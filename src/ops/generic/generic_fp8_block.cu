// FP8 E4M3 weights with 128x128 block scales (FP8_E4M3FN_B128_F32) times E4M3 activations scaled
// per token and 128 values, on the E4M3 tensor-core MMA (sm_89 on), for prefill calls (#1254).
//
// A 128-value K tile is one scale block of both operands: its MMA sum is folded into the FP32
// accumulator times the token's activation scale and the weight block's scale, as the block-scaled
// checkpoints (DeepSeek, Qwen3 FP8) define the product. The register MMA's A16 path decodes the
// codes to BF16 and runs the BF16 MMA, half the E4M3 MMA's rate on every chip that has both.

#include "core/per_device.h"
#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/common/route_probe.h"
#include "ninferno/ops/prefill_routes.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <atomic>
#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail::generic {
namespace {

constexpr int kBM      = 128; // tokens a CTA
constexpr int kBN      = 128; // weight rows a CTA (SwiGLU: 64 gate and 64 up rows, eight by eight)
constexpr int kBK      = 128; // one scale block
constexpr int kStages  = 3;
constexpr int kWarpsT  = 2;
constexpr int kWarpsR  = 4;
constexpr int kWT      = kBM / kWarpsT; // 64 tokens a warp
constexpr int kWR      = kBN / kWarpsR; // 32 weight rows a warp
constexpr int kMT      = kWT / 16;
constexpr int kMR      = kWR / 8;
constexpr int kKSteps  = kBK / 32;
constexpr int kThreads = kWarpsT * kWarpsR * 32;
constexpr int kSmemBytes  = kStages * (kBM + kBN) * kBK;
constexpr int kQuantWarps = 8;

static_assert(kWR % 16 == 0, "SwiGLU pairs a gate MMA row group with the up group after it");

// 16-byte segment s of a 128-byte tile row r, XOR-swizzled so that ldmatrix's eight rows of one
// logical segment land in eight banks groups.
__device__ __forceinline__ int swizzled(int row, int segment) {
    return row * kBK + ((segment ^ (row & 7)) << 4);
}

// The parent weight row of tile row `tile_row` in row block `block_row`, and its local output
// row: under SwiGLU gate and up rows interleave in groups of eight (w4a4_local_row).
template <bool SwiGlu>
__device__ __forceinline__ int parent_row(const GemmArgs& a, int block_row, int tile_row) {
    if constexpr (SwiGlu) {
        const int g = tile_row >> 3;
        const int l = block_row * (kBN / 2) + (g >> 1) * 8 + (tile_row & 7);
        return a.row_begin + l + ((g & 1) ? a.up_offset : 0);
    } else {
        return a.row_begin + block_row * kBN + tile_row;
    }
}

__global__ __launch_bounds__(kQuantWarps *
                             32) void fp8_block_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                                int ldx, int k, int tokens,
                                                                std::uint8_t* __restrict__ codes,
                                                                float* __restrict__ scales) {
    const int groups = k / kBK;
    const int task   = static_cast<int>(blockIdx.x) * kQuantWarps + (threadIdx.x >> 5);
    const int lane   = threadIdx.x & 31;
    if (task >= tokens * groups) return;
    const int token   = task / groups;
    const int group   = task - token * groups;
    const uint2 raw   = *reinterpret_cast<const uint2*>(x + static_cast<std::int64_t>(token) * ldx +
                                                        group * kBK + lane * 4);
    const float2 v0   = bf16x2_bits_to_float2(raw.x);
    const float2 v1   = bf16x2_bits_to_float2(raw.y);
    float m           = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v1.x), fabsf(v1.y)));
    m                 = warp_max(m);
    const float scale = m > 0.0F ? m / 448.0F : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto lo       = __nv_cvt_float2_to_fp8x2(make_float2(v0.x * inverse, v0.y * inverse),
                                                   __NV_SATFINITE, __NV_E4M3);
    const auto hi       = __nv_cvt_float2_to_fp8x2(make_float2(v1.x * inverse, v1.y * inverse),
                                                   __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<std::uint32_t*>(codes + static_cast<std::int64_t>(token) * k + group * kBK +
                                      lane * 4) =
        static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
    if (lane == 0) scales[static_cast<std::int64_t>(token) * groups + group] = scale;
}

template <Epilogue E>
__global__ __launch_bounds__(kThreads, 1) void fp8_block_kernel(GemmArgs a,
                                                                const std::uint8_t* __restrict__ xq,
                                                                const float* __restrict__ xs) {
    constexpr bool kSwiGlu = E == Epilogue::SwiGlu;
    extern __shared__ __align__(128) std::uint8_t smem[];
    std::uint8_t* act_sh = smem;
    std::uint8_t* wgt_sh = smem + kStages * kBM * kBK;

    const int tid         = static_cast<int>(threadIdx.x);
    const int warp        = tid >> 5;
    const int lane        = tid & 31;
    const int warp_t      = warp / kWarpsR;
    const int warp_r      = warp % kWarpsR;
    const int k           = a.k;
    const int ktiles      = k / kBK;
    const int block_row   = static_cast<int>(blockIdx.x);
    const int token_begin = static_cast<int>(blockIdx.y) * kBM;
    const auto* codes     = a.codes;
    const auto* wscales   = reinterpret_cast<const float*>(a.scales);

    // The weight block rows of this tile: one for Store / AddResidual (the 128 rows of a
    // 128-aligned tile), the gate's and the up's under SwiGLU (64-aligned halves).
    const int gate_block = parent_row<kSwiGlu>(a, block_row, 0) >> 7;
    const int up_block   = kSwiGlu ? parent_row<kSwiGlu>(a, block_row, 8) >> 7 : gate_block;

    auto stage = [&](int slot, int kt) {
        const int k0     = kt * kBK;
        std::uint8_t* as = act_sh + slot * kBM * kBK;
        std::uint8_t* ws = wgt_sh + slot * kBN * kBK;
#pragma unroll
        for (int i = 0; i < (kBM * 8) / kThreads; ++i) {
            const int task  = tid + i * kThreads;
            const int row   = task >> 3;
            const int seg   = task & 7;
            const int token = token_begin + row;
            const bool ok   = token < a.tokens;
            cp_async_zfill<16, Cache::cg>(
                as + swizzled(row, seg),
                xq + static_cast<std::int64_t>(ok ? token : 0) * k + k0 + seg * 16, ok ? 16 : 0);
        }
#pragma unroll
        for (int i = 0; i < (kBN * 8) / kThreads; ++i) {
            const int task = tid + i * kThreads;
            const int row  = task >> 3;
            const int seg  = task & 7;
            const int pr   = parent_row<kSwiGlu>(a, block_row, row);
            cp_async<16, Cache::cg>(ws + swizzled(row, seg),
                                    codes + static_cast<std::int64_t>(pr) * k + k0 + seg * 16);
        }
    };

#pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < ktiles) stage(s, s);
        cp_commit();
    }

    float acc[kMT][kMR][4] = {};
    const int a_row_offset = (lane & 7) + (((lane >> 3) & 1) << 3);
    const int a_seg_offset = lane >> 4;
    const int b_row_offset = lane & 7;
    const int b_seg_offset = (lane >> 3) & 1;
    const int acc_token    = lane >> 2;

#pragma unroll 1
    for (int kt = 0; kt < ktiles; ++kt) {
        // The fold's scales, read ahead of the wait.
        float token_scale[kMT][2];
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int token = token_begin + warp_t * kWT + mt * 16 + acc_token + h * 8;
                token_scale[mt][h] =
                    token < a.tokens ? __ldg(xs + static_cast<std::int64_t>(token) * ktiles + kt)
                                     : 0.0F;
            }
        }
        const float gate_scale =
            __ldg(wscales + static_cast<std::int64_t>(gate_block) * a.scale_tiles + kt);
        const float up_scale =
            kSwiGlu ? __ldg(wscales + static_cast<std::int64_t>(up_block) * a.scale_tiles + kt)
                    : gate_scale;

        cp_wait<kStages - 2>();
        __syncthreads();
        const int next = kt + kStages - 1;
        if (next < ktiles) stage(next % kStages, next);
        cp_commit();

        const std::uint8_t* as  = act_sh + (kt % kStages) * kBM * kBK;
        const std::uint8_t* ws  = wgt_sh + (kt % kStages) * kBN * kBK;
        float part[kMT][kMR][4] = {};
#pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            unsigned af[kMT][4];
            unsigned bf[kMR][2];
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                const int row = warp_t * kWT + mt * 16 + a_row_offset;
                ldmatrix_x4(af[mt][0], af[mt][1], af[mt][2], af[mt][3],
                            smem_addr(as + swizzled(row, ks * 2 + a_seg_offset)));
            }
#pragma unroll
            for (int mr = 0; mr < kMR; ++mr) {
                const int row = warp_r * kWR + mr * 8 + b_row_offset;
                ldmatrix_x2(bf[mr][0], bf[mr][1],
                            smem_addr(ws + swizzled(row, ks * 2 + b_seg_offset)));
            }
#pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
                for (int mr = 0; mr < kMR; ++mr) {
                    mma_fp8_e4m3(part[mt][mr][0], part[mt][mr][1], part[mt][mr][2], part[mt][mr][3],
                                 af[mt][0], af[mt][1], af[mt][2], af[mt][3], bf[mr][0], bf[mr][1]);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
            for (int mr = 0; mr < kMR; ++mr) {
                // Under SwiGLU the warp's MMA row groups alternate gate, up (kWR % 16 == 0).
                const float w  = (kSwiGlu && (mr & 1)) ? up_scale : gate_scale;
                const float s0 = token_scale[mt][0] * w;
                const float s1 = token_scale[mt][1] * w;
                acc[mt][mr][0] = fmaf(part[mt][mr][0], s0, acc[mt][mr][0]);
                acc[mt][mr][1] = fmaf(part[mt][mr][1], s0, acc[mt][mr][1]);
                acc[mt][mr][2] = fmaf(part[mt][mr][2], s1, acc[mt][mr][2]);
                acc[mt][mr][3] = fmaf(part[mt][mr][3], s1, acc[mt][mr][3]);
            }
        }
    }
    cp_wait<0>();

    const int acc_row = 2 * (lane & 3);
#pragma unroll
    for (int mt = 0; mt < kMT; ++mt) {
#pragma unroll
        for (int mr = 0; mr < kMR; mr += (kSwiGlu ? 2 : 1)) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int token = token_begin + warp_t * kWT + mt * 16 + acc_token + (i >> 1) * 8;
                const int tile_row = warp_r * kWR + mr * 8 + acc_row + (i & 1);
                const int local    = w4a4_local_row<kSwiGlu, kBN>(block_row, tile_row);
                if (local >= a.rows || token >= a.tokens) continue;
                float value = acc[mt][mr][i];
                if constexpr (kSwiGlu) value = generic_gate(a, value) * acc[mt][mr + 1][i];
                store_output<E>(a, local, token, value);
            }
        }
    }
}

template <Epilogue E>
void launch_fp8_block_tile(const GemmArgs& a, const std::uint8_t* xq, const float* xs,
                           cudaStream_t s) {
    const auto kernel = fp8_block_kernel<E>;
    static ::ninferno::PerDevice<bool> sized;
    constexpr int kRowsPerBlock = E == Epilogue::SwiGlu ? kBN / 2 : kBN;
    const dim3 grid(static_cast<unsigned>((a.rows + kRowsPerBlock - 1) / kRowsPerBlock),
                    static_cast<unsigned>((a.tokens + kBM - 1) / kBM));
    if (KernelResources* described = kernel_describe_target()) {
        cudaFuncAttributes attributes{};
        CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
        describe_kernel(*described, attributes, grid, kThreads, kSmemBytes, false);
        return;
    }
    ::ninferno::allow_dynamic_smem(sized, kernel, kSmemBytes);
    kernel<<<grid, kThreads, kSmemBytes, s>>>(a, xq, xs);
    CUDA_CHECK(cudaGetLastError());
}

std::atomic<std::uint64_t> calls{0};

std::size_t aligned256(std::size_t bytes) {
    return (bytes + 255U) & ~static_cast<std::size_t>(255U);
}

} // namespace

std::uint64_t fp8_block_a8_call_count() noexcept { return calls.load(std::memory_order_relaxed); }

bool fp8_block_a8_admits(QType qtype, LinearPolicy policy, std::int32_t k, std::int32_t tokens) {
    return qtype == QType::FP8_E4M3FN_B128_F32 && allows_a8(policy) && current_features().mma_fp8 &&
           route_probe_state.quantized_act != 0 && !invariant_routes_active() &&
           tokens >= kPrefillBandMinTokens && k > 0 && (k % kBK) == 0;
}

std::size_t fp8_block_a8_workspace_bytes(std::int32_t k, std::int32_t tokens) {
    const auto t  = static_cast<std::size_t>(tokens);
    const auto kk = static_cast<std::size_t>(k);
    return aligned256(t * kk) + aligned256(t * (kk / kBK) * sizeof(float)) + 256U;
}

bool fp8_block_a8_shape(const GemmArgs& a, Epilogue epilogue) {
    const int row_align = epilogue == Epilogue::SwiGlu ? kBN / 2 : kBN;
    return a.k > 0 && (a.k % kBK) == 0 && a.scale_tiles == a.k / kBK && a.rows > 0 &&
           (a.rows % row_align) == 0 && (a.row_begin % row_align) == 0 &&
           (epilogue != Epilogue::SwiGlu || (a.up_offset % row_align) == 0) && (a.ldx % 4) == 0 &&
           (reinterpret_cast<std::uintptr_t>(a.x) % 8) == 0 && a.tokens > 0;
}

void launch_fp8_block_a8(Epilogue epilogue, const GemmArgs& a, WorkspaceArena& workspace,
                         cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto t       = static_cast<std::size_t>(a.tokens);
    const DeviceSpan c = workspace.alloc_bytes(t * static_cast<std::size_t>(a.k), 256);
    const DeviceSpan s =
        workspace.alloc_bytes(t * static_cast<std::size_t>(a.k / kBK) * sizeof(float), 256);
    auto* xq        = static_cast<std::uint8_t*>(c.data);
    auto* xs        = static_cast<float*>(s.data);
    const int tasks = a.tokens * (a.k / kBK);
    if (kernel_describe_target() == nullptr) {
        fp8_block_quantize_kernel<<<static_cast<unsigned>((tasks + kQuantWarps - 1) / kQuantWarps),
                                    kQuantWarps * 32, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, a.tokens, xq, xs);
        CUDA_CHECK(cudaGetLastError());
        calls.fetch_add(1, std::memory_order_relaxed);
    }
    switch (epilogue) {
    case Epilogue::Store:
        launch_fp8_block_tile<Epilogue::Store>(a, xq, xs, stream);
        return;
    case Epilogue::AddResidual:
        launch_fp8_block_tile<Epilogue::AddResidual>(a, xq, xs, stream);
        return;
    case Epilogue::SwiGlu:
        launch_fp8_block_tile<Epilogue::SwiGlu>(a, xq, xs, stream);
        return;
    }
    throw std::invalid_argument("fp8 block A8: unknown epilogue");
}

} // namespace ninferno::ops::detail::generic
