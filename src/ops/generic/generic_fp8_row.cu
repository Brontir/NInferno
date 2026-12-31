// FP8 E4M3 weights of any [N,K] with one multiplier a row (BF16 or FP32) times E4M3 activations
// scaled per token, on the E4M3 tensor-core MMA (sm_89 on): the tile of Qwen3.8-27B's registered
// shapes (fp8_a8_tma_mma.cuh; without TMA the cp.async tile it extends) with K, the first row and
// the epilogue of a generic call.
//
// An output is one sum over K in order at either depth of the tile, so a token's bytes do not
// depend on the call's width.

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/generic/generic_fp8_block.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/generic_tile_finish.cuh"
#include "ops/linear/fp8/fp8_template_launch.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail::generic {

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 89
// No E4M3 mma.sync: fp8_block_refusal keeps every call from here.
void launch_fp8_row_a8(int, Epilogue, const GemmArgs&, bool, WorkspaceArena*, cudaStream_t) {
    throw std::logic_error("generic FP8 row tile: needs the E4M3 MMA (sm_89)");
}
#else
namespace {

constexpr int kQuantThreads = 256;

// One CTA a token: its largest magnitude, then its codes, by the arithmetic of the registered
// shapes' quantizer (fp8_a8.cu). The row is read twice, the second time from L1.
__global__ __launch_bounds__(kQuantThreads,
                             2) void fp8_row_quantize_kernel(const __nv_bfloat16* __restrict__ x,
                                                             int ldx, int k,
                                                             std::uint8_t* __restrict__ codes,
                                                             float* __restrict__ scales) {
    __shared__ float maxima[kQuantThreads / 32];
    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const auto* from  = reinterpret_cast<const uint2*>(x + static_cast<std::int64_t>(token) * ldx);
    auto* to          = reinterpret_cast<unsigned*>(codes + static_cast<std::int64_t>(token) * k);
    const int quarter = k / 4;

    auto held = __float2bfloat162_rn(0.0F);
    for (int i = tid; i < quarter; i += kQuantThreads) {
        const uint2 v = load_ldg<uint2>(from + i);
        held          = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.x)));
        held          = __hmax2(held, __habs2(load_vec<__nv_bfloat162>(&v.y)));
    }
    const float2 pair = __bfloat1622float2(held);
    const float most  = warp_max(fmaxf(pair.x, pair.y));
    if (lane == 0) maxima[tid >> 5] = most;
    __syncthreads();
    const float largest = warp_max(lane < kQuantThreads / 32 ? maxima[lane] : 0.0F);
    const float scale   = largest > 0.0F ? largest / 448.0F : 0.0F;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto encode   = [&](unsigned bits) {
        const float2 v = bf16x2_bits_to_float2(bits);
        return static_cast<unsigned>(__nv_cvt_float2_to_fp8x2(
            make_float2(v.x * inverse, v.y * inverse), __NV_SATFINITE, __NV_E4M3));
    };
    for (int i = tid; i < quarter; i += kQuantThreads) {
        const uint2 v = load_ldg<uint2>(from + i);
        to[i]         = encode(v.x) | (encode(v.y) << 16);
    }
    if (tid == 0) scales[token] = scale;
}

// The gate rows of a warp, then its up rows `up_offset` below them.
template <class Schedule>
struct CallPairs {
    static constexpr bool kPaired          = true;
    static constexpr bool kWarpPaired      = true;
    static constexpr bool kContiguousPairs = true;
    int up_offset;
    int plane_rows; // the rows the codes' TMA map spans

    __device__ __forceinline__ int weight_row(int begin, int row, int) const {
        constexpr int half = Schedule::kWarpRows / 2;
        const int within   = row % Schedule::kWarpRows;
        return begin + row / Schedule::kWarpRows * half + within % half +
               (within >= half ? up_offset : 0);
    }
};

// The tile has multiplied a sum by its token's and its row's scale (fp8_finish_mma_tile).
struct ScaledRows {
    __device__ __forceinline__ float operator()(const GemmArgs&, int) const { return 1.0F; }
};

template <class Tile, Epilogue E, class Scale>
void launch_tile(const GemmArgs& a, const Fp8A8Workspace& x, cudaStream_t stream) {
    constexpr bool kPair = E == Epilogue::SwiGlu;
    using Finish         = TileFinish<E, ScaledRows>;
#    if NINFERNO_BUILD_ARCH >= 90
    using S = Tile;
#    else
    using S = typename Tile::Base;
#    endif
    using Rows = std::conditional_t<kPair, CallPairs<S>, Fp8IdentityRows>;
    const Fp8A8Operands<Scale> p{.x        = x.codes,
                                 .x_scales = x.scales,
                                 .codes    = a.codes + static_cast<std::int64_t>(a.row_begin) * a.k,
                                 .scales   = reinterpret_cast<const Scale*>(a.scales) + a.row_begin,
                                 .rows     = kPair ? 2 * a.rows : a.rows,
                                 .k        = a.k,
                                 .tokens   = a.tokens};
    Rows rows{};
    if constexpr (kPair) rows = {a.up_offset, a.up_offset + a.rows};
    // A described launch (route_resources) names the matrix kernel, not the quantizer.
    if (KernelResources* described = kernel_describe_target()) {
        const auto describe = [&](auto kernel, int bytes) {
            cudaFuncAttributes attributes{};
            CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
            const int grid = p.rows / S::kBlockRows * div_up(a.tokens, S::kBlockTokens);
            describe_kernel(*described, attributes, dim3(grid), S::kThreads, bytes, false);
        };
        const auto pick = [&]<bool Full>() {
#    if NINFERNO_BUILD_ARCH >= 90
            describe(fp8_a8_tma_mma_kernel<S, Full, TileFinishOutput, Finish, false, Rows, Scale>,
                     fp8_tma_scratch_bytes<S, Finish> + S::kBarrierBytes);
#    else
            describe(fp8_a8_mma_kernel<S, Full, Finish, TileFinishOutput, Rows, Scale>,
                     fp8_mma_shared_bytes<S, Finish>);
#    endif
        };
        if (a.tokens % S::kBlockTokens == 0)
            pick.template operator()<true>();
        else
            pick.template operator()<false>();
        return;
    }
#    if NINFERNO_BUILD_ARCH >= 90
    launch_fp8_a8_tma_mma_native<S>(p, TileFinishOutput{}, Finish{a, {}}, stream, nullptr, rows);
#    else
    launch_fp8_a8_mma_typed<S>(p, TileFinishOutput{}, Finish{a, {}}, stream, rows);
#    endif
}

template <class Tile, class Scale>
void launch_tile(Epilogue epilogue, const GemmArgs& a, const Fp8A8Workspace& x,
                 cudaStream_t stream) {
    switch (epilogue) {
    case Epilogue::Store:
        return launch_tile<Tile, Epilogue::Store, Scale>(a, x, stream);
    case Epilogue::AddResidual:
        return launch_tile<Tile, Epilogue::AddResidual, Scale>(a, x, stream);
    case Epilogue::SwiGlu:
        return launch_tile<Tile, Epilogue::SwiGlu, Scale>(a, x, stream);
    }
    throw std::invalid_argument("generic FP8 row tile: unknown epilogue");
}

} // namespace

void launch_fp8_row_a8(int schedule, Epilogue epilogue, const GemmArgs& a, bool f32_scales,
                       WorkspaceArena* workspace, cudaStream_t stream) {
    const auto tile = [&](const Fp8A8Workspace& x) {
        const auto launch = [&]<class Tile>() {
            static_assert(Tile::kBlockK == kFp8BlockK);
            if (f32_scales) return launch_tile<Tile, float>(epilogue, a, x, stream);
            launch_tile<Tile, __nv_bfloat16>(epilogue, a, x, stream);
        };
        // The tiles of kFp8BlockSchedules.
        if (schedule == 0)
            return launch.template operator()<Fp8A8TmaMmaSchedule<128, 128, 128, 2, 4, 3, 1>>();
        if (schedule == 1)
            return launch.template operator()<Fp8A8TmaMmaSchedule<128, 256, 128, 2, 4, 2, 1>>();
        if (schedule == 2)
            return launch.template operator()<Fp8A8TmaMmaSchedule<64, 64, 128, 2, 2, 3, 2>>();
        if (schedule == 3)
            return launch.template operator()<Fp8A8TmaMmaSchedule<32, 128, 128, 1, 4, 2, 2>>();
        throw std::invalid_argument("generic FP8 row tile: unknown schedule");
    };
    if (kernel_describe_target() != nullptr) return tile({});
    if (workspace == nullptr) throw std::invalid_argument("generic FP8 row tile: no workspace");
    auto scope   = workspace->scope();
    const auto x = allocate_fp8_a8_workspace(*workspace, a.tokens, a.k);
    fp8_row_quantize_kernel<<<static_cast<unsigned>(a.tokens), kQuantThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(a.x), a.ldx, a.k, x.codes, x.scales);
    CUDA_CHECK(cudaGetLastError());
    note_fp8_block_a8_call();
    tile(x);
}
#endif

} // namespace ninferno::ops::detail::generic
