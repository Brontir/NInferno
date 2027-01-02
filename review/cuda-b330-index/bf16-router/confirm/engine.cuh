// The BF16 router of a prompt's call (moe.cpp launch_wide_router). A warp takes 16 experts and
// walks K alone, as the register MMA's tile of four warps does, so a logit is summed in the same
// order and is the same to the byte at every width. That tile read x from global memory in every
// step of 32 values and waited for it 64 times over a K of 2,048. Here a CTA copies its columns'
// whole K into shared memory first, and its weights come eight steps ahead.
//
// A tile has 8 or 16 columns where the register MMA's has up to 64, so the grid reads each weight
// more often. That pays while the CTAs are few: 8 columns for one wave of the board's SMs, 16 for
// two, and the wider tile past that (decision 411).
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/common/memory.cuh"
#include "ops/moe/moe_gemm.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail::moe {

namespace {

constexpr int kWarps   = 4;
constexpr int kThreads = 32 * kWarps;
constexpr int kRows    = 16 * kWarps;
constexpr int kAhead   = 8;  // steps of a set of weight loads
constexpr int kPad     = 16; // values between two columns: their rows in banks apart

template <int NT>
__global__ __launch_bounds__(kThreads, NT == 1 ? 2 : 1) void staged_router_kernel(GemmArgs a) {
    using Decoder       = generic::Bf16Decoder;
    using Run           = typename Decoder::Run;
    constexpr int R     = Decoder::kRun;
    constexpr int kStep = 4 * R;
    extern __shared__ __align__(16) unsigned char staged_router_x[];
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int col0  = static_cast<int>(blockIdx.y) * 8 * NT;
    const int count = min(8 * NT, a.tokens - col0);
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int quad = lane & 3, group = lane >> 2;
    const int row   = static_cast<int>(blockIdx.x) * kRows + warp * 16 + group;
    const int k     = a.w.k;
    const int steps = k / kStep;
    const int pitch = k + kPad;
    auto* const x   = reinterpret_cast<__nv_bfloat16*>(staged_router_x);
    for (int c = warp; c < count; c += kWarps) {
        const auto* src =
            static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(col0 + c) * a.ldx;
        for (int p = 8 * lane; p < k; p += 8 * 32) {
            cp_async<16, Cache::cg>(x + c * pitch + p, src + p);
        }
    }
    cp_commit();

    using Runs      = Run[1][1][2];
    const auto load = [&](Runs(&set)[kAhead], int base) {
#pragma unroll
        for (int d = 0; d < kAhead; ++d) {
            if (base + d >= steps) break;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int l     = row + 8 * h;
                set[d][0][0][h] = l < a.rows ? Decoder::load(a.w, l, (base + d) * kStep + quad * R)
                                             : Decoder::zero();
            }
        }
    };
    Runs sets[2][kAhead];
    load(sets[0], 0);
    // The R8 gate/up's activations, the tasks spread over the grid (GemmArgs::xq).
    if (a.xq != nullptr) {
        const std::int64_t tasks  = static_cast<std::int64_t>(a.tokens) * (a.xq_ld / 32);
        const std::int64_t cta    = static_cast<std::int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
        const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * gridDim.y * kThreads;
        for (std::int64_t task = cta * kThreads + tid; task < tasks; task += stride) {
            quantize_x_task(static_cast<const __nv_bfloat16*>(a.xq), a.xq_ldx, a.xq_k, a.xq_ld,
                            task, a.xq_codes, a.xq_scales, a.xq_sums, a.xq_lanes, a.xq_group);
        }
    }
    cp_wait<0>();
    __syncthreads();

    const __nv_bfloat16* col[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int c = n * 8 + group;
        col[n]      = c < count ? x + c * pitch : nullptr;
    }
    float acc[1][1][NT][4]{};
    const auto compute = [&](const Runs(&set)[kAhead], int base) {
#pragma unroll
        for (int d = 0; d < kAhead; ++d) {
            if (base + d >= steps) break;
            generic::mma_step<Decoder, NT, R / 4, 1, 1>(acc, set[d], col, (base + d) * kStep, quad,
                                                        k);
        }
    };
#pragma unroll 1
    for (int base = 0; base < steps; base += 2 * kAhead) {
        load(sets[1], base + kAhead);
        compute(sets[0], base);
        load(sets[0], base + 2 * kAhead);
        compute(sets[1], base + kAhead);
    }

#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const int l = row + (e >= 2 ? 8 : 0);
        if (l >= a.rows) continue;
        const float bias = moe_bias(a, l);
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            const int c = n * 8 + 2 * quad + (e & 1);
            if (c >= count) continue;
            a.out_f32[static_cast<std::int64_t>(col0 + c) * a.rows + l] = acc[0][0][n][e] + bias;
        }
    }
}

// Each warp owns 16 experts and eight tokens. In one turn
// every lane reads one aligned vector from each operand row.
// Pair both loads before consuming the preceding turn.
__global__ __launch_bounds__(32) void paired_router(GemmArgs a) {
    const int tid = threadIdx.x, quad = tid % 4, group = (tid % 32) / 4;
    const int row0   = blockIdx.x * 16 + group;
    const int token0 = blockIdx.y * 8;
    pdl::wait_for_dependencies();
    if (tid == 0) pdl::trigger_dependents();
    constexpr int Depth = 8;
    const int k         = a.w.k;
    const int t         = min(token0 + group, a.tokens - 1);
    const auto* x =
        static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::int64_t>(t) * a.ldx + quad * 8;
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(a.w.codes) +
                    static_cast<std::int64_t>(row0) * k + quad * 8;

    struct Tile {
        uint4 lo, hi, b;
    };

    using Ring      = Tile[Depth];
    const auto load = [&](Ring& pipe, int at) {
#pragma unroll
        for (int j = 0; j < Depth; ++j) {
            int p      = at + 32 * j;
            pipe[j].lo = load_vec<uint4>(w + p);
            pipe[j].hi = load_vec<uint4>(w + 8 * k + p);
            pipe[j].b  = load_vec<uint4>(x + p);
        }
    };
    float c[4]         = {};
    const auto product = [&](const Ring& pipe) {
#pragma unroll
        for (int j = 0; j < Depth; ++j) {
            const auto v = pipe[j];
            mma_bf16(c[0], c[1], c[2], c[3], v.lo.x, v.hi.x, v.lo.y, v.hi.y, v.b.x, v.b.y);
            mma_bf16(c[0], c[1], c[2], c[3], v.lo.z, v.hi.z, v.lo.w, v.hi.w, v.b.z, v.b.w);
        }
    };
    Ring pipe[2];
    constexpr int stride = 32 * Depth;
    load(pipe[0], 0);
#pragma unroll 1
    for (int p = 0; p < k; p += 2 * stride) {
        load(pipe[1], p + stride);
        product(pipe[0]);
        if (p + 2 * stride < k) load(pipe[0], p + 2 * stride);
        product(pipe[1]);
    }
#pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = row0 + 8 * (i / 2), token = token0 + quad * 2 + (i & 1);
        if (token < a.tokens)
            a.out_f32[static_cast<std::int64_t>(token) * a.rows + row] = c[i] + moe_bias(a, row);
    }
}

template <int NT>
bool launch(const GemmArgs& a, cudaStream_t stream) {
    const std::size_t bytes = static_cast<std::size_t>(8 * NT) * (a.w.k + kPad) * 2;
    if (bytes > static_cast<std::size_t>(kMaxSharedBytesPerBlock)) { return false; }
    const auto kernel = staged_router_kernel<NT>;
    CUDA_CHECK(cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                    static_cast<int>(bytes)));
    CUDA_CHECK(pdl::launch({dim3((a.rows + kRows - 1) / kRows, (a.tokens + 8 * NT - 1) / (8 * NT)),
                            dim3(kThreads), bytes, stream},
                           a.pdl != 0, false, kernel, a));
    return true;
}

} // namespace

bool launch_stock(const GemmArgs& a, int sms, cudaStream_t stream) {
    if (!build_features().mma_bf16_native || a.w.k % 32 != 0 || a.ldx % 8 != 0 ||
        reinterpret_cast<std::uintptr_t>(a.x) % 16 != 0) {
        return false;
    }
    const auto ctas = [&](int columns) {
        return static_cast<std::int64_t>((a.rows + kRows - 1) / kRows) *
               ((a.tokens + columns - 1) / columns);
    };
    if (ctas(8) <= sms) { return launch<1>(a, stream); }
    return ctas(16) <= 2 * static_cast<std::int64_t>(sms) && launch<2>(a, stream);
}

bool launch_router_staged(const GemmArgs& a, int sms, cudaStream_t stream) {
    if (!build_features().mma_bf16_native || a.w.k % 32 != 0 || a.ldx % 8 != 0 ||
        reinterpret_cast<std::uintptr_t>(a.x) % 16 != 0) {
        return false;
    }
    const auto ctas = [&](int columns) {
        return static_cast<std::int64_t>((a.rows + kRows - 1) / kRows) *
               ((a.tokens + columns - 1) / columns);
    };
    // Two turns of eight 32-value steps. A warp replaces
    // each quarter of the CTA up to the narrow grid limit.
    if (!a.xq && a.rows % 16 == 0 && a.w.k % 512 == 0 &&
        static_cast<std::size_t>(a.w.k + kPad) * 16 <= kMaxSharedBytesPerBlock &&
        2 * ctas(8) <= sms) {
        const dim3 grid(a.rows / 16, (a.tokens + 7) / 8);
        CUDA_CHECK(pdl::launch({grid, dim3(32), 0, stream}, a.pdl != 0, false, paired_router, a));
        return true;
    }
    if (ctas(8) <= sms) { return launch<1>(a, stream); }
    return ctas(16) <= 2 * static_cast<std::int64_t>(sms) && launch<2>(a, stream);
}

} // namespace ninferno::ops::detail::moe
