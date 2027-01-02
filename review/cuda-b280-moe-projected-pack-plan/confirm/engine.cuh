// Routing kernels of the generic MoE Op: top-k selection, the expert-major slot plan with its job
// list, and the weighted combine. Every one is deterministic: the selection breaks exact ties
// toward the lower expert id, the plan orders an expert's slots by assignment (token-major, then
// rank), and the combine adds a token's experts in rank order.
#include "ops/moe/moe_route.cuh"
#include "ops/moe/moe_route_short.cuh"

#include "core/per_device.h"
#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/common/arch_limits.h"
#include "ops/moe/moe_internal.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops::detail::moe {
namespace {

constexpr int kSelectWarps    = 8;
// Warps that plan a short call: one assignment a lane, 16 tokens of top-8.
constexpr int kPlanShortWarps = 4;
// A combine CTA covers 64 runs of eight features of one token: a token of 2048..2816 features
// spreads over four to six CTAs instead of one.
constexpr int kCombineThreads = 64;
// Experts whose runs a thread has in flight before it sums them.
constexpr int kCombineBatch = 8;

// The caller already supplied every logit after its rounding boundary.
// Only the expert activation (a.xq, not a.x) needs R8 packing.
template <bool Quantize>
__global__ void projected_router_kernel(GemmArgs a) {
    pdl::wait_for_dependencies();
    const auto* logits        = static_cast<const __nv_bfloat16*>(a.x);
    const std::int64_t start  = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    const std::int64_t n      = static_cast<std::int64_t>(a.tokens) * a.rows;
    for (std::int64_t i = start; i < n; i += stride) { a.out_f32[i] = __bfloat162float(logits[i]); }
    if constexpr (Quantize) {
        const std::int64_t tasks = static_cast<std::int64_t>(a.tokens) * (a.xq_ld / 32);
        for (std::int64_t i = start; i < tasks; i += stride) {
            quantize_x_task(static_cast<const __nv_bfloat16*>(a.xq), a.xq_ldx, a.xq_k, a.xq_ld, i,
                            a.xq_codes, a.xq_scales, a.xq_sums, a.xq_lanes, a.xq_group);
        }
    }
}

void old_projected(const GemmArgs& args, cudaStream_t stream) {
    constexpr int threads = 128;
    const auto rows       = std::max(args.rows, args.xq_ld / 32);
    const auto work       = static_cast<std::int64_t>(args.tokens) * rows;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>((work + threads - 1) / threads, 4096));
    const auto kernel =
        args.xq != nullptr ? projected_router_kernel<true> : projected_router_kernel<false>;
    CUDA_CHECK(
        pdl::launch({dim3(blocks), dim3(threads), 0, stream}, args.pdl != 0, true, kernel, args));
}

// plan_short needs 32 assignment words and 16 ballot words per planning warp.
// Selection owns the rest, one row of ranks or scores per token. All 16 rows still fit in 48 KiB.
constexpr int kWidePlanWords = (32 + 16) * kPlanShortWarps;

constexpr std::size_t wide_shared_bytes(int tokens) {
    return kWidePlanWords * sizeof(int) + tokens * kWideExperts * sizeof(unsigned);
}

static_assert(wide_shared_bytes(kPlanWarps) <= kStaticSharedBytesPerBlock);

// Distribute a row across a power of two warps. Only the maximum reduction
// crosses warps. The selecting warp still sums the original sixteen values per
// lane and uses the same butterfly, including the final ordered renormalization.
template <int PerRow>
__device__ __forceinline__ void stage_softmax(const SelectArgs& s, int tid, int* peaks,
                                              unsigned* scores) {
    static_assert(PerRow > 0 && (PerRow & (PerRow - 1)) == 0);
    constexpr int stride = 32 * PerRow;
    constexpr int items  = kWideExperts / stride;
    const int token = tid / stride, slot = tid % stride;
    float values[items];
    float peak = -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < items; ++j) {
        const int e = slot + j * stride;
        const float u =
            token < s.tokens && e < s.experts ? s.logits[token * s.experts + e] : -CUDART_INF_F;
        values[j] = u;
        peak      = fmaxf(peak, u);
    }
#pragma unroll
    for (int o = 16; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffU, peak, o));
    if ((tid & 31) == 0) peaks[tid / 32] = __float_as_int(peak);
    __syncthreads();
    peak = __int_as_float(peaks[token * PerRow + tid % PerRow]);
#pragma unroll
    for (int o = PerRow / 2; o; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffU, peak, o));
    if (token < s.tokens) {
#pragma unroll
        for (int j = 0; j < items; ++j) {
            scores[token * kWideExperts + slot + stride * j] =
                __float_as_uint(expf(values[j] - peak));
        }
    }
}

template <int Warps, bool SigmoidWindow = false, int ScoreWarps = 0, typename... Projected>
__global__ __launch_bounds__(Warps * 32) void select_plan_wide_kernel(SelectArgs s, PlanArgs p,
                                                                      Projected... projected) {
    static_assert(Warps >= kPlanShortWarps);
    constexpr bool Prepared = ScoreWarps != 0;
    static_assert(sizeof...(Projected) == 1 ? SigmoidWindow : !(Prepared && SigmoidWindow));
    static_assert(!Prepared || ScoreWarps <= Warps);
    extern __shared__ __align__(16) int plan_smem[];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    auto* scores = reinterpret_cast<unsigned*>(plan_smem + kWidePlanWords);
    if constexpr (sizeof...(Projected) != 0) {
        pdl::wait_for_dependencies();
        s.sigmoid = 1;
    }
    if constexpr (Prepared && !SigmoidWindow) {
        s.sigmoid = 0;
        stage_softmax<ScoreWarps>(s, tid, plan_smem, scores);
        __syncthreads();
    } else if constexpr (Prepared) {
        // For up to four scores per lane, share the sigmoid work across the CTA.
        // Each warp later selects from its own row in the existing scratch.
        const auto* input = (projected, ...);
        for (int i = tid; i < s.tokens * kWideExperts; i += Warps * 32) {
            const int token = i / kWideExperts, e = i % kWideExperts;
            if (e < s.experts) {
                const float v = __bfloat162float(input[token * s.experts + e]);
                scores[i]     = __float_as_uint(1.0F / (1.0F + expf(-v)));
            }
        }
        __syncthreads();
    }
    if (warp < s.tokens) {
        if constexpr (sizeof...(Projected) != 0) {
            select_token_lanes<16, false, true, true, Prepared>(ProjectedRow{s, (projected, ...)},
                                                                warp, lane, plan_smem,
                                                                scores + warp * kWideExperts);
        } else {
            select_token_lanes<16, false, true, SigmoidWindow, Prepared>(
                s, warp, lane, plan_smem, scores + warp * kWideExperts);
        }
    }
    __syncthreads();
    auto* workspace = reinterpret_cast<unsigned*>(plan_smem + kPlanShortWarps * 32);
    if (p.assignments <= 32) {
        plan_short<1>(p, warp, lane, plan_smem, workspace);
    } else if (p.assignments <= 64) {
        plan_short<2>(p, warp, lane, plan_smem, workspace);
    } else {
        plan_short<kPlanShortWarps>(p, warp, lane, plan_smem, workspace);
    }
}

template <int Warps, bool SigmoidWindow, int ScoreWarps, typename... Projected>
__device__ __forceinline__ void wide_plan_body(SelectArgs s, PlanArgs p, Projected... projected) {
    static_assert(Warps >= kPlanShortWarps);
    constexpr bool Prepared = ScoreWarps != 0;
    static_assert(sizeof...(Projected) == 1 ? SigmoidWindow : !(Prepared && SigmoidWindow));
    static_assert(!Prepared || ScoreWarps <= Warps);
    extern __shared__ __align__(16) int plan_smem[];
    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    auto* scores = reinterpret_cast<unsigned*>(plan_smem + kWidePlanWords);
    if constexpr (sizeof...(Projected) != 0) {
        pdl::wait_for_dependencies();
        s.sigmoid = 1;
    }
    if constexpr (Prepared && !SigmoidWindow) {
        s.sigmoid = 0;
        stage_softmax<ScoreWarps>(s, tid, plan_smem, scores);
        __syncthreads();
    } else if constexpr (Prepared) {
        // For up to four scores per lane, share the sigmoid work across the CTA.
        // Each warp later selects from its own row in the existing scratch.
        const auto* input = (projected, ...);
        for (int i = tid; i < s.tokens * kWideExperts; i += Warps * 32) {
            const int token = i / kWideExperts, e = i % kWideExperts;
            if (e < s.experts) {
                const float v = __bfloat162float(input[token * s.experts + e]);
                scores[i]     = __float_as_uint(1.0F / (1.0F + expf(-v)));
            }
        }
        __syncthreads();
    }
    if (warp < s.tokens) {
        if constexpr (sizeof...(Projected) != 0) {
            select_token_lanes<16, false, true, true, Prepared>(ProjectedRow{s, (projected, ...)},
                                                                warp, lane, plan_smem,
                                                                scores + warp * kWideExperts);
        } else {
            select_token_lanes<16, false, true, SigmoidWindow, Prepared>(
                s, warp, lane, plan_smem, scores + warp * kWideExperts);
        }
    }
    __syncthreads();
    auto* workspace = reinterpret_cast<unsigned*>(plan_smem + kPlanShortWarps * 32);
    if (p.assignments <= 32) {
        plan_short<1>(p, warp, lane, plan_smem, workspace);
    } else if (p.assignments <= 64) {
        plan_short<2>(p, warp, lane, plan_smem, workspace);
    } else {
        plan_short<kPlanShortWarps>(p, warp, lane, plan_smem, workspace);
    }
}

struct ProjectedPack {
    const __nv_bfloat16* input;
    std::int8_t* codes;
    float* scales;
    float* sums;
    int ldx, k, ld, lanes, group;
};

template <int Warps, int ScoreWarps>
__global__ __launch_bounds__(Warps * 32) void packed_plan(SelectArgs s, PlanArgs p,
                                                          const __nv_bfloat16* scores,
                                                          ProjectedPack q) {
    if (blockIdx.x == 0) {
        wide_plan_body<Warps, true, ScoreWarps>(s, p, scores);
        return;
    }
    pdl::wait_for_dependencies();
    const auto task = static_cast<std::int64_t>(blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (task < static_cast<std::int64_t>(s.tokens) * (q.ld / 32)) {
        quantize_x_task(q.input, q.ldx, q.k, q.ld, task, q.codes, q.scales, q.sums, q.lanes,
                        q.group);
    }
}
void old_plan(const SelectArgs& select,const PlanArgs& plan,cudaStream_t stream){
 const bool short_tokens=select.tokens<=kSelectWarps;
        const auto kernel = select.sigmoid ? (short_tokens ? select_plan_wide_kernel<kSelectWarps, true>
                                                    : select_plan_wide_kernel<kPlanWarps, true>)
                                           : (short_tokens ? select_plan_wide_kernel<kSelectWarps>
                                                    : select_plan_wide_kernel<kPlanWarps>);
        const unsigned threads = 32 * (short_tokens ? kSelectWarps : kPlanWarps);
        CUDA_CHECK(pdl::launch({dim3(1), dim3(threads), wide_shared_bytes(select.tokens), stream},
                               false, true, kernel, select, plan));
}
bool try_packed_plan(const SelectArgs& select, const PlanArgs& plan, const GemmArgs& a,
                     cudaStream_t stream, bool pdl) {
    if (a.xq == nullptr || !select.sigmoid || select.tokens > kPlanWarps || select.experts <= 256 ||
        select.experts > kWideExperts || plan.assignments > kPlanShortWarps * 32) {
        return false;
    }

    const ProjectedPack q{static_cast<const __nv_bfloat16*>(a.xq),
                          a.xq_codes,
                          a.xq_scales,
                          a.xq_sums,
                          a.xq_ldx,
                          a.xq_k,
                          a.xq_ld,
                          a.xq_lanes,
                          a.xq_group};
    constexpr int per_lane = 4;
    const bool share       = select.tokens * kWideExperts <= per_lane * kPlanWarps * 32;
    const bool narrow      = !share && select.tokens <= kSelectWarps;
    const auto kernel      = share    ? packed_plan<kPlanWarps, kPlanWarps>
                             : narrow ? packed_plan<kSelectWarps, 0>
                                      : packed_plan<kPlanWarps, 0>;
    const unsigned threads = 32 * (narrow ? kSelectWarps : kPlanWarps);
    const auto tasks       = static_cast<std::int64_t>(select.tokens) * (q.ld / 32);
    const auto blocks      = 1 + static_cast<unsigned>((tasks + threads - 1) / threads);
    CUDA_CHECK(pdl::launch({dim3(blocks), dim3(threads), wide_shared_bytes(select.tokens), stream},
                           pdl, true, kernel, select, plan, static_cast<const __nv_bfloat16*>(a.x),
                           q));
    return true;
}

}}
