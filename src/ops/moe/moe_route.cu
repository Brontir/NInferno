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

template <int PerLane>
__global__ __launch_bounds__(kSelectWarps * 32) void select_kernel(SelectArgs a) {
    const int lane  = static_cast<int>(threadIdx.x) & 31;
    const int token = static_cast<int>(blockIdx.x) * kSelectWarps + (static_cast<int>(threadIdx.x) >> 5);
    if (token >= a.tokens) return;
    select_token_lanes<PerLane, true>(a, token, lane);
}

template <bool Distributed>
__global__ __launch_bounds__(kPlanWarps * 32) void plan_kernel(PlanArgs a) {
    extern __shared__ int plan_smem[];
    plan_body<kPlanWarps, Distributed>(a, plan_smem);
}

// A call of at most kPlanWarps tokens selects and plans in one CTA, one launch fewer: warp t
// selects token t as select_kernel's warp does, and after the barrier the CTA plans, up to 128
// assignments as a short call does (plan_short), more as plan_kernel does.
__global__ __launch_bounds__(kPlanWarps * 32) void select_plan_kernel(SelectArgs s, PlanArgs p) {
    extern __shared__ __align__(16) int plan_smem[];
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    if (warp < s.tokens) select_token(s, warp, lane);
    __syncthreads();
    if (p.assignments > kPlanShortWarps * 32) {
        plan_body<kPlanWarps>(p, plan_smem);
        return;
    }
    if (tid < p.assignments) plan_smem[tid] = p.ids[tid] | ((tid / p.top_k) << 16);
    plan_short<kPlanShortWarps>(p, warp, lane, plan_smem,
                                reinterpret_cast<unsigned*>(plan_smem + kPlanShortWarps * 32));
}

// The same for at most 32 C experts and top-k 8 (moe_route_short.cuh).
template <int C, bool Single>
__global__ __launch_bounds__(kPlanWarps * 32) void route_short_kernel(SelectArgs s, PlanArgs p) {
    extern __shared__ __align__(16) unsigned char route_smem[];
    pdl::wait_for_dependencies();
    route_short<C, kPlanShortWarps, false, Single>(s, p, static_cast<int>(threadIdx.x) >> 5,
                                                   static_cast<int>(threadIdx.x) & 31, route_smem);
}

template <int C>
void launch_route_short(const SelectArgs& select, const PlanArgs& plan, cudaStream_t stream,
                        bool pdl) {
    static_assert(route_short_smem_bytes<C, kPlanShortWarps>(kPlanWarps) <=
                  kStaticSharedBytesPerBlock);
    const std::size_t smem = route_short_smem_bytes<C, kPlanShortWarps>(select.tokens);
    const bool single      = plan.assignments <= 32 && plan.job_columns >= select.tokens;
    const auto kernel      = single ? route_short_kernel<C, true> : route_short_kernel<C, false>;
    CUDA_CHECK(pdl::launch({dim3(1), dim3(kPlanWarps * 32), smem, stream}, pdl, true, kernel,
                           select, plan));
}

// Grid (token, run of 64 * 8 features); each thread owns one run of eight features. It issues
// the loads of up to kCombineBatch experts' runs before it sums them, in k order: the sums of the
// loop that loaded one run at a time, the same bytes (one CTA per token with a load per k waited
// on L2 eight times; Qwen3.6-35B 1.86 -> 1.40 us, Nemotron 2.48 -> 1.36 us, Gemma 4 26B 2.31 ->
// 1.22 us in a graph, RTX 5090).
template <int FixedK>
__global__ __launch_bounds__(kCombineThreads) void combine_kernel(CombineArgs a) {
    const int top_k = FixedK != 0 ? FixedK : a.top_k;
    // CombineArgs::pdl: y comes from the down stage.
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int t = static_cast<int>(blockIdx.x);
    const int h =
        (static_cast<int>(blockIdx.y) * kCombineThreads + static_cast<int>(threadIdx.x)) * 8;
    if (h >= a.hidden) return;
    const auto* y    = static_cast<const __nv_bfloat16*>(a.y);
    auto* out        = static_cast<__nv_bfloat16*>(a.out) + static_cast<std::int64_t>(t) * a.hidden;
    const int* slots     = a.slot_of + static_cast<std::int64_t>(t) * top_k;
    const float* weights = a.weights + static_cast<std::int64_t>(t) * top_k;
    uint4 shared{};
    uint4 residual{};
    if (a.shared != nullptr) {
        shared = *reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.shared) +
                                                 static_cast<std::int64_t>(t) * a.hidden + h);
    }
    if (a.add_residual) residual = *reinterpret_cast<const uint4*>(out + h);
    float gate = 1.0F;
    if (a.shared_gate != nullptr) {
        const float l = __bfloat162float(static_cast<const __nv_bfloat16*>(a.shared_gate)[t]);
        gate          = 1.0F / (1.0F + expf(-l));
    }
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int k0 = 0; k0 < top_k; k0 += kCombineBatch) {
        uint4 raw[kCombineBatch];
        float w[kCombineBatch];
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                w[i]   = weights[k0 + i];
                raw[i] = *reinterpret_cast<const uint4*>(
                    y + static_cast<std::int64_t>(slots[k0 + i]) * a.hidden + h);
            }
        }
#pragma unroll
        for (int i = 0; i < kCombineBatch; ++i) {
            if (k0 + i < top_k) {
                const auto* v = reinterpret_cast<const __nv_bfloat162*>(&raw[i]);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(v[j]);
                    acc[2 * j]     = fmaf(w[i], f.x, acc[2 * j]);
                    acc[2 * j + 1] = fmaf(w[i], f.y, acc[2 * j + 1]);
                }
            }
        }
    }
    if (a.shared != nullptr) {
        const auto* v = reinterpret_cast<const __nv_bfloat162*>(&shared);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(v[j]);
            acc[2 * j]     = fmaf(gate, f.x, acc[2 * j]);
            acc[2 * j + 1] = fmaf(gate, f.y, acc[2 * j + 1]);
        }
    }
    if (a.add_residual) {
        const auto* r = reinterpret_cast<const __nv_bfloat162*>(&residual);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(r[j]);
            acc[2 * j] += f.x;
            acc[2 * j + 1] += f.y;
        }
    }
    uint4 packed;
    auto* o = reinterpret_cast<__nv_bfloat162*>(&packed);
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = __floats2bfloat162_rn(acc[2 * j], acc[2 * j + 1]);
    *reinterpret_cast<uint4*>(out + h) = packed;
}

// For a single token, the expert-major Y row indices permute exactly [0,K).
// Issue all K reads independently of slot_of, then visit the pairs in rank
// order to preserve each FP32 sum. Each lane owns its column for the entire
// kernel. No other lane reads it, including in the partial final CTA.
template <int K>
__global__ __launch_bounds__(kCombineThreads) void combine_single_kernel(CombineArgs a) {
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    constexpr int stride = kCombineThreads;
    const int tid        = static_cast<int>(threadIdx.x);
    const int h          = (static_cast<int>(blockIdx.x) * stride + tid) * 2;
    if (h >= a.hidden) return;
    const auto* y = static_cast<const __nv_bfloat16*>(a.y);
    auto* out     = static_cast<__nv_bfloat16*>(a.out) + h;
    __nv_bfloat162 shared{}, residual{};
    if (a.shared != nullptr) {
        const auto* x = static_cast<const __nv_bfloat16*>(a.shared) + h;
        shared        = *reinterpret_cast<const __nv_bfloat162*>(x);
    }
    if (a.add_residual) residual = *reinterpret_cast<const __nv_bfloat162*>(out);
    const float logit = a.shared_gate != nullptr
                            ? __bfloat162float(*static_cast<const __nv_bfloat16*>(a.shared_gate))
                            : 0.0F;
    int slot[K];
    float weight[K];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        slot[i]   = a.slot_of[i];
        weight[i] = a.weights[i];
    }
    extern __shared__ __nv_bfloat162 pairs[];
#pragma unroll
    for (int i = 0; i < K; ++i) {
        pairs[stride * i + tid] = *reinterpret_cast<const __nv_bfloat162*>(y + i * a.hidden + h);
    }
    const float gate = a.shared_gate != nullptr ? 1.0F / (1.0F + expf(-logit)) : 1.0F;
    float lo = 0.0F, hi = 0.0F;
#pragma unroll
    for (int i = 0; i < K; ++i) {
        const auto v = __bfloat1622float2(pairs[stride * slot[i] + tid]);
        lo           = fmaf(weight[i], v.x, lo);
        hi           = fmaf(weight[i], v.y, hi);
    }
    if (a.shared != nullptr) {
        const auto v = __bfloat1622float2(shared);
        lo           = fmaf(gate, v.x, lo);
        hi           = fmaf(gate, v.y, hi);
    }
    if (a.add_residual) {
        const auto v = __bfloat1622float2(residual);
        lo += v.x;
        hi += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(out) = __floats2bfloat162_rn(lo, hi);
}

void launch_combine_single(const CombineArgs& args, cudaStream_t stream) {
    static const auto kernels =
        std::array{combine_single_kernel<9>,  combine_single_kernel<10>, combine_single_kernel<11>,
                   combine_single_kernel<12>, combine_single_kernel<13>, combine_single_kernel<14>,
                   combine_single_kernel<15>, combine_single_kernel<16>};
    const auto kernel      = kernels[args.top_k - 9];
    const unsigned blocks  = (args.hidden / 2 + kCombineThreads - 1) / kCombineThreads;
    const std::size_t smem = sizeof(__nv_bfloat162) * kCombineThreads * args.top_k;
    if (args.pdl != 0) {
        CUDA_CHECK(pdl::launch_dependent({dim3(blocks), dim3(kCombineThreads), smem, stream},
                                         kernel, args));
        return;
    }
    kernel<<<blocks, kCombineThreads, smem, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

template <int K>
void launch_combine_k(const CombineArgs& args, cudaStream_t stream) {
    if constexpr (K == 0) {
        // Beyond one token, the staging footprint grows with all assignments.
        // Bound offsets for the single token's 32-bit physical row addresses.
        if (args.tokens == 1 && args.top_k > 8 && args.top_k <= 16 &&
            args.hidden <= std::numeric_limits<int>::max() / 16) {
            return launch_combine_single(args, stream);
        }
    }
    const dim3 grid(
        static_cast<unsigned>(args.tokens),
        static_cast<unsigned>((args.hidden / 8 + kCombineThreads - 1) / kCombineThreads));
    if (args.pdl != 0) {
        CUDA_CHECK(pdl::launch_dependent({grid, dim3(kCombineThreads), 0, stream},
                                         combine_kernel<K>, args));
        return;
    }
    combine_kernel<K><<<grid, kCombineThreads, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_select(const SelectArgs& args, cudaStream_t stream) {
    const unsigned blocks = static_cast<unsigned>((args.tokens + kSelectWarps - 1) / kSelectWarps);
    const auto kernel     = args.experts <= 64    ? select_kernel<2>
                            : args.experts <= 128 ? select_kernel<4>
                            : args.experts <= 256 ? select_kernel<8>
                            : args.experts <= 512 ? select_kernel<16>
                                                  : select_kernel<kPerLane>;
    kernel<<<blocks, kSelectWarps * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// Plan counters: (kPlanWarps + 2) ints per expert. NINFERNO-SPECIAL(arch:sm75): kMaxExperts of them
// take 72 KiB, over Turing's 64 KiB; the kernels ask for what the build holds, and a call for what
// its own experts need (910 on Turing, more than any MoE served).
constexpr std::size_t kPlanSharedCeiling =
    std::min(sizeof(int) * (kPlanWarps + 2) * kMaxExperts, kMaxSharedBytesPerBlock);

std::size_t plan_shared_bytes(int experts) {
    const std::size_t bytes = sizeof(int) * static_cast<std::size_t>(kPlanWarps + 2) * experts;
    if (bytes > kPlanSharedCeiling) {
        throw std::invalid_argument("moe: " + std::to_string(experts) +
                                    " experts exceed this build's plan shared memory");
    }
    return bytes;
}

} // namespace

void launch_plan(const PlanArgs& args, cudaStream_t stream) {
    const std::size_t smem = plan_shared_bytes(args.experts);
    static ::ninferno::PerDevice<bool> attribute;
    // Eight full warps of experts amortize the cross-warp scan. Smaller plans
    // fit the default shared-memory limit and retain the one-warp scan.
    if (args.experts >= 256) {
        ::ninferno::allow_dynamic_smem(attribute, plan_kernel<true>,
                                       static_cast<int>(kPlanSharedCeiling));
        plan_kernel<true><<<1, kPlanWarps * 32, smem, stream>>>(args);
    } else {
        plan_kernel<false><<<1, kPlanWarps * 32, smem, stream>>>(args);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_select_plan(const SelectArgs& select, const PlanArgs& plan, cudaStream_t stream,
                        bool pdl) {
    if (select.tokens > kPlanWarps) {
        throw std::invalid_argument("moe: a fused selection and plan covers at most 16 tokens");
    }
    // Urgent, as the router: one CTA on the path that sets the layer's length, which beside the
    // shared expert's grids on the branch stream waited for an SM (RTX 5090, Nemotron 3.5 C=1
    // decode: 11 us beside them).
    if (short_route(select.experts, select.top_k)) {
        if (select.experts <= 128) {
            launch_route_short<4>(select, plan, stream, pdl);
        } else {
            launch_route_short<8>(select, plan, stream, pdl);
        }
        return;
    }
    const std::size_t smem =
        std::max(plan_shared_bytes(plan.experts), std::size_t{48 * kPlanShortWarps * sizeof(int)});
    static ::ninferno::PerDevice<bool> attribute;
    ::ninferno::allow_dynamic_smem(attribute, select_plan_kernel, static_cast<int>(kPlanSharedCeiling));
    CUDA_CHECK(pdl::launch({dim3(1), dim3(kPlanWarps * 32), smem, stream}, false, true,
                           select_plan_kernel, select, plan));
}

void launch_combine(const CombineArgs& args, cudaStream_t stream) {
    switch (args.top_k) {
    case 2:
        return launch_combine_k<2>(args, stream);
    case 4:
        return launch_combine_k<4>(args, stream);
    default:
        return launch_combine_k<0>(args, stream);
    }
}

} // namespace ninferno::ops::detail::moe
