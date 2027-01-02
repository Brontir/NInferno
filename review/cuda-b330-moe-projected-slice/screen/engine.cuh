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

// Four independent rows per block. A full lane removes the expert
// bounds in the standalone selector and eight picks unroll the winner
// loop. Keep the existing ranks, sorting network and all reductions.
constexpr int kEightWarps = 4;

template <int PerLane, bool Plain>
__global__ __launch_bounds__(kEightWarps * 32) void select_eight_kernel(SelectArgs a) {
    const int token = static_cast<int>(blockIdx.x) * kEightWarps + (threadIdx.x >> 5);
    if (token >= a.tokens) return;
    a.experts = 32 * PerLane;
    a.top_k   = 8;
    if constexpr (Plain) {
        a.sigmoid        = 0;
        a.selection_bias = nullptr;
        a.expert_scale   = nullptr;
    }
    select_token_lanes<PerLane, true>(a, token, threadIdx.x & 31);
}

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

template <int PerLane, bool Standalone = false, bool Wide = false, bool SigmoidWindow = false,
          bool Prepared = false, class Args = SelectArgs, typename... Scratch>
__device__ __forceinline__ void pending_token_lanes(const Args& a, int token, int lane,
                                                   Scratch... scratch) {
    static_assert(!Wide || PerLane == 16);
    static_assert(sizeof...(Scratch) == (Wide ? 2 : 0));
    const auto [words, row] = WideScratch{scratch...};

    const float* logits = a.logits + static_cast<std::int64_t>(token) * a.experts;
    const float NegInf  = -CUDART_INF_F;
    float l[PerLane], bias[PerLane], escale[PerLane];
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e   = lane + 32 * i;
        const bool in = e < a.experts;
        if constexpr (Prepared) {
            l[i] = in ? __uint_as_float(row[e]) : NegInf;
        } else if constexpr (std::is_same_v<Args, ProjectedRow>) {
            l[i] = in ? __bfloat162float(a.input[token * a.experts + e]) : NegInf;
        } else {
            l[i] = in ? logits[e] : NegInf;
        }
        bias[i]   = in && a.selection_bias != nullptr ? a.selection_bias[e] : 0.0F;
        escale[i] = !Wide && in && a.expert_scale != nullptr ? a.expert_scale[e] : 1.0F;
    }
    float m = NegInf;
    if (!Prepared && !a.sigmoid) {
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            if (lane + 32 * i < a.experts) m = fmaxf(m, l[i]);
        }
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffU, m, o));
    }
    float score[PerLane];
    unsigned key[PerLane];
    float z = 0.0F;
#pragma unroll
    for (int i = 0; i < PerLane; ++i) {
        const int e = lane + 32 * i;
        score[i]    = 0.0F;
        key[i]      = 0U;
        if (e < a.experts) {
            if constexpr (Prepared) {
                score[i] = l[i];
            } else {
                score[i] = a.sigmoid ? 1.0F / (1.0F + expf(-l[i])) : expf(l[i] - m);
            }
            z += a.sigmoid ? 0.0F : score[i];
            const float r = score[i] + bias[i];
            key[i]        = rank_key(r != r ? NegInf : r);
        }
    }
    if (!a.sigmoid) {
        for (int o = 16; o > 0; o >>= 1) z += __shfl_xor_sync(0xffffffffU, z, o);
    }

    // The standalone wide row reuses just the score exchange of
    // the fused planner. Keep its exact rank scan and release the
    // live scores before that scan.
    if constexpr (Wide && Standalone) {
#pragma unroll
        for (int i = 0; i < PerLane; ++i) row[lane + 32 * i] = __float_as_uint(score[i]);
    }
    // Lane k keeps pick k (no per-thread arrays of picks: under the 512-thread plan CTA they
    // spilled to local memory), and writes it.
    float my_score   = 0.0F;
    float my_scale   = 1.0F;
    int my_id        = 0;
    float picked_sum = 0.0F;
    if constexpr (PerLane <= 8) {
        // Each lane sorts its candidates once, best first, as one 64-bit value each: the key, then
        // ~id (the lower id first among equal keys), 0 for an absent expert. A pick is then one
        // warp max over the lanes' heads, and its lane pops its head: the scan of every candidate
        // and the second reduction a pick took were a dependent chain of one warp (GV100,
        // 256 experts, top 8: 13.5k cycles a selection). The picks, their order and every sum
        // are the scan's.
        unsigned long long c[PerLane];
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            c[i] = key[i] == 0U ? 0ULL
                                : (static_cast<unsigned long long>(key[i]) << 32) |
                                      static_cast<unsigned>(~(lane + 32 * i));
        }
        // Standalone only. The fused top-2 call at these widths takes route_short.
        if (Standalone && a.top_k == 2) {
            unsigned long long first = 0, second = 0;
#pragma unroll
            for (int i = 0; i < PerLane; ++i) first = c[i] > first ? c[i] : first;
            first = warp_max64(first);
#pragma unroll
            for (int i = 0; i < PerLane; ++i)
                second = c[i] != first && c[i] > second ? c[i] : second;
            second = warp_max64(second);
            my_id  = static_cast<int>(~static_cast<unsigned>(lane ? second : first));
        } else {
            // Sorting networks for two, four or eight packed ranks.
            const auto order = [&](int i, int j) {
                const unsigned long long hi = c[i] > c[j] ? c[i] : c[j];
                const unsigned long long lo = c[i] > c[j] ? c[j] : c[i];
                c[i]                        = hi;
                c[j]                        = lo;
            };
            if constexpr (PerLane == 2) {
                order(0, 1);
            } else if constexpr (PerLane == 4) {
                order(0, 2);
                order(1, 3);
                order(0, 1);
                order(2, 3);
                order(1, 2);
            } else {
                order(0, 2);
                order(1, 3);
                order(4, 6);
                order(5, 7);
                order(0, 4);
                order(1, 5);
                order(2, 6);
                order(3, 7);
                order(0, 1);
                order(2, 3);
                order(4, 5);
                order(6, 7);
                order(2, 4);
                order(3, 5);
                order(1, 4);
                order(3, 6);
                order(1, 2);
                order(3, 4);
                order(5, 6);
            }
            for (int k = 0; k < a.top_k; ++k) {
                const unsigned long long top = warp_max64(c[0]);
                if (c[0] == top) {
#pragma unroll
                    for (int i = 0; i + 1 < PerLane; ++i) c[i] = c[i + 1];
                    c[PerLane - 1] = 0ULL;
                }
                if (lane == k) my_id = static_cast<int>(~static_cast<unsigned>(top));
            }
        }
    } else {
        bool picked = false;
        if constexpr (Wide && !Standalone) {
            // Sigmoid saturates near 1, often putting many distinct ranks in one bucket.
            if constexpr (SigmoidWindow) {
                picked = pick_wide_window(key, a.top_k, lane, my_id);
            } else if (!a.sigmoid) {
                picked = try_wide_picks(key, a.top_k, lane, row, my_id);
            }
        }
        for (int k = picked ? a.top_k : 0; k < a.top_k; ++k) {
            // Zero is below every real rank. Reduce independent chains first,
            // then resolve ties with the smallest index from each matching lane.
            unsigned maxima[4] = {};
#pragma unroll
            for (int i = 0; i < PerLane; ++i) { maxima[i & 3] = max(maxima[i & 3], key[i]); }
            const unsigned top =
                warp_max(max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3])));
            unsigned masks[4] = {};
#pragma unroll
            for (int i = 0; i < PerLane; ++i) {
                if (key[i] == top) { masks[i & 3] |= 1u << i; }
            }
            const unsigned mask = (masks[0] | masks[1]) | (masks[2] | masks[3]);
            const unsigned id   = mask ? lane + 32 * (__ffs(mask) - 1) : 0xffffffffu;
            const int best_id   = static_cast<int>(~warp_max(~id));
            // Defer the score lookup when the gather fits sixteen pairs of shuffles.
            if constexpr (PerLane <= 16) {
#pragma unroll
                for (int i = 0; i < PerLane; ++i) {
                    if (lane + 32 * i == best_id) key[i] = 0;
                }
                if (lane == k) my_id = best_id;
            } else {
                // The winner's own score (not its selection rank) and expert scale.
                float s = 0.0F, sc = 1.0F;
                if ((best_id & 31) == lane) {
                    const int i = best_id >> 5;
#pragma unroll
                    for (int j = 0; j < PerLane; ++j) {
                        if (j == i) {
                            key[j] = 0;
                            s      = score[j];
                            sc     = escale[j];
                        }
                    }
                }
                s  = __shfl_sync(0xffffffffU, s, best_id & 31);
                sc = __shfl_sync(0xffffffffU, sc, best_id & 31);
                if (!a.sigmoid) s /= z;
                if (lane == k) {
                    my_score = s;
                    my_scale = sc;
                    my_id    = best_id;
                }
                picked_sum += s;
            }
        }
    }
    if constexpr (Wide) {
        if constexpr (!Standalone) {
#pragma unroll
            for (int i = 0; i < PerLane; ++i) row[lane + 32 * i] = __float_as_uint(score[i]);
        }
        __syncwarp();
        my_score = __uint_as_float(row[my_id]);
        my_scale = a.expert_scale ? a.expert_scale[my_id] : 1.0F;
        if (!a.sigmoid) my_score /= z;
    } else if constexpr (PerLane <= 16) {
        // Lane k's pick's score and expert scale from the lane that holds it, then the sum in
        // pick order (lane 0's first), as the scan added them.
        const int owner = my_id & 31, at = my_id >> 5;
        float s = 0.0F, sc = 1.0F;
#pragma unroll
        for (int i = 0; i < PerLane; ++i) {
            const float si  = __shfl_sync(0xffffffffU, score[i], owner);
            const float sci = __shfl_sync(0xffffffffU, escale[i], owner);
            if (i == at) {
                s  = si;
                sc = sci;
            }
        }
        if (!a.sigmoid) s /= z;
        my_score = s;
        my_scale = sc;
    }
    if constexpr (PerLane <= 16) {
        for (int k = 0; k < a.top_k; ++k) picked_sum += __shfl_sync(0xffffffffU, my_score, k);
    }
    if (lane < a.top_k) {
        if constexpr (Wide && !Standalone) words[token * a.top_k + lane] = my_id | (token << 16);
        float w = a.renormalize ? my_score / picked_sum : my_score;
        w *= a.routed_scale;
        if (a.expert_scale != nullptr) w *= my_scale;
        a.ids[static_cast<std::int64_t>(token) * a.top_k + lane]     = my_id;
        a.weights[static_cast<std::int64_t>(token) * a.top_k + lane] = w;
    }
}

// Use one staged score row per warp. A standalone call does not
// need the fused planner's assignment words.
__global__ __launch_bounds__(kEightWarps * 32) void select_score_kernel(SelectArgs a) {
    const int warp  = threadIdx.x / 32;
    const int token = blockIdx.x * kEightWarps + warp;
    if (token >= a.tokens) return;
    __shared__ unsigned row[kEightWarps][kWideExperts];
    pending_token_lanes<16, true, true>(a, token, threadIdx.x & 31, nullptr, row[warp]);
}
// A 23-bit rank delta and the 9-bit inverse expert ID fit one
// warp max. Every positive delta dominates every excluded key.
// If a row cannot fill all picks this way, rerun its full scan.
__device__ __forceinline__ void projected_window(SelectArgs a, const __nv_bfloat16* scores, int t,
                                                 int lane) {
    const auto* row = scores + static_cast<std::int64_t>(t) * a.experts;
    unsigned key[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = i * 32 + lane;
        key[i]      = 0;
        if (e < a.experts) {
            const float p = 1.0F / (1.0F + expf(-__bfloat162float(row[e])));
            const float r = p + (a.selection_bias ? a.selection_bias[e] : 0.0F);
            key[i]        = rank_key(r != r ? -CUDART_INF_F : r);
        }
    }
    const unsigned peak     = wide_max(key);
    constexpr unsigned span = ~0u >> 9;
    const unsigned floor    = peak > span ? peak - span : 0u;
#pragma unroll
    for (int i = 0; i < 16; ++i)
        key[i] = key[i] > floor ? ((key[i] - floor) << 9) | (511u - (32 * i + lane)) : 0u;
    int id = 0;
    for (int k = 0; k < a.top_k; ++k) {
        const unsigned top = wide_max(key);
        if (!top) {
            select_token_lanes<16, true>(ProjectedRow{a, scores}, t, lane);
            return;
        }
        if (lane == k) id = 511 - (top & 511u);
#pragma unroll
        for (int i = 0; i < 16; ++i)
            if (key[i] == top) key[i] = 0u;
    }
    // Read a winning value only after its rank is settled.
    const float score = 1.0F / (1.0F + expf(-__bfloat162float(row[id])));
    const float scale = a.expert_scale ? a.expert_scale[id] : 1.0F;
    float sum         = 0.0F;
    for (int k = 0; k < a.top_k; ++k) sum += __shfl_sync(0xffffffffu, score, k);
    if (lane < a.top_k) {
        const auto j = static_cast<std::int64_t>(t) * a.top_k + lane;
        a.ids[j]     = id;
        a.weights[j] = (a.renormalize ? score / sum : score) * a.routed_scale * scale;
    }
}

template <int Mode>
__global__ __launch_bounds__(128) void projected_slice(SelectArgs a, GemmArgs g, int slices) {
    pdl::wait_for_dependencies();
    if (blockIdx.x < static_cast<unsigned>(slices)) {
        const int warp = threadIdx.x / 32, lane = threadIdx.x & 31;
        const int t        = blockIdx.x * 4 + warp;
        const auto* values = static_cast<const __nv_bfloat16*>(g.x);
        if (t >= a.tokens) return;
        if constexpr (Mode == 0) select_token_lanes<16, true>(ProjectedRow{a, values}, t, lane);
        if constexpr (Mode == 1) {
            __shared__ unsigned row[4][512];
            pending_token_lanes<16, true, true>(ProjectedRow{a, values}, t, lane, nullptr,
                                                row[warp]);
        }
        if constexpr (Mode == 2) projected_window(a, values, t, lane);
        return;
    }
    const auto task = static_cast<std::int64_t>(blockIdx.x - slices) * blockDim.x + threadIdx.x;
    if (task < static_cast<std::int64_t>(a.tokens) * (g.xq_ld / 32)) {
        quantize_x_task(static_cast<const __nv_bfloat16*>(g.xq), g.xq_ldx, g.xq_k, g.xq_ld, task,
                        g.xq_codes, g.xq_scales, g.xq_sums, g.xq_lanes, g.xq_group);
    }
}

template <int Mode>
void launch_slice(const SelectArgs& s, const GemmArgs& a, cudaStream_t stream) {
    const int slices         = (s.tokens + 3) / 4;
    const std::int64_t tasks = a.xq ? static_cast<std::int64_t>(a.tokens) * (a.xq_ld / 32) : 0;
    const auto blocks        = static_cast<unsigned>(slices + (tasks + 127) / 128);
    CUDA_CHECK(pdl::launch({dim3(blocks), dim3(128), 0, stream}, a.pdl != 0, true,
                           projected_slice<Mode>, s, a, slices));
}

}}
