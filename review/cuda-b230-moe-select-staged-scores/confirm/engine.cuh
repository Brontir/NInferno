// Routing kernels of the generic MoE Op: top-k selection, the expert-major slot plan with its job
// list, and the weighted combine. Every one is deterministic: the selection breaks exact ties
// toward the lower expert id, the plan orders an expert's slots by assignment (token-major, then
// rank), and the combine adds a token's experts in rank order.
// The routing device functions of the generic MoE Op, used by its routing kernels (moe_route.cu).
#pragma once

#include "ops/generic/generic_w4a8.cuh"
#include "ops/moe/moe_internal.h"

#include <math_constants.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail::moe {

inline constexpr int kPerLane = kMaxExperts / 32;

// Where an R8 gate/up keeps 32-value block b of a row of `blocks` (lanes: GemmArgs::r8_lanes and
// xq_lanes; group: x_group and xq_group):
// R8 lane sl of a row's `lanes` sums groups g = sl, sl + lanes, ... of `group` blocks each, so
// block j of group g = i * lanes + sl goes to (i * group + j) * w + sl, w the lanes of round i
// (all but a last, partial round). For each (i, j) a row's lanes then read adjacent blocks: a
// 16-byte load of eight lanes touches two 128-byte lines, not eight (RTX 4090, synthetic Q3_K T = 4
// over 32 MB: L1 data wavefronts 5.6 -> 2.1 M, 46.9 -> 42.0 us). lanes and group are powers of
// two, blocks a multiple of group; lanes 1 keeps the row in order.
__host__ __device__ __forceinline__ int r8_x_slot(int b, int blocks, int lanes, int group) {
    if (lanes <= 1) return b;
    const int g      = b / group;
    const int j      = b - g * group;
    const int i      = g / lanes;
    const int sl     = g - i * lanes;
    const int groups = blocks / group;
    const int width  = (i + 1) * lanes <= groups ? lanes : groups - i * lanes;
    return i * group * lanes + j * width + sl;
}

// One task of the grouped W4A8 activation quantizer: row `task / (ld / 32)`, 32-value block
// `task % (ld / 32)` of x (rows at stride ldx, K values), into codes at stride ld (blocks past K
// zero), scales and sums [row * ld / 32 + slot], slot = r8_x_slot(block, ld / 32, lanes, group).
// The dense W4A8 quantizer's arithmetic (w4a8_quantize_block), so a row's codes are the dense
// path's and the R8 CTA's own.
__device__ __forceinline__ void quantize_x_task(const __nv_bfloat16* x, int ldx, int k, int ld,
                                                std::int64_t task, std::int8_t* codes,
                                                float* scales, float* sums, int lanes = 1,
                                                int group = 1) {
    const int blocks  = ld / 32;
    const int row     = static_cast<int>(task / blocks);
    const int block   = static_cast<int>(task - static_cast<std::int64_t>(row) * blocks);
    const int slot        = r8_x_slot(block, blocks, lanes, group);
    const std::int64_t at = static_cast<std::int64_t>(row) * blocks + slot;
    unsigned words[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float scale       = 0.0F;
    int qsum          = 0;
    if (block * 32 < k) {
        float v[32];
        generic::w4a8_load_block(x + static_cast<std::int64_t>(row) * ldx + block * 32, v);
        generic::w4a8_quantize_block(v, words, scale, qsum);
    }
    auto* dst  = reinterpret_cast<uint4*>(codes + at * 32);
    dst[0]     = make_uint4(words[0], words[1], words[2], words[3]);
    dst[1]     = make_uint4(words[4], words[5], words[6], words[7]);
    scales[at] = scale;
    sums[at]   = scale * static_cast<float>(qsum);
}

// The selection order as one unsigned key per expert: a rank's bits made monotonic, with -0
// folded into +0 (the two compare equal and tie by id); 0 is below every expert (an absent lane).
__device__ __forceinline__ unsigned rank_key(float rank) {
    const unsigned u = __float_as_uint(rank + 0.0F);
    return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}

__device__ __forceinline__ unsigned warp_max(unsigned v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffU, v);
#else
    for (int o = 16; o > 0; o >>= 1) v = max(v, __shfl_xor_sync(0xffffffffU, v, o));
    return v;
#endif
}

// The warp's largest 64-bit value: on sm_80 on, two 32-bit reductions (the high half, then the low
// half among the lanes that hold it); before, five shuffle steps.
__device__ __forceinline__ unsigned long long warp_max64(unsigned long long v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned hi = __reduce_max_sync(0xffffffffU, static_cast<unsigned>(v >> 32));
    const unsigned lo = __reduce_max_sync(
        0xffffffffU, static_cast<unsigned>(v >> 32) == hi ? static_cast<unsigned>(v) : 0U);
    return (static_cast<unsigned long long>(hi) << 32) | lo;
#else
    for (int o = 16; o > 0; o >>= 1) {
        const unsigned long long w = __shfl_xor_sync(0xffffffffU, v, o);
        v                          = w > v ? w : v;
    }
    return v;
#endif
}

// Keep the two scratch pointers out of standalone instantiations. Even unused
// default parameters changed the standalone selector's instruction schedule.
struct WideScratch {
    int* words    = nullptr;
    unsigned* row = nullptr;
};

// Keep the BF16 pointer out of WideScratch, including its standalone instantiations.
struct ProjectedRow : SelectArgs {
    const __nv_bfloat16* input;
};

inline constexpr int kWideExperts = 512;

__device__ __forceinline__ unsigned wide_max(const unsigned (&keys)[16]) {
    unsigned maxima[4] = {};
#pragma unroll
    for (int i = 0; i < 16; ++i) maxima[i & 3] = max(maxima[i & 3], keys[i]);
    return warp_max(max(max(maxima[0], maxima[1]), max(maxima[2], maxima[3])));
}

// Try one reduction per pick. Order buckets of 512 adjacent keys using the low
// nine bits for inverse expert id. Every real rank (including -infinity) has a
// nonzero bucket. Keep the full keys for the check and the original selection.
__device__ __forceinline__ bool try_wide_picks(const unsigned (&key)[16], int k, int lane,
                                               unsigned* row, int& pick) {
    constexpr unsigned mask = kWideExperts - 1;
    unsigned packed[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int e = lane + 32 * i;
        row[e]      = key[i];
        packed[i]   = key[i] ? (key[i] & ~mask) | (mask - e) : 0U;
    }
    __syncwarp();
    int id = 0;
    for (int slot = 0; slot < k; ++slot) {
        const unsigned winner = wide_max(packed);
        if (lane == slot) id = static_cast<int>(mask - (winner & mask));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (packed[i] == winner) packed[i] = 0U;
        }
    }

    // Check full keys in pick order, including the boundary with all nonwinners.
    // Equal full keys share a bucket and already occur in increasing id order.
    // No approximate ordering reaches the output.
    const unsigned mine = row[id];
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (packed[i]) packed[i] = key[i];
    }
    const unsigned remaining = wide_max(packed);
    const unsigned next      = __shfl_down_sync(0xffffffffU, mine, 1);
    const bool ordered       = mine >= (lane == k - 1 ? remaining : next);
    if (!__all_sync(0xffffffffU, lane >= k || ordered)) return false;
    pick = id;
    return true;
}

// The rank window has 28 bits and retains exact differences, leaving four bits for
// the inverse index within one lane. Its local maximum already knows its winner.
// Each discarded key is at most floor, strictly below every survivor.
// A failed count leaves the original keys intact for the full selection below.
__device__ __forceinline__ bool pick_wide_window(const unsigned (&key)[16], int k, int lane,
                                                 int& pick) {
    const unsigned peak     = wide_max(key);
    constexpr unsigned span = ~0U >> 4;
    const unsigned floor    = peak > span ? peak - span : 0U;
    unsigned packed[16];
    unsigned count = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const bool kept = key[i] > floor;
        packed[i]       = kept ? ((key[i] - floor) << 4) | (15U - i) : 0U;
        count += kept;
    }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    count = __reduce_add_sync(0xffffffffU, count);
#else
#    pragma unroll
    for (int o = 16; o > 0; o >>= 1) count += __shfl_xor_sync(0xffffffffU, count, o);
#endif
    if (count < static_cast<unsigned>(k)) return false;
    for (int slot = 0; slot < k; ++slot) {
        unsigned winners[4] = {};
#pragma unroll
        for (int i = 0; i < 16; ++i) winners[i & 3] = max(winners[i & 3], packed[i]);
        const unsigned local = max(max(winners[0], winners[1]), max(winners[2], winners[3]));
        const unsigned high  = warp_max(local >> 4);
        // Among ties use inverse id = 32 * (15 - i) + (31 - lane), highest first.
        const unsigned inverse = ((local & 15U) << 5) | (31U - lane);
        const int id = 511 - static_cast<int>(warp_max((local >> 4) == high ? inverse : 0U));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i * 32 + lane == id) packed[i] = 0U;
        }
        if (lane == slot) pick = id;
    }
    return true;
}

// One warp per token; lane l holds experts l, l + 32, ... (PerLane of them at most). The k picks
// are k arg-max reductions over the experts not yet taken, by (rank, then the lower id): rank =
// score + selection bias, NaN ranked last. A pick is two warp max reductions, over the key and
// then over ~id among the lanes that hold it; the logits load independently. The picks, the
// softmax sum and the weights are those of the published order: each weight is its score over
// the warp's sum, the picked scores summed in pick order. The wide fused plan looks up
// only its winners' scales and uses one score row in shared memory per selecting warp.
// Other routes issue every load (logits, selection bias, expert scale) up front.
template <int PerLane, bool Standalone = false, bool Wide = false, bool SigmoidWindow = false,
          bool Prepared = false, class Args = SelectArgs, typename... Scratch>
__device__ __forceinline__ void select_token_lanes(const Args& a, int token, int lane,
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
        if constexpr (Wide && !Standalone)
            words[token * a.top_k + lane] = my_id | (token << 16);
        float w = a.renormalize ? my_score / picked_sum : my_score;
        w *= a.routed_scale;
        if (a.expert_scale != nullptr) w *= my_scale;
        a.ids[static_cast<std::int64_t>(token) * a.top_k + lane]     = my_id;
        a.weights[static_cast<std::int64_t>(token) * a.top_k + lane] = w;
    }
}

// The lanes' arrays sized to the call's experts (a bound of 32 a lane kept them in registers but
// cost twice the time at 256 experts).
__device__ __forceinline__ void select_token(const SelectArgs& a, int token, int lane) {
    if (a.experts <= 64) {
        select_token_lanes<2>(a, token, lane);
    } else if (a.experts <= 128) {
        select_token_lanes<4>(a, token, lane);
    } else if (a.experts <= 256) {
        select_token_lanes<8>(a, token, lane);
    } else if (a.experts <= 512) {
        select_token_lanes<16>(a, token, lane);
    } else {
        select_token_lanes<kPerLane>(a, token, lane);
    }
}

// One or two adjacent experts per thread. Keep each expert's two totals in registers
// until it can publish the offsets, with one full-width prefix per warp in shared memory.
template <int Warps, int Experts>
__device__ __forceinline__ void plan_experts(const PlanArgs& a, int* base, int* offsets,
                                             int* job_offsets, int tid, bool publish) {
    static_assert(Warps <= 32);
    const int E    = a.experts;
    const int lane = tid & 31, warp = tid >> 5;
    int count[Experts] = {}, jobs[Experts] = {};
    int slots = 0, njobs = 0;
#pragma unroll
    for (int i = 0; i < Experts; ++i) {
        const int e = tid * Experts + i;
        if (e < E) {
            int running = 0;
#pragma unroll
            for (int w = 0; w < Warps; ++w) {
                const int c     = base[w * E + e];
                base[w * E + e] = running;
                running += c;
            }
            count[i] = running;
            jobs[i]  = (running + a.job_columns - 1) / a.job_columns;
            slots += count[i];
            njobs += jobs[i];
        }
    }
    int start = slots, job = njobs;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int x = __shfl_up_sync(0xffffffffu, start, o);
        const int y = __shfl_up_sync(0xffffffffu, job, o);
        if (lane >= o) {
            start += x;
            job += y;
        }
    }
    const int active = (E + 32 * Experts - 1) / (32 * Experts);
    int before = 0, prior = 0;
    if (E > 32) {
        if (lane == 31 && warp < active) {
            offsets[warp]     = start;
            job_offsets[warp] = job;
        }
        __syncthreads();
        // Reduce totals of the earlier warps. Wait until all reads finish before
        // reusing the slots array for final per-expert offsets.
        before = lane < warp && lane < active ? offsets[lane] : 0;
        prior  = lane < warp && lane < active ? job_offsets[lane] : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        before = __reduce_add_sync(0xffffffffu, before);
        prior  = __reduce_add_sync(0xffffffffu, prior);
#else
#    pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            before += __shfl_xor_sync(0xffffffffu, before, d);
            prior += __shfl_xor_sync(0xffffffffu, prior, d);
        }
#endif
        __syncthreads();
    }
    if (publish && lane == 31 && warp == active - 1) *a.job_total = prior + job;
    start += before - slots;
    job += prior - njobs;
#pragma unroll
    for (int i = 0; i < Experts; ++i) {
        const int e = tid * Experts + i;
        if (e < E) {
            offsets[e]     = start;
            job_offsets[e] = job;
            start += count[i];
            job += jobs[i];
        }
    }
    __syncthreads();
}

// The plan does not depend on the warp count: an expert's slots follow the assignment order
// whatever range each warp walks.
// One CTA of Warps warps. Warp w owns a contiguous range of assignments. (1) counts per (warp,
// expert); (2) each expert's slots start at offsets[e] and warp w's share of them at offsets[e] +
// base[w][e]; (3) every warp walks its range in order and hands out slots, so an expert's slots
// follow the assignment order.
template <int Warps, bool Distributed = false, bool Windows = false>
__device__ __forceinline__ void plan_body(const PlanArgs& a, int* plan_smem, int span = 0) {
    static_assert(!Windows || (Distributed && Warps % 4 == 0));
    const int E      = a.experts;
    int* base        = plan_smem;             // [Warps][E]
    int* offsets     = plan_smem + Warps * E; // [E]
    int* job_offsets = offsets + E;           // [E]
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int warp   = tid >> 5;
    const int A      = a.assignments;
    // One CTA per contiguous window. Reserve the first and last quarter
    // of the counter rows to count all assignments before and after the
    // window. The ordinary scan then yields global offsets for the middle
    // warps. Only those warps assign slots. No CTA needs another's writes.
    constexpr int side = Windows ? Warps / 4 : 0;
    const bool publish = !Windows || blockIdx.x == 0;
    const int chunk    = Windows ? span : (A + Warps - 1) / Warps;
    const int extent   = (Warps - 2 * side) * chunk;
    const int first    = Windows ? static_cast<int>(blockIdx.x) * extent : 0;
    const int after    = Windows ? min(A, first + extent) : A;
    const int lo       = min(after, first + max(0, warp - side) * chunk);
    const int hi       = warp < side ? lo : min(after, lo + chunk);

    // The call's fused-combine tickets start at zero (PlanArgs::zero_tickets).
    if (publish) {
        for (int i = tid; i < a.zero_count; i += blockDim.x) a.zero_tickets[i] = 0;
    }
    for (int i = tid; i < Warps * E; i += blockDim.x) base[i] = 0;
    __syncthreads();
    if constexpr (Windows) {
        const int row = (warp % side) * E;
        for (int i = tid; i < first; i += blockDim.x) atomicAdd(&base[row + a.ids[i]], 1);
        for (int i = after + tid; i < A; i += blockDim.x)
            atomicAdd(&base[row + (Warps - side) * E + a.ids[i]], 1);
    }
    for (int x = lo + lane; x < hi; x += 32) atomicAdd(&base[warp * E + a.ids[x]], 1);
    __syncthreads();
    if constexpr (!Distributed) {
        for (int e = tid; e < E; e += blockDim.x) {
            int running = 0;
            for (int w = 0; w < Warps; ++w) {
                const int c     = base[w * E + e];
                base[w * E + e] = running;
                running += c;
            }
            offsets[e]     = running; // the total until the scan
            job_offsets[e] = (running + a.job_columns - 1) / a.job_columns; // jobs, likewise
        }
        __syncthreads();
        // Exclusive scans over the experts, by warp 0: lane l owns a contiguous run of experts.
        if (warp == 0) {
            const int per = (E + 31) / 32;
            const int b   = min(E, lane * per);
            const int end = min(E, b + per);
            int slots = 0, jobs = 0;
            for (int e = b; e < end; ++e) {
                slots += offsets[e];
                jobs += job_offsets[e];
            }
            int slot_prefix = slots, job_prefix = jobs;
            for (int o = 1; o < 32; o <<= 1) {
                const int s = __shfl_up_sync(0xffffffffU, slot_prefix, o);
                const int j = __shfl_up_sync(0xffffffffU, job_prefix, o);
                if (lane >= o) {
                    slot_prefix += s;
                    job_prefix += j;
                }
            }
            int slot_at = slot_prefix - slots;
            int job_at  = job_prefix - jobs;
            for (int e = b; e < end; ++e) {
                const int s = offsets[e], j = job_offsets[e];
                offsets[e]     = slot_at;
                job_offsets[e] = job_at;
                slot_at += s;
                job_at += j;
            }
            if (lane == 31) *a.job_total = job_prefix;
        }
        __syncthreads();
    } else {
        static_assert(kMaxExperts <= Warps * 64);
        if (E <= Warps * 32)
            plan_experts<Warps, 1>(a, base, offsets, job_offsets, tid, publish);
        else
            plan_experts<Warps, 2>(a, base, offsets, job_offsets, tid, publish);
    }
    // The job list: expert e's slots cut into runs of job_columns.
    const int width = a.job_columns;
    for (int e = tid; publish && e < E; e += blockDim.x) {
        const int begin = offsets[e];
        const int total = (e + 1 < E ? offsets[e + 1] : A) - begin;
        for (int j = 0; j * width < total; ++j) {
            const int job     = job_offsets[e] + j;
            a.job_expert[job] = e;
            a.job_begin[job]  = begin + j * width;
            a.job_count[job]  = min(width, total - j * width);
        }
    }
    // Slots, in assignment order within every expert.
    const unsigned below = (1U << lane) - 1U;
    for (int x0 = lo; x0 < hi; x0 += 32) {
        const int x         = x0 + lane;
        const bool valid    = x < hi;
        const int e         = valid ? a.ids[x] : -1;
        const unsigned same = __match_any_sync(0xffffffffU, e);
        int slot            = 0;
        if (valid) slot = offsets[e] + base[warp * E + e] + __popc(same & below);
        __syncwarp();
        if (valid && (same & below) == 0) base[warp * E + e] += __popc(same);
        __syncwarp();
        if (valid) {
            a.packed_token[slot] = x / a.top_k;
            a.slot_of[x]         = slot;
        }
    }
}

} // namespace ninferno::ops::detail::moe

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

// Use one staged score row per warp. A standalone call does not
// need the fused planner's assignment words.
__global__ __launch_bounds__(kEightWarps * 32) void select_score_kernel(SelectArgs a) {
    const int warp  = threadIdx.x / 32;
    const int token = blockIdx.x * kEightWarps + warp;
    if (token >= a.tokens) return;
    __shared__ unsigned row[kEightWarps][kWideExperts];
    select_token_lanes<16, true, true>(a, token, threadIdx.x & 31, nullptr, row[warp]);
}

}
void launch_select(const SelectArgs& args, cudaStream_t stream) {
    if (args.tokens > kPlanWarps && args.top_k == 8 &&
        (args.experts == 128 || args.experts == 256)) {
        const unsigned blocks =
            static_cast<unsigned>((args.tokens + kEightWarps - 1) / kEightWarps);
        const bool plain = !args.sigmoid && !args.selection_bias && !args.expert_scale;
        const auto kernel =
            args.experts == 128
                ? (plain ? select_eight_kernel<4, true> : select_eight_kernel<4, false>)
                : (plain ? select_eight_kernel<8, true> : select_eight_kernel<8, false>);
        kernel<<<blocks, kEightWarps * 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned blocks = static_cast<unsigned>((args.tokens + kSelectWarps - 1) / kSelectWarps);
    const auto kernel     = args.experts <= 64    ? select_kernel<2>
                            : args.experts <= 128 ? select_kernel<4>
                            : args.experts <= 256 ? select_kernel<8>
                            : args.experts <= 512 ? select_kernel<16>
                                                  : select_kernel<kPerLane>;
    kernel<<<blocks, kSelectWarps * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

void trial_select(const SelectArgs& args, cudaStream_t stream) {
    if (args.experts > 256 && args.experts <= kWideExperts && args.top_k >= 8 &&
        args.tokens > kPlanWarps && args.tokens <= (kSelectWarps / 4) * device_class().sms) {
        const unsigned blocks =
            static_cast<unsigned>((args.tokens + kEightWarps - 1) / kEightWarps);
        select_score_kernel<<<blocks, kEightWarps * 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (args.tokens > kPlanWarps && args.top_k == 8 &&
        (args.experts == 128 || args.experts == 256)) {
        const unsigned blocks =
            static_cast<unsigned>((args.tokens + kEightWarps - 1) / kEightWarps);
        const bool plain = !args.sigmoid && !args.selection_bias && !args.expert_scale;
        const auto kernel =
            args.experts == 128
                ? (plain ? select_eight_kernel<4, true> : select_eight_kernel<4, false>)
                : (plain ? select_eight_kernel<8, true> : select_eight_kernel<8, false>);
        kernel<<<blocks, kEightWarps * 32, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const unsigned blocks = static_cast<unsigned>((args.tokens + kSelectWarps - 1) / kSelectWarps);
    const auto kernel     = args.experts <= 64    ? select_kernel<2>
                            : args.experts <= 128 ? select_kernel<4>
                            : args.experts <= 256 ? select_kernel<8>
                            : args.experts <= 512 ? select_kernel<16>
                                                  : select_kernel<kPerLane>;
    kernel<<<blocks, kSelectWarps * 32, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}


}
