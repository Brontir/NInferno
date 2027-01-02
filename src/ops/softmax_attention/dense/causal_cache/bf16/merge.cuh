#pragma once

#include "ops/softmax_attention/dense/causal_cache/bf16/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"
#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_merge_columns.cuh"
#include "ops/common/memory.cuh"
#include "ops/softmax_attention/common/causal_merge_shape.h"

namespace ninferno::ops::detail {

// Merge one query/head's split statistics once per CTA, from this thread's split's stored maximum
// and sum (loaded beside the positions; thread `tid` holds split `tid`). Published scalars are
// separate from the reduction/weight storage, so later writes cannot race another warp's scalar
// read.
template <class Schedule>
__device__ __forceinline__ float bf16_kv_merge_statistics(float stored_m, float stored_l,
                                                          int splits, float* weights,
                                                          float* warp_sums, float* scalars) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float m      = tid < splits ? stored_m : -CUDART_INF_F;
    const float warp_m = warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(tid < Schedule::kWarps ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? stored_l : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? exp2_approx(m - maximum) : 0.0f;
    const float denominator = block_reduce_sum<Schedule::kThreads>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

// Four independent warps per row. Each reduces at most four
// base-two split weights and folds a pair of adjacent output columns.
template <class G>
__global__ void bf16_stripe_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                         const std::int32_t* valid_columns, int width,
                                         Bf16KvPartition partition, __nv_bfloat16* out,
                                         const __nv_bfloat16* gate) {
    static_assert(G::kHeadDim == 256);
    constexpr int Slots  = 4;
    constexpr int Stripe = 64, Items = 2;
    const int lane    = threadIdx.x;
    const int batch   = blockIdx.z;
    const int token   = blockIdx.y;
    const int head    = blockIdx.x % G::QHeads;
    const int d0      = (blockIdx.x / G::QHeads) * Stripe;
    const int column  = batch * width + token;
    const auto output = causal_q_index<G>(head, d0, column);
    const int live    = valid_columns ? valid_columns[batch] : width;
    if (token >= live) {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            const auto idx = output + lane * Items + i;
            out[idx]       = causal_gated_output(0.0f, gate ? gate + idx : nullptr);
        }
        return;
    }
    const auto dst = output + lane * Items;
    __nv_bfloat16 ga{}, gb{};
    if (gate) {
        ga = gate[dst];
        gb = gate[dst + 1];
    }
    const auto stride = static_cast<std::int64_t>(width) * G::QHeads;
    const auto base   = stride * partition.capacity * batch;
    const auto stat   = base + causal_stat_index<G>(head, token, lane, width);
    const float raw_m = lane < partition.capacity ? partial.maximum[stat] : -CUDART_INF_F;
    const float raw_l = lane < partition.capacity ? partial.sum[stat] : 0.0f;
    using V           = float2;
    // Reserve one register pair for each possible partial. No staging, CTA
    // synchronization or workspace changes. Only live pairs enter the sum.
    const auto start = partial.acc + base * 256 +
                       causal_partial_index<G>(head, d0 + lane * Items, token, 0, width);
    const auto fetch = [&](int s) { return load_vec<V>(start + s * stride * 256); };
    V first[Slots]{};
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < partition.capacity) first[i] = fetch(i);
    const int window   = positions[batch * width + (partition.aligned ? token : live - 1)] + 1;
    const int n        = partition.aligned ? Bf16KvPartition::aligned_live(window).splits
                                           : partition.live(window).splits;
    const float m      = lane < n ? raw_m : -CUDART_INF_F;
    const float l      = lane < n ? raw_l : 0.f;
    const float max_m  = warp_max<Slots>(fmaxf(m, -CUDART_INF_F));
    const float weight = l > 0.f && max_m > -CUDART_INF_F ? exp2_approx(m - max_m) : 0.f;
    // The full reduction adds zeros for higher lanes. Keep the same
    // shuffle-down order for the contributing lanes.
    const float total = __shfl_sync(kFullWarpMask, warp_reduce_sum<Slots>(l * weight), 0);
    float sums[Items]{};
    const auto add = [&](int s, V v) {
        const float w = __shfl_sync(0xffffffffu, weight, s);
        if (w != 0.f) {
            sums[0] += v.x * w;
            sums[1] += v.y * w;
        }
    };
#pragma unroll
    for (int i = 0; i < Slots; i++)
        if (i < n) add(i, first[i]);
#pragma unroll
    for (float& x : sums) x = total > 0.f ? x / total : 0.f;

    const auto a = causal_gated_output(sums[0], gate != nullptr, ga);
    const auto b = causal_gated_output(sums[1], gate != nullptr, gb);
    if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
        *reinterpret_cast<__nv_bfloat162*>(out + dst) = __halves2bfloat162(a, b);
    } else {
        out[dst]     = a;
        out[dst + 1] = b;
    }
}

// One CTA merges DChunk output columns of one query head and token; the independent loads go out
// together, as causal_natural_merge_kernel's do (common/causal_merge.cuh).
template <typename Geometry, class Schedule, bool MultiBatch, bool Masked, bool Aligned = false,
          bool ShortStats = false, bool DirectColumns = false>
__launch_bounds__(Schedule::kThreads) __global__
    void bf16_kv_merge_kernel(const float* partial_acc, const float* partial_m,
                              const float* partial_l, const std::int32_t* positions,
                              const std::int32_t* valid_columns, std::int32_t tokens,
                              std::int32_t batch_size, Bf16KvPartition partition,
                              __nv_bfloat16* out, const __nv_bfloat16* gate) {
    const int split_count = partition.capacity;
    constexpr int DChunk  = Schedule::kDChunk;
    static_assert(DChunk <= Geometry::kHeadDim);
    using Columns = CausalMergeColumns<Geometry, DChunk, Schedule::kThreads, DirectColumns>;
    static_assert(Columns::kStageFloats == kCausalMergeStageFloats); // the chunk law's stage

    const int q_head      = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * DChunk;
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid = threadIdx.x;
    if (q_head >= Geometry::QHeads || token >= tokens) { return; }
    if constexpr (MultiBatch) {
        if (batch >= batch_size) { return; }
    }

    if constexpr (MultiBatch) {
        positions += batch * tokens;
        const std::int64_t partial_acc_row = static_cast<std::int64_t>(batch) * Geometry::kHeadDim *
                                             Geometry::QHeads * tokens * split_count;
        const std::int64_t partial_stat_row =
            static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_acc += partial_acc_row;
        partial_m += partial_stat_row;
        partial_l += partial_stat_row;
    }
    // Every split the partials hold (the capacity), before the live count is known.
    const auto stat_index = causal_stat_index<Geometry>(q_head, token, tid, tokens);
    const float stored_m  = tid < split_count ? partial_m[stat_index] : -CUDART_INF_F;
    const float stored_l  = tid < split_count ? partial_l[stat_index] : 0.0f;
    int output_column     = token;
    if constexpr (MultiBatch) { output_column += batch * tokens; }
    const int d      = d_start + tid;
    const bool owner = tid < DChunk && d < Geometry::kHeadDim;
    __nv_bfloat16 gate_value{};
    if (gate && owner) gate_value = gate[causal_q_index<Geometry>(q_head, d, output_column)];
    const int live_columns = Masked ? valid_columns[batch] : tokens;
    if constexpr (Masked) {
        const int absolute_column = token;
        if (absolute_column >= live_columns) {
            if (owner) {
                const auto index = causal_q_index<Geometry>(q_head, d, output_column);
                out[index]       = causal_gated_output(0.0f, gate ? gate + index : nullptr);
            }
            return;
        }
    }

    // Aligned: each column merges the splits its own position runs (Bf16KvPartition::aligned_row),
    // as a decode of that column alone does. Otherwise the call's window sets the partition.
    const int window = Aligned ? positions[token] + 1 : positions[live_columns - 1] + 1;
    const int active_split_count =
        Aligned ? Bf16KvPartition::aligned_live(window).splits : partition.live(window).splits;
    Columns columns(partial_acc, q_head, d_start, token, tokens, active_split_count);

    __shared__ float weights[Schedule::kThreads], warp_sums[Schedule::kWarps], scalars[2];
    __shared__ __align__(16) float stage[Columns::kStageFloats];
    const float head_l =
        ShortStats ? causal_merge_one_warp_stats<false>(stored_m, stored_l, active_split_count,
                                                        weights, scalars)
                   : bf16_kv_merge_statistics<Schedule>(stored_m, stored_l, active_split_count,
                                                        weights, warp_sums, scalars);
    const float numerator = columns.numerator(weights, stage);
    if (!owner) return;

    const float value = (head_l > 0.0f) ? numerator / head_l : 0.0f;
    const auto index  = causal_q_index<Geometry>(q_head, d, output_column);
    out[index]        = causal_gated_output(value, gate != nullptr, gate_value);
}


} // namespace ninferno::ops::detail
