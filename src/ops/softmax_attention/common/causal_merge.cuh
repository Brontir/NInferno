#pragma once
#include "core/device.h"
#include "core/device_class.h"
#include <stdexcept>
#include "ops/softmax_attention/common/causal_operands.h"

#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_merge_columns.cuh"
#include "ops/softmax_attention/common/causal_merge_shape.h"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/common/causal_softmax.cuh"

namespace ninferno::ops::detail {

// The splits' maximum, the weights (published to `weights`, zero for a split that adds nothing)
// and their sum, from this thread's split's stored maximum and sum (loaded beside the positions,
// before the live split count is known; thread `tid` holds split `tid`).
__device__ __forceinline__ float causal_merge_natural_statistics(float stored_m, float stored_l,
                                                                 int splits, float* weights,
                                                                 float* warp_sums, float* scalars) {
    static_assert(CausalKvPartition::kMaxSplits <= 256);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float m      = tid < splits ? stored_m : -CUDART_INF_F;
    const float warp_m = warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(tid < 8 ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? stored_l : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? expf(m - maximum) : 0.0f;
    const float denominator = block_reduce_sum<256>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

// One CTA merges DChunk output columns of one query head and token over the live splits. The
// loads that do not depend on each other go out together: the positions, the splits' maxima and
// sums, the gate and the first two stages of partials (CausalMergeColumns), so a call waits on
// about two L2 round trips before its split loop, not five.
template <class Geometry, int DChunk, bool MultiBatch, bool Masked, bool InverseRotation,
          bool Aligned = false, bool ShortStats = false, bool DirectColumns = false>
__launch_bounds__(256) __global__
    void causal_natural_merge_kernel(const float* partial_acc, const float* partial_m,
                                     const float* partial_l, const std::int32_t* positions,
                                     const std::int32_t* valid_columns, std::int32_t tokens,
                                     std::int32_t batch_size, CausalKvPartition partition,
                                     __nv_bfloat16* out, const __nv_bfloat16* gate) {
    static_assert(Geometry::kHeadDim == kCausalHeadDim);
    static_assert(DChunk > 0 && DChunk <= kCausalHeadDim);
    static_assert(!InverseRotation || DChunk == kCausalHeadDim);
    using Columns = CausalMergeColumns<Geometry, DChunk, 256, DirectColumns>;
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
    const int tid         = static_cast<int>(threadIdx.x);
    const int split_count = partition.capacity;
    if (q_head >= Geometry::QHeads || token >= tokens) return;
    if constexpr (MultiBatch) {
        if (batch >= batch_size) return;
    }
    if constexpr (MultiBatch) {
        positions += static_cast<std::int64_t>(batch) * tokens;
        partial_acc +=
            static_cast<std::int64_t>(batch) * 256 * Geometry::QHeads * tokens * split_count;
        partial_m += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_l += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
    }
    // Every split the partials hold (the capacity), before the live count is known.
    const auto stat_index = causal_stat_index<Geometry>(q_head, token, tid, tokens);
    const float stored_m  = tid < split_count ? partial_m[stat_index] : -CUDART_INF_F;
    const float stored_l  = tid < split_count ? partial_l[stat_index] : 0.0f;
    // Aligned: each column merges the splits its own position runs
    // (CausalKvPartition::aligned_row), as a decode of that column alone does. Otherwise the
    // call's window sets the partition.
    const int window  = Aligned ? positions[token] + 1 : positions[tokens - 1] + 1;
    int output_column = token;
    if constexpr (MultiBatch) output_column += batch * tokens;
    const int d      = d_start + tid;
    const bool owner = tid < DChunk && d < 256;
    __nv_bfloat16 gate_value{};
    if constexpr (!InverseRotation) {
        if (gate && owner) gate_value = gate[causal_q_index<Geometry>(q_head, d, output_column)];
    }
    if constexpr (Masked) {
        const int absolute_column = token;
        if (absolute_column >= valid_columns[batch]) {
            if (owner) {
                const auto index = causal_q_index<Geometry>(q_head, d, output_column);
                out[index]       = causal_gated_output(0.0f, gate ? gate + index : nullptr);
            }
            return;
        }
    }

    const int active_splits =
        Aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    Columns columns(partial_acc, q_head, d_start, token, tokens, active_splits);
    __shared__ float weights[256], warp_sums[8], scalars[2];
    __shared__ __align__(16) float stage[Columns::kStageFloats];
    const float head_l =
        ShortStats
            ? causal_merge_one_warp_stats<true>(stored_m, stored_l, active_splits, weights, scalars)
            : causal_merge_natural_statistics(stored_m, stored_l, active_splits, weights, warp_sums,
                                              scalars);
    const float numerator = columns.numerator(weights, stage);
    if (!owner) return;

    const float value = head_l > 0.0F ? numerator / head_l : 0.0F;
    if constexpr (InverseRotation) {
        __shared__ float normalized[kCausalHeadDim];
        normalized[tid] = value;
        __syncthreads();
        if (tid < 32)
            causal_store_inverse_rotated_row<Geometry>(normalized, out, q_head, output_column);
    } else {
        const auto index = causal_q_index<Geometry>(q_head, d, output_column);
        out[index]       = causal_gated_output(value, gate != nullptr, gate_value);
    }
}

// Small capacities need at most one warp to reduce their statistics. Every
// stripe repeats that warp tree instead of waiting for a CTA exchange. The
// block tree would only add seven zero warp totals to the denominator.
template <class G, int Slots, bool EarlyGate = false>
__global__ void causal_short_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                          const std::int32_t* valid_columns, int width,
                                          CausalKvPartition partition, __nv_bfloat16* out,
                                          const __nv_bfloat16* gate) {
    constexpr int Stripe = 64, Items = 2;
    const int lane    = threadIdx.x;
    const int batch   = blockIdx.z;
    const int token   = blockIdx.y;
    const int head    = blockIdx.x % G::QHeads;
    const int d0      = (blockIdx.x / G::QHeads) * Stripe;
    const int column  = batch * width + token;
    const auto output = causal_q_index<G>(head, d0, column);
    if (valid_columns && token >= valid_columns[batch]) {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            const auto idx = output + lane * Items + i;
            out[idx]       = causal_gated_output(0.0f, gate ? gate + idx : nullptr);
        }
        return;
    }
    const auto dst = output + lane * Items;
    __nv_bfloat16 ga{}, gb{};
    if constexpr (EarlyGate) {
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
    const int window = positions[batch * width + (partition.aligned ? token : width - 1)] + 1;
    const int n =
        partition.aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    const float m      = lane < n ? raw_m : -CUDART_INF_F;
    const float l      = lane < n ? raw_l : 0.f;
    // The short register tree first combines each live maximum with
    // -inf in the full warp. The high lanes add only zeros to lane zero.
    const float max_m  = EarlyGate ? warp_max<Slots>(fmaxf(m, -CUDART_INF_F)) : warp_max(m);
    const float weight = l > 0.f && max_m > -CUDART_INF_F ? expf(m - max_m) : 0.f;
    const float total  = EarlyGate ? __shfl_sync(kFullWarpMask, warp_sum<Slots>(l * weight), 0)
                                   : warp_sum(l * weight);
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

    if constexpr (EarlyGate) {
        const auto a = causal_gated_output(sums[0], true, ga);
        const auto b = causal_gated_output(sums[1], true, gb);
        if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
            store_vec(out + dst, __halves2bfloat162(a, b));
        } else {
            out[dst]     = a;
            out[dst + 1] = b;
        }
    } else {
#pragma unroll
        for (int i = 0; i < Items; i++) {
            const auto idx = output + lane * Items + i;
            out[idx]       = causal_gated_output(sums[i], gate ? gate + idx : nullptr);
        }
    }
}

// Two adjacent heads per CTA. Two warps cover one head, with one
// aligned float4 per lane and live split. No cross-warp communication.
template <class G, int Slots>
__global__ void causal_gated_panel_merge_kernel(CausalPartialView partial,
                                                const std::int32_t* positions,
                                                const std::int32_t* valid_columns, int width,
                                                CausalKvPartition partition, __nv_bfloat16* out,
                                                const __nv_bfloat16* gate) {
    static_assert(G::kHeadDim == 256 && (Slots == 4 || Slots == 8));
    constexpr int Items = 4;
    const int lane      = threadIdx.x & 31;
    const int head      = blockIdx.x * 2 + threadIdx.x / 64;
    if constexpr (G::QHeads % 2 != 0)
        if (head >= G::QHeads) return;
    const int d     = (threadIdx.x % 64) * Items;
    const int batch = blockIdx.z, token = blockIdx.y;
    const int column  = batch * width + token;
    const auto output = causal_q_index<G>(head, d, column);
    if (valid_columns && token >= valid_columns[batch]) {
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            const auto idx = output + i;
            out[idx]       = causal_gated_output(0.f, gate ? gate + idx : nullptr);
        }
        return;
    }
    const auto stride = static_cast<std::int64_t>(width) * G::QHeads;
    const auto base   = stride * partition.capacity * batch;
    const auto stat   = base + causal_stat_index<G>(head, token, lane, width);
    const float raw_m = lane < partition.capacity ? partial.maximum[stat] : -CUDART_INF_F;
    const float raw_l = lane < partition.capacity ? partial.sum[stat] : 0.f;
    const int window  = positions[batch * width + (partition.aligned ? token : width - 1)] + 1;
    const int active =
        partition.aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    const int n      = min(active, partition.capacity);
    const auto start = partial.acc + base * 256 + causal_partial_index<G>(head, d, token, 0, width);
    float4 values[Slots]{};
#pragma unroll
    for (int s = 0; s < Slots; ++s)
        if (s < n) values[s] = load_vec<float4>(start + s * stride * 256);

    __nv_bfloat16 gates[Items]{};
    if (gate) {
#pragma unroll
        for (int i = 0; i < Items; ++i) gates[i] = gate[output + i];
    }
    // The full-warp XOR tree first pairs each live lane with empty
    // lanes. Retain the first fmaxf against -inf even for a NaN.
    const float m      = lane < n ? raw_m : -CUDART_INF_F;
    const float l      = lane < n ? raw_l : 0.f;
    const float max_m  = warp_max<Slots>(fmaxf(m, -CUDART_INF_F));
    const float weight = l > 0.f && max_m > -CUDART_INF_F ? expf(m - max_m) : 0.f;
    const float total  = __shfl_sync(kFullWarpMask, warp_sum<Slots>(l * weight), 0);
    float sums[Items]{};
#pragma unroll
    for (int s = 0; s < Slots; ++s) {
        const float w = __shfl_sync(kFullWarpMask, weight, s);
        if (w != 0.f) {
            sums[0] += values[s].x * w;
            sums[1] += values[s].y * w;
            sums[2] += values[s].z * w;
            sums[3] += values[s].w * w;
        }
    }
#pragma unroll
    for (float& x : sums) x = total > 0.f ? x / total : 0.f;
#pragma unroll
    for (int i = 0; i < Items; i += 2) {
        const auto a = causal_gated_output(sums[i], gate != nullptr, gates[i]);
        const auto b = causal_gated_output(sums[i + 1], gate != nullptr, gates[i + 1]);
        auto* dst    = out + output + i;
        if ((reinterpret_cast<std::uintptr_t>(out) & 3u) == 0) {
            store_vec(dst, __halves2bfloat162(a, b));
        } else {
            dst[0] = a;
            dst[1] = b;
        }
    }
}

// Four or fewer partials. Each lane retains the eight columns it
// needs for the inverse H256 transform. No inter-warp row handoff.
template <class G>
__global__ void causal_short_rotated_kernel(CausalPartialView partial,
                                            const std::int32_t* positions,
                                            const std::int32_t* valid_columns, int width,
                                            CausalKvPartition partition, __nv_bfloat16* out) {
    constexpr int Slots = 4;
    const int lane = threadIdx.x, head = blockIdx.x, t = blockIdx.y, b = blockIdx.z;
    const int column = b * width + t;
    const auto dst   = causal_q_index<G>(head, lane, column);
    if (valid_columns && t >= valid_columns[b]) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[dst + 32 * j] = __float2bfloat16(0.f);
        return;
    }
    const auto stride = static_cast<std::int64_t>(width) * G::QHeads;
    const auto base   = stride * partition.capacity * b;
    const auto idx    = base + causal_stat_index<G>(head, t, lane, width);
    const float raw_m = lane < partition.capacity ? partial.maximum[idx] : -CUDART_INF_F;
    const float raw_l = lane < partition.capacity ? partial.sum[idx] : 0.f;
    const int window  = positions[b * width + (partition.aligned ? t : width - 1)] + 1;
    const int active =
        partition.aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    const auto start = partial.acc + base * 256 + causal_partial_index<G>(head, lane, t, 0, width);
    float v[Slots][8]{};
#pragma unroll
    for (int i = 0; i < Slots; i++) {
        if (i < active) {
#pragma unroll
            for (int j = 0; j < 8; j++) v[i][j] = start[i * stride * 256 + 32 * j];
        }
    }
    const float m     = lane < active ? raw_m : -CUDART_INF_F;
    const float l     = lane < active ? raw_l : 0.f;
    const float max_m = warp_max<Slots>(fmaxf(m, -CUDART_INF_F));
    const float w     = l > 0.f && max_m > -CUDART_INF_F ? expf(m - max_m) : 0.f;
    const float total = __shfl_sync(kFullWarpMask, warp_reduce_sum<Slots>(l * w), 0);
    float x[8]{};
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const float scale = __shfl_sync(kFullWarpMask, w, i);
        if (scale != 0.f) {
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] += v[i][j] * scale;
        }
    }
#pragma unroll
    for (float& a : x) a = total > 0.f ? a / total : 0.f;
    normalized_hadamard_d256_inplace(x, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) causal_store_output(out + dst + 32 * j, x[j]);
}

// AlignedCapable: the call site may pass an aligned partition (the parallel tiles of the invariant
// route profile); only those sites build the aligned merge.
template <class G, class S, bool MultiBatch, bool Masked, bool InverseRotation,
          bool AlignedCapable = false>
void launch_causal_natural_merge(const CausalAttentionOperands& p,
                                 const std::int32_t* valid_columns, CausalKvPartition partition,
                                 CausalPartialView partial, cudaStream_t stream) {
    static_assert(S::kThreads == 256);
    // The rotated store converts whole rows in a warp; it takes no gate.
    if (InverseRotation && p.gate)
        throw std::invalid_argument("causal merge: a gate needs the unrotated store");
    if (!aligned_to(partial.acc, 16))
        throw std::invalid_argument("causal merge: the partials need 16-byte alignment");
    const int columns = p.width * p.batch;
    if constexpr (!InverseRotation) {
        if (partition.capacity <= 8 && (AlignedCapable || !partition.aligned)) {
            const dim3 grid(G::QHeads * 4, p.width, p.batch);
            const auto fold = [&]<int Slots>() {
                // A panel CTA handles two heads. Keep the latency-oriented
                // path for decode and for grids smaller than one wave.
                if (p.gate && p.width > 1 &&
                    static_cast<std::int64_t>(G::QHeads) * columns >= 2LL * device_class().sms) {
                    const dim3 panels((G::QHeads + 1) / 2, p.width, p.batch);
                    causal_gated_panel_merge_kernel<G, Slots><<<panels, 128, 0, stream>>>(
                        partial, p.positions, Masked ? valid_columns : nullptr, p.width, partition,
                        p.out, p.gate);
                    return;
                }
                const auto fn = p.gate ? causal_short_merge_kernel<G, Slots, true>
                                       : causal_short_merge_kernel<G, Slots>;
                fn<<<grid, 32, 0, stream>>>(partial, p.positions, Masked ? valid_columns : nullptr,
                                            p.width, partition, p.out, p.gate);
            };
            if (partition.capacity <= 4)
                fold.template operator()<4>();
            else
                fold.template operator()<8>();
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if constexpr (InverseRotation) {
        // Below three CTAs per SM a single warp does not hide the
        // eight column loads. Leave sparse grids on the staged merge.
        if (partition.capacity <= 4 && (AlignedCapable || !partition.aligned) &&
            static_cast<std::int64_t>(G::QHeads) * columns >= 3LL * device_class().sms) {
            const dim3 grid(G::QHeads, p.width, p.batch);
            causal_short_rotated_kernel<G><<<grid, 32, 0, stream>>>(
                partial, p.positions, Masked ? valid_columns : nullptr, p.width, partition, p.out);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    // The column chunk by the law of causal_merge_shape.h: the grid, the splits and the SMs.
    const int d_chunk = causal_merge_d_chunk(S::kDChunk, InverseRotation, G::QHeads, columns,
                                             partition.capacity, device_class().sms);
    const auto launch = [&]<bool Aligned, int DChunk>() {
        const dim3 grid(G::QHeads, div_up(G::kHeadDim, DChunk), columns);
        // One CTA per full 256-column row. Use direct column owners
        // only for the upper half of the short-statistics capacity.
        const auto fold = [&]() {
            if constexpr (DChunk == 256) {
                if (partition.capacity >= 8 && partition.capacity <= 16)
                    return causal_natural_merge_kernel<G, DChunk, MultiBatch, Masked,
                                                       InverseRotation, Aligned, true, true>;
            }
            return partition.capacity <= 16
                       ? causal_natural_merge_kernel<G, DChunk, MultiBatch, Masked, InverseRotation,
                                                     Aligned, true>
                       : causal_natural_merge_kernel<G, DChunk, MultiBatch, Masked, InverseRotation,
                                                     Aligned, false>;
        }();
        fold<<<grid, S::kThreads, 0, stream>>>(partial.acc, partial.maximum, partial.sum,
                                               p.positions, valid_columns, p.width, p.batch,
                                               partition, p.out, p.gate);
        CUDA_CHECK(cudaGetLastError());
    };
    const auto shaped = [&]<bool Aligned>() {
        if constexpr (!InverseRotation && S::kDChunk > kCausalMergeNarrowDChunk) {
            if (d_chunk == kCausalMergeNarrowDChunk)
                return launch.template operator()<Aligned, kCausalMergeNarrowDChunk>();
        }
        launch.template operator()<Aligned, S::kDChunk>();
    };
    if constexpr (AlignedCapable) {
        if (partition.aligned) return shaped.template operator()<true>();
    } else {
        if (partition.aligned)
            throw std::invalid_argument(
                "causal merge: aligned splits at a site that never takes them");
    }
    shaped.template operator()<false>();
}

} // namespace ninferno::ops::detail
