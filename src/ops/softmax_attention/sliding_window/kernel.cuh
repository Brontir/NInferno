#pragma once

#include "ops/softmax_attention/common/context_query.cuh"

namespace ninferno::ops {

// Geometry: ContextQueryD128 (the Qwen, Gemma 4 and Muse drafters), ContextQueryD128G8 (Qwen4's
// DFlash2 drafter, 16/2 heads) or ContextQueryD64 (gpt-oss's).
template <class Geometry>
struct SlidingWindowAttentionPolicy {
    using Geo                        = Geometry;
    static constexpr bool PageMapped = false;
    static constexpr bool kRegisterSplitQ = true;

    const std::int32_t* positions;
    int padded_context;
    int window_mask;
    // Int8 ring only: the lane's FP16 G64 scales, [2] x padded x heads (core/cyclic_kv_cache.h).
    const __half* k_scale = nullptr;
    const __half* v_scale = nullptr;
    // The query block's causal half only (context_query_block_allows).
    bool causal_block = false;

    __device__ __forceinline__ int context_count(int value) const { return min(value, window_mask); }

    __device__ __forceinline__ int query_position(int token) const { return positions[token]; }

    __device__ __forceinline__ bool allow_context(int query, int key) const {
        return key >= query - (window_mask);
    }

    __device__ __forceinline__ std::int64_t context_tile(int kv_head, int, int) const {
        return static_cast<std::int64_t>(Geo::D) * padded_context * kv_head;
    }

    __device__ __forceinline__ std::int64_t context_index(std::int64_t tile, int d, int position,
                                                          int) const {
        const int slot = position & (window_mask);
        return tile + d + static_cast<std::int64_t>(Geo::D) * slot;
    }

    __device__ __forceinline__ std::int64_t scale_index(int kv_head, int key0, int, int row,
                                                        int d) const {
        const int slot = (key0 + row) & (window_mask);
        return (d >> 6) + (Geo::D / 64) * (static_cast<std::int64_t>(padded_context) * kv_head +
                                           static_cast<std::int64_t>(slot));
    }

    template <int Tokens, int KeyBlock>
    __device__ __forceinline__ void prime(int, int, int, int) {}
};

// KT/VT: BF16/FP16 ring, or int8 codes (Int8Group64; the scales follow each lane's codes).
template <class Geo, int Tokens, int WarpsPerCta, int KeyBlock, bool DirectOutput,
          typename KT = __nv_bfloat16, typename VT = __half>
__launch_bounds__(WarpsPerCta * 32, 2) __global__
    void sliding_window_attention_split_partial_kernel(
        const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ query_k,
        const __nv_bfloat16* __restrict__ query_v, const std::int32_t* __restrict__ positions,
        const std::int32_t* __restrict__ valid_columns, const std::int32_t* __restrict__ lanes,
        const KT* __restrict__ context_k, const VT* __restrict__ context_v, int padded_context,
        int window_mask, int max_context, int split_capacity, float scale,
        float* __restrict__ partial_acc, float* __restrict__ partial_m,
        float* __restrict__ partial_l, __nv_bfloat16* __restrict__ out, bool causal_block) {
    constexpr bool Int8 = std::is_same_v<KT, std::int8_t>;
    static_assert(Int8 == std::is_same_v<VT, std::int8_t>);
    const int batch = static_cast<int>(blockIdx.z);
    const std::int64_t rows          = static_cast<std::int64_t>(padded_context) * Geo::Hkv;
    const std::int64_t lane_elements = rows * (Int8 ? Geo::D + 2 * (Geo::D / 64) : Geo::D);
    context_k += lane_elements * lanes[batch];
    context_v += lane_elements * lanes[batch];
    const std::int32_t* batch_positions = positions + static_cast<std::int64_t>(Tokens) * batch;
    SlidingWindowAttentionPolicy<Geo> policy{
        .positions      = batch_positions,
        .padded_context = padded_context,
        .window_mask    = window_mask,
        .causal_block   = causal_block,
    };
    if constexpr (Int8) {
        policy.k_scale = reinterpret_cast<const __half*>(context_k + rows * Geo::D);
        policy.v_scale = reinterpret_cast<const __half*>(context_v + rows * Geo::D);
    }
    context_query_split_partial_body<SlidingWindowAttentionPolicy<Geo>, Tokens, WarpsPerCta,
                                     KeyBlock, DirectOutput>(
        q, query_k, query_v, valid_columns, context_k, context_v, policy,
        DirectOutput && valid_columns[batch] == 0 ? 0 : batch_positions[0], max_context,
        split_capacity, scale, partial_acc, partial_m, partial_l, out);
}

// Four adjacent output dimensions per lane. At most four partials
// can be live here. For D64 two rows share a warp. Each half computes
// its own tree, skipping only the first add of an empty upper half.
// A full warp always belongs to the same token, even on a masked call.
template <class Geo, int Tokens, int KeyBlock, int Lanes>
__launch_bounds__(128, 2) __global__
    void ring_parallel_fold_kernel(const float* __restrict__ partial_acc,
                                   const float* __restrict__ partial_m,
                                   const float* __restrict__ partial_l,
                                   const std::int32_t* __restrict__ positions,
                                   const std::int32_t* __restrict__ valid_columns, int window_mask,
                                   int max_context, int split_capacity,
                                   __nv_bfloat16* __restrict__ out) {
    constexpr int D = Geo::D;
    static_assert(D == 4 * Lanes && (Lanes == 16 || Lanes == 32));
    constexpr unsigned Mask = 0xffffffffu;
    const int row           = blockIdx.x * (128 / Lanes) + threadIdx.x / Lanes;
    const int lane          = threadIdx.x & (Lanes - 1);
    const int batch = blockIdx.z, token = row / Geo::Hq;
    constexpr int rows = Geo::Hq * Tokens;
    static_assert(Geo::Hq % (128 / Lanes) == 0);
    const int ctx   = positions[batch * Tokens];
    const int stat  = batch * split_capacity * rows + row;
    const int first = stat * D + lane * 4;
    auto* dst       = out + (batch * rows + row) * D + lane * 4;
    if (ctx < 0 || ctx > max_context || token >= valid_columns[batch]) {
        store_vec(dst, make_uint2(0, 0));
        return;
    }
    const int active =
        min(split_capacity, max(1, (min(ctx, window_mask) + KeyBlock - 1) / KeyBlock));
    const float m = lane < active ? partial_m[stat + lane * rows] : -CUDART_INF_F;
    const float l = lane < active ? partial_l[stat + lane * rows] : 0.f;
    float4 x[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        if (r < active) x[r] = load_vec<float4>(partial_acc + first + r * rows * D);
    const float maximum = warp_max<Lanes>(m);
    const float weight  = lane < active ? expf(m - maximum) : 0.f;
    const float sum     = warp_sum<Lanes>(l * weight);
    float4 y{};
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        if (r >= active) break;
        const float w = __shfl_sync(Mask, weight, r, Lanes);
        y.x += x[r].x * w;
        y.y += x[r].y * w;
        y.z += x[r].z * w;
        y.w += x[r].w * w;
    }
    uint2 pair{};
    if (sum > 0.f) {
        pair.x = pack_bf16x2(y.x / sum, y.y / sum);
        pair.y = pack_bf16x2(y.z / sum, y.w / sum);
    }
    store_vec(dst, pair);
}

template <class Geo, int Tokens, int KeyBlock, int WarpsPerBlock, bool Packed = false>
__launch_bounds__(WarpsPerBlock * 32, 2) __global__ void sliding_window_attention_reduce_kernel(
    const float* __restrict__ partial_acc, const float* __restrict__ partial_m,
    const float* __restrict__ partial_l, const std::int32_t* __restrict__ positions,
    const std::int32_t* __restrict__ valid_columns, int window_mask, int max_context,
    int split_capacity, __nv_bfloat16* __restrict__ out) {
    static_assert(WarpsPerBlock >= 1 && WarpsPerBlock <= 8);
    constexpr unsigned Mask = 0xffffffffu;
    constexpr int Items     = Geo::D / 32; // a warp's lanes over one output row

    const int warp       = static_cast<int>(threadIdx.x) >> 5;
    const int lane       = static_cast<int>(threadIdx.x) & 31;
    const int batch      = static_cast<int>(blockIdx.z);
    const int output_row = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
    const int token      = output_row / Geo::Hq;
    const int q_head     = output_row - token * Geo::Hq;
    if (warp >= WarpsPerBlock || token >= Tokens) return;

    constexpr std::int64_t QueryElements = static_cast<std::int64_t>(Geo::D) * Geo::Hq * Tokens;
    constexpr std::int64_t StatElements  = static_cast<std::int64_t>(Geo::Hq) * Tokens;
    partial_acc += QueryElements * split_capacity * batch;
    partial_m += StatElements * split_capacity * batch;
    partial_l += StatElements * split_capacity * batch;
    positions += static_cast<std::int64_t>(Tokens) * batch;
    out += QueryElements * batch;

    const int length = positions[0];
    if (length < 0 || length > max_context || token >= valid_columns[batch]) {
#pragma unroll
        for (int item = 0; item < Items; ++item) {
            const int d                                       = lane + item * 32;
            out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(0.0f);
        }
        return;
    }
    const int context_count = min(length, window_mask);
    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;

    if constexpr (Packed) {
        // A split launch caps its workspace at one warp of statistics.
        // Read each live pair once and keep its weight in the owning lane.
        const auto stat      = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        const float m        = lane < active_splits ? partial_m[stat] : -CUDART_INF_F;
        const float l        = lane < active_splits ? partial_l[stat] : 0.0f;
        const float global_m = warp_max<32>(m, Mask);
        const float weight   = lane < active_splits ? expf(m - global_m) : 0.0f;
        const float global_l = warp_sum<32>(l * weight, Mask);
        static_assert(Items == 2 || Items == 4);
        using Slice = std::conditional_t<Items == 4, float4, float2>;
        float numerator[Items]{};
        // Issue adjacent components together. Each keeps its original ordered FMA chain.
#pragma unroll 8
        for (int split = 0; split < active_splits; ++split) {
            const auto offset =
                context_query_partial_index<Tokens, Geo>(q_head, lane * Items, token, split);
            const auto v  = load_vec<Slice>(partial_acc + offset);
            const float w = __shfl_sync(Mask, weight, split);
            numerator[0] += v.x * w;
            numerator[1] += v.y * w;
            if constexpr (Items == 4) {
                numerator[2] += v.z * w;
                numerator[3] += v.w * w;
            }
        }
        auto* dst = out + context_query_q_index<Geo>(q_head, lane * Items, token);
#pragma unroll
        for (int i = 0; i < Items; i++)
            numerator[i] = global_l > 0.0f ? numerator[i] / global_l : 0.0f;
        if ((reinterpret_cast<std::uintptr_t>(out) & (Items * 2 - 1)) == 0) {
            const unsigned lo = pack_bf16x2(numerator[0], numerator[1]);
            if constexpr (Items == 4)
                store_vec(reinterpret_cast<uint2*>(dst),
                          make_uint2(lo, pack_bf16x2(numerator[2], numerator[3])));
            else
                store_vec(reinterpret_cast<unsigned*>(dst), lo);
        } else {
#pragma unroll
            for (int i = 0; i < Items; i++) dst[i] = __float2bfloat16(numerator[i]);
        }
    } else {
        __shared__ float weights[WarpsPerBlock][32];
        float local_m = -CUDART_INF_F;
        for (int split = lane; split < active_splits; split += 32) {
            local_m = fmaxf(local_m,
                            partial_m[context_query_stat_index<Tokens, Geo>(q_head, token, split)]);
        }
        const float global_m = warp_max<32>(local_m, Mask);

        float local_l = 0.0f;
        for (int split = lane; split < active_splits; split += 32) {
            const auto stat      = context_query_stat_index<Tokens, Geo>(q_head, token, split);
            const float weight   = expf(partial_m[stat] - global_m);
            weights[warp][split] = weight;
            local_l += partial_l[stat] * weight;
        }
        const float global_l = warp_sum<32>(local_l, Mask);
        __syncwarp(Mask);

#pragma unroll
    for (int item = 0; item < Items; ++item) {
        const int d     = lane + item * 32;
        float numerator = 0.0f;
        for (int split = 0; split < active_splits; ++split) {
            numerator +=
                partial_acc[context_query_partial_index<Tokens, Geo>(q_head, d, token, split)] *
                weights[warp][split];
        }
        const float value = global_l > 0.0f ? numerator / global_l : 0.0f;
        out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(value);
    }
    }
}

} // namespace ninferno::ops
