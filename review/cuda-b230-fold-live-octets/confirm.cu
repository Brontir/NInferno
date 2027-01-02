#include "bench.h"
#include <math_constants.h>
namespace context {
inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
inline constexpr int kContextQueryHeadDim  = 128;
inline constexpr int kContextQueryQHeads   = 32;
inline constexpr int kContextQueryKVHeads  = 8;

// The compile-time head geometry of a context-query profile: the head width and the query and
// key/value head counts (the GQA group is their ratio). A CTA holds every query row of one
// key/value head (Tokens x Group rows, 16 to a warp).
template <int HeadDim, int QHeads, int KVHeads>
struct ContextQueryGeometry {
    static constexpr int D     = HeadDim;
    static constexpr int Hq    = QHeads;
    static constexpr int Hkv   = KVHeads;
    static constexpr int Group = QHeads / KVHeads;
    static_assert(HeadDim == 64 || HeadDim == 128);
    static_assert(QHeads % KVHeads == 0);
};
// The DFlash drafters of Qwen, Gemma 4 and Muse Glimmer (D128, 32/8), and gpt-oss's (D64, 64/8).
using ContextQueryD128 =
    ContextQueryGeometry<kContextQueryHeadDim, kContextQueryQHeads, kContextQueryKVHeads>;
using ContextQueryD64 = ContextQueryGeometry<64, 64, 8>;
// Qwen4-35B-A3B's DFlash2 drafter (D128, 16/2: group 8).
using ContextQueryD128G8 = ContextQueryGeometry<128, 16, 2>;

template <class Geo, int Tokens>
inline constexpr int kContextQueryWarps = (Tokens * Geo::Group + 15) / 16;

template <class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_q_index(int q_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(Geo::D) *
               (static_cast<std::int64_t>(q_head) + static_cast<std::int64_t>(Geo::Hq) * token);
}

template <class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_query_kv_index(int kv_head, int d,
                                                                     int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(Geo::D) *
               (static_cast<std::int64_t>(kv_head) + static_cast<std::int64_t>(Geo::Hkv) * token);
}

template <int Tokens, class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_partial_index(int q_head, int d, int token,
                                                                    int split) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(Geo::D) *
               (static_cast<std::int64_t>(q_head) +
                static_cast<std::int64_t>(Geo::Hq) *
                    (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split));
}

template <int Tokens, class Geo = ContextQueryD128>
__device__ __forceinline__ std::int64_t context_query_stat_index(int q_head, int token, int split) {
    return static_cast<std::int64_t>(q_head) +
           static_cast<std::int64_t>(Geo::Hq) *
               (static_cast<std::int64_t>(token) + static_cast<std::int64_t>(Tokens) * split);
}

namespace old {
template <int Tokens, int KeyBlock, class Geo = ContextQueryD128>
__device__ __forceinline__ void
context_query_reduce_body(const __nv_bfloat16* __restrict__ partial_acc,
                          const float* __restrict__ partial_m, const float* __restrict__ partial_l,
                          int length, int context_count,
                          const std::int32_t* __restrict__ valid_columns, int max_context,
                          int split_capacity, __nv_bfloat16* __restrict__ out) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    constexpr std::int64_t QueryElements = static_cast<std::int64_t>(Geo::D) * Geo::Hq * Tokens;
    constexpr std::int64_t StatElements  = static_cast<std::int64_t>(Geo::Hq) * Tokens;
    partial_acc += QueryElements * split_capacity * batch;
    partial_m += StatElements * split_capacity * batch;
    partial_l += StatElements * split_capacity * batch;
    out += QueryElements * batch;
    if (q_head >= Geo::Hq || token >= Tokens) { return; }
    if (length < 0 || length > max_context || token >= valid_columns[batch]) {
        if (tid < Geo::D) {
            out[context_query_q_index<Geo>(q_head, tid, token)] = __float2bfloat16(0.0f);
        }
        return;
    }

    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
    // The plan uses at most two panels. Pair split i with i+32 before
    // the warp tree, matching the original denominator addition order.
    // The numerator FMAs still visit splits in ascending order.
    if (active_splits <= 64) {
        __shared__ float weights[64];
        __shared__ float den;
        if (tid < 32) {
            const int lane       = tid & 31;
            const auto lo        = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
            const auto hi        = lo + 32 * Geo::Hq * Tokens;
            const float ml       = lane < active_splits ? partial_m[lo] : -CUDART_INF_F;
            const float mh       = lane + 32 < active_splits ? partial_m[hi] : -CUDART_INF_F;
            const float ll       = lane < active_splits ? partial_l[lo] : 0.f;
            const float lh       = lane + 32 < active_splits ? partial_l[hi] : 0.f;
            const float global_m = warp_max(fmaxf(ml, mh));
            const float wl       = expf(ml - global_m);
            const float wh       = expf(mh - global_m);
            const float global_l = warp_sum(__fmul_rn(ll, wl) + __fmul_rn(lh, wh));
            weights[lane]        = wl;
            weights[lane + 32]   = wh;
            if (!tid) den = global_l;
        }
        __syncthreads();
        if (tid >= Geo::D) return;
        const float global_l = den;
        float numerator      = 0.f;
#pragma unroll 8
        for (int split = 0; split < active_splits; ++split) {
            numerator += __bfloat162float(partial_acc[context_query_partial_index<Tokens, Geo>(
                             q_head, tid, token, split)]) *
                         weights[split];
        }
        const float value = global_l > 0.0f ? numerator / global_l : 0.0f;
        out[context_query_q_index<Geo>(q_head, tid, token)] = __float2bfloat16(value);
        return;
    }
    // Preserve the strided reduction for larger future plans.
    __shared__ float reduce[128];

    float local_m = -CUDART_INF_F;
    for (int split = tid; split < active_splits; split += blockDim.x) {
        local_m = fmaxf(local_m, partial_m[context_query_stat_index<Tokens, Geo>(q_head, token, split)]);
    }
    reduce[tid] = local_m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]); }
        __syncthreads();
    }
    const float global_m = reduce[0];
    __syncthreads();

    float local_l = 0.0f;
    for (int split = tid; split < active_splits; split += blockDim.x) {
        const auto idx = context_query_stat_index<Tokens, Geo>(q_head, token, split);
        local_l += partial_l[idx] * expf(partial_m[idx] - global_m);
    }
    reduce[tid] = local_l;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] += reduce[tid + stride]; }
        __syncthreads();
    }
    const float global_l = reduce[0];

    if (tid < Geo::D) {
        float numerator = 0.0f;
        for (int split = 0; split < active_splits; ++split) {
            const auto stat    = context_query_stat_index<Tokens, Geo>(q_head, token, split);
            const float weight = expf(partial_m[stat] - global_m);
            numerator +=
                __bfloat162float(
                    partial_acc[context_query_partial_index<Tokens, Geo>(q_head, tid, token, split)]) *
                weight;
        }
        const float value = global_l > 0.0f ? numerator / global_l : 0.0f;
        out[context_query_q_index<Geo>(q_head, tid, token)] = __float2bfloat16(value);
    }
}

template <class Geo, int Tokens, int KeyBlock>
__launch_bounds__(128, 2) __global__
    void context_attention_reduce_kernel(const __nv_bfloat16* __restrict__ partial_acc,
                                         const float* __restrict__ partial_m,
                                         const float* __restrict__ partial_l,
                                         const std::int32_t* __restrict__ context_length,
                                         const std::int32_t* __restrict__ valid_columns,
                                         int max_context, int split_capacity,
                                         __nv_bfloat16* __restrict__ out) {
    const int length = context_length[static_cast<int>(blockIdx.z)];
    context_query_reduce_body<Tokens, KeyBlock, Geo>(partial_acc, partial_m, partial_l, length, length,
                                                valid_columns, max_context, split_capacity, out);
}

template <class Geo, int Tokens, int KeyBlock>
__launch_bounds__(128, 2) __global__
    void context_window_reduce_kernel(const __nv_bfloat16* __restrict__ partial_acc,
                                      const float* __restrict__ partial_m,
                                      const float* __restrict__ partial_l,
                                      const std::int32_t* __restrict__ context_length,
                                      const std::int32_t* __restrict__ valid_columns,
                                      int max_context, int split_capacity, int window,
                                      __nv_bfloat16* __restrict__ out) {
    const int length = context_length[static_cast<int>(blockIdx.z)];
    // ContextWindowPolicy::context_count: the window's tiles start at a multiple of the tile
    // height.
    const int count = length - (max(length - window, 0) / KeyBlock) * KeyBlock;
    context_query_reduce_body<Tokens, KeyBlock, Geo>(partial_acc, partial_m, partial_l, length,
                                                     count, valid_columns, max_context,
                                                     split_capacity, out);
}

template <class Geo, int Tokens>
__launch_bounds__(128) __global__ void context_fold_reduce_kernel(
    const __nv_bfloat16* __restrict__ window_acc, const float* __restrict__ window_m,
    const float* __restrict__ window_l, int window_splits, const __nv_bfloat16* __restrict__ far_acc,
    const float* __restrict__ far_m, const float* __restrict__ far_l, int far_splits,
    const std::int32_t* __restrict__ context_length, const std::int32_t* __restrict__ valid_columns,
    int max_context, int window, int window_key_block, int far_key_block, float alpha,
    __nv_bfloat16* __restrict__ out) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int d      = static_cast<int>(threadIdx.x);
    constexpr std::int64_t QueryElements = static_cast<std::int64_t>(Geo::D) * Geo::Hq * Tokens;
    constexpr std::int64_t StatElements  = static_cast<std::int64_t>(Geo::Hq) * Tokens;
    window_acc += QueryElements * window_splits * batch;
    window_m += StatElements * window_splits * batch;
    window_l += StatElements * window_splits * batch;
    far_acc += QueryElements * far_splits * batch;
    far_m += StatElements * far_splits * batch;
    far_l += StatElements * far_splits * batch;
    out += QueryElements * batch;
    if (q_head >= Geo::Hq || token >= Tokens || d >= Geo::D) { return; }
    const int length = context_length[batch];
    // As the plain reduce: a frontier the split bodies refused wrote no partials.
    if (length < 0 || length > max_context || valid_columns[batch] > Tokens ||
        token >= valid_columns[batch]) {
        out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(0.0f);
        return;
    }
    // select_key_block admits only 32 and 64.
    const auto active = [](int count, int key_block, int capacity) {
        const int tiles =
            (static_cast<unsigned>(count) + key_block - 1) >> (key_block == 32 ? 5 : 6);
        return tiles > 0 ? min(tiles, capacity) : 1;
    };
    float window_lse, window_value, far_lse, far_value;
    // The window's tiles start at a multiple of the tile height
    // (ContextWindowPolicy::context_count).
    const int window_begin = max(length - window, 0);
    const int window_count = length - (window_begin & -window_key_block);
    const int nw           = active(window_count, window_key_block, window_splits);
    const int nf           = active(length, far_key_block, far_splits);
    // Warp zero stages the window and warp one the far memory. Each lane
    // owns up to two splits. Keep every output's two FMA chains in the
    // original order, including the per-branch normalization.
    __shared__ float weight[2][64];
    __shared__ float normalizer[2][64];
    __shared__ float peaks[2];
    if (d < 64) {
        const int half              = d / 32;
        const int lane              = d & 31;
        const int n                 = half == 0 ? nw : nf;
        const float* pm             = half == 0 ? window_m : far_m;
        const float* pl             = half == 0 ? window_l : far_l;
        const auto lo               = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        const auto hi               = lo + 32 * Geo::Hq * Tokens;
        const float ml              = lane < n ? pm[lo] : -CUDART_INF_F;
        const float mh              = lane + 32 < n ? pm[hi] : -CUDART_INF_F;
        const float peak            = warp_max(fmaxf(ml, mh));
        const float wl              = peak == -CUDART_INF_F ? 0.f : expf(ml - peak);
        const float wh              = peak == -CUDART_INF_F ? 0.f : expf(mh - peak);
        weight[half][lane]          = wl;
        weight[half][lane + 32]     = wh;
        normalizer[half][lane]      = lane < n ? pl[lo] : 0.f;
        normalizer[half][lane + 32] = lane + 32 < n ? pl[hi] : 0.f;
        if (!lane) peaks[half] = peak;
    }
    __syncthreads();
    const auto finish = [&](int half, int n, const __nv_bfloat16* acc, float& lse, float& value) {
        const float peak = peaks[half];
        if (peak == -CUDART_INF_F) {
            lse   = -CUDART_INF_F;
            value = 0.f;
            return;
        }
        float sum = 0.f, numerator = 0.f;
#pragma unroll 8
        for (int split = 0; split < n; ++split) {
            const auto idx = context_query_partial_index<Tokens, Geo>(q_head, d, token, split);
            const float w  = weight[half][split];
            sum += normalizer[half][split] * w;
            numerator += __bfloat162float(acc[idx]) * w;
        }
        lse   = sum > 0.f ? peak + logf(sum) : -CUDART_INF_F;
        value = sum > 0.f ? numerator / sum : 0.f;
    };
    finish(0, nw, window_acc, window_lse, window_value);
    finish(1, nf, far_acc, far_lse, far_value);
    far_lse = far_lse == -CUDART_INF_F ? far_lse : far_lse / alpha;
    const float top = fmaxf(window_lse, far_lse);
    float value     = 0.0f;
    if (top > -CUDART_INF_F) {
        const float zw = window_lse == -CUDART_INF_F ? 0.0f : expf(window_lse - top);
        const float zf = far_lse == -CUDART_INF_F ? 0.0f : expf(far_lse - top);
        value          = (zw * window_value + zf * far_value) / (zw + zf);
    }
    out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(value);
}

}
template <int Tokens, int KeyBlock, class Geo = ContextQueryD128, bool Panel = false>
__device__ __forceinline__ void
context_query_reduce_body(const __nv_bfloat16* __restrict__ partial_acc,
                          const float* __restrict__ partial_m, const float* __restrict__ partial_l,
                          int length, int context_count,
                          const std::int32_t* __restrict__ valid_columns, int max_context,
                          int split_capacity, __nv_bfloat16* __restrict__ out) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    constexpr std::int64_t QueryElements = static_cast<std::int64_t>(Geo::D) * Geo::Hq * Tokens;
    constexpr std::int64_t StatElements  = static_cast<std::int64_t>(Geo::Hq) * Tokens;
    partial_acc += QueryElements * split_capacity * batch;
    partial_m += StatElements * split_capacity * batch;
    partial_l += StatElements * split_capacity * batch;
    out += QueryElements * batch;
    if (q_head >= Geo::Hq || token >= Tokens) { return; }
    if (length < 0 || length > max_context || token >= valid_columns[batch]) {
        if (tid < Geo::D) {
            out[context_query_q_index<Geo>(q_head, tid, token)] = __float2bfloat16(0.0f);
        }
        return;
    }

    const int context_tiles = (context_count + KeyBlock - 1) / KeyBlock;
    const int active_splits = context_tiles > 0 ? min(context_tiles, split_capacity) : 1;
    // One whole panel: issue the 32 BF16 loads with constant
    // offsets before the split weights. Every output warp has the
    // same statistics, so the CTA needs no exchange.
    if (Panel && active_splits == 32) {
        if (tid >= Geo::D) return;
        const int lane  = tid & 31;
        const auto stat = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        const float m = partial_m[stat], l = partial_l[stat];
        __nv_bfloat16 x[32];
#pragma unroll
        for (int i = 0; i < 32; ++i)
            x[i] = partial_acc[context_query_partial_index<Tokens, Geo>(q_head, tid, token, i)];
        const float peak   = warp_max(fmaxf(m, -CUDART_INF_F));
        const float weight = expf(m - peak);
        const float total  = warp_sum(__fmul_rn(l, weight) + 0.f);
        float numerator    = 0.f;
#pragma unroll
        for (int i = 0; i < 32; ++i)
            numerator += __bfloat162float(x[i]) * __shfl_sync(kFullWarpMask, weight, i);
        const float value                                   = total > 0.f ? numerator / total : 0.f;
        out[context_query_q_index<Geo>(q_head, tid, token)] = __float2bfloat16(value);
        return;
    }
    // The plan uses at most two panels. Pair split i with i+32 before
    // the warp tree, matching the original denominator addition order.
    // The numerator FMAs still visit splits in ascending order.
    if (active_splits <= 64) {
        __shared__ float weights[64];
        __shared__ float den;
        if (tid < 32) {
            const int lane       = tid & 31;
            const auto lo        = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
            const auto hi        = lo + 32 * Geo::Hq * Tokens;
            const float ml       = lane < active_splits ? partial_m[lo] : -CUDART_INF_F;
            const float mh       = lane + 32 < active_splits ? partial_m[hi] : -CUDART_INF_F;
            const float ll       = lane < active_splits ? partial_l[lo] : 0.f;
            const float lh       = lane + 32 < active_splits ? partial_l[hi] : 0.f;
            const float global_m = warp_max(fmaxf(ml, mh));
            const float wl       = expf(ml - global_m);
            const float wh       = expf(mh - global_m);
            const float global_l = warp_sum(__fmul_rn(ll, wl) + __fmul_rn(lh, wh));
            weights[lane]        = wl;
            weights[lane + 32]   = wh;
            if (!tid) den = global_l;
        }
        __syncthreads();
        if (tid >= Geo::D) return;
        const float global_l = den;
        float numerator      = 0.f;
#pragma unroll 8
        for (int split = 0; split < active_splits; ++split) {
            numerator += __bfloat162float(partial_acc[context_query_partial_index<Tokens, Geo>(
                             q_head, tid, token, split)]) *
                         weights[split];
        }
        const float value = global_l > 0.0f ? numerator / global_l : 0.0f;
        out[context_query_q_index<Geo>(q_head, tid, token)] = __float2bfloat16(value);
        return;
    }
    // Preserve the strided reduction for larger future plans.
    __shared__ float reduce[128];

    float local_m = -CUDART_INF_F;
    for (int split = tid; split < active_splits; split += blockDim.x) {
        local_m = fmaxf(local_m, partial_m[context_query_stat_index<Tokens, Geo>(q_head, token, split)]);
    }
    reduce[tid] = local_m;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] = fmaxf(reduce[tid], reduce[tid + stride]); }
        __syncthreads();
    }
    const float global_m = reduce[0];
    __syncthreads();

    float local_l = 0.0f;
    for (int split = tid; split < active_splits; split += blockDim.x) {
        const auto idx = context_query_stat_index<Tokens, Geo>(q_head, token, split);
        local_l += partial_l[idx] * expf(partial_m[idx] - global_m);
    }
    reduce[tid] = local_l;
    __syncthreads();
    for (int stride = 64; stride > 0; stride >>= 1) {
        if (tid < stride) { reduce[tid] += reduce[tid + stride]; }
        __syncthreads();
    }
    const float global_l = reduce[0];

    if (tid < Geo::D) {
        float numerator = 0.0f;
        for (int split = 0; split < active_splits; ++split) {
            const auto stat    = context_query_stat_index<Tokens, Geo>(q_head, token, split);
            const float weight = expf(partial_m[stat] - global_m);
            numerator +=
                __bfloat162float(
                    partial_acc[context_query_partial_index<Tokens, Geo>(q_head, tid, token, split)]) *
                weight;
        }
        const float value = global_l > 0.0f ? numerator / global_l : 0.0f;
        out[context_query_q_index<Geo>(q_head, tid, token)] = __float2bfloat16(value);
    }
}

template <class Geo, int Tokens, int KeyBlock, bool Panel = false>
__launch_bounds__(128, 2) __global__
    void context_attention_reduce_kernel(const __nv_bfloat16* __restrict__ partial_acc,
                                         const float* __restrict__ partial_m,
                                         const float* __restrict__ partial_l,
                                         const std::int32_t* __restrict__ context_length,
                                         const std::int32_t* __restrict__ valid_columns,
                                         int max_context, int split_capacity,
                                         __nv_bfloat16* __restrict__ out) {
    const int length = context_length[static_cast<int>(blockIdx.z)];
    context_query_reduce_body<Tokens, KeyBlock, Geo, Panel>(partial_acc, partial_m, partial_l,
                                                            length, length, valid_columns,
                                                            max_context, split_capacity, out);
}

template <class Geo, int Tokens, int KeyBlock, bool Panel = false>
__launch_bounds__(128, 2) __global__
    void context_window_reduce_kernel(const __nv_bfloat16* __restrict__ partial_acc,
                                      const float* __restrict__ partial_m,
                                      const float* __restrict__ partial_l,
                                      const std::int32_t* __restrict__ context_length,
                                      const std::int32_t* __restrict__ valid_columns,
                                      int max_context, int split_capacity, int window,
                                      __nv_bfloat16* __restrict__ out) {
    const int length = context_length[static_cast<int>(blockIdx.z)];
    // ContextWindowPolicy::context_count: the window's tiles start at a multiple of the tile
    // height.
    const int count = length - (max(length - window, 0) / KeyBlock) * KeyBlock;
    context_query_reduce_body<Tokens, KeyBlock, Geo, Panel>(partial_acc, partial_m, partial_l,
                                                            length, count, valid_columns,
                                                            max_context, split_capacity, out);
}

template <class Geo, int Tokens, bool Panel = false>
__launch_bounds__(128) __global__
    void context_fold_reduce_kernel(const __nv_bfloat16* __restrict__ window_acc,
                                    const float* __restrict__ window_m,
                                    const float* __restrict__ window_l, int window_splits,
                                    const __nv_bfloat16* __restrict__ far_acc,
                                    const float* __restrict__ far_m,
                                    const float* __restrict__ far_l, int far_splits,
                                    const std::int32_t* __restrict__ context_length,
                                    const std::int32_t* __restrict__ valid_columns, int max_context,
                                    int window, int window_key_block, int far_key_block,
                                    float alpha, __nv_bfloat16* __restrict__ out) {
    const int q_head = static_cast<int>(blockIdx.x);
    const int token  = static_cast<int>(blockIdx.y);
    const int batch  = static_cast<int>(blockIdx.z);
    const int d      = static_cast<int>(threadIdx.x);
    constexpr std::int64_t QueryElements = static_cast<std::int64_t>(Geo::D) * Geo::Hq * Tokens;
    constexpr std::int64_t StatElements  = static_cast<std::int64_t>(Geo::Hq) * Tokens;
    window_acc += QueryElements * window_splits * batch;
    window_m += StatElements * window_splits * batch;
    window_l += StatElements * window_splits * batch;
    far_acc += QueryElements * far_splits * batch;
    far_m += StatElements * far_splits * batch;
    far_l += StatElements * far_splits * batch;
    out += QueryElements * batch;
    if (q_head >= Geo::Hq || token >= Tokens || d >= Geo::D) { return; }
    const int length = context_length[batch];
    // As the plain reduce: a frontier the split bodies refused wrote no partials.
    if (length < 0 || length > max_context || valid_columns[batch] > Tokens ||
        token >= valid_columns[batch]) {
        out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(0.0f);
        return;
    }
    // select_key_block admits only 32 and 64.
    const auto active = [](int count, int key_block, int capacity) {
        const int tiles =
            (static_cast<unsigned>(count) + key_block - 1) >> (key_block == 32 ? 5 : 6);
        return tiles > 0 ? min(tiles, capacity) : 1;
    };
    float window_lse, window_value, far_lse, far_value;
    // The window's tiles start at a multiple of the tile height
    // (ContextWindowPolicy::context_count).
    const int window_begin = max(length - window, 0);
    const int window_count = length - (window_begin & -window_key_block);
    const int nw           = active(window_count, window_key_block, window_splits);
    const int nf           = active(length, far_key_block, far_splits);
    // One panel: process the two probability measures side by
    // side. Two warps per branch, two columns per lane. Exchange
    // normalized FP32 values only after each branch finishes.
    if constexpr (Panel) {
        static_assert(Geo::D == 128);
        const int branch = d / 64, pair = d % 64, lane = d & 31;
        const auto stat = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        if (length <= window) {
            // FoldFarPolicy accepts neither a context key nor a query
            // key here. Its normalized output and its mass are both zero.
            // Use the entire CTA for the window. Keep the final FP32 merge
            // and its signed-zero behavior even with only one nonempty side.
            const float m    = lane < nw ? window_m[stat] : -CUDART_INF_F;
            const float l    = lane < nw ? window_l[stat] : 0.f;
            const float peak = warp_max(fmaxf(m, -CUDART_INF_F));
            const float w    = peak == -CUDART_INF_F ? 0.f : expf(m - peak);
            float total = 0.f, num = 0.f;
            const auto fold = [&]<int Slots>() {
                __nv_bfloat16 x[Slots];
#pragma unroll
                for (int j = 0; j < Slots; ++j) {
                    if (j < nw)
                        x[j] = window_acc[context_query_partial_index<Tokens, Geo>(q_head, d, token,
                                                                                   j)];
                }
#pragma unroll
                for (int j = 0; j < Slots; ++j) {
                    const float weight = __shfl_sync(kFullWarpMask, w, j);
                    const float count  = __shfl_sync(kFullWarpMask, l, j);
                    if (j < nw) {
                        total += count * weight;
                        num += __bfloat162float(x[j]) * weight;
                    }
                }
            };
            if (nw <= 8)
                fold.template operator()<8>();
            else if (nw <= 16)
                fold.template operator()<16>();
            else if (nw <= 24)
                fold.template operator()<24>();
            else
                fold.template operator()<32>();
            const float ln = total > 0.f ? peak + logf(total) : -CUDART_INF_F;
            float result   = 0.f;
            if (ln > -CUDART_INF_F) {
                const float zw = expf(ln - ln);
                result         = (zw * (num / total) + 0.f) / zw;
            }
            out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(result);
            return;
        }
        const int n        = branch ? nf : nw;
        const float m      = lane < n ? (branch ? far_m : window_m)[stat] : -CUDART_INF_F;
        const float l      = lane < n ? (branch ? far_l : window_l)[stat] : 0.f;
        const auto* acc    = branch ? far_acc : window_acc;
        const float peak   = warp_max(fmaxf(m, -CUDART_INF_F));
        const float weight = peak == -CUDART_INF_F ? 0.f : expf(m - peak);
        float sum = 0.f, lo = 0.f, hi = 0.f;
        const auto combine = [&]<bool Full>() {
            // The producer leaves slots beyond the live count untouched.
            __nv_bfloat162 x[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (Full || j < n) {
                    const auto idx =
                        context_query_partial_index<Tokens, Geo>(q_head, pair * 2, token, j);
                    x[j] = load_vec<__nv_bfloat162>(acc + idx);
                }
            }
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                if (!Full && j >= n) break;
                const float w  = __shfl_sync(kFullWarpMask, weight, j);
                const float2 a = __bfloat1622float2(x[j]);
                sum += __shfl_sync(kFullWarpMask, l, j) * w;
                lo += a.x * w;
                hi += a.y * w;
            }
        };
        if (peak != -CUDART_INF_F) {
            if (n == 32)
                combine.template operator()<true>();
            else
                combine.template operator()<false>();
        }
        __shared__ float2 rows[2][64];
        __shared__ float mass[2];
        if (!pair) mass[branch] = sum > 0.f ? peak + logf(sum) : -CUDART_INF_F;
        rows[branch][pair] = sum > 0.f ? make_float2(lo / sum, hi / sum) : make_float2(0.f, 0.f);
        __syncthreads();
        const float ln = mass[0], lf = mass[1] == -CUDART_INF_F ? mass[1] : mass[1] / alpha;
        const float top = fmaxf(ln, lf);
        float value     = 0.f;
        if (top > -CUDART_INF_F) {
            const float zw = ln == -CUDART_INF_F ? 0.f : expf(ln - top);
            const float zf = lf == -CUDART_INF_F ? 0.f : expf(lf - top);
            const float2 a = rows[0][d / 2], b = rows[1][d / 2];
            const float near_value = (d & 1) ? a.y : a.x, far_pair = (d & 1) ? b.y : b.x;
            value = (zw * near_value + zf * far_pair) / (zw + zf);
        }
        out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(value);
        return;
    }
    // Warp zero stages the window and warp one the far memory. Each lane
    // owns up to two splits. Keep every output's two FMA chains in the
    // original order, including the per-branch normalization.
    __shared__ float weight[2][64];
    __shared__ float normalizer[2][64];
    __shared__ float peaks[2];
    if (d < 64) {
        const int half              = d / 32;
        const int lane              = d & 31;
        const int n                 = half == 0 ? nw : nf;
        const float* pm             = half == 0 ? window_m : far_m;
        const float* pl             = half == 0 ? window_l : far_l;
        const auto lo               = context_query_stat_index<Tokens, Geo>(q_head, token, lane);
        const auto hi               = lo + 32 * Geo::Hq * Tokens;
        const float ml              = lane < n ? pm[lo] : -CUDART_INF_F;
        const float mh              = lane + 32 < n ? pm[hi] : -CUDART_INF_F;
        const float peak            = warp_max(fmaxf(ml, mh));
        const float wl              = peak == -CUDART_INF_F ? 0.f : expf(ml - peak);
        const float wh              = peak == -CUDART_INF_F ? 0.f : expf(mh - peak);
        weight[half][lane]          = wl;
        weight[half][lane + 32]     = wh;
        normalizer[half][lane]      = lane < n ? pl[lo] : 0.f;
        normalizer[half][lane + 32] = lane + 32 < n ? pl[hi] : 0.f;
        if (!lane) peaks[half] = peak;
    }
    __syncthreads();
    const auto finish = [&](int half, int n, const __nv_bfloat16* acc, float& lse, float& value) {
        const float peak = peaks[half];
        if (peak == -CUDART_INF_F) {
            lse   = -CUDART_INF_F;
            value = 0.f;
            return;
        }
        float sum = 0.f, numerator = 0.f;
#pragma unroll 8
        for (int split = 0; split < n; ++split) {
            const auto idx = context_query_partial_index<Tokens, Geo>(q_head, d, token, split);
            const float w  = weight[half][split];
            sum += normalizer[half][split] * w;
            numerator += __bfloat162float(acc[idx]) * w;
        }
        lse   = sum > 0.f ? peak + logf(sum) : -CUDART_INF_F;
        value = sum > 0.f ? numerator / sum : 0.f;
    };
    finish(0, nw, window_acc, window_lse, window_value);
    finish(1, nf, far_acc, far_lse, far_value);
    far_lse = far_lse == -CUDART_INF_F ? far_lse : far_lse / alpha;
    const float top = fmaxf(window_lse, far_lse);
    float value     = 0.0f;
    if (top > -CUDART_INF_F) {
        const float zw = window_lse == -CUDART_INF_F ? 0.0f : expf(window_lse - top);
        const float zf = far_lse == -CUDART_INF_F ? 0.0f : expf(far_lse - top);
        value          = (zw * window_value + zf * far_value) / (zw + zf);
    }
    out[context_query_q_index<Geo>(q_head, d, token)] = __float2bfloat16(value);
}

template<class G,int T,int K>
void run_case(int batch,int cap,bool masked,int op,int short_live=0,int FK=K){
    constexpr int H=G::Hq,D=G::D;
    int rows=T*H*batch, n=rows*D,nstat=rows*cap;
    constexpr int maxctx=98304,window=1024;
    constexpr float alpha=1.5f;
    Buf<float> m(nstat),l(nstat),fm(nstat),fl(nstat);
    Buf<B> v(nstat*D),fv(op==2?v.n:1),out(n);
    Buf<int> pos(batch),valid(batch);
    auto x=vals<B>(v.n),y=vals<B>(fv.n);
    auto a=vals<float>(nstat,2.f),b=vals<float>(nstat,.5f);
    auto c=vals<float>(nstat,2.f),d=vals<float>(nstat,.5f);
    for(int i=0;i<nstat;i++) {
        b[i]+=1.f;d[i]+=1.f;
        if(i%H==0 || i%11==7){c[i]=-INFINITY;d[i]=0.f;}
        if(i%7==5){a[i]=-INFINITY;b[i]=0.f;}
    }
    m.up(a);l.up(b);fm.up(c);fl.up(d);v.up(x);fv.up(y);
    std::vector<int> len(batch),live(batch,T);
    for(int i=0;i<batch;i++){
        len[i]=cap==31?31*K-1:cap==32?9237-i*13:173451-i*29;
        if(short_live)len[i]=std::max(1,K*short_live-1-i*193);
        if(short_live==33)len[i]=0;
        if(short_live==34)len[i]=window-i;
        if(short_live==35)len[i]=window+1-i;
        if(short_live==36)len[i]=window+99-i;
        if(short_live==37)len[i]=1919-i;
        if(short_live==38)len[i]=24553-i;
        if(masked){
            live[i]=i==batch-1 && batch>1?0:std::max(1,T-i-1);
            if(i%2==1)len[i]=K*2+3;
        }
    }
    for(int row=0; row<batch;row++) {
        const int full=std::max(1,std::min(cap,(len[row]+K-1)/K));
        const int far=std::max(0,len[row]-window);
        const int far_full=std::max(1,std::min(cap,(len[row]+FK-1)/FK));
        for(int j=0;j<cap;j++)for(int t=0;t<T*H;t++){
            int i=(row*cap+j)*T*H+t;
            if(j>=full) {
                a[i]=NAN;b[i]=NAN;
                std::fill_n(x.data()+D*i,D,B(NAN));
            }
            if(j>=far_full){
                c[i]=NAN;d[i]=NAN;
                std::fill_n(y.data()+D*i,D,B(NAN));
            }else if(j*FK>=far){
                c[i]=-INFINITY;d[i]=0.f;
                std::fill_n(y.data()+D*i,D,B(0.f));
            }
        }
    }
    m.up(a);l.up(b);fm.up(c);fl.up(d);v.up(x);fv.up(y);
    pos.up(len);valid.up(live);
    const bool panel=cap==32&&rows<=3*sms;
    auto launch=[&](bool cand){
        dim3 grid(H,T,batch);
        if(!op){
            auto fn=cand?(panel?context_attention_reduce_kernel<G,T,K,true>:context_attention_reduce_kernel<G,T,K>):old::context_attention_reduce_kernel<G,T,K>;
            fn<<<grid,128,0,s>>>(v.p,m.p,l.p,pos.p,valid.p,maxctx,cap,out.p);
        }else if(op==1){
            auto fn=cand?(panel?context_window_reduce_kernel<G,T,K,true>:context_window_reduce_kernel<G,T,K>):old::context_window_reduce_kernel<G,T,K>;
            fn<<<grid,128,0,s>>>(v.p,m.p,l.p,pos.p,valid.p,maxctx,cap,window,out.p);
        }else if constexpr(D==128&&H==32){
            auto fn=cand?(panel?context_fold_reduce_kernel<G,T,true>:context_fold_reduce_kernel<G,T>):old::context_fold_reduce_kernel<G,T>;
            fn<<<grid,128,0,s>>>(v.p,m.p,l.p,cap,fv.p,fm.p,fl.p,cap,pos.p,valid.p,maxctx,window,K,FK,alpha,out.p);
        }
    };
    std::vector<B> gold;
    check(launch,[&](bool candidate){
        auto y=out.get();
        if(!candidate)gold=y;else compare(y,gold);
        out.reset();
    });
    for(int i=0;i<rows;i++){
        const int row=i/(H*T),t=(i/H)%T,h=i%H;
        const int key=(row*cap*T+t)*H+h;
        const int fc=std::max(1,std::min(cap,(len[row]+FK-1)/FK));
        const int wc=std::max(1,std::min(cap,(len[row]+K-1)/K-std::max(0,len[row]-window)/K));
        if(t>=live[row]){
            for(int j=0;j<D;j++)VALID(float(gold[i*D+j])==0.f);
            continue;
        }
        auto fold=[&](auto& top,auto& sum,auto& data,int count,int j){
            double num=0.,den=0.;
            for(int z=0;z<count;z++){
                const int idx=key+z*T*H;
                const double w=std::exp(double(top[idx]));
                num+=w*float(data[D*idx+j]);
                den+=w*sum[idx];
            }
            return std::pair<double,double>(den?num/den:0.,den);
        };
        for(int j=0;j<D;j++){
            auto [near_val,near_z]=fold(a,b,x,op?wc:fc,j);
            double want=near_val;
            if(op==2){
                auto [far_val,far_z]=fold(c,d,y,fc,j);
                const double mass=std::pow(far_z,1./alpha);
                if(near_z+mass>0.)want=(near_z*near_val+mass*far_val)/(near_z+mass);
            }
            VALID(std::abs(want-float(gold[i*D+j]))<=.008*std::abs(want)+.000001);
        }
    }
    bench("r1g",T,batch,H,cap,short_live+(masked?64:0)+(panel?128:0)+(FK!=K?256:0),rows>384?8:26,launch);
}
template<class G,int T>void sweep(){
    constexpr int K=T*G::Group>64?64:32;
    for(int batch:{1,2,3}){
        if(batch>1&&batch*T>12)continue;
        run_case<G,T,K>(batch,32,false,2);
        run_case<G,T,K>(batch,32,true,2,38);
        if(batch*T*G::Hq<=3*sms){
            for(int n:{3,5,6,10,12,13,14,18,19,20,22,26,27,28,33,34,35,36,37})run_case<G,T,K>(batch,32,false,2,n);
        }
        if(T==3)run_case<G,T,K>(batch,31,false,2);
        if constexpr(T>8){
          if(batch*T*G::Hq<=3*sms){
            for(int n:{15,33,34,35,36,37,38})run_case<G,T,K>(batch,32,false,2,n,64);
          }
        }
    }
}
void run(){
    using G=ContextQueryD128;
    sweep<G,1>();sweep<G,2>();sweep<G,3>();sweep<G,4>();sweep<G,5>();
    sweep<G,7>();sweep<G,9>();sweep<G,11>();sweep<G,14>();
}
}





int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");context::run();CK(cudaStreamDestroy(s));return 0;}
