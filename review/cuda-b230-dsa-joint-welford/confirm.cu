#include "bench.h"
#include <math_constants.h>
namespace score {
#define NINFERNO_FMA_MMA 0
#define NINFERNO_SM75_MMA 0
#define NINFERNO_HAS_CP_ASYNC 1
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

inline constexpr int kGemma4PageTokensLog2 = 6; // kPagedKVPageSize = 64

struct Gemma4KvAddress {
    std::int32_t capacity        = 0; // rows of one head plane (a page pool: 64 * pages)
    std::int64_t image_elements  = 0; // slot storage: elements of one image, D * capacity * Hkv
    const std::int32_t* tables   = nullptr; // paged: I32 [pages_per_row, table rows]
    std::int32_t pages_per_row   = 0;
    const std::int32_t* bindings = nullptr; // per batch row: its table row or image; null: 0
    const std::int32_t* stored   = nullptr; // per batch row: tokens that write; null: all
};

#ifdef __CUDACC__
// The table row or image of batch row b.
__device__ __forceinline__ int gemma4_kv_binding(const Gemma4KvAddress& a, int b) {
    return a.bindings != nullptr ? a.bindings[b] : 0;
}

// Whether token j of batch row b writes its keys and values (Gemma4KvLayer::stored).
__device__ __forceinline__ bool gemma4_kv_stores(const Gemma4KvAddress& a, int b, int j) {
    return a.stored == nullptr || j < a.stored[b];
}

// Element offset of a binding's planes from the start of the layer's k (or v) tensor.
__device__ __forceinline__ std::int64_t gemma4_kv_plane_offset(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? 0 : static_cast<std::int64_t>(binding) * a.image_elements;
}

// The table row of a paged binding, or null for slot storage.
__device__ __forceinline__ const std::int32_t* gemma4_kv_table(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? a.tables + static_cast<std::int64_t>(binding) * a.pages_per_row
                               : nullptr;
}

// Pool row of absolute position p through one table row.
__device__ __forceinline__ int gemma4_kv_page_slot(const std::int32_t* table, int p) {
    return (table[p >> kGemma4PageTokensLog2] << kGemma4PageTokensLog2) +
           (p & ((1 << kGemma4PageTokensLog2) - 1));
}

// A row's scale sits at (element offset of the row) / D in the scale plane: the scale planes
// are the code planes without their D axis.

// Row of absolute position p inside one head plane of the binding.
__device__ __forceinline__ int gemma4_kv_slot(const Gemma4KvAddress& a, int binding, int p) {
    const std::int32_t* table = gemma4_kv_table(a, binding);
    return table != nullptr ? gemma4_kv_page_slot(table, p) : p % a.capacity;
}
#endif

constexpr int kDim=128;
__device__ __forceinline__ const __nv_bfloat16*
row_at(const __nv_bfloat16* base, const Gemma4KvAddress& a, int binding, int p, int dim) {
    return base + gemma4_kv_plane_offset(a, binding) +
           static_cast<std::int64_t>(gemma4_kv_slot(a, binding, p)) * dim;
}
struct LayerNormMoments {
    float mean;
    float m2;
    int count;
};

__device__ __forceinline__ LayerNormMoments layer_norm_merge(LayerNormMoments a,
                                                             LayerNormMoments b) {
    if (b.count == 0) { return a; }
    if (a.count == 0) { return b; }
    const float delta = b.mean - a.mean;
    const int count   = a.count + b.count;
    const float ratio = static_cast<float>(b.count) / static_cast<float>(count);
    return LayerNormMoments{
        a.mean + delta * ratio,
        a.m2 + b.m2 +
            delta * delta *
                (static_cast<float>(a.count) * static_cast<float>(b.count) /
                 static_cast<float>(count)),
        count,
    };
}

__device__ __forceinline__ LayerNormMoments layer_norm_warp_reduce(LayerNormMoments value) {
    constexpr unsigned mask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const LayerNormMoments other{
            __shfl_down_sync(mask, value.mean, offset),
            __shfl_down_sync(mask, value.m2, offset),
            __shfl_down_sync(mask, value.count, offset),
        };
        value = layer_norm_merge(value, other);
    }
    return value;
}

__device__ __forceinline__ void layer_norm_update(LayerNormMoments& moments, float value) {
    ++moments.count;
    const float delta = value - moments.mean;
    moments.mean += delta / static_cast<float>(moments.count);
    moments.m2 += delta * (value - moments.mean);
}

template <int Block>
__device__ __forceinline__ void layer_norm_row(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                               const __nv_bfloat16* bias, __nv_bfloat16* out,
                                               std::int32_t d, std::int64_t rows, float eps) {
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows) { return; }
    const std::int64_t base = row * d;

    LayerNormMoments local{0.0f, 0.0f, 0};
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        const float value = __bfloat162float(x[base + i]);
        ++local.count;
        const float delta = value - local.mean;
        local.mean += delta / static_cast<float>(local.count);
        local.m2 += delta * (value - local.mean);
    }

    __shared__ float means[Block];
    __shared__ float m2s[Block];
    __shared__ int counts[Block];
    means[threadIdx.x]  = local.mean;
    m2s[threadIdx.x]    = local.m2;
    counts[threadIdx.x] = local.count;
    __syncthreads();

    for (int offset = Block / 2; offset >= 32; offset >>= 1) {
        if (static_cast<int>(threadIdx.x) < offset) {
            const LayerNormMoments a{means[threadIdx.x], m2s[threadIdx.x], counts[threadIdx.x]};
            const LayerNormMoments b{means[threadIdx.x + offset], m2s[threadIdx.x + offset],
                                     counts[threadIdx.x + offset]};
            const LayerNormMoments merged = layer_norm_merge(a, b);
            means[threadIdx.x]            = merged.mean;
            m2s[threadIdx.x]              = merged.m2;
            counts[threadIdx.x]           = merged.count;
        }
        __syncthreads();
    }

    // Warp zero holds the roots of the 32 subtrees. Its shuffle tree has
    // the same merge order and retains the actual counts of ragged rows.
    static_assert(Block >= 32);
    if (threadIdx.x < 32) {
        LayerNormMoments final{means[threadIdx.x], m2s[threadIdx.x], counts[threadIdx.x]};
        if ((d % 32) == 0 && d <= 8192) {
            // One tree for each lane modulo 32 has exactly d/32 inputs.
#pragma unroll
            for (int step = 16; step > 0; step >>= 1) {
                const float delta = __shfl_down_sync(0xffffffffu, final.mean, step) - final.mean;
                const float m2    = __shfl_down_sync(0xffffffffu, final.m2, step);
                final.mean += delta * 0.5F;
                final.m2 = final.m2 + m2 + delta * delta * (float(d) / float(4 * step));
            }
        } else {
            final = layer_norm_warp_reduce(final);
        }
        if (threadIdx.x == 0) {
            means[0] = final.mean;
            m2s[0]   = final.m2;
        }
    }
    __syncthreads();
    const float mean = means[0];
    const float inv  = rsqrtf(m2s[0] / static_cast<float>(d) + eps);
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        const float value = (__bfloat162float(x[base + i]) - mean) * inv;
        out[base + i] =
            __float2bfloat16_rn(value * __bfloat162float(weight[i]) + __bfloat162float(bias[i]));
    }
}
struct QueryNorm {
    const __nv_bfloat16* input;
    const __nv_bfloat16* weight;
    const __nv_bfloat16* bias;
    __nv_bfloat16* out;
    int dimension;
};

namespace master {
template <bool Joint = false>
__global__ __launch_bounds__(Joint ? 256 : kDim) void index_keys_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys,
    QueryNorm query = {}) {
    if constexpr (Joint) {
        if (blockIdx.y != 0) {
            layer_norm_row<256>(query.input, query.weight, query.bias, query.out, query.dimension,
                                gridDim.x, eps);
            return;
        }
    }
    __shared__ float scratch[kDim / 32];
    const int t = blockIdx.x, d = threadIdx.x;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    // A joint grid uses 256 threads per block. The upper half still
    // participates in every barrier, but owns no key channel.
    const bool active = d < kDim;
    const float x =
        active ? __bfloat162float(k_raw[static_cast<std::int64_t>(t) * kDim + d]) : 0.0F;
    const auto total = [&](float v) {
        v = warp_sum(v);
        __syncthreads();
        if (active && (d & 31) == 0) scratch[d >> 5] = v;
        __syncthreads();
        return scratch[0] + scratch[1] + scratch[2] + scratch[3];
    };
    const float mean = total(x) / kDim;
    const float diff = x - mean;
    const float var  = total(diff * diff) / kDim;
    if (!active) return;
    const float y =
        diff * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
    row[d] = __float2bfloat16(y);
}

// A warp owns four consecutive D32 slices. Each butterfly and the order of its
// four partial sums match the block reduction above. No cross-warp scratch.
__global__ __launch_bounds__(128) void index_keys_warp_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys, int tokens) {
    const int t = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= tokens) return;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    float x[4], m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::int64_t>(t) * kDim + i * 32 + lane;
        x[i]              = __bfloat162float(k_raw[offset]);
        m[i]              = warp_sum(x[i]);
    }
    const float mean = (m[0] + m[1] + m[2] + m[3]) / kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] -= mean;
        m[i] = warp_sum(x[i] * x[i]);
    }
    const float var    = (m[0] + m[1] + m[2] + m[3]) / kDim;
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const float y =
            x[i] * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        row[d] = __float2bfloat16(y);
    }
}

}
namespace r18 {
template <bool Joint = false>
__global__ __launch_bounds__(Joint ? 256 : kDim) void index_keys_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys,
    QueryNorm query = {}) {
    if constexpr (Joint) {
        if (blockIdx.y != 0) {
            layer_norm_row<256>(query.input, query.weight, query.bias, query.out, query.dimension,
                                gridDim.x, eps);
            return;
        }
    }
    __shared__ float scratch[kDim / 32];
    const int t = blockIdx.x, d = threadIdx.x;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    // A joint grid uses 256 threads per block. The upper half still
    // participates in every barrier, but owns no key channel.
    const bool active = d < kDim;
    const float x =
        active ? __bfloat162float(k_raw[static_cast<std::int64_t>(t) * kDim + d]) : 0.0F;
    const auto total = [&](float v) {
        v = warp_sum(v);
        __syncthreads();
        if (active && (d & 31) == 0) scratch[d >> 5] = v;
        __syncthreads();
        return scratch[0] + scratch[1] + scratch[2] + scratch[3];
    };
    const float mean = total(x) / kDim;
    const float diff = x - mean;
    const float var  = total(diff * diff) / kDim;
    if (!active) return;
    const float y =
        diff * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
    row[d] = __float2bfloat16(y);
}

// A warp owns four consecutive D32 slices. Each butterfly and the order of its
// four partial sums match the block reduction above. No cross-warp scratch.
template <int Rows = 4>
__global__ __launch_bounds__(Rows * 32) void index_keys_warp_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys, int tokens) {
    const int t = blockIdx.x * Rows + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= tokens) return;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    float x[4], m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::int64_t>(t) * kDim + i * 32 + lane;
        x[i]              = __bfloat162float(k_raw[offset]);
        m[i]              = warp_sum(x[i]);
    }
    const float mean = (m[0] + m[1] + m[2] + m[3]) / kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] -= mean;
        m[i] = warp_sum(x[i] * x[i]);
    }
    const float var    = (m[0] + m[1] + m[2] + m[3]) / kDim;
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const float y =
            x[i] * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        row[d] = __float2bfloat16(y);
    }
}

}
namespace r19 {
template <bool Joint = false>
__global__ __launch_bounds__(Joint ? 256 : kDim) void index_keys_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys,
    QueryNorm query = {}) {
    if constexpr (Joint) {
        if (blockIdx.y != 0) {
            layer_norm_row<256>(query.input, query.weight, query.bias, query.out, query.dimension,
                                gridDim.x, eps);
            return;
        }
    }
    __shared__ float scratch[kDim / 32];
    const int t = blockIdx.x, d = threadIdx.x;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    // A joint grid uses 256 threads per block. The upper half still
    // participates in every barrier, but owns no key channel.
    const bool active = d < kDim;
    const float x =
        active ? __bfloat162float(k_raw[static_cast<std::int64_t>(t) * kDim + d]) : 0.0F;
    const auto total = [&](float v) {
        v = warp_sum(v);
        __syncthreads();
        if (active && (d & 31) == 0) scratch[d >> 5] = v;
        __syncthreads();
        return scratch[0] + scratch[1] + scratch[2] + scratch[3];
    };
    const float mean = total(x) / kDim;
    const float diff = x - mean;
    const float var  = total(diff * diff) / kDim;
    if (!active) return;
    const float y =
        diff * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
    row[d] = __float2bfloat16(y);
}

// A warp owns four consecutive D32 slices. Each butterfly and the order of its
// four partial sums match the block reduction above. No cross-warp scratch.
__global__ __launch_bounds__(128) void index_keys_warp_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys, int tokens) {
    const int t = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= tokens) return;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    // Each XOR butterfly duplicates the partials. After the first
    // step each half can finish two of the four independent stripes.
    const auto total = [&](float a, float b, float c, float d) {
        const auto step = [](float x, int bit) {
            return x + __shfl_xor_sync(kFullWarpMask, x, bit);
        };
        a        = step(a, 16);
        b        = step(b, 16);
        c        = step(c, 16);
        d        = step(d, 16);
        float lo = step(lane < 16 ? a : c, 8);
        float hi = step(lane < 16 ? b : d, 8);
        float v  = (lane & 8) ? hi : lo;
        v        = step(v, 4);
        v        = step(v, 2);
        v        = step(v, 1);
        return __shfl_sync(kFullWarpMask, v, 0) + __shfl_sync(kFullWarpMask, v, 8) +
               __shfl_sync(kFullWarpMask, v, 16) + __shfl_sync(kFullWarpMask, v, 24);
    };
    float x[4], m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::int64_t>(t) * kDim + i * 32 + lane;
        x[i]              = __bfloat162float(k_raw[offset]);
        m[i]              = x[i];
    }
    const float mean = total(m[0], m[1], m[2], m[3]) / kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] -= mean;
        m[i] = x[i] * x[i];
    }
    const float var    = total(m[0], m[1], m[2], m[3]) / kDim;
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const float y =
            x[i] * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        row[d] = __float2bfloat16(y);
    }
}

}
namespace r20f {
template <int Block, int Values, bool Shift>
__device__ __forceinline__ void
layer_norm_bounded_row(const __nv_bfloat16* x, const __nv_bfloat16* weight, __nv_bfloat16* out,
                       int d, float eps, const __nv_bfloat16* bias) {
    const std::int64_t base = std::int64_t(blockIdx.x) * d;
    LayerNormMoments local{0.0F, 0.0F, 0};
    __nv_bfloat16 inputs[Values], gains[Values];
#pragma unroll
    for (int j = 0; j < Values; ++j) {
        const int i = j * Block + threadIdx.x;
        if (i < d) {
            inputs[j] = x[base + i];
            gains[j]  = weight[i];
        }
    }
#pragma unroll
    for (int j = 0; j < Values; ++j) {
        if (j * Block + threadIdx.x < d) layer_norm_update(local, __bfloat162float(inputs[j]));
    }
    __shared__ float means[Block];
    __shared__ float sums[Block];
    int lane    = threadIdx.x;
    means[lane] = local.mean;
    sums[lane]  = local.m2;
    __syncthreads();
#pragma unroll
    for (int offset = Block / 2; offset >= 32; offset >>= 1) {
        if (lane < offset) {
            if (d % Block != 0 && offset == Block / 2) {
                const LayerNormMoments other{means[lane + offset], sums[lane + offset], d / Block};
                local = layer_norm_merge(local, other);
            } else {
                const float delta = means[lane + offset] - local.mean;
                local.mean += delta * 0.5F;
                local.m2 =
                    local.m2 + sums[lane + offset] + delta * delta * (float(d) / float(4 * offset));
            }
            means[lane] = local.mean;
            sums[lane]  = local.m2;
        }
        __syncthreads();
    }
    if (lane < 32) {
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            const float delta = __shfl_down_sync(0xffffffffu, local.mean, step) - local.mean;
            const float other = __shfl_down_sync(0xffffffffu, local.m2, step);
            local.mean += delta * 0.5F;
            local.m2 = local.m2 + other + delta * delta * (float(d) / float(4 * step));
        }
        if (lane == 0) {
            means[0] = local.mean;
            sums[0]  = rsqrtf(local.m2 / float(d) + eps);
        }
    }
    __syncthreads();
    const float mean = means[0], inv = sums[0];
#pragma unroll
    for (int j = 0; j < Values; ++j) {
        const int i = j * Block + threadIdx.x;
        if (i < d) {
            const float value = (__bfloat162float(inputs[j]) - mean) * inv;
            if constexpr (Shift) {
                out[base + i] = __float2bfloat16_rn(value * __bfloat162float(gains[j]) +
                                                    __bfloat162float(bias[i]));
            } else {
                out[base + i] =
                    __float2bfloat16_rn(__fmaf_rn(value, __bfloat162float(gains[j]), 0.f));
            }
        }
    }
}

template <int Block, int Values>
__global__ void layer_norm_unshifted_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                            __nv_bfloat16* out, int d, float eps) {
    layer_norm_bounded_row<Block, Values, false>(x, weight, out, d, eps, nullptr);
}


template <bool Joint = false, int Values = 0>
__global__ __launch_bounds__(Joint ? 256 : kDim) void index_keys_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys,
    QueryNorm query = {}) {
    if constexpr (Joint) {
        if (blockIdx.y != 0) {
            if constexpr (Values == 0) {
                layer_norm_row<256>(query.input, query.weight, query.bias, query.out,
                                    query.dimension, gridDim.x, eps);
            } else {
                // try_dsa_prepare_index checks H % 128 == 0 and H <= 8192.
                layer_norm_bounded_row<256, Values, true>(query.input, query.weight, query.out,
                                                          query.dimension, eps, query.bias);
            }
            return;
        }
    }
    __shared__ float scratch[kDim / 32];
    const int t = blockIdx.x, d = threadIdx.x;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    // A joint grid uses 256 threads per block. The upper half still
    // participates in every barrier, but owns no key channel.
    const bool active = d < kDim;
    const float x =
        active ? __bfloat162float(k_raw[static_cast<std::int64_t>(t) * kDim + d]) : 0.0F;
    const auto total = [&](float v) {
        v = warp_sum(v);
        __syncthreads();
        if (active && (d & 31) == 0) scratch[d >> 5] = v;
        __syncthreads();
        return scratch[0] + scratch[1] + scratch[2] + scratch[3];
    };
    const float mean = total(x) / kDim;
    const float diff = x - mean;
    const float var  = total(diff * diff) / kDim;
    if (!active) return;
    const float y =
        diff * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
    row[d] = __float2bfloat16(y);
}

// A warp owns four consecutive D32 slices. Each butterfly and the order of its
// four partial sums match the block reduction above. No cross-warp scratch.
__global__ __launch_bounds__(128) void index_keys_warp_kernel(
    const __nv_bfloat16* k_raw, const __nv_bfloat16* weight, const __nv_bfloat16* bias, float eps,
    const std::int32_t* positions, int width, Gemma4KvAddress a, __nv_bfloat16* keys, int tokens) {
    const int t = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= tokens) return;
    const int b = t / width, j = t % width;
    if (!gemma4_kv_stores(a, b, j)) return;
    float x[4], m[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto offset = static_cast<std::int64_t>(t) * kDim + i * 32 + lane;
        x[i]              = __bfloat162float(k_raw[offset]);
        m[i]              = warp_sum(x[i]);
    }
    const float mean = (m[0] + m[1] + m[2] + m[3]) / kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        x[i] -= mean;
        m[i] = warp_sum(x[i] * x[i]);
    }
    const float var    = (m[0] + m[1] + m[2] + m[3]) / kDim;
    const int binding  = gemma4_kv_binding(a, b);
    __nv_bfloat16* row = keys + gemma4_kv_plane_offset(a, binding) +
                         static_cast<std::int64_t>(gemma4_kv_slot(a, binding, positions[t])) * kDim;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int d = i * 32 + lane;
        const float y =
            x[i] * rsqrtf(var + eps) * __bfloat162float(weight[d]) + __bfloat162float(bias[d]);
        row[d] = __float2bfloat16(y);
    }
}

}
void trial(int T,int batch,int h,int layout,int variant){
 constexpr int D=128;
 int rows=T*batch,pages=(T+79)/64,cap=layout==1?pages*batch*64:T+16;
 Buf<B> raw(rows*D),weight(h),bias(h),input(h*rows),norm(input.n),keys(layout==1?cap*D:cap*batch*D);
 Buf<int> pos(rows),idx(batch),table(pages*batch),stored(batch);
 auto qa=vals<B>(input.n,2.f),wa=vals<B>(weight.n,1.f),ba=vals<B>(bias.n),ka=vals<B>(raw.n);
 std::vector<int> pp(rows),ii(batch),tt(table.n),st(batch);
 for(int j=0;j<rows;j++)pp[j]=16+j%T;
 for(int j=0;j<batch;j++)ii[j]=batch-1-j,st[j]=std::max(0,T-j*2);
 for(int j=0;j<table.n;j++)tt[j]=int(table.n)-1-j;
 pos.up(pp);idx.up(ii);table.up(tt);input.up(qa);raw.up(ka);weight.up(wa);bias.up(ba);stored.up(st);
 Gemma4KvAddress a{cap,int64_t(cap)*D,layout==1?table.p:nullptr,pages,idx.p,stored.p};
 QueryNorm q{input.p,weight.p,bias.p,norm.p,h};
 constexpr float eps=1.e-6f;
 auto launch=[&](bool cand){
    if(variant==20){
       auto fn=cand?(rows>sms?r20f::index_keys_kernel<true>:h<=4096?r20f::index_keys_kernel<true,16>:r20f::index_keys_kernel<true,32>):master::index_keys_kernel<true>;
       fn<<<dim3(rows,2),256,0,s>>>(raw.p,weight.p,bias.p,eps,pos.p,T,a,keys.p,q);
    }else if(variant==19){
       auto fn=cand?r19::index_keys_warp_kernel:master::index_keys_warp_kernel;
       fn<<<(rows+3)/4,128,0,s>>>(raw.p,weight.p,bias.p,eps,pos.p,T,a,keys.p,rows);
    }else if(cand)r18::index_keys_warp_kernel<1><<<rows,32,0,s>>>(raw.p,weight.p,bias.p,eps,pos.p,T,a,keys.p,rows);
    else master::index_keys_kernel<false><<<rows,128,0,s>>>(raw.p,weight.p,bias.p,eps,pos.p,T,a,keys.p);
 };
 std::vector<B> gold,ref;
 check(launch,[&](bool cand){
    auto y=keys.get();auto z=norm.get();
    if(!cand){gold=y;ref=z;}else{compare(y,gold);compare(z,ref);}
    keys.reset();norm.reset();
 });
 auto validate=[&](const B* x,const B* y,int dim){
    double sum=0,sq=0;
    for(int i=0;i<dim;i++){double v=float(x[i]);sum+=v;sq+=v*v;}
    double mean=sum/dim,inv=1./std::sqrt(sq/dim-mean*mean+eps);
    for(int i=0;i<dim;i++){
       double want=(double(float(x[i]))-mean)*inv*float(wa[i])+float(ba[i]);
       VALID(std::abs(want-float(y[i]))<.005*std::abs(want)+.00002);
    }
 };
 for(int col=0;col<rows;col++){
    int binding=ii[col/T],j=pp[col];
    int slot=layout==1?tt[binding*pages+j/64]*64+j%64:binding*cap+j%cap;
    if(col%T<st[col/T])validate(ka.data()+col*D,gold.data()+slot*D,D);
    else VALID(!memcmp(gold.data()+slot*D,"ZZ",2));
    if(variant==20)validate(qa.data()+col*h,ref.data()+col*h,h);
 }
 auto name=variant==20?"r20f":"r19";
 bench(name,T,batch,h,rows,layout+(variant==20&&rows>sms?2:0),rows>2048?12:30,launch);
}
void run(){
 for(int layout:{0,1})for(int b:{1,4}){
    for(int t:{512,1005,2049,2891,4117,5149,8193})if(b*t>=2048)trial(t,b,128,layout,19);
    for(int t:{1,3,7,9,15,19,30,39,62})if(t*b<=64){
       for(int h:{2048,2304,2432,2560,2688,2816,3072,3200,3712,3968,4096,4224,4736,5120,6272,6528,7552,8192})trial(t,b,h,layout,20);
    }
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");score::run();CK(cudaStreamDestroy(s));return 0;}
