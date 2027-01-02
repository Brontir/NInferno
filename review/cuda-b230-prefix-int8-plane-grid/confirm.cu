#include "bench.h"
namespace kv {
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

struct DflashRopeFrequencies {
    double values[64];

    __device__ __forceinline__ double operator[](int pair) const { return values[pair]; }
};

inline constexpr DflashRopeFrequencies kDflashRopeTable{{
    1.00000000000000000e+00, 7.77365030238775789e-01, 6.04296390238132863e-01,
    4.69758881670649164e-01, 3.65174127254837722e-01, 2.83873596475875456e-01,
    2.20673406908458991e-01, 1.71543789634287902e-01, 1.33352143216332403e-01,
    1.03663292843769794e-01, 8.05842187761481865e-02, 6.26433536656885587e-02,
    4.86967525165863113e-02, 3.78551524925863012e-02, 2.94272717620928173e-02,
    2.28757320031839559e-02, 1.77827941003892293e-02, 1.38237222735789964e-02,
    1.07460782832131743e-02, 8.35362546957826163e-03, 6.49381631576211298e-03,
    5.04806571666747105e-03, 3.92418975848453627e-03, 3.05052789026702539e-03,
    2.37137370566165538e-03, 1.84342299240911056e-03, 1.43301257023696268e-03,
    1.11397385999480246e-03, 8.65964323360065387e-04, 6.73170382414498242e-04,
    5.23299114681494734e-04, 4.06794432108304740e-04, 3.16227766016837939e-04,
    2.45824406892019762e-04, 1.91095297497044048e-04, 1.48550801717277505e-04,
    1.15478198468945822e-04, 8.97687132447314224e-05, 6.97830584859866353e-05,
    5.42469093701132573e-05, 4.21696503428582224e-05, 3.27812115139345850e-05,
    2.54829674797934641e-05, 1.98095677855033870e-05, 1.53992652605949185e-05,
    1.19708503049572999e-05, 9.30572040929699043e-06, 7.23394162736674728e-06,
    5.62341325190349121e-06, 4.37144481261108992e-06, 3.39820832894255927e-06,
    2.64164832038609264e-06, 2.05352502645714607e-06, 1.59633854428794220e-06,
    1.24093776075171953e-06, 9.64661619911199141e-07, 7.49894209332455848e-07,
    5.82941534713607427e-07, 4.53158363760081793e-07, 3.52269465147310129e-07,
    2.73841963426436139e-07, 2.12875166179637264e-07, 1.65481709994318135e-07,
    1.28639694493697462e-07,
}};

static __device__ __constant__ DflashRopeFrequencies kDflashRopeInvFrequency = kDflashRopeTable;

// sin and cos of an FP64 RoPE angle: the reduction to [-pi, pi] in FP64 (a position near 2^18
// times a frequency near 1 leaves an FP32 product a few hundredths of a radian off), the sine and
// cosine of the reduced angle in FP32. Full FP64 sincos costs some sixty FP64 instructions, which
// GeForce parts issue at 1/64 rate; this costs three.
__device__ __forceinline__ void rope_angle_sincos(double angle, float* sine, float* cosine) {
    constexpr double kInvTwoPi = 1.59154943091895336e-01;
    constexpr double kTwoPi    = 6.28318530717958648e+00;
    const float reduced        = static_cast<float>(angle - nearbyint(angle * kInvTwoPi) * kTwoPi);
    sincosf(reduced, sine, cosine);
}

__device__ __forceinline__ void dflash_rope_sincos(const std::int32_t* positions, int token,
                                                   int pair, float* sine, float* cosine) {
    rope_angle_sincos(static_cast<double>(positions[token]) * kDflashRopeInvFrequency[pair], sine,
                      cosine);
}

struct KVCacheInt8QuantParams {
    __half scale;
    float inverse_scale;
};

// Exact persistent group-scale boundary shared by standalone and fused append. The stored scale is
// FP16-RNE(absmax/127); codes always use the reciprocal of that represented FP16 value.
__device__ __forceinline__ KVCacheInt8QuantParams kv_cache_int8_quant_params(float absmax) {
    const __half scale            = __float2half_rn(absmax > 0.0f ? absmax / 127.0f : 0.0f);
    const float represented_scale = __half2float(scale);
    return {
        .scale         = scale,
        .inverse_scale = represented_scale > 0.0f ? 1.0f / represented_scale : 0.0f,
    };
}

__device__ __forceinline__ std::int8_t kv_cache_int8_quant_code(float x, float inv_scale) {
    if (inv_scale == 0.0f) { return static_cast<std::int8_t>(0); }
    int q = __float2int_rn(x * inv_scale);
    q     = max(-127, min(127, q));
    return static_cast<std::int8_t>(q);
}

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}
__device__ __forceinline__ std::uint32_t bf16x2_bits_to_f16x2_bits(std::uint32_t bits) {
    const auto in_range = [](float v) { return isfinite(v) ? fminf(fmaxf(v, -65504.0F), 65504.0F) : v; };
    const __half2 converted = __floats2half2_rn(in_range(__uint_as_float(bits << 16)),
                                                in_range(__uint_as_float(bits & 0xffff0000U)));
    return load_vec<std::uint32_t>(&converted);
}
constexpr int kMaxProjectedPrefixLayers=8;
struct ProjectedPrefix {
    const __nv_bfloat16* key;
    const __nv_bfloat16* value;
    const __nv_bfloat16* k_bias;
    const __nv_bfloat16* v_bias;
    const __nv_bfloat16* k_norm;
    const float* inv_freq;
    const std::int32_t* positions;
    const std::int32_t* counts;
    const std::int32_t* selectors;
    const std::int32_t* tables;
    __nv_bfloat16* cache_k;
    __half* cache_v;
    std::int64_t k_stride;
    std::int64_t v_stride;
    int width;
    int min_count;
    int max_count;
    int capacity; // logical pages or ring capacity
    int pitch;    // physical pages or padded ring capacity
    float eps;
    float rotary_scale;
};

// Two warps read all 64 distinct frequencies. Keep the table in read-only global memory
// so each warp can issue a coalesced load instead of serializing on constant addresses.
static __device__
    __align__(128) const DflashRopeFrequencies kDraftRingFrequencies = kDflashRopeTable;

struct QuantizedPrefix:ProjectedPrefix{__half* key_scales;__half* value_scales;};
constexpr int kKVCacheAppendPrefixHeadDim=128,kKVCacheAppendPrefixHeads=8,kKVCacheAppendPrefixPage=64;
namespace master {
// A warp contains four G64 groups. A token contains four complete warps.
// A lane reads eight contiguous values and writes their codes in a single store.
__device__ __forceinline__ void
kv_cache_append_prefix_i8_vector(const __nv_bfloat16* __restrict__ src,
                                 std::int8_t* __restrict__ dst, __half* __restrict__ scale_dst,
                                 bool writes_scale) {
    const int4 a   = load_vec<int4>(src);
    const auto* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
    float x[8];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 pair = __bfloat1622float2(ha[i]);
        x[2 * i]          = pair.x;
        x[2 * i + 1]      = pair.y;
        m                 = fmaxf(m, fmaxf(fabsf(pair.x), fabsf(pair.y)));
    }
    const auto params = kv_cache_int8_quant_params(warp_max<8>(m));
    alignas(8) std::int8_t codes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) codes[i] = kv_cache_int8_quant_code(x[i], params.inverse_scale);
    store_vec(dst, *reinterpret_cast<const int2*>(codes));
    if (writes_scale) *scale_dst = params.scale;
}

// Int8Group64 at D=128 (the DFlash drafters' full layers): a unit is 16 values of one head, four
// consecutive units are one G64 group, so the group's absmax is two xor shuffles; the stored scale
// is FP16-RNE(absmax / 127) and the codes use the reciprocal of that represented value, as the
// target's int8 codec does.
__device__ __forceinline__ void
kv_cache_append_prefix_i8_unit(const __nv_bfloat16* __restrict__ src, std::int8_t* __restrict__ dst,
                               __half* __restrict__ scale_dst, bool active, bool writes_scale) {
    float x[16];
    if (active) {
        const int4 a             = *reinterpret_cast<const int4*>(src);
        const int4 b             = *reinterpret_cast<const int4*>(src + 8);
        const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fa  = __bfloat1622float2(ha[i]);
            const float2 fb  = __bfloat1622float2(hb[i]);
            x[2 * i]         = fa.x;
            x[2 * i + 1]     = fa.y;
            x[8 + 2 * i]     = fb.x;
            x[8 + 2 * i + 1] = fb.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = 0.0f;
    }
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
    m                   = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m                   = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const __half scale  = __float2half_rn(m > 0.0f ? m / 127.0f : 0.0f);
    const float shown   = __half2float(scale);
    const float inverse = shown > 0.0f ? 1.0f / shown : 0.0f;
    if (!active) return;
    alignas(16) std::int8_t codes[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int q = inverse == 0.0f ? 0 : max(-127, min(127, __float2int_rn(x[i] * inverse)));
        codes[i]    = static_cast<std::int8_t>(q);
    }
    *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(codes);
    if (writes_scale) *scale_dst = scale;
}

template <int Elements>
__global__ void kv_cache_append_prefix_paged_i8_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ table_rows, std::int8_t* __restrict__ cache_k,
    std::int8_t* __restrict__ cache_v, __half* __restrict__ scale_k, __half* __restrict__ scale_v,
    const std::int32_t* __restrict__ block_tables, int physical_pages, int logical_pages,
    int min_count, int max_count, int width) {
    constexpr int HeadDim        = 128;
    constexpr int Groups         = HeadDim / 64;
    static_assert(Elements == 8 || Elements == 16);
    constexpr int UnitsPerHead   = HeadDim / Elements;
    constexpr int UnitsPerToken  = kKVCacheAppendPrefixHeads * UnitsPerHead;
    constexpr int TokensPerBlock = 256 / UnitsPerToken;
    const int batch              = static_cast<int>(blockIdx.y);
    const int count              = counts[batch];
    if (count < min_count || count > max_count) return;

    constexpr std::int64_t ElementsPerToken = HeadDim * kKVCacheAppendPrefixHeads;
    const std::int64_t input_offset         = ElementsPerToken * width * batch;
    k += input_offset;
    v += input_offset;
    positions += static_cast<std::int64_t>(width) * batch;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(logical_pages) * table_rows[batch];

    const int local         = static_cast<int>(threadIdx.x);
    const int local_token   = local / UnitsPerToken;
    const int unit_in_token = local - local_token * UnitsPerToken;
    const int lane          = local & 31;
    const int token         = static_cast<int>(blockIdx.x) * TokensPerBlock + local_token;
    int position            = 0;
    int physical_page       = 0;
    if (lane == 0 && token < count) {
        position      = positions[token];
        physical_page = block_table[position >> 6];
    }
    position      = __shfl_sync(0xffffffffu, position, 0);
    physical_page = __shfl_sync(0xffffffffu, physical_page, 0);
    // The short route assigns whole warps to each token.
    const bool active  = token < count;
    const int kv_head  = unit_in_token / UnitsPerHead;
    const int d        = (unit_in_token - kv_head * UnitsPerHead) * Elements;
    const int page_off = position & (kKVCacheAppendPrefixPage - 1);
    const std::int64_t src =
        static_cast<std::int64_t>(d) +
        static_cast<std::int64_t>(HeadDim) * (kv_head + kKVCacheAppendPrefixHeads * token);
    const std::int64_t slot =
        page_off + static_cast<std::int64_t>(kKVCacheAppendPrefixPage) *
                       (physical_page + static_cast<std::int64_t>(physical_pages) * kv_head);
    const std::int64_t dst       = d + HeadDim * slot;
    const std::int64_t scale_off = (d >> 6) + Groups * slot;
    const bool writes_scale      = (d & 63) == 0;
    if constexpr (Elements == 8) {
        if (!active) return;
        kv_cache_append_prefix_i8_vector(k + src, cache_k + dst, scale_k + scale_off, writes_scale);
        kv_cache_append_prefix_i8_vector(v + src, cache_v + dst, scale_v + scale_off, writes_scale);
    } else {
        kv_cache_append_prefix_i8_unit(k + (active ? src : 0), cache_k + dst, scale_k + scale_off,
                                       active, writes_scale);
        kv_cache_append_prefix_i8_unit(v + (active ? src : 0), cache_v + dst, scale_v + scale_off,
                                       active, writes_scale);
    }
}

// Int8Group64 cyclic ring at D=128 (core/cyclic_kv_cache.h): per lane the codes [128] x padded x
// heads, then the FP16 group scales [2] x padded x heads. Both layouts use complete warps per
// token, and each consecutive group of 64 values shares one represented scale.
template <int Capacity, int Elements>
__global__ void kv_cache_append_prefix_cyclic_i8_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ lanes, std::int8_t* __restrict__ cache_k,
    std::int8_t* __restrict__ cache_v, int min_count, int max_count, int width,
    int padded_capacity) {
    static_assert(Capacity == 2048 || Capacity == 4096);
    constexpr int HeadDim        = kKVCacheAppendPrefixHeadDim;
    constexpr int Heads          = kKVCacheAppendPrefixHeads;
    constexpr int Groups         = HeadDim / 64;
    static_assert(Elements == 8 || Elements == 16);
    constexpr int UnitsPerHead   = HeadDim / Elements;
    constexpr int UnitsPerToken  = Heads * UnitsPerHead;
    constexpr int TokensPerBlock = 256 / UnitsPerToken;
    const int batch              = static_cast<int>(blockIdx.y);
    const int count              = counts[batch];
    if (count < min_count || count > max_count) return;

    constexpr std::int64_t ElementsPerToken = HeadDim * Heads;
    const std::int64_t input_offset         = ElementsPerToken * width * batch;
    k += input_offset;
    v += input_offset;
    positions += static_cast<std::int64_t>(width) * batch;
    const std::int64_t rows       = static_cast<std::int64_t>(padded_capacity) * Heads;
    const std::int64_t lane_bytes = rows * (HeadDim + 2 * Groups);
    cache_k += lane_bytes * lanes[batch];
    cache_v += lane_bytes * lanes[batch];
    __half* scale_k = reinterpret_cast<__half*>(cache_k + rows * HeadDim);
    __half* scale_v = reinterpret_cast<__half*>(cache_v + rows * HeadDim);

    const int local         = static_cast<int>(threadIdx.x);
    const int local_token   = local / UnitsPerToken;
    const int unit_in_token = local - local_token * UnitsPerToken;
    const int token         = static_cast<int>(blockIdx.x) * TokensPerBlock + local_token;
    // The short route assigns whole warps to each token.
    const bool active      = token < count;
    const int slot         = active ? positions[token] & (Capacity - 1) : 0;
    const int kv_head      = unit_in_token / UnitsPerHead;
    const int d            = (unit_in_token - kv_head * UnitsPerHead) * Elements;
    const std::int64_t src = static_cast<std::int64_t>(d) +
                             static_cast<std::int64_t>(HeadDim) * (kv_head + Heads * token);
    const std::int64_t row       = slot + static_cast<std::int64_t>(padded_capacity) * kv_head;
    const std::int64_t dst       = d + HeadDim * row;
    const std::int64_t scale_off = (d >> 6) + Groups * row;
    const bool writes_scale      = (d & 63) == 0;
    if constexpr (Elements == 8) {
        if (!active) return;
        kv_cache_append_prefix_i8_vector(k + src, cache_k + dst, scale_k + scale_off, writes_scale);
        kv_cache_append_prefix_i8_vector(v + src, cache_v + dst, scale_v + scale_off, writes_scale);
    } else {
        kv_cache_append_prefix_i8_unit(k + (active ? src : 0), cache_k + dst, scale_k + scale_off,
                                       active, writes_scale);
        kv_cache_append_prefix_i8_unit(v + (active ? src : 0), cache_v + dst, scale_v + scale_off,
                                       active, writes_scale);
    }
}

}
namespace r36f {
// A warp contains four G64 groups. A token contains four complete warps.
// A lane reads eight contiguous values and writes their codes in a single store.
__device__ __forceinline__ void
kv_cache_append_prefix_i8_vector(const __nv_bfloat16* __restrict__ src,
                                 std::int8_t* __restrict__ dst, __half* __restrict__ scale_dst,
                                 bool writes_scale) {
    const int4 a   = load_vec<int4>(src);
    const auto* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
    float x[8];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 pair = __bfloat1622float2(ha[i]);
        x[2 * i]          = pair.x;
        x[2 * i + 1]      = pair.y;
        m                 = fmaxf(m, fmaxf(fabsf(pair.x), fabsf(pair.y)));
    }
    const auto params = kv_cache_int8_quant_params(warp_max<8>(m));
    alignas(8) std::int8_t codes[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) codes[i] = kv_cache_int8_quant_code(x[i], params.inverse_scale);
    store_vec(dst, *reinterpret_cast<const int2*>(codes));
    if (writes_scale) *scale_dst = params.scale;
}

// Int8Group64 at D=128 (the DFlash drafters' full layers): a unit is 16 values of one head, four
// consecutive units are one G64 group, so the group's absmax is two xor shuffles; the stored scale
// is FP16-RNE(absmax / 127) and the codes use the reciprocal of that represented value, as the
// target's int8 codec does.
__device__ __forceinline__ void
kv_cache_append_prefix_i8_unit(const __nv_bfloat16* __restrict__ src, std::int8_t* __restrict__ dst,
                               __half* __restrict__ scale_dst, bool active, bool writes_scale) {
    float x[16];
    if (active) {
        const int4 a             = *reinterpret_cast<const int4*>(src);
        const int4 b             = *reinterpret_cast<const int4*>(src + 8);
        const __nv_bfloat162* ha = reinterpret_cast<const __nv_bfloat162*>(&a);
        const __nv_bfloat162* hb = reinterpret_cast<const __nv_bfloat162*>(&b);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 fa  = __bfloat1622float2(ha[i]);
            const float2 fb  = __bfloat1622float2(hb[i]);
            x[2 * i]         = fa.x;
            x[2 * i + 1]     = fa.y;
            x[8 + 2 * i]     = fb.x;
            x[8 + 2 * i + 1] = fb.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 16; ++i) x[i] = 0.0f;
    }
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) m = fmaxf(m, fabsf(x[i]));
    m                   = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m                   = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    const __half scale  = __float2half_rn(m > 0.0f ? m / 127.0f : 0.0f);
    const float shown   = __half2float(scale);
    const float inverse = shown > 0.0f ? 1.0f / shown : 0.0f;
    if (!active) return;
    alignas(16) std::int8_t codes[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int q = inverse == 0.0f ? 0 : max(-127, min(127, __float2int_rn(x[i] * inverse)));
        codes[i]    = static_cast<std::int8_t>(q);
    }
    *reinterpret_cast<int4*>(dst) = *reinterpret_cast<const int4*>(codes);
    if (writes_scale) *scale_dst = scale;
}

template <int Elements, bool Split = false>
__global__ void kv_cache_append_prefix_paged_i8_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ table_rows, std::int8_t* __restrict__ cache_k,
    std::int8_t* __restrict__ cache_v, __half* __restrict__ scale_k, __half* __restrict__ scale_v,
    const std::int32_t* __restrict__ block_tables, int physical_pages, int logical_pages,
    int min_count, int max_count, int width) {
    constexpr int HeadDim        = 128;
    constexpr int Groups         = HeadDim / 64;
    static_assert(Elements == 8 || Elements == 16);
    constexpr int UnitsPerHead   = HeadDim / Elements;
    constexpr int UnitsPerToken  = kKVCacheAppendPrefixHeads * UnitsPerHead;
    constexpr int TokensPerBlock = 256 / UnitsPerToken;
    const int batch              = static_cast<int>(blockIdx.y);
    const int count              = counts[batch];
    if (count < min_count || count > max_count) return;

    constexpr std::int64_t ElementsPerToken = HeadDim * kKVCacheAppendPrefixHeads;
    const std::int64_t input_offset         = ElementsPerToken * width * batch;
    k += input_offset;
    v += input_offset;
    positions += static_cast<std::int64_t>(width) * batch;
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(logical_pages) * table_rows[batch];

    const int local         = static_cast<int>(threadIdx.x);
    const int local_token   = local / UnitsPerToken;
    const int unit_in_token = local - local_token * UnitsPerToken;
    const int lane          = local & 31;
    const int token         = static_cast<int>(blockIdx.x) * TokensPerBlock + local_token;
    int position            = 0;
    int physical_page       = 0;
    if (lane == 0 && token < count) {
        position      = positions[token];
        physical_page = block_table[position >> 6];
    }
    position      = __shfl_sync(0xffffffffu, position, 0);
    physical_page = __shfl_sync(0xffffffffu, physical_page, 0);
    // The short route assigns whole warps to each token.
    const bool active  = token < count;
    const int kv_head  = unit_in_token / UnitsPerHead;
    const int d        = (unit_in_token - kv_head * UnitsPerHead) * Elements;
    const int page_off = position & (kKVCacheAppendPrefixPage - 1);
    const std::int64_t src =
        static_cast<std::int64_t>(d) +
        static_cast<std::int64_t>(HeadDim) * (kv_head + kKVCacheAppendPrefixHeads * token);
    const std::int64_t slot =
        page_off + static_cast<std::int64_t>(kKVCacheAppendPrefixPage) *
                       (physical_page + static_cast<std::int64_t>(physical_pages) * kv_head);
    const std::int64_t dst       = d + HeadDim * slot;
    const std::int64_t scale_off = (d >> 6) + Groups * slot;
    const bool writes_scale      = (d & 63) == 0;
    if constexpr (Split) {
        static_assert(Elements == 8);
        if (!active) return;
        if (blockIdx.z == 0)
            kv_cache_append_prefix_i8_vector(k + src, cache_k + dst, scale_k + scale_off,
                                             writes_scale);
        else
            kv_cache_append_prefix_i8_vector(v + src, cache_v + dst, scale_v + scale_off,
                                             writes_scale);
    } else if constexpr (Elements == 8) {
        if (!active) return;
        kv_cache_append_prefix_i8_vector(k + src, cache_k + dst, scale_k + scale_off, writes_scale);
        kv_cache_append_prefix_i8_vector(v + src, cache_v + dst, scale_v + scale_off, writes_scale);
    } else {
        kv_cache_append_prefix_i8_unit(k + (active ? src : 0), cache_k + dst, scale_k + scale_off,
                                       active, writes_scale);
        kv_cache_append_prefix_i8_unit(v + (active ? src : 0), cache_v + dst, scale_v + scale_off,
                                       active, writes_scale);
    }
}

// Int8Group64 cyclic ring at D=128 (core/cyclic_kv_cache.h): per lane the codes [128] x padded x
// heads, then the FP16 group scales [2] x padded x heads. Both layouts use complete warps per
// token, and each consecutive group of 64 values shares one represented scale.
template <int Capacity, int Elements, bool Split = false>
__global__ void kv_cache_append_prefix_cyclic_i8_kernel(
    const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const std::int32_t* __restrict__ positions, const std::int32_t* __restrict__ counts,
    const std::int32_t* __restrict__ lanes, std::int8_t* __restrict__ cache_k,
    std::int8_t* __restrict__ cache_v, int min_count, int max_count, int width,
    int padded_capacity) {
    static_assert(Capacity == 2048 || Capacity == 4096);
    constexpr int HeadDim        = kKVCacheAppendPrefixHeadDim;
    constexpr int Heads          = kKVCacheAppendPrefixHeads;
    constexpr int Groups         = HeadDim / 64;
    static_assert(Elements == 8 || Elements == 16);
    constexpr int UnitsPerHead   = HeadDim / Elements;
    constexpr int UnitsPerToken  = Heads * UnitsPerHead;
    constexpr int TokensPerBlock = 256 / UnitsPerToken;
    const int batch              = static_cast<int>(blockIdx.y);
    const int count              = counts[batch];
    if (count < min_count || count > max_count) return;

    constexpr std::int64_t ElementsPerToken = HeadDim * Heads;
    const std::int64_t input_offset         = ElementsPerToken * width * batch;
    k += input_offset;
    v += input_offset;
    positions += static_cast<std::int64_t>(width) * batch;
    const std::int64_t rows       = static_cast<std::int64_t>(padded_capacity) * Heads;
    const std::int64_t lane_bytes = rows * (HeadDim + 2 * Groups);
    cache_k += lane_bytes * lanes[batch];
    cache_v += lane_bytes * lanes[batch];
    __half* scale_k = reinterpret_cast<__half*>(cache_k + rows * HeadDim);
    __half* scale_v = reinterpret_cast<__half*>(cache_v + rows * HeadDim);

    const int local         = static_cast<int>(threadIdx.x);
    const int local_token   = local / UnitsPerToken;
    const int unit_in_token = local - local_token * UnitsPerToken;
    const int token         = static_cast<int>(blockIdx.x) * TokensPerBlock + local_token;
    // The short route assigns whole warps to each token.
    const bool active      = token < count;
    const int slot         = active ? positions[token] & (Capacity - 1) : 0;
    const int kv_head      = unit_in_token / UnitsPerHead;
    const int d            = (unit_in_token - kv_head * UnitsPerHead) * Elements;
    const std::int64_t src = static_cast<std::int64_t>(d) +
                             static_cast<std::int64_t>(HeadDim) * (kv_head + Heads * token);
    const std::int64_t row       = slot + static_cast<std::int64_t>(padded_capacity) * kv_head;
    const std::int64_t dst       = d + HeadDim * row;
    const std::int64_t scale_off = (d >> 6) + Groups * row;
    const bool writes_scale      = (d & 63) == 0;
    if constexpr (Split) {
        static_assert(Elements == 8);
        if (!active) return;
        if (blockIdx.z == 0)
            kv_cache_append_prefix_i8_vector(k + src, cache_k + dst, scale_k + scale_off,
                                             writes_scale);
        else
            kv_cache_append_prefix_i8_vector(v + src, cache_v + dst, scale_v + scale_off,
                                             writes_scale);
    } else if constexpr (Elements == 8) {
        if (!active) return;
        kv_cache_append_prefix_i8_vector(k + src, cache_k + dst, scale_k + scale_off, writes_scale);
        kv_cache_append_prefix_i8_vector(v + src, cache_v + dst, scale_v + scale_off, writes_scale);
    } else {
        kv_cache_append_prefix_i8_unit(k + (active ? src : 0), cache_k + dst, scale_k + scale_off,
                                       active, writes_scale);
        kv_cache_append_prefix_i8_unit(v + (active ? src : 0), cache_v + dst, scale_v + scale_off,
                                       active, writes_scale);
    }
}

}
template<int Cap>
void trial(int T,int batch,bool masked,int base){
 constexpr int D=128,H=8;
 constexpr bool Paged=Cap==0;
 int pages=(base+T+63)/64;
 int pitch=Paged?pages*batch:Cap+64;
 int stride=Paged?pitch*64:pitch*batch;
 int nr=stride*H;
 Buf<B> keys(D*H*T*batch),values(keys.n);
 Buf<int8_t> ko(nr*(D+4)),vo(ko.n);
 Buf<int> pos(T*batch),idx(batch),count(batch),table(pages*batch);
 auto x=vals<B>(keys.n,2.f),y=vals<B>(keys.n,5.f);
 std::vector<int8_t> g(ko.n,0x5a),v(vo.n,0x5a);
 for(int j=0;j<64;j++){x[j]=B(0.f);y[j]=B(float(j%7-3)*1.e-7f);}
 std::vector<int> pp(pos.n),ii(batch),cc(batch),tt(table.n);
 for(int j=0;j<T*batch;j++)pp[j]=base+j%T;
 for(int j=0;j<batch;j++)ii[j]=batch-j-1,cc[j]=!masked?T:j%4==1?0:std::max(1,T-j%7);
 for(int j=0;j<pages*batch;j++)tt[j]=pages*batch-1-j;
 pos.up(pp);idx.up(ii);count.up(cc);table.up(tt);keys.up(x);values.up(y);
 for(int col=0;col<T*batch;col++){
   int j=col%T,r=col/T,seq=ii[r],z=pp[col];
   if(j>=cc[r])continue;
   for(int h=0;h<H;h++){
      int row=Paged?(h*pitch+tt[seq*pages+z/64])*64+z%64:(seq*H+h)*pitch+z%(Cap?Cap:1);
      int dst=(!Paged?seq*H*pitch*4:0)+row*D;
      int si=Paged?nr*D+4*row:(seq+1)*H*pitch*D+4*row;
      for(int q=0;q<2;q++)for(int d:{0,64}){
         const B* p=(q?y:x).data()+(col*H+h)*D+d;
         auto& out=q?v:g;
         float peak=0.f;
         for(int i=0;i<64;i++)peak=std::max(peak,std::abs(float(p[i])));
         __half scale=__float2half_rn(peak/127.f);
         memcpy(out.data()+si+d/32,&scale,2);
         float inv=float(scale)>0?1.f/float(scale):0.f;
         for(int i=0;i<64;i++)out[dst+d+i]=int8_t(std::clamp(int(nearbyintf(float(p[i])*inv)),-127,127));
      }
   }
 }
 bool wide=T*batch>128;
 for(int variant:{36}){
    bool target=!wide&&2*((T+1)/2)*batch<=sms;
    auto launch=[&](bool cand){
      int elements=wide?(cand&&variant==34?8:16):(cand&&variant==35?4:8);
      int nt=elements/4;
      dim3 grid((T+nt-1)/nt,batch,cand&&target?2:1);
#define FIRE(NS,E,SPLIT) do { \
 if constexpr(Paged) NS::kv_cache_append_prefix_paged_i8_kernel<E,SPLIT><<<grid,256,0,s>>>(keys.p,values.p,pos.p,count.p,idx.p,ko.p,vo.p,reinterpret_cast<__half*>(ko.p+nr*D),reinterpret_cast<__half*>(vo.p+nr*D),table.p,pitch,pages,0,T,T); \
 else NS::kv_cache_append_prefix_cyclic_i8_kernel<Cap,E,SPLIT><<<grid,256,0,s>>>(keys.p,values.p,pos.p,count.p,idx.p,ko.p,vo.p,0,T,T,pitch); \
 }while(0)
#define BEFORE(E) do { \
 if constexpr(Paged) master::kv_cache_append_prefix_paged_i8_kernel<E><<<grid,256,0,s>>>(keys.p,values.p,pos.p,count.p,idx.p,ko.p,vo.p,reinterpret_cast<__half*>(ko.p+nr*D),reinterpret_cast<__half*>(vo.p+nr*D),table.p,pitch,pages,0,T,T); \
 else master::kv_cache_append_prefix_cyclic_i8_kernel<Cap,E><<<grid,256,0,s>>>(keys.p,values.p,pos.p,count.p,idx.p,ko.p,vo.p,0,T,T,pitch); \
 }while(0)
      if(cand&&target)FIRE(r36f,8,true);
      else if(cand&&!wide)FIRE(r36f,8,false);
      else if(cand)FIRE(r36f,16,false);
      else if(elements==8)BEFORE(8);
      else BEFORE(16);
#undef FIRE
#undef BEFORE
    };
    check(launch,[&](bool cand){
       compare(ko.get(),g);compare(vo.get(),v);
       ko.reset();vo.reset();
    });
    auto name="r"+std::to_string(variant)+"f";
    bench(name.c_str(),T,batch,Cap,wide?16:8,masked+(target?4:0),18,launch);
    ko.reset();vo.reset();
 }
}
void run(){
 for(int t:{1,2,5,9,13,16,17,19,23,26,31,32,33,49,63,64,65,112,127,128,129,147,217})for(int b:{1,2,4}){
   for(bool masked:{false,true}){
      if(masked&&b==1)continue;
      trial<0>(t,b,masked,123);
      trial<2048>(t,b,masked,2047);
      if(b<=2)trial<4096>(t,b,masked,4091);
   }
 }
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");kv::run();CK(cudaStreamDestroy(s));return 0;}
