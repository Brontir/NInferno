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
namespace master {
__device__ __forceinline__ void encode_group(float2 lo, float2 hi, std::int8_t* dst, __half* scale,
                                             int lane) {
    const auto u     = __floats2bfloat162_rn(lo.x, lo.y);
    const auto a     = load_vec<unsigned>(&u);
    const auto v     = __floats2bfloat162_rn(hi.x, hi.y);
    const auto b     = load_vec<unsigned>(&v);
    const auto a0    = __shfl_sync(kFullWarpMask, a, (lane & 15) * 2);
    const auto b0    = __shfl_sync(kFullWarpMask, b, (lane & 15) * 2);
    const auto a1    = __shfl_sync(kFullWarpMask, a, (lane & 15) * 2 + 1);
    const auto b1    = __shfl_sync(kFullWarpMask, b, (lane & 15) * 2 + 1);
    const auto first = lane < 16 ? a0 : b0, second = lane < 16 ? a1 : b1;
    const auto x = __bfloat1622float2(load_vec<__nv_bfloat162>(&first));
    const auto y = __bfloat1622float2(load_vec<__nv_bfloat162>(&second));
    const auto q = kv_cache_int8_quant_params(
        warp_max<16>(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(y.x), fabsf(y.y)))));
    alignas(4) std::int8_t codes[4] = {kv_cache_int8_quant_code(x.x, q.inverse_scale),
                                       kv_cache_int8_quant_code(x.y, q.inverse_scale),
                                       kv_cache_int8_quant_code(y.x, q.inverse_scale),
                                       kv_cache_int8_quant_code(y.y, q.inverse_scale)};
    store_vec(dst + lane * 4, load_vec<std::uint32_t>(codes));
    if ((lane & 15) == 0) scale[lane >> 4] = q.scale;
}

template <bool Paged, bool Rotate>
__device__ __forceinline__ void append_quantized_head(const QuantizedPrefix& p, std::int64_t t,
                                                      std::int64_t row, int selector, int head,
                                                      int lane) {
    constexpr int D   = 128;
    const auto offset = head * D + lane * 2;
    const auto* key   = p.key + t * p.k_stride + offset;
    const auto* value = p.value + t * p.v_stride + offset;
    const auto pair   = [](const __nv_bfloat16* x) {
        return __bfloat1622float2(load_vec<__nv_bfloat162>(x));
    };
    __shared__ float cosines[64], sines[64];
    if (Rotate && threadIdx.x < 64) {
        dflash_rope_sincos(p.positions, static_cast<int>(t), threadIdx.x, &sines[threadIdx.x],
                           &cosines[threadIdx.x]);
    }
    const auto a  = pair(key);
    const auto b  = pair(key + 64);
    const auto wa = pair(p.k_norm + lane * 2);
    const auto wb = pair(p.k_norm + lane * 2 + 64);
    // Keep the D128 reduction order and the BF16 boundary before rotation.
    const float sum    = warp_reduce_sum(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
    float inv          = lane == 0 ? rsqrtf(sum * (1.f / D) + p.eps) : 0.f;
    inv                = __shfl_sync(kFullWarpMask, inv, 0);
    const auto rounded = [](float x, float y) {
        return __bfloat1622float2(__floats2bfloat162_rn(x, y));
    };
    auto lo = rounded(a.x * inv * wa.x, a.y * inv * wa.y);
    auto hi = rounded(b.x * inv * wb.x, b.y * inv * wb.y);
    if constexpr (Rotate) {
        __syncthreads();
        const int i      = lane * 2;
        const auto first = lo;
        lo               = rounded(first.x * cosines[i] - hi.x * sines[i],
                                   first.y * cosines[i + 1] - hi.y * sines[i + 1]);
        hi               = rounded(hi.x * cosines[i] + first.x * sines[i],
                                   hi.y * cosines[i + 1] + first.y * sines[i + 1]);
    }

    auto* keys   = reinterpret_cast<std::int8_t*>(p.cache_k);
    auto* values = reinterpret_cast<std::int8_t*>(p.cache_v);
    auto* sk     = p.key_scales;
    auto* sv     = p.value_scales;
    if constexpr (!Paged) {
        // A ring lane stores all its codes, then the two scales of every head row.
        const auto rows = static_cast<std::int64_t>(p.pitch) * 8;
        keys += selector * rows * (D + 4);
        values += selector * rows * (D + 4);
        sk = reinterpret_cast<__half*>(keys + rows * D);
        sv = reinterpret_cast<__half*>(values + rows * D);
        row -= selector * rows;
    }
    encode_group(lo, hi, keys + row * D, sk + row * 2, lane);
    encode_group(pair(value), pair(value + 64), values + row * D, sv + row * 2, lane);
}

// The eight warps share the angle table for a live token. Each warp normalizes
// and rotates one key, then writes both rows to the same resolved cache address.
template <int D, bool Paged, bool Rotate, class Params>
__device__ __forceinline__ void append_projected_prefix(const Params& p) {
    constexpr int E  = D / 32;
    const int batch  = blockIdx.y;
    const int column = blockIdx.x;
    const int count  = p.counts[batch];
    if (count < p.min_count || count > p.max_count || column >= count) return;
    const int head     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int f        = head * D + lane * E;
    const auto t       = static_cast<std::int64_t>(batch) * p.width + column;
    const int pos      = p.positions[t];
    const int selector = p.selectors[batch];
    std::int64_t row;
    if constexpr (Paged) {
        const auto page = p.tables[static_cast<std::int64_t>(selector) * p.capacity + (pos >> 6)];
        row             = (static_cast<std::int64_t>(head) * p.pitch + page) * 64 + (pos & 63);
    } else {
        row = (static_cast<std::int64_t>(selector) * 8 + head) * p.pitch + (pos & (p.capacity - 1));
    }
    if constexpr (std::is_same_v<Params, QuantizedPrefix>) {
        static_assert(D == 128);
        append_quantized_head<Paged, Rotate>(p, t, row, selector, head, lane);
        return;
    }
    const auto dst = row * D + lane * E;

    __shared__ float cosines[D / 2], sines[D / 2];
    if (threadIdx.x < D / 2) {
        float s, c;
        rope_angle_sincos(static_cast<double>(pos) * static_cast<double>(p.inv_freq[threadIdx.x]),
                          &s, &c);
        cosines[threadIdx.x] = c * p.rotary_scale;
        sines[threadIdx.x]   = s * p.rotary_scale;
    }
    float x[E];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        x[j] = __bfloat162float(p.key[t * p.k_stride + f + j]);
        if (p.k_bias) x[j] += __bfloat162float(p.k_bias[f + j]);
        sum += x[j] * x[j];
    }
    const float inv = rsqrtf(warp_sum(sum) / D + p.eps);
#pragma unroll
    for (int j = 0; j < E; ++j) x[j] *= inv * __bfloat162float(p.k_norm[lane * E + j]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const int i       = (lane & 15) * E + j;
        const float other = __shfl_xor_sync(kFullWarpMask, x[j], 16);
        x[j]              = fmaf(x[j], cosines[i], (lane < 16 ? -other : other) * sines[i]);
    }
#pragma unroll
    for (int j = 0; j < E; j += 2) {
        *reinterpret_cast<__nv_bfloat162*>(p.cache_k + dst + j) =
            __floats2bfloat162_rn(x[j], x[j + 1]);
        auto v = load_vec<__nv_bfloat162>(p.value + t * p.v_stride + f + j);
        if (p.v_bias) {
            const auto pair = __bfloat1622float2(v);
            v               = __floats2bfloat162_rn(pair.x + __bfloat162float(p.v_bias[f + j]),
                                                    pair.y + __bfloat162float(p.v_bias[f + j + 1]));
        }
        // A separate preparation rounds V to BF16 before the saturating cache conversion.
        *reinterpret_cast<std::uint32_t*>(p.cache_v + dst + j) =
            bf16x2_bits_to_f16x2_bits(load_vec<std::uint32_t>(&v));
    }
}

template <int D, bool Paged, class Params = ProjectedPrefix, bool Rotate = true>
__global__ void __launch_bounds__(256) append_projected_prefix_kernel(Params p) {
    append_projected_prefix<D, Paged, Rotate>(p);
}

struct PrefixGroup {
    ProjectedPrefix layers[kMaxProjectedPrefixLayers];
};

template <int D>
__global__ void __launch_bounds__(256)
    append_projected_layers_kernel(const __grid_constant__ PrefixGroup group) {
    // Every thread in the CTA reads the same descriptor directly from parameter
    // space. The group is read-only and carries no device-side indirection.
    const auto& p = group.layers[blockIdx.z];
    if (p.tables) {
        append_projected_prefix<D, true, true>(p);
    } else {
        append_projected_prefix<D, false, true>(p);
    }
}

}
namespace r29f {
__device__ __forceinline__ void encode_group(float2 lo, float2 hi, std::int8_t* dst, __half* scale,
                                             int lane) {
    const auto u     = __floats2bfloat162_rn(lo.x, lo.y);
    const auto a     = load_vec<unsigned>(&u);
    const auto v     = __floats2bfloat162_rn(hi.x, hi.y);
    const auto b     = load_vec<unsigned>(&v);
    const auto a0    = __shfl_sync(kFullWarpMask, a, (lane & 15) * 2);
    const auto b0    = __shfl_sync(kFullWarpMask, b, (lane & 15) * 2);
    const auto a1    = __shfl_sync(kFullWarpMask, a, (lane & 15) * 2 + 1);
    const auto b1    = __shfl_sync(kFullWarpMask, b, (lane & 15) * 2 + 1);
    const auto first = lane < 16 ? a0 : b0, second = lane < 16 ? a1 : b1;
    const auto x = __bfloat1622float2(load_vec<__nv_bfloat162>(&first));
    const auto y = __bfloat1622float2(load_vec<__nv_bfloat162>(&second));
    const auto q = kv_cache_int8_quant_params(
        warp_max<16>(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(y.x), fabsf(y.y)))));
    alignas(4) std::int8_t codes[4] = {kv_cache_int8_quant_code(x.x, q.inverse_scale),
                                       kv_cache_int8_quant_code(x.y, q.inverse_scale),
                                       kv_cache_int8_quant_code(y.x, q.inverse_scale),
                                       kv_cache_int8_quant_code(y.y, q.inverse_scale)};
    store_vec(dst + lane * 4, load_vec<std::uint32_t>(codes));
    if ((lane & 15) == 0) scale[lane >> 4] = q.scale;
}

template <bool Paged, bool Rotate>
__device__ __forceinline__ void append_quantized_head(const QuantizedPrefix& p, std::int64_t t,
                                                      std::int64_t row, int selector, int head,
                                                      int lane) {
    constexpr int D   = 128;
    const auto offset = head * D + lane * 2;
    const auto* key   = p.key + t * p.k_stride + offset;
    const auto* value = p.value + t * p.v_stride + offset;
    const auto pair   = [](const __nv_bfloat16* x) {
        return __bfloat1622float2(load_vec<__nv_bfloat162>(x));
    };
    __shared__ float cosines[64], sines[64];
    if (Rotate && threadIdx.x < 64) {
        dflash_rope_sincos(p.positions, static_cast<int>(t), threadIdx.x, &sines[threadIdx.x],
                           &cosines[threadIdx.x]);
    }
    const auto a  = pair(key);
    const auto b  = pair(key + 64);
    const auto wa = pair(p.k_norm + lane * 2);
    const auto wb = pair(p.k_norm + lane * 2 + 64);
    // Keep the D128 reduction order and the BF16 boundary before rotation.
    const float sum    = warp_reduce_sum(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
    float inv          = lane == 0 ? rsqrtf(sum * (1.f / D) + p.eps) : 0.f;
    inv                = __shfl_sync(kFullWarpMask, inv, 0);
    const auto rounded = [](float x, float y) {
        return __bfloat1622float2(__floats2bfloat162_rn(x, y));
    };
    auto lo = rounded(a.x * inv * wa.x, a.y * inv * wa.y);
    auto hi = rounded(b.x * inv * wb.x, b.y * inv * wb.y);
    if constexpr (Rotate) {
        __syncthreads();
        const int i      = lane * 2;
        const auto first = lo;
        lo               = rounded(first.x * cosines[i] - hi.x * sines[i],
                                   first.y * cosines[i + 1] - hi.y * sines[i + 1]);
        hi               = rounded(hi.x * cosines[i] + first.x * sines[i],
                                   hi.y * cosines[i + 1] + first.y * sines[i + 1]);
    }

    auto* keys   = reinterpret_cast<std::int8_t*>(p.cache_k);
    auto* values = reinterpret_cast<std::int8_t*>(p.cache_v);
    auto* sk     = p.key_scales;
    auto* sv     = p.value_scales;
    if constexpr (!Paged) {
        // A ring lane stores all its codes, then the two scales of every head row.
        const auto rows = static_cast<std::int64_t>(p.pitch) * 8;
        keys += selector * rows * (D + 4);
        values += selector * rows * (D + 4);
        sk = reinterpret_cast<__half*>(keys + rows * D);
        sv = reinterpret_cast<__half*>(values + rows * D);
        row -= selector * rows;
    }
    encode_group(lo, hi, keys + row * D, sk + row * 2, lane);
    encode_group(pair(value), pair(value + 64), values + row * D, sv + row * 2, lane);
}

// The eight warps share the angle table for a live token. Each warp normalizes
// and rotates one key, then writes both rows to the same resolved cache address.
template <int D, bool Paged, bool Rotate, class Params>
__device__ __forceinline__ void append_projected_prefix(const Params& p) {
    constexpr int E  = D / 32;
    const int batch  = blockIdx.y;
    const int column = blockIdx.x;
    const int count  = p.counts[batch];
    if (count < p.min_count || count > p.max_count || column >= count) return;
    const int head     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int f        = head * D + lane * E;
    const auto t       = static_cast<std::int64_t>(batch) * p.width + column;
    const int pos      = p.positions[t];
    const int selector = p.selectors[batch];
    std::int64_t row;
    if constexpr (Paged) {
        const auto page = p.tables[static_cast<std::int64_t>(selector) * p.capacity + (pos >> 6)];
        row             = (static_cast<std::int64_t>(head) * p.pitch + page) * 64 + (pos & 63);
    } else {
        row = (static_cast<std::int64_t>(selector) * 8 + head) * p.pitch + (pos & (p.capacity - 1));
    }
    if constexpr (std::is_same_v<Params, QuantizedPrefix>) {
        static_assert(D == 128);
        append_quantized_head<Paged, Rotate>(p, t, row, selector, head, lane);
        return;
    }
    const auto dst = row * D + lane * E;

    // validate_projected checks the base and stride alignment of
    // both projections. Bias and gain vectors only need BF16 alignment.
    __nv_bfloat162 keys_in[E / 2], values_in[E / 2];
#pragma unroll
    for (int j = 0; j < E; j += 2) {
        keys_in[j / 2]   = load_vec<__nv_bfloat162>(p.key + t * p.k_stride + f + j);
        values_in[j / 2] = load_vec<__nv_bfloat162>(p.value + t * p.v_stride + f + j);
    }
    // The value projection does not depend on the phase or RMS.
#pragma unroll
    for (int j = 0; j < E; j += 2) {
        auto v = values_in[j / 2];
        if (p.v_bias) {
            const auto pair = __bfloat1622float2(v);
            v               = __floats2bfloat162_rn(pair.x + __bfloat162float(p.v_bias[f + j]),
                                                    pair.y + __bfloat162float(p.v_bias[f + j + 1]));
        }
        // A separate preparation rounds V to BF16 before the saturating cache conversion.
        *reinterpret_cast<std::uint32_t*>(p.cache_v + dst + j) =
            bf16x2_bits_to_f16x2_bits(load_vec<std::uint32_t>(&v));
    }
    __shared__ float cosines[D / 2], sines[D / 2];
    if (threadIdx.x < D / 2) {
        float s, c;
        rope_angle_sincos(static_cast<double>(pos) * static_cast<double>(p.inv_freq[threadIdx.x]),
                          &s, &c);
        cosines[threadIdx.x] = c * p.rotary_scale;
        sines[threadIdx.x]   = s * p.rotary_scale;
    }
    float x[E];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        x[j] = __bfloat162float((j & 1) ? keys_in[j / 2].y : keys_in[j / 2].x);
        if (p.k_bias) x[j] += __bfloat162float(p.k_bias[f + j]);
        sum += x[j] * x[j];
    }
    const float inv = rsqrtf(warp_sum(sum) / D + p.eps);
#pragma unroll
    for (int j = 0; j < E; ++j) x[j] *= inv * __bfloat162float(p.k_norm[lane * E + j]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const int i       = (lane & 15) * E + j;
        const float other = __shfl_xor_sync(kFullWarpMask, x[j], 16);
        x[j]              = fmaf(x[j], cosines[i], (lane < 16 ? -other : other) * sines[i]);
    }
#pragma unroll
    for (int j = 0; j < E; j += 2) {
        *reinterpret_cast<__nv_bfloat162*>(p.cache_k + dst + j) =
            __floats2bfloat162_rn(x[j], x[j + 1]);
    }
}

template <int D, bool Paged, class Params = ProjectedPrefix, bool Rotate = true>
__global__ void __launch_bounds__(256) append_projected_prefix_kernel(Params p) {
    append_projected_prefix<D, Paged, Rotate>(p);
}

struct PrefixGroup {
    ProjectedPrefix layers[kMaxProjectedPrefixLayers];
};

template <int D>
__global__ void __launch_bounds__(256)
    append_projected_layers_kernel(const __grid_constant__ PrefixGroup group) {
    // Every thread in the CTA reads the same descriptor directly from parameter
    // space. The group is read-only and carries no device-side indirection.
    const auto& p = group.layers[blockIdx.z];
    if (p.tables) {
        append_projected_prefix<D, true, true>(p);
    } else {
        append_projected_prefix<D, false, true>(p);
    }
}

}
namespace r32f {
__device__ __forceinline__ void encode_group(float2 lo, float2 hi, std::int8_t* dst, __half* scale,
                                             int lane) {
    const auto u     = __floats2bfloat162_rn(lo.x, lo.y);
    const auto a     = load_vec<unsigned>(&u);
    const auto v     = __floats2bfloat162_rn(hi.x, hi.y);
    const auto b     = load_vec<unsigned>(&v);
    const auto a0    = __shfl_sync(kFullWarpMask, a, (lane & 15) * 2);
    const auto b0    = __shfl_sync(kFullWarpMask, b, (lane & 15) * 2);
    const auto a1    = __shfl_sync(kFullWarpMask, a, (lane & 15) * 2 + 1);
    const auto b1    = __shfl_sync(kFullWarpMask, b, (lane & 15) * 2 + 1);
    const auto first = lane < 16 ? a0 : b0, second = lane < 16 ? a1 : b1;
    const auto x = __bfloat1622float2(load_vec<__nv_bfloat162>(&first));
    const auto y = __bfloat1622float2(load_vec<__nv_bfloat162>(&second));
    const auto q = kv_cache_int8_quant_params(
        warp_max<16>(fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(y.x), fabsf(y.y)))));
    alignas(4) std::int8_t codes[4] = {kv_cache_int8_quant_code(x.x, q.inverse_scale),
                                       kv_cache_int8_quant_code(x.y, q.inverse_scale),
                                       kv_cache_int8_quant_code(y.x, q.inverse_scale),
                                       kv_cache_int8_quant_code(y.y, q.inverse_scale)};
    store_vec(dst + lane * 4, load_vec<std::uint32_t>(codes));
    if ((lane & 15) == 0) scale[lane >> 4] = q.scale;
}

template <bool Paged, bool Rotate>
__device__ __forceinline__ void append_quantized_head(const QuantizedPrefix& p, std::int64_t t,
                                                      std::int64_t row, int selector, int head,
                                                      int lane) {
    constexpr int D   = 128;
    const auto offset = head * D + lane * 2;
    const auto* key   = p.key + t * p.k_stride + offset;
    const auto* value = p.value + t * p.v_stride + offset;
    const auto pair   = [](const __nv_bfloat16* x) {
        return __bfloat1622float2(load_vec<__nv_bfloat162>(x));
    };
    __shared__ float cosines[64], sines[64];
    if (Rotate && threadIdx.x < 64) {
        const int i     = threadIdx.x;
        const auto freq = __ldg(kDraftRingFrequencies.values + i);
        rope_angle_sincos(static_cast<double>(p.positions[t]) * freq, sines + i, cosines + i);
    }
    const auto a  = pair(key);
    const auto b  = pair(key + 64);
    const auto wa = pair(p.k_norm + lane * 2);
    const auto wb = pair(p.k_norm + lane * 2 + 64);
    // Keep the D128 reduction order and the BF16 boundary before rotation.
    const float sum    = warp_sum(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y);
    const float inv    = rsqrtf(sum * (1.f / D) + p.eps);
    const auto rounded = [](float x, float y) {
        return __bfloat1622float2(__floats2bfloat162_rn(x, y));
    };
    auto lo = rounded(a.x * inv * wa.x, a.y * inv * wa.y);
    auto hi = rounded(b.x * inv * wb.x, b.y * inv * wb.y);
    auto* keys   = reinterpret_cast<std::int8_t*>(p.cache_k);
    auto* values = reinterpret_cast<std::int8_t*>(p.cache_v);
    auto* sk     = p.key_scales;
    auto* sv     = p.value_scales;
    if constexpr (!Paged) {
        // A ring lane stores all its codes, then the two scales of every head row.
        const auto rows = static_cast<std::int64_t>(p.pitch) * 8;
        keys += selector * rows * (D + 4);
        values += selector * rows * (D + 4);
        sk = reinterpret_cast<__half*>(keys + rows * D);
        sv = reinterpret_cast<__half*>(values + rows * D);
        row -= selector * rows;
    }
    encode_group(pair(value), pair(value + 64), values + row * D, sv + row * 2, lane);
    if constexpr (Rotate) {
        __syncthreads();
        const int i      = lane * 2;
        const auto first = lo;
        lo               = rounded(first.x * cosines[i] - hi.x * sines[i],
                                   first.y * cosines[i + 1] - hi.y * sines[i + 1]);
        hi               = rounded(hi.x * cosines[i] + first.x * sines[i],
                                   hi.y * cosines[i + 1] + first.y * sines[i + 1]);
    }

    encode_group(lo, hi, keys + row * D, sk + row * 2, lane);
}

// The eight warps share the angle table for a live token. Each warp normalizes
// and rotates one key, then writes both rows to the same resolved cache address.
template <int D, bool Paged, bool Rotate, class Params>
__device__ __forceinline__ void append_projected_prefix(const Params& p) {
    constexpr int E  = D / 32;
    const int batch  = blockIdx.y;
    const int column = blockIdx.x;
    const int count  = p.counts[batch];
    if (count < p.min_count || count > p.max_count || column >= count) return;
    const int head     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int f        = head * D + lane * E;
    const auto t       = static_cast<std::int64_t>(batch) * p.width + column;
    const int pos      = p.positions[t];
    const int selector = p.selectors[batch];
    std::int64_t row;
    if constexpr (Paged) {
        const auto page = p.tables[static_cast<std::int64_t>(selector) * p.capacity + (pos >> 6)];
        row             = (static_cast<std::int64_t>(head) * p.pitch + page) * 64 + (pos & 63);
    } else {
        row = (static_cast<std::int64_t>(selector) * 8 + head) * p.pitch + (pos & (p.capacity - 1));
    }
    if constexpr (std::is_same_v<Params, QuantizedPrefix>) {
        static_assert(D == 128);
        append_quantized_head<Paged, Rotate>(p, t, row, selector, head, lane);
        return;
    }
    const auto dst = row * D + lane * E;

    __shared__ float cosines[D / 2], sines[D / 2];
    if (threadIdx.x < D / 2) {
        float s, c;
        rope_angle_sincos(static_cast<double>(pos) * static_cast<double>(p.inv_freq[threadIdx.x]),
                          &s, &c);
        cosines[threadIdx.x] = c * p.rotary_scale;
        sines[threadIdx.x]   = s * p.rotary_scale;
    }
    float x[E];
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < E; ++j) {
        x[j] = __bfloat162float(p.key[t * p.k_stride + f + j]);
        if (p.k_bias) x[j] += __bfloat162float(p.k_bias[f + j]);
        sum += x[j] * x[j];
    }
    const float inv = rsqrtf(warp_sum(sum) / D + p.eps);
#pragma unroll
    for (int j = 0; j < E; ++j) x[j] *= inv * __bfloat162float(p.k_norm[lane * E + j]);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < E; ++j) {
        const int i       = (lane & 15) * E + j;
        const float other = __shfl_xor_sync(kFullWarpMask, x[j], 16);
        x[j]              = fmaf(x[j], cosines[i], (lane < 16 ? -other : other) * sines[i]);
    }
#pragma unroll
    for (int j = 0; j < E; j += 2) {
        *reinterpret_cast<__nv_bfloat162*>(p.cache_k + dst + j) =
            __floats2bfloat162_rn(x[j], x[j + 1]);
        auto v = load_vec<__nv_bfloat162>(p.value + t * p.v_stride + f + j);
        if (p.v_bias) {
            const auto pair = __bfloat1622float2(v);
            v               = __floats2bfloat162_rn(pair.x + __bfloat162float(p.v_bias[f + j]),
                                                    pair.y + __bfloat162float(p.v_bias[f + j + 1]));
        }
        // A separate preparation rounds V to BF16 before the saturating cache conversion.
        *reinterpret_cast<std::uint32_t*>(p.cache_v + dst + j) =
            bf16x2_bits_to_f16x2_bits(load_vec<std::uint32_t>(&v));
    }
}

template <int D, bool Paged, class Params = ProjectedPrefix, bool Rotate = true>
__global__ void __launch_bounds__(256) append_projected_prefix_kernel(Params p) {
    append_projected_prefix<D, Paged, Rotate>(p);
}

struct PrefixGroup {
    ProjectedPrefix layers[kMaxProjectedPrefixLayers];
};

template <int D>
__global__ void __launch_bounds__(256)
    append_projected_layers_kernel(const __grid_constant__ PrefixGroup group) {
    // Every thread in the CTA reads the same descriptor directly from parameter
    // space. The group is read-only and carries no device-side indirection.
    const auto& p = group.layers[blockIdx.z];
    if (p.tables) {
        append_projected_prefix<D, true, true>(p);
    } else {
        append_projected_prefix<D, false, true>(p);
    }
}

}
template<int D,bool Paged,bool Quant,bool Rotate>
void trial(int T,int batch,bool bias,int first,int layers){
 constexpr int H=8;
 using Q=QuantizedPrefix;
 int stride=D*H;
 int pitch=Paged?((first+T+63)/64)*batch:2048;
 int capacity=Paged?pitch/batch:2048;
 int per=Paged?pitch*64:pitch*batch;
 int nr=per*H,bytes=Quant?D+4:D*2;
 Buf<B> keys(stride*T*batch*layers),vals_in(keys.n),kb(stride),vb(stride),weight(D);
 Buf<unsigned char> ko(layers*nr*bytes),vo(ko.n);
 Buf<float> inv(D/2);Buf<int> pos(T*batch),idx(batch),count(batch),table(pitch);
 auto x=vals<B>(keys.n,2.f),y=vals<B>(keys.n,2.f),a=vals<B>(stride),b=vals<B>(stride),w=vals<B>(D,1.f);
 auto f=vals<float>(D/2,1.f);
 std::vector<int> pp(pos.n),ii(batch),cc(batch),tt(pitch);
 for(int j=0;j<T*batch;j++)pp[j]=first+j%T;
 for(int j=0;j<batch;j++)ii[j]=batch-j-1,cc[j]=j%4==1?0:std::max(1,T-j%7);
 for(int j=0;j<pitch;j++)tt[j]=pitch-1-j;
 pos.up(pp);idx.up(ii);count.up(cc);table.up(tt);inv.up(f);
 keys.up(x);vals_in.up(y);kb.up(a);vb.up(b);weight.up(w);
 auto params=[&](int layer){
    ProjectedPrefix p{keys.p+layer*stride,vals_in.p+layer*stride,bias?kb.p:nullptr,bias?vb.p:nullptr,weight.p,Quant?nullptr:inv.p,pos.p,count.p,idx.p,Paged?table.p:nullptr,
      reinterpret_cast<B*>(ko.p+layer*nr*bytes),reinterpret_cast<__half*>(vo.p+layer*nr*bytes),stride*layers,stride*layers,T,0,T,capacity,pitch,1.e-5f,Quant?1.f:1.125f};
    return p;
 };
 auto p=params(0);
 Q q{p,Paged?reinterpret_cast<__half*>(ko.p+nr*D):nullptr,Paged?reinterpret_cast<__half*>(vo.p+nr*D):nullptr};
 for(int variant:{29,32}){
    if(Quant==(variant==29)||(!Rotate&&variant==31))continue;
    auto launch=[&](bool cand){
      dim3 grid(T,batch,layers);
      if constexpr(Quant){
         auto fn=master::append_projected_prefix_kernel<D,Paged,Q,Rotate>;
         if(cand)fn=r32f::append_projected_prefix_kernel<D,Paged,Q,Rotate>;
         fn<<<grid,256,0,s>>>(q);
      }else if(layers==1){
         auto fn=cand?r29f::append_projected_prefix_kernel<D,Paged>:master::append_projected_prefix_kernel<D,Paged>;
         fn<<<grid,256,0,s>>>(p);
      }else{
         master::PrefixGroup a{};r29f::PrefixGroup b{};
         for(int l=0;l<layers;l++)a.layers[l]=b.layers[l]=params(l);
         if(cand)r29f::append_projected_layers_kernel<D><<<grid,256,0,s>>>(b);
         else master::append_projected_layers_kernel<D><<<grid,256,0,s>>>(a);
      }
    };
    std::vector<unsigned char> g,v;
    check(launch,[&](bool cand){
       if(!cand){g=ko.get();v=vo.get();}
       else {compare(ko.get(),g);compare(vo.get(),v);}
       ko.reset();vo.reset();
    });
    for(int col=0;col<T*batch;col++){
      int j=col%T,r=col/T,seq=ii[r],z=pp[col];
      for(int l=0;l<layers;l++)for(int h=0;h<H;h++){
        int row=Paged?(h*pitch+tt[seq*capacity+z/64])*64+z%64:(seq*H+h)*pitch+z%capacity;
        int off=l*nr*bytes;
        if(!Paged&&Quant)off+=seq*H*pitch*4;
        int dst=off+row*(Quant?D:D*2);
        if(j>=cc[r]){VALID(g[dst]==0x5a&&v[dst]==0x5a);continue;}
        double norm=0.,key[D],value[D];
        for(int d=0;d<D;d++){
           int ix=(col*layers+l)*stride+h*D+d;
           key[d]=float(x[ix])+(bias?float(a[h*D+d]):0.f);
           value[d]=float(B(float(y[ix])+(bias?float(b[h*D+d]):0.f)));
           norm+=key[d]*key[d];
        }
        for(int d=0;d<D;d++){
           key[d]=key[d]/std::sqrt(norm/D+p.eps)*float(w[d]);
           if(Quant)key[d]=float(B(float(key[d])));
        }
        if(Rotate)for(int d=0;d<D/2;d++){
           double angle=z*(Quant?kDflashRopeTable.values[d]:double(f[d]));
           double c=std::cos(angle)*p.rotary_scale,sn=std::sin(angle)*p.rotary_scale;
           double lo=key[d],hi=key[d+D/2];
           key[d]=lo*c-hi*sn;key[d+D/2]=lo*sn+hi*c;
        }
        for(int d=0;d<D;d++){
           if(Quant){
             int si=Paged?nr*D+4*row:(seq+1)*H*pitch*D+4*row;
             float sk=float(*reinterpret_cast<const __half*>(g.data()+si+2*(d/64)));
             float sv=float(*reinterpret_cast<const __half*>(v.data()+si+2*(d/64)));
             VALID(std::abs(double(int8_t(g[dst+d]))*sk-key[d])<.009*std::abs(key[d])+.025+sk);
             VALID(std::abs(double(int8_t(v[dst+d]))*sv-value[d])<.0001+sv*.51);
           }else{
             auto k0=float(*reinterpret_cast<const B*>(g.data()+dst+2*d));
             auto v0=float(*reinterpret_cast<const __half*>(v.data()+dst+2*d));
             VALID(std::abs(key[d]-k0)<.005*std::abs(key[d])+.00003);
             VALID(v0==float(__float2half_rn(float(value[d]))));
           }
        }
      }
    }
    auto name="r"+std::to_string(variant)+"f";
    bench(name.c_str(),T,batch,D,layers,Paged+2*bias+4*Rotate,24,launch);
    ko.reset();vo.reset();
 }
}
void run(){
 for(int t:{1,5,8,15,21,51,95})for(int b:{1,2}){
   for(int layers:{1,3})for(bool bias:{false,true}){
      trial<64,true,false,true>(t,b,bias,123,layers);
      trial<128,true,false,true>(t,b,bias,123,layers);
      trial<64,false,false,true>(t,b,bias,4087,layers);
      trial<128,false,false,true>(t,b,bias,4087,layers);
   }
   trial<128,true,true,true>(t,b,false,123,1);trial<128,false,true,true>(t,b,false,4087,1);
   trial<128,true,true,false>(t,b,false,123,1);trial<128,false,true,false>(t,b,false,4087,1);
 }
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");kv::run();CK(cudaStreamDestroy(s));return 0;}
