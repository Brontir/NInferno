#pragma once

#include "ninferno/ops/kv_cache_append.h"
#include "ops/common/dflash_rope.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail {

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

// One CTA per live column, one warp per D128 head. Preserve both the post-norm and
// post-rotation BF16 rounding points of the three separate operators.
static __global__ __launch_bounds__(256) void append_draft_ring_kernel(ProjectedPrefix p) {
    constexpr int d  = 128;
    const int column = blockIdx.x;
    const int batch  = blockIdx.y;
    const int count  = p.counts[batch];
    if (count < p.min_count || count > p.max_count || column >= count) return;
    const int tid  = threadIdx.x;
    const int lane = tid % 32;
    const int head = tid / 32;
    const auto t   = std::int64_t(batch) * p.width + column;
    const int pos  = p.positions[t];
    const auto row =
        (std::int64_t(p.selectors[batch]) * 8 + head) * p.pitch + (pos & (p.capacity - 1));
    const auto* key   = p.key + t * p.k_stride + head * d + lane * 2;
    const auto* value = p.value + t * p.v_stride + head * d + lane * 4;

    const auto pair = [](const __nv_bfloat16* x) {
        return __bfloat1622float2(load_vec<__nv_bfloat162>(x));
    };
    const auto a  = pair(key);
    const auto b  = pair(key + 64);
    const auto wa = pair(p.k_norm + 2 * lane);
    const auto wb = pair(p.k_norm + 2 * lane + 64);
    const auto v  = load_vec<uint2>(value);
    __shared__ float c[64], s[64];
    if (tid < 64) {
        const auto freq = __ldg(kDraftRingFrequencies.values + tid);
        rope_angle_sincos(static_cast<double>(pos) * freq, s + tid, c + tid);
    }

    // V is independent of the key normalization and angle exchange.
    const auto halfs = make_uint2(bf16x2_bits_to_f16x2_bits(v.x), bf16x2_bits_to_f16x2_bits(v.y));
    store_vec(p.cache_v + row * d + 4 * lane, halfs);
    const float z   = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    const float inv = rsqrtf(warp_sum(z) * (1.f / 128.f) + p.eps);
    const auto lo   = __bfloat1622float2(__floats2bfloat162_rn(a.x * inv * wa.x, a.y * inv * wa.y));
    const auto hi   = __bfloat1622float2(__floats2bfloat162_rn(b.x * inv * wb.x, b.y * inv * wb.y));
    __syncthreads();

    // Match the standalone rotation's contractions. Both high-half products round before
    // the FMA. Contracting hi*cos instead can move a BF16 result by one unit.
    const int i      = lane * 2;
    const auto first = __floats2bfloat162_rn(fmaf(lo.x, c[i], -(hi.x * s[i])),
                                             fmaf(lo.y, c[i + 1], -(hi.y * s[i + 1])));
    const auto second =
        __floats2bfloat162_rn(fmaf(lo.x, s[i], hi.x * c[i]), fmaf(lo.y, s[i + 1], hi.y * c[i + 1]));
    store_vec(p.cache_k + row * d + i, first);
    store_vec(p.cache_k + row * d + i + 64, second);
}

struct QuantizedPrefix : ProjectedPrefix {
    __half* key_scales;
    __half* value_scales;
};

// The RMSNorm warp owns pairs (2*i, 2*i+1) and (64+2*i, 65+2*i).
// Transpose once into four consecutive codes per lane. Each half-warp
// can then compute its G64 scale without a whole-warp exchange.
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

} // namespace ninferno::ops::detail
