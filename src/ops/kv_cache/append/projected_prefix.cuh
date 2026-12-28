#pragma once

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

struct QuantizedPrefix : ProjectedPrefix {
    __half* key_scales;
    __half* value_scales;
};

__device__ __forceinline__ void quantize_prefix_pair(const float (&k)[4], const float (&v)[4],
                                                     std::int8_t* k_dst, std::int8_t* v_dst,
                                                     __half* k_scale, __half* v_scale, int lane) {
    float a = 0, b = 0;
    // Each half-warp owns one contiguous 64-channel group of this head.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a = fmaxf(a, fabsf(k[j]));
        b = fmaxf(b, fabsf(v[j]));
    }
    a                = warp_max<16>(a);
    b                = warp_max<16>(b);
    const auto key   = kv_cache_int8_quant_params(a);
    const auto value = kv_cache_int8_quant_params(b);
    alignas(4) std::int8_t kc[4], vc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        kc[j] = kv_cache_int8_quant_code(k[j], key.inverse_scale);
        vc[j] = kv_cache_int8_quant_code(v[j], value.inverse_scale);
    }
    store_vec(k_dst, load_vec<unsigned>(kc));
    store_vec(v_dst, load_vec<unsigned>(vc));
    if ((lane & 15) == 0) {
        *k_scale = key.scale;
        *v_scale = value.scale;
    }
}

// The eight warps share the angle table for a live token. Each warp normalizes
// and rotates one key, then writes both rows to the same resolved cache address.
template <int D, bool Paged, class Params = ProjectedPrefix>
__global__ void __launch_bounds__(256) append_projected_prefix_kernel(Params p) {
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
    if constexpr (std::is_same_v<Params, QuantizedPrefix>) {
        static_assert(D == 128);
        float k[4], v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            k[j]        = __bfloat162float(__float2bfloat16_rn(x[j]));
            float value = __bfloat162float(p.value[t * p.v_stride + f + j]);
            if (p.v_bias) value += __bfloat162float(p.v_bias[f + j]);
            v[j] = __bfloat162float(__float2bfloat16_rn(value));
        }
        auto* keys   = reinterpret_cast<std::int8_t*>(p.cache_k);
        auto* values = reinterpret_cast<std::int8_t*>(p.cache_v);
        auto* sk     = p.key_scales;
        auto* sv     = p.value_scales;
        if constexpr (!Paged) {
            // A ring lane stores all its codes, then the two scales of every head row.
            const auto rows   = static_cast<std::int64_t>(p.pitch) * 8;
            const auto offset = selector * rows * (D + 4);
            keys += offset;
            values += offset;
            sk = reinterpret_cast<__half*>(keys + rows * D);
            sv = reinterpret_cast<__half*>(values + rows * D);
            row -= selector * rows;
        }
        const auto scale = 2 * row + (lane >> 4);
        const auto off   = D * row + 4 * lane;
        quantize_prefix_pair(k, v, keys + off, values + off, sk + scale, sv + scale, lane);
    } else {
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
}

} // namespace ninferno::ops::detail
