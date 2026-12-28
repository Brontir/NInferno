#pragma once

#include "ops/common/dflash_rope.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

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

// The eight warps share the angle table for a live token. Each warp normalizes
// and rotates one key, then writes both rows to the same resolved cache address.
template <int D, bool Paged>
__global__ void __launch_bounds__(256) append_projected_prefix_kernel(ProjectedPrefix p) {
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

} // namespace ninferno::ops::detail
