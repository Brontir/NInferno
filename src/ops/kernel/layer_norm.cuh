#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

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
__launch_bounds__(Block) __global__
    void layer_norm_d1152_warp_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                      const __nv_bfloat162* bias, __nv_bfloat162* out,
                                      std::int64_t rows, float eps) {
    constexpr int d        = 1152;
    constexpr int pairs    = d / 2;
    constexpr int warps    = Block / 32;
    const int lane         = static_cast<int>(threadIdx.x) & 31;
    const int warp         = static_cast<int>(threadIdx.x) >> 5;
    const std::int64_t row = static_cast<std::int64_t>(blockIdx.x) * warps + warp;
    if (row >= rows) { return; }
    const std::int64_t base = row * pairs;

    LayerNormMoments local{0.0f, 0.0f, 0};
    for (int pair = lane; pair < pairs; pair += 32) {
        const float2 values = __bfloat1622float2(x[base + pair]);
        layer_norm_update(local, values.x);
        layer_norm_update(local, values.y);
    }
    local                   = layer_norm_warp_reduce(local);
    constexpr unsigned mask = 0xffffffffu;
    const float mean        = __shfl_sync(mask, local.mean, 0);
    const float m2          = __shfl_sync(mask, local.m2, 0);
    const float inv         = rsqrtf(m2 / static_cast<float>(d) + eps);

    for (int pair = lane; pair < pairs; pair += 32) {
        const float2 values = __bfloat1622float2(x[base + pair]);
        const float2 scales = __bfloat1622float2(weight[pair]);
        const float2 shifts = __bfloat1622float2(bias[pair]);
        out[base + pair]    = __floats2bfloat162_rn((values.x - mean) * inv * scales.x + shifts.x,
                                                    (values.y - mean) * inv * scales.y + shifts.y);
    }
}

template <int Block>
__global__ void layer_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                  const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t d,
                                  std::int64_t rows, float eps) {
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

    for (int offset = Block / 2; offset > 0; offset >>= 1) {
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

    const float mean = means[0];
    const float inv  = rsqrtf(m2s[0] / static_cast<float>(d) + eps);
    for (std::int32_t i = static_cast<std::int32_t>(threadIdx.x); i < d; i += Block) {
        const float value = (__bfloat162float(x[base + i]) - mean) * inv;
        out[base + i] =
            __float2bfloat16_rn(value * __bfloat162float(weight[i]) + __bfloat162float(bias[i]));
    }
}

// Preserve the existing Welford tree. The 1152-wide route visits
// adjacent pairs in a warp. The other widths visit one element per
// lane per pass and merge 256 equally populated subtrees.
template <int D, int Block, bool Interpolate = false>
__global__ void
bias_residual_layer_norm_kernel(__nv_bfloat16* x, const __nv_bfloat16* projected,
                                const __nv_bfloat16* branch_bias, const __nv_bfloat16* weight,
                                const __nv_bfloat16* bias, float eps, __nv_bfloat16* out,
                                int tokens, const std::int32_t* __restrict__ indices = nullptr,
                                const float* __restrict__ weights = nullptr) {
    constexpr bool warp = D == 1152;
    constexpr int lanes = warp ? 32 : Block;
    constexpr int per   = warp ? 2 : 1;
    constexpr int count = D / lanes;
    const int lane      = threadIdx.x % lanes;
    const auto row      = std::int64_t(blockIdx.x) * (Block / lanes) + threadIdx.x / lanes;
    if (row >= tokens) return;
    const auto base = row * D;
    __nv_bfloat162 pairs[warp ? count / 2 : 1];
    __nv_bfloat16 values[warp ? 1 : count];
    LayerNormMoments local{0.f, 0.f, 0};
    if constexpr (warp) {
        const auto pair = [](auto* p) { return reinterpret_cast<const __nv_bfloat162*>(p); };
#pragma unroll
        for (int j = 0; j < count / 2; ++j) {
            const int i  = lane + 32 * j;
            const auto a = __bfloat1622float2(pair(Interpolate ? x : projected)[base / 2 + i]);
            const auto b = __bfloat1622float2(pair(branch_bias)[i]);
            float2 r{};
            if constexpr (Interpolate) {
#pragma unroll
                for (int corner = 0; corner < 4; ++corner) {
                    const auto c      = 4 * row + corner;
                    const auto offset = std::int64_t(indices[c]) * (D / 2) + i;
                    const float2 v    = __bfloat1622float2(pair(projected)[offset]);
                    r.x               = fmaf(v.x, weights[c], r.x);
                    r.y               = fmaf(v.y, weights[c], r.y);
                }
            } else {
                r = __bfloat1622float2(pair(x)[base / 2 + i]);
            }
            const auto u = __bfloat1622float2(__floats2bfloat162_rn(a.x + b.x, a.y + b.y));
            pairs[j]     = __floats2bfloat162_rn(r.x + u.x, r.y + u.y);
            reinterpret_cast<__nv_bfloat162*>(x)[base / 2 + i] = pairs[j];
            const auto v                                       = __bfloat1622float2(pairs[j]);
            layer_norm_update(local, v.x);
            layer_norm_update(local, v.y);
        }
    } else {
#pragma unroll
        for (int j = 0; j < count; ++j) {
            const int i       = (lane + lanes * (j / per)) * per + j % per;
            const auto branch =
                __float2bfloat16_rn(__bfloat162float((Interpolate ? x : projected)[base + i]) +
                                    __bfloat162float(branch_bias[i]));
            float r = 0.0F;
            if constexpr (Interpolate) {
#pragma unroll
                for (int corner = 0; corner < 4; ++corner) {
                    const auto c      = 4 * row + corner;
                    const auto offset = std::int64_t(indices[c]) * D + i;
                    r                 = fmaf(__bfloat162float(projected[offset]), weights[c], r);
                }
            } else {
                r = __bfloat162float(x[base + i]);
            }
            values[j]   = __float2bfloat16_rn(r + __bfloat162float(branch));
            x[base + i] = values[j];
            layer_norm_update(local, __bfloat162float(values[j]));
        }
    }
    __shared__ float2 parts[lanes];
    if constexpr (!warp) {
        parts[lane] = make_float2(local.mean, local.m2);
        __syncthreads();
#pragma unroll
        for (int step = lanes / 2; step >= 32; step >>= 1) {
            if (lane < step) {
                const float2 b    = parts[lane + step];
                const float delta = b.x - local.mean;
                local.mean += delta * .5f;
                local.m2    = local.m2 + b.y + delta * delta * (float(D) / float(4 * step));
                parts[lane] = make_float2(local.mean, local.m2);
            }
            __syncthreads();
        }
    }
    if (lane < 32) {
#pragma unroll
        for (int step = 16; step > 0; step >>= 1) {
            const float delta = __shfl_down_sync(0xffffffffu, local.mean, step) - local.mean;
            const float m2    = __shfl_down_sync(0xffffffffu, local.m2, step);
            local.mean += delta * .5f;
            local.m2 = local.m2 + m2 + delta * delta * (float(D) / float(4 * step));
        }
    }
    float mean, inv;
    if constexpr (warp) {
        mean = __shfl_sync(0xffffffffu, local.mean, 0);
        inv  = rsqrtf(__shfl_sync(0xffffffffu, local.m2, 0) / float(D) + eps);
    } else {
        if (lane == 0) parts[0] = make_float2(local.mean, rsqrtf(local.m2 / float(D) + eps));
        __syncthreads();
        mean = parts[0].x;
        inv  = parts[0].y;
    }
    if constexpr (warp) {
#pragma unroll
        for (int j = 0; j < count / 2; ++j) {
            const int i  = lane + 32 * j;
            const auto v = __bfloat1622float2(pairs[j]);
            const auto w = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(weight)[i]);
            const auto b = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(bias)[i]);
            reinterpret_cast<__nv_bfloat162*>(out)[base / 2 + i] = __floats2bfloat162_rn(
                (v.x - mean) * inv * w.x + b.x, (v.y - mean) * inv * w.y + b.y);
        }
    } else {
#pragma unroll
        for (int j = 0; j < count; ++j) {
            const int i   = (lane + lanes * (j / per)) * per + j % per;
            const float v = (__bfloat162float(values[j]) - mean) * inv;
            out[base + i] =
                __float2bfloat16_rn(v * __bfloat162float(weight[i]) + __bfloat162float(bias[i]));
        }
    }
}

} // namespace ninferno::ops
