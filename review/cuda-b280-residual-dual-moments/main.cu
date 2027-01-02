#include "tim.cuh"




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

// H multiple of 128. The first merge joins lanes exactly 128
// apart. All later pairs have equal counts, even at H=2688.
// The caller bounds d by Block * Values. Keep both input and gain
// in BF16 until their uses. Issuing all loads first also separates
// the serial Welford recurrence from the memory accesses.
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

    constexpr unsigned mask = 0xffffffffu;
    LayerNormMoments local{0.0f, 0.0f, 0};
    __nv_bfloat162 input[pairs / 32];
#pragma unroll
    for (int i = 0; i < pairs / 32; ++i) {
        input[i]            = x[base + lane + 32 * i];
        const float2 values = __bfloat1622float2(input[i]);
        layer_norm_update(local, values.x);
        layer_norm_update(local, values.y);
    }
    // Every lane saw 36 elements. Two equal-count Welford states merge with
    // ratio 1/2 and M2 correction count/2. Keep the descending tree.
#pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        const float delta = __shfl_down_sync(mask, local.mean, step) - local.mean;
        const float m2    = __shfl_down_sync(mask, local.m2, step);
        local.mean += delta * 0.5F;
        local.m2 = local.m2 + m2 + delta * delta * static_cast<float>(d / (4 * step));
    }
    const float mean = __shfl_sync(mask, local.mean, 0);
    const float m2   = __shfl_sync(mask, local.m2, 0);
    const float inv  = rsqrtf(m2 / static_cast<float>(d) + eps);

#pragma unroll
    for (int i = 0; i < pairs / 32; ++i) {
        const int pair      = lane + 32 * i;
        const float2 values = __bfloat1622float2(input[i]);
        const float2 scales = __bfloat1622float2(weight[pair]);
        const float2 shifts = __bfloat1622float2(bias[pair]);
        out[base + pair]    = __floats2bfloat162_rn((values.x - mean) * inv * scales.x + shifts.x,
                                                    (values.y - mean) * inv * scales.y + shifts.y);
    }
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

template <int Block>
__global__ void layer_norm_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                  const __nv_bfloat16* bias, __nv_bfloat16* out, std::int32_t d,
                                  std::int64_t rows, float eps) {
    layer_norm_row<Block>(x, weight, bias, out, d, rows, eps);
}

// Preserve the existing Welford tree. The 1152-wide route visits
// adjacent pairs in a warp. The other widths visit one element per
// lane per pass and merge 256 equally populated subtrees.
template <int D, int Block>
__global__ void bias_residual_layer_norm_kernel(__nv_bfloat16* x, const __nv_bfloat16* projected,
                                                const __nv_bfloat16* branch_bias,
                                                const __nv_bfloat16* weight,
                                                const __nv_bfloat16* bias, float eps,
                                                __nv_bfloat16* out, int tokens) {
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
            const auto a = __bfloat1622float2(pair(projected)[base / 2 + i]);
            const auto b = __bfloat1622float2(pair(branch_bias)[i]);
            const auto r = __bfloat1622float2(pair(x)[base / 2 + i]);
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
            const auto branch = __float2bfloat16_rn(__bfloat162float(projected[base + i]) +
                                                    __bfloat162float(branch_bias[i]));
            values[j] =
                __float2bfloat16_rn(__bfloat162float(x[base + i]) + __bfloat162float(branch));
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


template <int D, int Block>
__global__ void late(__nv_bfloat16* x, const __nv_bfloat16* projected,
                                                const __nv_bfloat16* branch_bias,
                                                const __nv_bfloat16* weight,
                                                const __nv_bfloat16* bias, float eps,
                                                __nv_bfloat16* out, int tokens) {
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
            const auto a = __bfloat1622float2(pair(projected)[base / 2 + i]);
            const auto b = __bfloat1622float2(pair(branch_bias)[i]);
            const auto r = __bfloat1622float2(pair(x)[base / 2 + i]);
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
            const auto branch = __float2bfloat16_rn(__bfloat162float(projected[base + i]) +
                                                    __bfloat162float(branch_bias[i]));
            values[j] =
                __float2bfloat16_rn(__bfloat162float(x[base + i]) + __bfloat162float(branch));
            x[base + i] = values[j];
            layer_norm_update(local, __bfloat162float(values[j]));
        }
    }
    __shared__ float2 parts[lanes];
    if constexpr (!warp) {
        static_assert(lanes==256);
        parts[lane]=make_float2(local.mean,local.m2);
        __syncthreads();
    }
    if(lane<32) {
        if constexpr(!warp){
            // Lane i owns the eight moments at i + 32*w. Finish the
            // 128, 64 and 32 merges with registers in the same tree.
        float2 roots[4];
#pragma unroll
        for(int p=0;p<4;++p) {
            const float2 a=parts[lane+32*p], b=parts[lane+32*p+128];
            const float delta=b.x-a.x;
            roots[p]=make_float2(a.x+delta*.5f,a.y+b.y+delta*delta*(float(D)/512.f));
        }
#pragma unroll
        for(int step=2;step>0;step>>=1){
#pragma unroll
            for(int p=0;p<step;++p) {
                const auto b=roots[p+step];
                const float delta=b.x-roots[p].x;
                roots[p].x+=delta*.5f;
                roots[p].y=roots[p].y+b.y+delta*delta*(float(D)/float(128*step));
            }
        }
        local.mean=roots[0].x;
        local.m2=roots[0].y;
        }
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


template <int D, int Block>
__global__ void early(__nv_bfloat16* x, const __nv_bfloat16* projected,
                                                const __nv_bfloat16* branch_bias,
                                                const __nv_bfloat16* weight,
                                                const __nv_bfloat16* bias, float eps,
                                                __nv_bfloat16* out, int tokens) {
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
            const auto a = __bfloat1622float2(pair(projected)[base / 2 + i]);
            const auto b = __bfloat1622float2(pair(branch_bias)[i]);
            const auto r = __bfloat1622float2(pair(x)[base / 2 + i]);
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
            const auto branch = __float2bfloat16_rn(__bfloat162float(projected[base + i]) +
                                                    __bfloat162float(branch_bias[i]));
            values[j] =
                __float2bfloat16_rn(__bfloat162float(x[base + i]) + __bfloat162float(branch));
            x[base + i] = values[j];
            layer_norm_update(local, __bfloat162float(values[j]));
        }
    }
    __nv_bfloat16 gains[count], shifts[count];
    if constexpr (!warp) {
#pragma unroll
        for(int j=0;j<count;++j) {
            const int i=lane+lanes*j;
            gains[j]=weight[i];
            shifts[j]=bias[i];
        }
    }
    __shared__ float2 parts[lanes];
    if constexpr (!warp) {
        static_assert(lanes==256);
        parts[lane]=make_float2(local.mean,local.m2);
        __syncthreads();
    }
    if(lane<32) {
        if constexpr(!warp){
            // Lane i owns the eight moments at i + 32*w. Finish the
            // 128, 64 and 32 merges with registers in the same tree.
        float2 roots[4];
#pragma unroll
        for(int p=0;p<4;++p) {
            const float2 a=parts[lane+32*p], b=parts[lane+32*p+128];
            const float delta=b.x-a.x;
            roots[p]=make_float2(a.x+delta*.5f,a.y+b.y+delta*delta*(float(D)/512.f));
        }
#pragma unroll
        for(int step=2;step>0;step>>=1){
#pragma unroll
            for(int p=0;p<step;++p) {
                const auto b=roots[p+step];
                const float delta=b.x-roots[p].x;
                roots[p].x+=delta*.5f;
                roots[p].y=roots[p].y+b.y+delta*delta*(float(D)/float(128*step));
            }
        }
        local.mean=roots[0].x;
        local.m2=roots[0].y;
        }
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
                __float2bfloat16_rn(v * __bfloat162float(gains[j]) + __bfloat162float(shifts[j]));
        }
    }
}



template<int Block,int Values>
__global__ void layer_norm_affine_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
 const __nv_bfloat16* bias, __nv_bfloat16* out,int d,float eps){
    layer_norm_bounded_row<Block,Values,true>(x,weight,out,d,eps,bias);
}
void run(int d,int n,int op,int near){
 int size=d*n;
 Buf<bf> x(size+8),p(size),y(size+8),w(d),z(d),b(d);
 for(auto t:{&x,&p,&w,&z,&b})t->fillbf();
 if(near)for(int j=0;j<size;++j)x.cpu[j]=bf(4.f+(j%17==0?0.03125f:0.f));
 x.put();auto in=x.cpu;
 float eps=1.e-6f;
 vector<bf> rc,ry;
 Jobs jobs;
 if(op==0){
   jobs={{"stock",[&]{layer_norm_kernel<256><<<n,256,0,ST>>>(x.d,w.d,z.d,y.d,d,n,eps);}},
   {"bounded",[&]{
    if(d<=1024)layer_norm_affine_kernel<256,4><<<n,256,0,ST>>>(x.d,w.d,z.d,y.d,d,eps);
    else if(d<=2048)layer_norm_affine_kernel<256,8><<<n,256,0,ST>>>(x.d,w.d,z.d,y.d,d,eps);
    else if(d<=4096)layer_norm_affine_kernel<256,16><<<n,256,0,ST>>>(x.d,w.d,z.d,y.d,d,eps);
    else layer_norm_affine_kernel<256,32><<<n,256,0,ST>>>(x.d,w.d,z.d,y.d,d,eps);
    }}};
 } else {
    auto add=[&]<int D>(){
      jobs.emplace_back("stock",[&]{bias_residual_layer_norm_kernel<D,256><<<n,256,0,ST>>>(x.d,p.d,b.d,w.d,z.d,eps,y.d,n);});
      jobs.emplace_back("early",[&]{early<D,256><<<n,256,0,ST>>>(x.d,p.d,b.d,w.d,z.d,eps,y.d,n);});
      jobs.emplace_back("roots",[&]{late<D,256><<<n,256,0,ST>>>(x.d,p.d,b.d,w.d,z.d,eps,y.d,n);});
    };
    if(d==768)add.operator()<768>();else add.operator()<1024>();
 }
 auto verify=[&]{
    x.get();y.get();
    if(rc.empty()){rc=x.cpu;ry=y.cpu;}
    EQ(memcmp(rc.data(),x.cpu.data(),2*(size+8))==0,0);
    EQ(memcmp(ry.data(),y.cpu.data(),2*(size+8))==0,1);
    for(int j=size;j<size+8;++j){EQ(float(x.cpu[j])==float(in[j]),j);EQ(memcmp(&y.cpu[j],"\301\301",2)==0,j);}
    for(int i=0;i<n;++i){
        double m=0,t=0;
        for(int l=0;l<d;++l){
            int j=i*d+l;
            bf v=op?bf(float(in[j])+float(bf(float(p.cpu[j])+float(b.cpu[l])))):in[j];
            EQ(float(v)==float(x.cpu[j]),j);
            double diff=float(v)-m;
            m+=diff/(l+1);
            t+=diff*(float(v)-m);
        }
        for(int l=0;l<d;++l){
            int j=i*d+l;
            double v=(float(x.cpu[j])-m)/sqrt(t/d+eps)*float(w.cpu[l])+float(z.cpu[l]);
            EQ(abs(float(y.cpu[j])-v)<=0.005*abs(v)+0.002,j);
        }
    }
 };
 // Keep X invariant during timing of the in-place residual path. All arms
 // see exact zero updates in replay after correctness on nonzero branches.
 auto key=to_string(d)+"-"+to_string(n)+"-"+to_string(near);
 if(op){
    for(auto&job:jobs){x.cpu=in;x.put();y.clear();job.second();finish();verify();}
    p.clear(0);b.clear(0);finish();x.cpu=in;x.put();
 }
 bench(op?"vision":"affine",key,jobs,[&]{x.cpu=in;x.put();y.clear();},[&]{if(!op)verify();},n*d>500000?4:16,4);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int n:{1,5,16,85,257,513,1536,4096}) for(int d:{128,256,384,512,640,768,896,1024,1280,1408,1536,1664,1792,1920,2048}) {
   if(n>1024&&d>2048)continue;
   run(d,n,0,0);if(n==16)run(d,n,0,1);
   if(d==768||d==1024)run(d,n,1,0);
 }
}
