#pragma once

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

inline constexpr float kRmsnormPackTailEps = 1.0e-6F;

// kRows: the target width, 5120 (Qwen3.8 27B) or 2048 (Qwen4-35B-A3B, Qwen3.6-35B-A3B).
template <int kBlock, int kRows>
__device__ __forceinline__ float rmsnorm_pack_tail_inverse(float local_sum, float* warp_sums,
                                                           float* inverse) {
    constexpr int kWarps = kBlock / kWarpSize;
    const int lane       = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp       = static_cast<int>(threadIdx.x) / kWarpSize;

    local_sum = warp_reduce_sum(local_sum);
    if (lane == 0) { warp_sums[warp] = local_sum; }
    __syncthreads();
    if (warp == 0) {
        float block_sum = lane < kWarps ? warp_sums[lane] : 0.0F;
        block_sum       = warp_reduce_sum(block_sum);
        if (lane == 0) { *inverse = rsqrtf(block_sum * (1.0F / kRows) + kRmsnormPackTailEps); }
    }
    __syncthreads();
    return *inverse;
}

// Grid x selects a mask column, grid y its request. Anchor columns are never read.
template <int kBlock, int kRows>
__global__ __launch_bounds__(kBlock) void rmsnorm_pack_tail_kernel(
    const __nv_bfloat162* __restrict__ input, const __nv_bfloat162* __restrict__ weight,
    __nv_bfloat162* __restrict__ output, int width) {
    constexpr int kRmsnormPackTailPairsPerRow = kRows / 2;
    constexpr int kPairsPerThread             = kRmsnormPackTailPairsPerRow / kBlock;
    static_assert(kRmsnormPackTailPairsPerRow % kBlock == 0);

    const int tail  = static_cast<int>(blockIdx.x);
    const int batch = static_cast<int>(blockIdx.y);
    const std::int64_t input_base =
        static_cast<std::int64_t>(batch * width + tail + 1) * kRmsnormPackTailPairsPerRow;
    const std::int64_t output_base =
        static_cast<std::int64_t>(batch * (width - 1) + tail) * kRmsnormPackTailPairsPerRow;

    __nv_bfloat162 values[kPairsPerThread];
    __nv_bfloat162 weights[kPairsPerThread];
    float local_sum = 0.0F;
#pragma unroll
    for (int item = 0; item < kPairsPerThread; ++item) {
        const int pair = static_cast<int>(threadIdx.x) + item * kBlock;
        values[item]   = input[input_base + pair];
        weights[item]  = weight[pair];
        const float2 x = __bfloat1622float2(values[item]);
        local_sum += x.x * x.x + x.y * x.y;
    }

    __shared__ float warp_sums[kBlock / kWarpSize];
    __shared__ float inverse;
    const float inv = rmsnorm_pack_tail_inverse<kBlock, kRows>(local_sum, warp_sums, &inverse);

#pragma unroll
    for (int item = 0; item < kPairsPerThread; ++item) {
        const int pair             = static_cast<int>(threadIdx.x) + item * kBlock;
        const float2 x             = __bfloat1622float2(values[item]);
        const float2 w             = __bfloat1622float2(weights[item]);
        output[output_base + pair] = __floats2bfloat162_rn(x.x * inv * w.x, x.y * inv * w.y);
    }
}

// Two adjacent pairs per thread for the 2048-wide tail. Each 16-lane
// group owns the same 32 pairs as one warp in the 512-thread kernel.
__global__
__launch_bounds__(256) void rmsnorm_pack_tail_2048(const __nv_bfloat162* __restrict__ input,
                                                   const __nv_bfloat162* __restrict__ weight,
                                                   __nv_bfloat162* __restrict__ output, int width) {
    struct alignas(8) Vector {
        __nv_bfloat162 pair[2];
    };

    const int tail = blockIdx.x, batch = blockIdx.y;
    const int src = (batch * width + tail + 1) * 1024;
    const int dst = (batch * (width - 1) + tail) * 1024;
    Vector values[2], weights[2];
    float sum[2] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int at = threadIdx.x * 2 + 512 * i;
        values[i]    = *reinterpret_cast<const Vector*>(input + src + at);
        weights[i]   = *reinterpret_cast<const Vector*>(weight + at);
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 x = __bfloat1622float2(values[i].pair[p]);
            sum[p] += x.x * x.x + x.y * x.y;
        }
    }

    // Offsets 16, 8, 4 and 2 become 8, 4, 2 and 1 on even and odd
    // pairs separately. The original last add combines their results.
    __shared__ float partial[16];
    const float even = warp_reduce_sum<16>(sum[0]);
    const float odd  = warp_reduce_sum<16>(sum[1]);
    if (threadIdx.x % 16 == 0) partial[threadIdx.x / 16] = even + odd;
    __syncthreads();

    // Repeat the same tree over the 16 partials in each group, so
    // no second barrier is needed to broadcast a shared inverse.
    const int lane    = threadIdx.x % 8;
    const float total = warp_sum<8>(partial[lane] + partial[lane + 8]);
    const float inv   = rsqrtf(total * (1.0F / 2048) + kRmsnormPackTailEps);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        Vector result;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 x = __bfloat1622float2(values[i].pair[p]);
            const float2 w = __bfloat1622float2(weights[i].pair[p]);
            result.pair[p] = __floats2bfloat162_rn(x.x * inv * w.x, x.y * inv * w.y);
        }
        *reinterpret_cast<Vector*>(output + dst + threadIdx.x * 2 + 512 * i) = result;
    }
}

} // namespace ninferno::ops
