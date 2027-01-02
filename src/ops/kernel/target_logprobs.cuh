#pragma once

// Implements: include/ninferno/ops/target_logprobs.h
// Match: contiguous BF16 [physical_rows,C], I32 [C], and FP32 [C].
// Algorithm assumptions: one 256-thread CTA performs a single-pass online logsumexp per column.

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninferno::ops {

inline constexpr int kTargetLogprobsBlock = 256;

template <int BlockSize>
__device__ __forceinline__ float target_logprobs_block_max(float value) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int kWarps = BlockSize / kWarpSize;
    __shared__ float warp_maxima[kWarps];
    __shared__ float result;

    const int lane = static_cast<int>(threadIdx.x) & (kWarpSize - 1);
    const int warp = static_cast<int>(threadIdx.x) / kWarpSize;
    value          = warp_max(value);
    if (lane == 0) { warp_maxima[warp] = value; }
    __syncthreads();

    if (warp == 0) {
        value = lane < kWarps ? warp_maxima[lane] : -CUDART_INF_F;
        value = warp_max(value);
        if (lane == 0) { result = value; }
    }
    __syncthreads();
    return result;
}

template <int BlockSize, bool Given = false>
__launch_bounds__(BlockSize) __global__
    void target_logprobs_kernel(const __nv_bfloat16* logits, const std::int32_t* target_ids,
                                float* output, std::int32_t valid_rows, std::int32_t physical_rows,
                                const std::int32_t* ids = nullptr, float* detail = nullptr,
                                int k = 0) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base   = static_cast<std::int64_t>(column) * physical_rows;

    float local_max = -CUDART_INF_F;
    float local_sum = 0.0f;
    // Requires finite logits (see target_logprobs.h): -inf before any finite value in a
    // thread's subsequence NaN-poisons local_sum through expf(-inf - -inf).
    // Load eight independent rounds. Form their prefix maxima ahead of
    // the serial sum, retaining the original lane, update and reduction order.
    constexpr int width = 8;
    unsigned row        = threadIdx.x;
    for (; row + (width - 1) * BlockSize < static_cast<unsigned>(valid_rows);
         row += width * BlockSize) {
        float values[width], maxima[width];
#pragma unroll
        for (int j = 0; j < width; ++j) {
            values[j] = __bfloat162float(logits[base + row + j * BlockSize]);
            maxima[j] = fmaxf(j == 0 ? local_max : maxima[j - 1], values[j]);
        }
#pragma unroll
        for (int j = 0; j < width; ++j) {
            // On a rising maximum the contribution is exp(0) = 1. Otherwise
            // the scale is 1. Use just the nontrivial exponential and preserve
            // the two rounding steps of the existing finite-logit recurrence.
            const float weight = expf(-fabsf(values[j] - local_max));
            const bool rises   = maxima[j] > local_max;
            if (rises) local_sum = __fmul_rn(local_sum, weight);
            local_sum += rises ? 1.0F : weight;
            local_max = maxima[j];
        }
    }
    for (; row < static_cast<unsigned>(valid_rows); row += BlockSize) {
        const float value   = __bfloat162float(logits[base + row]);
        const float new_max = fmaxf(local_max, value);
        if (new_max > local_max) {
            local_sum *= expf(local_max - new_max);
        }
        local_max = new_max;
        local_sum += expf(value - local_max);
    }
    const float maximum = target_logprobs_block_max<BlockSize>(local_max);

    local_sum *= expf(local_max - maximum);
    __shared__ float warp_sums[BlockSize / kWarpSize];
    const float sum = block_reduce_sum<BlockSize>(local_sum, warp_sums);
    if (threadIdx.x == 0) {
        const float target = __bfloat162float(logits[base + target_ids[column]]);
        output[column]     = target - maximum - logf(sum);
    }
    if constexpr (Given) {
        // Lane zero of the down-shuffle and xor trees adds the same
        // terms in the same order within each warp. Across warps, gather
        // uses a serial sum and subtracts a precomputed log normalizer.
        // Match it even when its last bit differs from the target.
        if (threadIdx.x < static_cast<unsigned>(k)) {
            float total = 0.0F;
#pragma unroll
            for (int w = 0; w < BlockSize / kWarpSize; ++w) total += warp_sums[w];
            const float lse   = maximum + logf(total);
            const auto offset = static_cast<std::int64_t>(column) * k + threadIdx.x;
            const int id      = ids[offset];
            detail[offset] = id >= 0 && id < valid_rows ? __bfloat162float(logits[base + id]) - lse
                                                        : -CUDART_INF_F;
        }
    }
}

} // namespace ninferno::ops
