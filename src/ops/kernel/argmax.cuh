#pragma once

// Implements: include/ninferno/ops/argmax.h
// Match: contiguous BF16 [physical_rows,C], valid_rows <= physical_rows.
// One CTA reduces a tile. With several tiles an atomic winner selects the exact
// value/lower-id maximum per column.

#include "ops/common/score_id_order.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops {

// Keep the number of contenders per output independent of the number of columns.
inline constexpr int kArgmaxBlock = 512;

// NaN ranks as -inf (rank_score), so every route selects the same id of a row with NaN logits.
__device__ __forceinline__ bool argmax_better(float value, std::int32_t index, float best_value,
                                              std::int32_t best_index) {
    value      = rank_score(value);
    best_value = rank_score(best_value);
    return value > best_value || (value == best_value && index < best_index);
}

// A ranked BF16 is distinguished by the high half alone: float conversion appends 16 zeros,
// and the order transform inverts them only for negative values. Even -inf beats the sentinel.
__device__ __forceinline__ unsigned argmax_score(__nv_bfloat16 value) {
    return ordered_score_bits(__bfloat162float(value)) & 0xffff0000U;
}

__device__ __forceinline__ unsigned argmax_warp_max(unsigned key) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(0xffffffffU, key);
#else
    for (int offset = 16; offset > 0; offset >>= 1)
        key = max(key, __shfl_down_sync(0xffffffffU, key, offset));
    return key;
#endif
}

__device__ __forceinline__ unsigned argmax_block_max(unsigned key) {
    __shared__ unsigned winners[kArgmaxBlock / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    key            = argmax_warp_max(key);
    if (lane == 0) winners[warp] = key;
    __syncthreads();
    if (warp != 0) return 0;
    return argmax_warp_max(lane < kArgmaxBlock / 32 ? winners[lane] : 0U);
}

__launch_bounds__(kArgmaxBlock) __global__
    void argmax_kernel(const __nv_bfloat16* logits, std::int32_t* out, std::int32_t valid_rows,
                       std::int32_t physical_rows) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;

    float best_value        = __bfloat162float(logits[base]);
    std::int32_t best_index = 0;
    for (std::int32_t v = static_cast<std::int32_t>(threadIdx.x); v < valid_rows; v += blockDim.x) {
        const float value = __bfloat162float(logits[base + v]);
        if (argmax_better(value, v, best_value, best_index)) {
            best_value = value;
            best_index = v;
        }
    }

    __shared__ float values[kArgmaxBlock];
    __shared__ std::int32_t indices[kArgmaxBlock];
    values[threadIdx.x]  = best_value;
    indices[threadIdx.x] = best_index;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            const float other_value        = values[threadIdx.x + stride];
            const std::int32_t other_index = indices[threadIdx.x + stride];
            if (argmax_better(other_value, other_index, values[threadIdx.x],
                              indices[threadIdx.x])) {
                values[threadIdx.x]  = other_value;
                indices[threadIdx.x] = other_index;
            }
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) { out[t] = indices[0]; }
}

__launch_bounds__(kArgmaxBlock) __global__
    void argmax_tiled_atomic_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                                    std::int32_t valid_rows, std::int32_t physical_rows) {
    const std::int32_t t          = static_cast<std::int32_t>(blockIdx.y);
    const std::int64_t base       = static_cast<std::int64_t>(t) * physical_rows;
    const std::int32_t tile_start = static_cast<std::int32_t>(blockIdx.x) * kArgmaxBlock;

    // Inside a tile, an inverted offset in the low half breaks ties by the lowest id.
    static_assert(kArgmaxBlock <= 65536);
    const std::int32_t v = tile_start + threadIdx.x;
    const unsigned key   = argmax_block_max(
        v < valid_rows ? argmax_score(logits[base + v]) | (0xffffU - threadIdx.x) : 0U);
    if (threadIdx.x != 0 || key == 0) return;
    const unsigned best_score     = key & 0xffff0000U;
    const std::int32_t best_index = tile_start + static_cast<int>(~key & 0xffffU);

    // The cell is not cleared before the launch. What it holds is one more candidate when it is a
    // row of this head (the winner is the same: no row beats its own tile's) and none when it is
    // not (an id of another head, the bytes of a fresh buffer): the first winner replaces it.
    int current = out[t];
    while (true) {
        if (current >= 0 && current < valid_rows) {
            const unsigned score = argmax_score(logits[base + current]);
            if (score > best_score || (score == best_score && current <= best_index)) break;
        }
        const int observed = atomicCAS(reinterpret_cast<int*>(out + t), current, best_index);
        if (observed == current) { break; }
        current = observed;
    }
}

} // namespace ninferno::ops
