#pragma once

// Implements: include/ninferno/ops/argmax.h
// Match: contiguous BF16 [physical_rows,C], valid_rows <= physical_rows.
// One CTA reduces a tile. With several tiles an atomic winner selects the exact
// value/lower-id maximum per column.

#include "ops/common/score_id_order.cuh"
#include "ninferno/ops/sampling.h"

#include <cuda/atomic>
#include <cuda_bf16.h>
#include <cstdint>
#include <type_traits>

namespace ninferno::ops {

// Default tile width for small grids and columns without vector alignment.
inline constexpr int kArgmaxBlock = 512;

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

template <int Threads>
__device__ __forceinline__ unsigned argmax_block_max(unsigned key) {
    __shared__ unsigned winners[Threads / 32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    key            = argmax_warp_max(key);
    if (lane == 0) winners[warp] = key;
    __syncthreads();
    if (warp != 0) return 0;
    return argmax_warp_max(lane < Threads / 32 ? winners[lane] : 0U);
}

__launch_bounds__(kArgmaxBlock) __global__
    void argmax_kernel(const __nv_bfloat16* logits, std::int32_t* out, std::int32_t valid_rows,
                       std::int32_t physical_rows) {
    const std::int32_t t    = static_cast<std::int32_t>(blockIdx.x);
    const std::int64_t base = static_cast<std::int64_t>(t) * physical_rows;

    const auto row = static_cast<std::int32_t>(threadIdx.x);
    const auto key = argmax_block_max<kArgmaxBlock>(
        row < valid_rows ? argmax_score(logits[base + row]) | (0xffffU - row) : 0U);
    if (threadIdx.x == 0) out[t] = static_cast<std::int32_t>(~key & 0xffffU);
}

template <int Items>
struct alignas(Items > 8 ? 16 : 2 * Items) ArgmaxPack {
    __nv_bfloat16 values[Items];
};

template <int Items, bool Striped = false, int Tile = kArgmaxBlock, bool Verify = false,
          class Request = SamplingConfig>
__launch_bounds__(Tile / Items) __global__
    void argmax_tiled_atomic_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                                    std::int32_t valid_rows, std::int32_t physical_rows,
                                    const Request* cfg = nullptr) {
    if constexpr (Verify) {
        // A prepared request supplies the number of unadjusted raw
        // ids acceptance may read. It can change on each replay.
        if constexpr (std::is_same_v<Request, std::int32_t>) {
            if (static_cast<int>(blockIdx.y) >= __ldg(cfg + blockIdx.z)) return;
        } else {
            if (__ldg(&cfg[blockIdx.z].temperature) > 0.0F) return;
        }
    }
    const std::int32_t t          = Verify ? blockIdx.z * gridDim.y + blockIdx.y : blockIdx.y;
    const std::int64_t base       = static_cast<std::int64_t>(t) * physical_rows;
    const std::int32_t tile_start = static_cast<std::int32_t>(blockIdx.x) * Tile;

    // Issue the incumbent load before reducing the tile. A newer winner
    // either already beats this tile or is observed by compare_exchange.
    cuda::atomic_ref<int, cuda::thread_scope_device> winner(out[t]);
    int current = threadIdx.x == 0 ? winner.load(cuda::memory_order_relaxed) : 0;

    // Inside a tile, an inverted offset in the low half breaks ties by the lowest id.
    static_assert(Tile <= 65536);
    const int offset = Items * threadIdx.x;
    const int v      = tile_start + offset;
    unsigned packed  = 0;
    if constexpr (Striped) {
        // Adjacent lanes read adjacent BF16 elements in each round. The
        // physical column stride and start address need no vector alignment.
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            const int pos = threadIdx.x + i * (Tile / Items);
            if (tile_start + pos < valid_rows) {
                packed =
                    max(packed, argmax_score(logits[base + tile_start + pos]) | (0xffffU - pos));
            }
        }
    } else if (v + (Items - 1) < valid_rows) {
        const auto pack = *reinterpret_cast<const ArgmaxPack<Items>*>(logits + base + v);
#pragma unroll
        for (int i = 0; i < Items; ++i) {
            packed = max(packed, argmax_score(pack.values[i]) | (0xffffU - offset - i));
        }
    } else {
#pragma unroll
        for (int i = 0; i < Items - 1; ++i) {
            if (v + i < valid_rows)
                packed = max(packed, argmax_score(logits[base + v + i]) | (0xffffU - offset - i));
        }
    }
    const unsigned key = argmax_block_max<Tile / Items>(packed);
    if (threadIdx.x != 0 || key == 0) return;
    const unsigned best_score     = key & 0xffff0000U;
    const std::int32_t best_index = tile_start + static_cast<int>(~key & 0xffffU);

    // The cell is not cleared before the launch. What it holds is one more candidate when it is a
    // row of this head (the winner is the same: no row beats its own tile's) and none when it is
    // not (an id of another head, the bytes of a fresh buffer): the first winner replaces it.
    while (true) {
        if (current >= 0 && current < valid_rows) {
            const unsigned score = argmax_score(logits[base + current]);
            if (score > best_score || (score == best_score && current <= best_index)) break;
        }
        if (winner.compare_exchange_weak(current, best_index, cuda::memory_order_relaxed)) break;
    }
}

// The map can be nonmonotone. Rank the original head rows and
// convert only the final winner, once no other block needs its index.
template <int Threads>
__launch_bounds__(Threads) __global__
    void argmax_mapped_kernel(const __nv_bfloat16* logits, std::int32_t* out,
                              const std::int32_t* id_map, std::int32_t count, std::int32_t stride) {
    constexpr int width = 8;
    const int column    = blockIdx.x;
    const auto* src     = logits + static_cast<std::int64_t>(column) * stride;
    unsigned best       = 0;
    const int row       = threadIdx.x * width;
    if (row < count) {
        const auto pack = *reinterpret_cast<const ArgmaxPack<width>*>(src + row);
#pragma unroll
        for (int i = 0; i < width; i++)
            best = max(best, argmax_score(pack.values[i]) | (0xffffu - row - i));
    }
    const auto key = argmax_block_max<Threads>(best);
    if (threadIdx.x == 0) out[column] = id_map[(~key) & 0xffffu];
}

} // namespace ninferno::ops
