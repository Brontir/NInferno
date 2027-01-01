#pragma once

#include "ops/common/score_id_order.cuh"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cub/warp/warp_merge_sort.cuh>

#include "ops/common/top16.cuh"

#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail {

// For three token fragments keep a list in each half warp instead of
// sharing it across the block. The space saved lets two weight tiles
// coexist with the activations. One half warp owns the same column(s)
// across all eight row tiles. Keys retain all score and ID bits.
template <int Capacity, int Warps>
struct RunningTopK {
    static constexpr int kLists = (Capacity + 2 * Warps - 1) / (2 * Warps);
    std::uint64_t keys[kLists]{};

    template <int TileColumns>
    __device__ __forceinline__ void consume(const float* scores, int base, int valid, int columns) {
        const int lane = threadIdx.x & 15;
        const int row  = base + lane;
#pragma unroll
        for (int i = 0; i < kLists; ++i) {
            const int col = (threadIdx.x >> 4) + 2 * Warps * i;
            if (col < columns) {
                auto v = row < valid ? score_id_order_key(scores[lane * TileColumns + col], row)
                                     : std::uint64_t(0);
                // The carried list is descending. Only sort the fresh half.
                auto a  = top16::sort<true>(v);
                keys[i] = top16::finish(a > keys[i] ? a : keys[i]);
            }
        }
        __syncthreads();
    }

    __device__ __forceinline__ void publish(std::uint64_t* out, int groups, int columns) const {
#pragma unroll
        for (int i = 0; i < kLists; ++i) {
            const int col = (threadIdx.x >> 4) + 2 * Warps * i;
            if (col < columns)
                out[(col * groups + blockIdx.x) * kLinearTopK + (threadIdx.x & 15)] = keys[i];
        }
    }
};

struct UnusedTopKStorage {};

using LinearTopKPairSort = cub::WarpMergeSort<std::uint64_t, 1, 32>;

template <int Capacity, int Warps>
struct GroupedKSplitTopKStorage {
    std::uint64_t top_keys[Capacity][kLinearTopK];
    typename LinearTopKPairSort::TempStorage sort[Warps];
};

template <int Capacity, int Warps>
__device__ __forceinline__ void
grouped_ksplit_topk_initialize(GroupedKSplitTopKStorage<Capacity, Warps>& storage) {
    const int tid = static_cast<int>(threadIdx.x);
    for (int p = tid; p < Capacity * kLinearTopK; p += blockDim.x) {
        storage.top_keys[p / kLinearTopK][p % kLinearTopK] = 0;
    }
    __syncthreads();
}

template <int Capacity, int TileColumns, int Warps>
__device__ __forceinline__ void
grouped_ksplit_topk_consume(const float* scores,
                            GroupedKSplitTopKStorage<Capacity, Warps>& storage,
                            std::int32_t row_begin, std::int32_t valid_rows, int columns) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int column = warp; column < columns; column += Warps) {
        std::uint64_t key[1] = {0};
        if (lane < kLinearTopK) {
            const int row = row_begin + lane;
            if (row < valid_rows) {
                key[0] = score_id_order_key(scores[lane * TileColumns + column], row);
            }
        } else {
            key[0] = storage.top_keys[column][lane - kLinearTopK];
        }
        LinearTopKPairSort(storage.sort[warp]).Sort(key, ScoreIdOrderGreater{});
        if (lane < kLinearTopK) { storage.top_keys[column][lane] = key[0]; }
    }
    __syncthreads();
}

template <int Capacity, int Warps>
__device__ __forceinline__ void
grouped_ksplit_topk_publish(const GroupedKSplitTopKStorage<Capacity, Warps>& storage,
                            std::uint64_t* partial_keys, std::int32_t producer_groups, int columns) {
    const int tid   = static_cast<int>(threadIdx.x);
    const int group = static_cast<int>(blockIdx.x);
    for (int p = tid; p < columns * kLinearTopK; p += blockDim.x) {
        const int column = p / kLinearTopK;
        const int rank   = p - column * kLinearTopK;
        const std::int64_t destination =
            (static_cast<std::int64_t>(column) * producer_groups + group) * kLinearTopK + rank;
        partial_keys[destination] = storage.top_keys[column][rank];
    }
}

} // namespace ninferno::ops::detail
