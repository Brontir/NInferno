#pragma once

#include "core/per_device.h"
#include "core/device.h"
#include "ops/softmax_attention/dense/causal_cache/int8/grouped_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/tiled_mma.cuh"
#include "ops/softmax_attention/common/causal_merge.cuh"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace ninferno::ops::detail {

template <class G, class S, bool MultiBatch, bool Masked, bool Writable, class Input,
          bool ParallelQueries = false, bool Sides = false>
void launch_int8_kv_grouped_mma(const CausalAttentionOperands& p, Int8KvCacheView<Writable> cache,
                                Input input, CausalKvPartition partition, CausalPartialView partial,
                                cudaStream_t stream) {
    static_assert(Writable == Input::writes_cache);
    static_assert(!Sides || (MultiBatch && Masked && ParallelQueries && !Input::writes_cache));
    validate_quantized_causal_operands<G>(p, cache);
    if ((!ParallelQueries && p.width != S::kTokenTile) || (!Sides && MultiBatch != (p.batch > 1)) ||
        Sides != (p.places != nullptr) || (Sides && partition.aligned) ||
        Masked != (cache.valid_columns != nullptr) || partition.capacity < 1 ||
        partition.target > CausalKvPartition::kMaxSplits || partition.target < 1 ||
        partition.key_shift < 6 || partition.key_shift > 14 ||
        partition.capacity != partition.capacity_for(p.visible_capacity) || !partial.acc ||
        !partial.maximum || !partial.sum)
        throw std::invalid_argument("INT8 grouped attention: invalid schedule/partials");
    if constexpr (Input::writes_cache)
        if (!input.k || !input.v) throw std::invalid_argument("INT8 append requires K/V");
    const auto launch = [&]<bool Aligned>() {
        static constexpr auto kernel = int8_kv_grouped_mma_kernel<G, S, MultiBatch, Masked, Input,
                                                                  ParallelQueries, Aligned, Sides>;
        constexpr int bytes = S::kDynamicArena ? S::kArenaBytes : 0;
        if constexpr (S::kDynamicArena) {
            static ::ninferno::PerDevice<bool> status;
            ::ninferno::allow_dynamic_smem(status, kernel, bytes);
        }
        const dim3 grid(G::KVHeads * (ParallelQueries ? div_up(p.width, S::kTokenTile) : 1),
                        partition.capacity, p.batch);
        kernel<<<grid, S::kThreads, bytes, stream>>>(
            p.q, input, p.positions, cache.keys, cache.values, cache.key_scales, cache.value_scales,
            cache.tables, cache.valid_columns, cache.table_rows, cache.table_stride, p.width,
            p.visible_capacity, partition, p.scale, partial.acc, partial.maximum, partial.sum,
            p.places);
        CUDA_CHECK(cudaGetLastError());
    };
    // The invariant route profile launches the parallel tiles over the cache only
    // (CausalKvPartition::aligned_to_positions); only those instances are built aligned.
    if constexpr (ParallelQueries && !Input::writes_cache && !Sides) {
        if (partition.aligned) return launch.template operator()<true>();
    } else {
        if (partition.aligned)
            throw std::invalid_argument(
                "INT8 grouped attention: aligned splits need the parallel tiles");
    }
    launch.template operator()<false>();
}

template <class G, class S>
void launch_int8_kv_tiled_mma(const CausalAttentionOperands& p, Int8KvReadView cache,
                              cudaStream_t stream) {
    validate_quantized_causal_operands<G>(p, cache);
    if (p.batch != 1)
        throw std::invalid_argument("INT8 tiled attention requires a complete single query row");
    const auto invoke = [&]<class Metadata>(Metadata metadata) {
        static constexpr auto kernel = int8_kv_tiled_mma_kernel<G, S, Metadata>;
        static ::ninferno::PerDevice<bool> status;
        ::ninferno::allow_dynamic_smem(status, kernel, S::kSharedBytes);
        const dim3 grid(div_up(p.width, S::kQueryRows), G::QHeads);
        kernel<<<grid, S::kThreads, S::kSharedBytes, stream>>>(
            p.q, cache.keys, cache.values, cache.key_scales, cache.value_scales, metadata,
            p.positions, p.scale, p.out, p.width);
        CUDA_CHECK(cudaGetLastError());
    };
    if (!cache.table_rows)
        invoke(PagedKVDirectMetadata{cache.tables});
    else if (cache.valid_columns)
        invoke(PagedKVBatchMetadata<true>{cache.tables, cache.valid_columns, cache.table_rows,
                                          cache.table_stride});
    else
        invoke(PagedKVBatchMetadata<false>{cache.tables, nullptr, cache.table_rows,
                                           cache.table_stride});
}

} // namespace ninferno::ops::detail
