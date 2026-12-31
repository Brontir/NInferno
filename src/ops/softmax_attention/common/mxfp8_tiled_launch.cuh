#pragma once

#include "core/per_device.h"
#include "core/device.h"
#include "ops/softmax_attention/common/mxfp8_tiled_mma.cuh"
#include "ops/softmax_attention/common/mxfp8_tiled_plan.h"
#include <stdexcept>

namespace ninferno::ops::detail {

template <class G, class S, class Values, class View, bool KeyMask = false>
void launch_mxfp8_kv_tiled_mma(const CausalAttentionOperands& p, View cache,
                               CausalKvPartition partition, CausalPartialView partial,
                               cudaStream_t stream, CausalKeyBlockMask key_mask = {}) {
    validate_quantized_causal_operands<G>(p, cache);
    if (p.batch != 1 || partition.aligned || partition.target < 1 ||
        partition.target > kMxfp8TiledMaxSplits ||
        partition.capacity != partition.active(p.visible_capacity) || !partial.acc ||
        !partial.maximum || !partial.sum)
        throw std::invalid_argument("MXFP8 tiled attention: invalid batch or partial storage");
    const auto invoke = [&]<class Metadata>(Metadata metadata) {
        static constexpr auto kernel = mxfp8_kv_tiled_mma_kernel<G, S, Values, Metadata, KeyMask>;
        static ::ninferno::PerDevice<bool> status;
        ::ninferno::allow_dynamic_smem(status, kernel, S::kSharedBytes);
        const int tiles = div_up(p.width, S::kQueryRows);
        const dim3 grid = kFullPageK8V4<S, Values, KeyMask>
                              ? dim3(G::QHeads, partition.capacity, tiles)
                              : dim3(tiles, G::QHeads, partition.capacity);
        kernel<<<grid, S::kThreads, S::kSharedBytes, stream>>>(
            p.q, cache.keys, cache.values, cache.key_scales, cache.value_scales, metadata,
            p.positions, p.scale, p.width, partition, partial, key_mask);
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
