#pragma once

// The launches of the INT8 prompt kernel (int8/prompt_fast.cuh), sm_80 and later.

#include "core/device.h"
#include "core/per_device.h"
#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_layout.h"

#include <algorithm>
#include <optional>
#include <stdexcept>

namespace ninferno::ops::detail {

// One row's call. Its rows' blocks run in turn or side by side (int8_prompt_parallel_blocks), with
// the same bytes; `workspace` holds the rows' state or the blocks' partials between them
// (int8_prompt_workspace_bytes). A key mask runs its keys as one block and takes no workspace.
template <class G, bool KeyMask = false>
void launch_int8_kv_prompt_fast(const CausalAttentionOperands& p, Int8KvReadView cache,
                                int multiprocessors, WorkspaceArena* workspace, cudaStream_t stream,
                                CausalKeyBlockMask key_mask = {}) {
    validate_quantized_causal_operands<G>(p, cache);
    if (p.batch != 1)
        throw std::invalid_argument("INT8 prompt attention requires a complete single query row");
    static_assert(kInt8PromptCtaRows == Int8PromptFastShape<8>::kQueryRows &&
                  kInt8PromptParallelRows == Int8PromptFastShape<4, true>::kQueryRows &&
                  kInt8PromptTileKeys == kInt8PromptFastBc);
    const auto invoke = [&]<int Warps, bool Parallel, class Metadata>(
                            Metadata metadata, dim3 grid, int narrow_slots,
                            const Int8PromptBlocks& blocks) {
        using Shape = Int8PromptFastShape<Warps, Parallel>;
        static constexpr auto kernel =
            int8_kv_prompt_fast_kernel<G, Metadata, Warps, KeyMask, Parallel>;
        static ::ninferno::PerDevice<bool> status;
        ::ninferno::allow_dynamic_smem(status, kernel, Shape::kSharedBytes);
        kernel<<<grid, Shape::kThreads, Shape::kSharedBytes, stream>>>(
            p.q, cache.keys, cache.values, cache.key_scales, cache.value_scales, metadata,
            p.positions, p.scale, p.out, p.width, narrow_slots, blocks, key_mask);
        CUDA_CHECK(cudaGetLastError());
    };
    Int8PromptBlocks blocks;
    std::optional<WorkspaceArena::Scope> scope;
    if constexpr (!KeyMask) {
        const int count = blocks.cuts.count(p.visible_capacity, G::KVHeads);
        DeviceSpan scratch;
        if (count > 1) {
            scope.emplace(workspace->scope());
            scratch = workspace->alloc_bytes(
                std::min(int8_prompt_workspace_bytes(G::QHeads, G::KVHeads, p.width,
                                                     p.visible_capacity, multiprocessors),
                         workspace->capacity() - workspace->used()));
        }
        const int at_once =
            int8_prompt_parallel_blocks(G::QHeads, G::KVHeads, p.width, p.visible_capacity,
                                        multiprocessors, scratch.bytes);
        if (at_once > 0) {
            // The rows' state between two launches is a partial after theirs.
            if (count > 1) {
                WorkspaceArena partials(scratch);
                blocks.partial = allocate_causal_partials(partials, G::QHeads, p.width,
                                                          at_once + (at_once < count ? 1 : 0), 1)
                                     .view();
            }
            const Int8PromptMetadata metadata{cache.tables, cache.valid_columns, cache.table_rows,
                                              cache.table_stride};
            const int ctas = int8_prompt_parallel_ctas(G::QHeads, G::KVHeads, p.width);
            for (; blocks.first < count; blocks.first += at_once) {
                const int part = std::min(at_once, count - blocks.first);
                invoke.template operator()<4, true>(metadata, dim3(ctas, G::KVHeads, part), 0,
                                                    blocks);
                if (count == 1) continue;
                int8_prompt_block_merge_kernel<G>
                    <<<div_up(p.width * G::QHeads, 8), 256, 0, stream>>>(
                        blocks.partial, metadata, p.width, part, at_once, blocks.first == 0,
                        blocks.first + part == count, p.scale, p.out);
                CUDA_CHECK(cudaGetLastError());
            }
            return;
        }
        if (count > 1) {
            if (scratch.bytes < int8_prompt_state_bytes(G::QHeads, p.width))
                throw std::invalid_argument("INT8 prompt attention: the workspace holds no block");
            blocks.state = static_cast<uint4*>(scratch.data);
        }
    }
    const auto layout = int8_prompt_fast_layout(p.width, G::QHeads, multiprocessors);
    const auto sweep  = [&]<int Warps>(auto metadata) {
        // Four-warp CTAs never split: their 64 rows are already the half height.
        constexpr int kRows    = Int8PromptFastShape<Warps>::kQueryRows;
        const int narrow_slots = Warps == 8 ? layout.narrow_slots : 0;
        const int slots =
            narrow_slots + div_up(std::max(p.width - narrow_slots * kRows / 2, 0), kRows);
        invoke.template operator()<Warps, false>(metadata, dim3(slots, G::QHeads), narrow_slots,
                                                 blocks);
    };
    const auto shaped = [&](auto metadata) {
        if (layout.narrow)
            sweep.template operator()<4>(metadata);
        else
            sweep.template operator()<8>(metadata);
    };
    if (!cache.table_rows)
        shaped(PagedKVDirectMetadata{cache.tables});
    else if (cache.valid_columns)
        shaped(PagedKVBatchMetadata<true>{cache.tables, cache.valid_columns, cache.table_rows,
                                          cache.table_stride});
    else
        shaped(PagedKVBatchMetadata<false>{cache.tables, nullptr, cache.table_rows,
                                           cache.table_stride});
}

} // namespace ninferno::ops::detail
