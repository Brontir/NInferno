#pragma once

#include "ninferno/ops/attention_geometry.h"

#include "core/arena.h"
#include "core/cyclic_kv_cache.h"
#include "core/tensor.h"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops {

struct SlidingWindowAttentionExecutionEnvelope {
    std::uint32_t min_context = 0;
    std::uint32_t max_context = 0;
};

/**
 * Sliding-window grouped-query attention of a query block over a cyclic context, the block
 * symmetric (non-causal) or causal.
 *
 * The registered profiles are D=128, Hq=32, Hkv=8 (group 4; the Qwen, Gemma 4 and Muse drafters),
 * D=128, Hq=16, Hkv=2 (group 8; Qwen4-35B-A3B's DFlash2 drafter, BF16 context only) and D=64,
 * Hq=64, Hkv=8 (group 8; gpt-oss's drafter, whose full layers read their trained window, BF16
 * context only), window/cyclic capacity 2048 or 4096, scale=1/sqrt(D), T=1..16, and B=1..8.
 * q/out are contiguous BF16 [D,Hq,T,B], query_k/query_v are contiguous BF16 [D,Hkv,T,B],
 * positions is contiguous device I32 [T,B], and
 * valid_columns and lanes are contiguous device I32 [B]. Row b has V=valid_columns[b] live query
 * columns, positions[i,b]=L+i for i<V, and lanes[b] selects its cyclic-cache lane. Columns i>=V
 * are an inert physical tail and produce exact BF16 zero.
 *
 * The read-only cyclic BFloat16 context stores BF16 K and FP16 V for committed absolute positions
 * [max(0,L-window),L), with absolute position p stored at slot p mod window. Temporary query K/V is
 * a separate BF16 segment at [L,L+V). For live query position p_i, a populated context or
 * temporary key at p_j is visible
 * exactly when abs(p_j-p_i)<window. Thus distance window-1 is included and distance window is
 * excluded. Within the block, live query i sees every live temporary query row j of its batch row
 * (causal_block false: the DFlash drafters' bidirectional block) or exactly the rows j <= i
 * (causal_block true: a causal drafter, config is_causal). Query head h reads KV head
 * floor(h/group).
 *
 * The independent oracle evaluates the complete formula naively in FP64 from represented BF16
 * query/context K and BF16 query V / FP16 cached V, using a stable Softmax over exactly that
 * visible set. BF16 out is promoted for comparison; storage rounding belongs to the Op criterion.
 * q/query_k/query_v/positions/valid_columns/lanes, every cyclic-cache byte, out, and live workspace
 * allocations are pairwise non-overlapping. Inputs and context remain unchanged; out is the only
 * observable mutation and is completely overwritten.
 *
 * The caller guarantees envelope.min_context <= L <= envelope.max_context, sequential nonnegative
 * live positions, and that the selected lane contains the declared committed interval. The
 * envelope is a host launch/workspace resource promise; it never changes the admitted key set or
 * numerical result.
 */
void sliding_window_attention(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& lanes, AttentionHeadGeometry geometry,
                              std::uint32_t window, float scale,
                              const CyclicKVCacheLayerView& context,
                              SlidingWindowAttentionExecutionEnvelope envelope,
                              WorkspaceArena& workspace, Tensor& out, cudaStream_t stream,
                              bool causal_block = false);

/**
 * Return transient capacity for every T in the inclusive optimized interval at the exact batch
 * size. Geometry, window, and execution envelope are fixed profile inputs; invalid inputs throw.
 */
[[nodiscard]] std::size_t sliding_window_attention_workspace_capacity_bytes(
    AttentionHeadGeometry geometry, std::uint32_t window,
    SlidingWindowAttentionExecutionEnvelope envelope, std::int32_t min_tokens,
    std::int32_t max_tokens, std::int32_t batch_size);

} // namespace ninferno::ops
