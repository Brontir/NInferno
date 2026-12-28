#pragma once

// The union-sparse attention over an already appended cache, shared by qwen4_qsa_sparse_attention
// and qwen4_qsa_masked_attention.

#include "ops/qwen4_qsa/rows.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::qsa {

// A long prompt over BF16 KV, 16 query heads. A CTA holds both rows and writes the result
// directly, without partials or workspace. The caller applies the gate after rounding to BF16.
void bf16_pair_attention_cached(const Tensor& q, RowsView rows, SelectionView selection,
                                const PagedKVBatchLayerView& cache, Tensor& out,
                                cudaStream_t stream);

// q, gate (may be null) and out are BF16 [256, 16, r.width, r.batch] (views of a wider call when
// r.column0 > 0); row_blocks is the selection's bitmap of the same rows, `words` words a row.
// Allocates its partials from workspace (the caller scopes it).
void sparse_attention_cached(const __nv_bfloat16* q, int heads, RowsView r,
                             const std::uint32_t* row_blocks, int words, std::int32_t max_keys,
                             const PagedKVBatchLayerView& cache, WorkspaceArena& workspace,
                             const __nv_bfloat16* gate, __nv_bfloat16* out,
                             DeviceExecutionView execution);

[[nodiscard]] std::size_t sparse_attention_cached_bytes(KvCacheStorage storage,
                                                        std::int32_t max_keys, std::int32_t width,
                                                        std::int32_t batch, std::int32_t heads,
                                                        DeviceExecutionView execution);

} // namespace ninferno::ops::detail::qsa
