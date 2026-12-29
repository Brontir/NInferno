#pragma once

// Qwen4 QSA attention over an appended INT8 cache, every row by itself (row_attention.cuh): its
// shapes and launches.

#include "ops/qwen4_qsa/rows.h"

#include <cuda_bf16.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::qsa {

inline constexpr int kRowDim        = 256;
inline constexpr int kRowKvHeads    = 2;
inline constexpr int kRowTileBlocks = 8;
inline constexpr int kRowTileKeys   = kRowTileBlocks * kPool;
inline constexpr int kRowSplitTiles = 4;
inline constexpr int kRowMaxBlocks  = kTopPools + 1; // a row's pools and its tail block
inline constexpr int kRowMaxTiles   = (kRowMaxBlocks + kRowTileBlocks - 1) / kRowTileBlocks;
inline constexpr int kRowSplits     = (kRowMaxTiles + kRowSplitTiles - 1) / kRowSplitTiles;
inline constexpr int kRowGroup      = 4; // the rows that share the copies of their blocks
// The words of a group's plan (RowPlan).
inline constexpr int kRowPlanWords = 568 + kRowGroup * (kRowMaxBlocks + 2 * kRowMaxTiles);

/// The storages whose calls run the row kernel on this build: INT8-G64 from sm_80 on (integer
/// MMA).
[[nodiscard]] bool row_attention_takes(KvCacheStorage storage);

/// As sparse_attention_cached; q in the caller's basis. A row's bytes follow the row alone: neither
/// the width and batch of its call nor the board move them.
void row_attention_cached(const __nv_bfloat16* q, int heads, RowsView rows,
                          const std::uint32_t* row_blocks, int words,
                          const PagedKVBatchLayerView& cache, WorkspaceArena& workspace,
                          const __nv_bfloat16* gate, __nv_bfloat16* out,
                          DeviceExecutionView execution);

/// Its scratch, no less than a narrower call's.
[[nodiscard]] std::size_t row_attention_cached_bytes(std::int32_t width, std::int32_t batch,
                                                     std::int32_t heads,
                                                     DeviceExecutionView execution);

} // namespace ninferno::ops::detail::qsa
