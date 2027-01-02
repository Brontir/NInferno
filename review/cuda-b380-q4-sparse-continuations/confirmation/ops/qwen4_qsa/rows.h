#pragma once

// Device views and host checks shared by the Qwen4 QSA Ops (ninferno/ops/qwen4_qsa.h).

#include "ninferno/ops/qwen4_qsa.h"
#include "ops/common/tensor_checks.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops::detail::qsa {

inline constexpr int kDim       = kQwen4QsaIndexDim;
inline constexpr int kHeads     = kQwen4QsaIndexHeads;
inline constexpr int kPool      = kQwen4QsaPool;
inline constexpr int kTopPools  = kQwen4QsaTopPools;
inline constexpr int kPagePools = kQwen4QsaPoolsPerPage;

struct RowsView {
    const std::int32_t* positions;
    const std::int32_t* rope;
    const std::int32_t* valid; // null: every row live
    const std::int32_t* table_rows;
    int width;
    int batch;
    int axes;
    int group = 0; // rows a group of the union-sparse attention (0: min(width, 16))
    int first_group = 0; // the group a launch starts at (its grid counts from there)
};

struct SelectionView {
    float* scores;
    std::uint32_t* row_blocks;
    int pools;
    int blocks;
    int words;
    int score_rows; // rows the scores hold: rows [row0, row0 + score_rows) of every sequence
    int row0 = 0;   // the tile the index Op scores and selects (#1577)
};

// Pools, blocks and bitmap words of a selection whose rows see at most max_keys keys.
struct SelectionExtent {
    int pools, blocks, words;
};

inline SelectionExtent selection_extent(std::int32_t max_keys) {
    if (max_keys <= 0) throw std::invalid_argument("qwen4 QSA: max_keys must be positive");
    const int pools  = max_keys / kPool;
    const int blocks = pools + 1;
    return {pools, blocks, (blocks + 31) / 32};
}

#ifdef __CUDACC__
__device__ __forceinline__ int live_rows(const RowsView& rows, int b) {
    return rows.valid ? max(0, min(rows.width, rows.valid[b])) : rows.width;
}

// The union-sparse attention takes the rows of a sequence in tiles of at most 16: group z is tile
// z % tiles of sequence z / tiles; columns [begin, begin + rows) of it, the first `live` live.
struct RowTile {
    int b, begin, rows, live;
    std::int64_t column; // b * width + begin
};

__host__ __device__ __forceinline__ int row_tile_stride(int width, int group = 0) {
    const int g = group > 0 ? group : kQwen4QsaMaxSparseRows;
    return width < g ? width : g;
}

__host__ __device__ __forceinline__ int row_tiles(int width, int group = 0) {
    const int stride = row_tile_stride(width, group);
    return (width + stride - 1) / stride;
}

__device__ __forceinline__ RowTile row_tile(const RowsView& rows, int z) {
    const int stride = row_tile_stride(rows.width, rows.group),
              tiles  = row_tiles(rows.width, rows.group);
    const int b = z / tiles, begin = z % tiles * stride;
    const int n = min(stride, rows.width - begin);
    return {b, begin, n, max(0, min(n, live_rows(rows, b) - begin)),
            static_cast<std::int64_t>(b) * rows.width + begin};
}

__device__ __forceinline__ int rope_position(const RowsView& rows, int i, int b, int axis) {
    return rows.rope[(axis * rows.batch + b) * rows.width + i];
}
#endif

// The splits a call can have for their partials (FP32, `rows` of 256 values, a maximum and a sum a
// split) to fit the arena beside `beside` more bytes, at most `splits`; 0: none fits. The scratch
// is planned for the widest call; a narrower one, as a prompt's last chunk is, is cut finer to fill
// the SMs and may ask for more than there is.
inline int splits_in(const WorkspaceArena& arena, std::int64_t rows, int splits,
                     std::size_t beside = 0) {
    const auto pad   = [](std::size_t bytes) { return (bytes + 255) / 256 * 256; };
    const auto taken = [&](int count) {
        const std::size_t values = static_cast<std::size_t>(rows) * count * sizeof(float);
        return pad(arena.used()) + pad(values * 256) + 2 * pad(values) + pad(beside);
    };
    while (splits > 0 && taken(splits) > arena.capacity()) { --splits; }
    return splits;
}

inline RowsView rows_view(const Qwen4QsaRows& rows, int width, int batch, const char* op) {
    if (rows.positions.dtype != DType::I32 || rows.rope_positions.dtype != DType::I32 ||
        rows.table_rows.dtype != DType::I32 ||
        (rows.valid_columns.data && rows.valid_columns.dtype != DType::I32))
        throw std::invalid_argument(std::string(op) + ": row metadata must be I32");
    require_shape(rows.positions, width, batch, 1, 1, op, "positions");
    const int axes = rows.rope_positions.ne[2];
    if (axes != 1 && axes != 3)
        throw std::invalid_argument(std::string(op) + ": rope positions take 1 or 3 axes");
    require_shape(rows.rope_positions, width, batch, axes, 1, op, "rope positions");
    require_shape(rows.table_rows, batch, 1, 1, 1, op, "table rows");
    require_contiguous_nonnull(rows.positions, op, "positions");
    require_contiguous_nonnull(rows.rope_positions, op, "rope positions");
    require_contiguous_nonnull(rows.table_rows, op, "table rows");
    if (rows.valid_columns.data) {
        require_shape(rows.valid_columns, batch, 1, 1, 1, op, "valid columns");
        require_contiguous_nonnull(rows.valid_columns, op, "valid columns");
    }
    return {static_cast<const std::int32_t*>(rows.positions.data),
            static_cast<const std::int32_t*>(rows.rope_positions.data),
            static_cast<const std::int32_t*>(rows.valid_columns.data),
            static_cast<const std::int32_t*>(rows.table_rows.data),
            width,
            batch,
            axes};
}

inline SelectionView selection_view(const Qwen4QsaSelection& s, int width, int batch,
                                    const char* op) {
    const auto extent = selection_extent(s.max_keys);
    const int score_rows = s.scores.ne[1];
    if (score_rows < 1 || score_rows > width)
        throw std::invalid_argument(std::string(op) + ": scores must hold 1..W rows");
    require_shape(s.scores, extent.pools > 0 ? extent.pools : 1, score_rows, batch, 1, op,
                  "scores");
    require_shape(s.row_blocks, extent.words, width, batch, 1, op, "row blocks");
    return {static_cast<float*>(s.scores.data),
            static_cast<std::uint32_t*>(s.row_blocks.data),
            extent.pools,
            extent.blocks,
            extent.words,
            score_rows};
}

} // namespace ninferno::ops::detail::qsa
