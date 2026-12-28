#pragma once

#include <cstdint>

namespace ninferno::ops {

__global__ void prepare_masked_block_kernel(const std::int32_t* anchors,
                                            const std::int32_t* lengths,
                                            const std::int32_t* valid_columns, std::int32_t mask_id,
                                            std::int32_t* ids, std::int32_t* positions,
                                            std::int32_t block_size) {
    const int i = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    if (i >= block_size) return;
    const int offset  = i + block_size * b;
    const int valid   = valid_columns[b];
    ids[offset]       = i == 0 ? anchors[b] : mask_id;
    positions[offset] = lengths[b] + min(i, valid - 1);
}

// A feature tile is independent of every other tile. Only the first tile
// writes the ID and position consumed by the rest of the draft round.
struct MaskedBlockRows {
    const std::int32_t* anchors;
    const std::int32_t* lengths;
    const std::int32_t* valid;
    std::int32_t* ids;
    std::int32_t* positions;
    int mask;
    int width;

    __device__ __forceinline__ void emit(int b, int column, int id) const {
        const int offset  = b * width + column;
        ids[offset]       = id;
        positions[offset] = lengths[b] + min(column, valid[b] - 1);
    }
};

__global__ void prepare_masked_dense_kernel(MaskedBlockRows rows, const uint4* table, uint4* out,
                                            int vectors) {
    const int batch = blockIdx.z, column = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const int id             = column == 0 ? rows.anchors[batch] : rows.mask;
    const std::int64_t token = batch * rows.width + column;
    out[token * vectors + j] = table[static_cast<std::int64_t>(id) * vectors + j];
    if (j == 0) rows.emit(batch, column, id);
}

} // namespace ninferno::ops
