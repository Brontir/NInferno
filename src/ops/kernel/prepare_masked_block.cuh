#pragma once

#include "ops/kernel/embed_quartet.cuh"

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

// One CTA publishes the complete row independently of the embedding reads.
struct MaskedBlockRows {
    const std::int32_t* anchors;
    const std::int32_t* lengths;
    std::int32_t* valid;
    std::int32_t* ids;
    std::int32_t* positions;
    int mask;
    int width;

    template <bool Full>
    __device__ __forceinline__ void emit(int b, int column, int id) const {
        const int offset = b * width + column;
        ids[offset]      = id;
        if constexpr (Full) {
            // Column zero has one writer. No other lane reads this output.
            if (column == 0) valid[b] = width;
            positions[offset] = lengths[b] + column;
        } else {
            positions[offset] = lengths[b] + min(column, valid[b] - 1);
        }
    }
};

// The first x block in each group is reserved. Only group zero
// publishes a row. Its 16 ids and positions fit in half a warp.
template <bool Full>
__device__ __forceinline__ void emit_masked_row(MaskedBlockRows rows, int batch, int group) {
    if (group == 0 && threadIdx.x < rows.width) {
        rows.emit<Full>(batch, threadIdx.x, threadIdx.x == 0 ? rows.anchors[batch] : rows.mask);
    }
}

// One group reads the anchor. Each of the others scatters one mask
// vector to at most four consecutive columns of the same request.
inline constexpr int kMasksPerGroup = 4;

template <class Value>
__device__ __forceinline__ void scatter_masked_row(int batch, int group, int width, int vectors,
                                                   int j, Value value, Value* out) {
    const int start = group == 0 ? 0 : 1 + (group - 1) * kMasksPerGroup;
    const int count = group == 0 ? 1 : min(kMasksPerGroup, width - start);
#pragma unroll
    for (int i = 0; i < kMasksPerGroup; ++i) {
        const std::int64_t token = batch * width + start + i;
        if (i < count) out[token * vectors + j] = value;
    }
}

template <bool Full>
__global__ void prepare_masked_dense_kernel(MaskedBlockRows rows, const uint4* table, uint4* out,
                                            int vectors) {
    const int batch = blockIdx.z, group = blockIdx.y;
    if (blockIdx.x == 0) return emit_masked_row<Full>(rows, batch, group);
    const int j = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const int id      = group == 0 ? rows.anchors[batch] : rows.mask;
    const uint4 value = table[static_cast<std::int64_t>(id) * vectors + j];
    scatter_masked_row(batch, group, rows.width, vectors, j, value, out);
}

template <EmbeddingCodec Codec, bool Full>
__global__ void prepare_masked_quant_kernel(MaskedBlockRows rows, const std::uint8_t* codes,
                                            const std::uint8_t* high, const std::uint8_t* scales,
                                            EmbeddingQuartet* out, int dim, int stride) {
    const int batch = blockIdx.z, group = blockIdx.y;
    if (blockIdx.x == 0) return emit_masked_row<Full>(rows, batch, group);
    const int j = (blockIdx.x - 1) * blockDim.x + threadIdx.x;
    if (j >= dim / 4) return;
    const int id     = group == 0 ? rows.anchors[batch] : rows.mask;
    const auto value = decode_embedding_quartet<Codec>(id, j * 4, stride, codes, high, scales);
    scatter_masked_row(batch, group, rows.width, dim / 4, j, value, out);
}

} // namespace ninferno::ops
