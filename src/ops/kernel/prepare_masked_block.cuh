#pragma once

#include "ops/kernel/embed_quartet.cuh"
#include "ops/common/warp.cuh"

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

// Preserve both the rounded residual and the first attention input.
template <EmbeddingCodec Codec, int Block, int Passes>
__global__ void masked_rms_kernel(MaskedBlockRows rows, const std::uint8_t* codes,
                                  const std::uint8_t* high, const std::uint8_t* scales,
                                  const __nv_bfloat162* gain, __nv_bfloat162* residual,
                                  __nv_bfloat162* normed, int d, float eps, bool full) {
    const int batch = blockIdx.y, group = blockIdx.x;
    const int id = group == 0 ? rows.anchors[batch] : rows.mask;
    if (group == 0) {
        if (full)
            emit_masked_row<true>(rows, batch, group);
        else
            emit_masked_row<false>(rows, batch, group);
    }
    const int pairs = d / 2;
    __shared__ __align__(8) unsigned words[Block * Passes];
#pragma unroll
    for (int j = 0; j < Passes / 2; j++) {
        const int k = 4 * (threadIdx.x + Block * j);
        if (k < d) {
            if constexpr (Codec == EmbeddingCodec::Bf16)
                reinterpret_cast<uint2*>(words)[k / 4] = reinterpret_cast<const uint2*>(
                    codes)[(static_cast<std::int64_t>(id) * d + k) / 4];
            else
                reinterpret_cast<EmbeddingQuartet*>(words)[k / 4] =
                    decode_embedding_quartet<Codec>(id, k, d, codes, high, scales);
        }
    }
    __syncthreads();
    float sum = 0;
    __nv_bfloat162 v[Passes], w[Passes];
#pragma unroll
    for (int j = 0; j < Passes; j++) {
        const int k = threadIdx.x + Block * j;
        if (k < pairs) {
            v[j]         = reinterpret_cast<__nv_bfloat162*>(words)[k];
            w[j]         = gain[k];
            const auto a = __bfloat1622float2(v[j]);
            if constexpr (Passes == 2) {
                // D=2048 rounds the four-term expression from left to right.
                sum += a.x * a.x;
                sum += a.y * a.y;
            } else
                sum += a.x * a.x + a.y * a.y;
        }
    }
    __shared__ float partial[Block / 32];
    const float s = block_reduce_sum<Block>(sum, partial);
    __shared__ float inv;
    if (threadIdx.x == 0) inv = rsqrtf(s / static_cast<float>(d) + eps);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Passes; j++) {
        const int k = threadIdx.x + Block * j;
        if (k < pairs) {
            const auto a = __bfloat1622float2(v[j]), b = __bfloat1622float2(w[j]);
            const auto r   = __floats2bfloat162_rn(a.x * inv * b.x, a.y * inv * b.y);
            const int slot = (batch * rows.width + group) * pairs + k;
            residual[slot] = v[j];
            normed[slot]   = r;
        }
    }
}

} // namespace ninferno::ops
