#pragma once

#include "ops/kernel/embed_quartet.cuh"

namespace ninferno::ops {

// Gather into the first half of each projection input. Copy the
// matching hidden quartet into the second half in the same pass.
template <EmbeddingCodec Codec>
__global__ void embed_with_hidden_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                         const std::uint8_t* high, const std::uint8_t* scales,
                                         const EmbeddingQuartet* hidden, EmbeddingQuartet* out,
                                         int dim, int stride, float gain) {
    const int batch = blockIdx.y;
    const int q     = blockIdx.x * blockDim.x + threadIdx.x;
    const int width = dim / 4;
    if (q >= width) return;
    const auto offset = static_cast<std::int64_t>(batch) * width;
    const auto carry  = hidden[offset + q];
    const int id      = ids[batch];
    EmbeddingQuartet embedding;
    if constexpr (Codec == EmbeddingCodec::Bf16)
        embedding = reinterpret_cast<const EmbeddingQuartet*>(
            codes)[static_cast<std::int64_t>(id) * width + q];
    else
        embedding = decode_embedding_quartet<Codec>(id, q * 4, stride, codes, high, scales);
    // Keep the table's BF16 rounding before any run-time scale.
    if (gain != 1.0F) {
        const float2 lo = __bfloat1622float2(embedding.lo);
        const float2 hi = __bfloat1622float2(embedding.hi);
        embedding.lo    = __floats2bfloat162_rn(lo.x * gain, lo.y * gain);
        embedding.hi    = __floats2bfloat162_rn(hi.x * gain, hi.y * gain);
    }
    out[offset * 2 + q]         = embedding;
    out[offset * 2 + width + q] = carry;
}

} // namespace ninferno::ops
