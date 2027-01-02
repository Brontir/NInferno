#pragma once

#include "ops/common/warp.cuh"
#include "ops/kernel/embed_quartet.cuh"

namespace ninferno::ops {

// One block for each half of a projection row. Convert the lookup in
// quartets, then let the same lanes own the same BF16 pairs as in
// rmsnorm_transform_row<Concat>. The hidden half already has that layout.
template <EmbeddingCodec Codec, bool Offset = false, int Block = 256, int Passes = 6>
__global__ void embed_norm_concat_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                         const std::uint8_t* high, const std::uint8_t* scales,
                                         const __nv_bfloat162* weight, const __nv_bfloat162* hidden,
                                         const __nv_bfloat162* gain, __nv_bfloat162* out, int d,
                                         float eps) {
    static_assert(Passes % 2 == 0);
    const int row     = blockIdx.x;
    const bool lookup = blockIdx.y == 0;
    const int pairs   = d / 2;
    __shared__ __align__(8) unsigned packed[Block * Passes];
    if (lookup) {
        const int id = ids[row];
#pragma unroll
        for (int j = 0; j < Passes / 2; ++j) {
            const int k = 4 * (threadIdx.x + Block * j);
            if (k < d) {
                if constexpr (Codec == EmbeddingCodec::Bf16) {
                    const auto src = std::int64_t(id) * d + k;
                    reinterpret_cast<uint2*>(packed)[k / 4] =
                        reinterpret_cast<const uint2*>(codes)[src / 4];
                } else {
                    const auto q = decode_embedding_quartet<Codec>(id, k, d, codes, high, scales);
                    reinterpret_cast<__nv_bfloat162*>(packed)[k / 2]     = q.lo;
                    reinterpret_cast<__nv_bfloat162*>(packed)[k / 2 + 1] = q.hi;
                }
            }
        }
        __syncthreads();
    }
    const auto* x = lookup ? reinterpret_cast<const __nv_bfloat162*>(packed) : hidden + row * pairs;
    const auto* w = lookup ? weight : gain;
    __nv_bfloat162 input[Passes], weights[Passes];
    float sum = 0.0F;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (i < pairs) {
            weights[j]     = w[i];
            input[j]       = x[i];
            const float2 a = __bfloat1622float2(input[j]);
            sum += a.x * a.x + a.y * a.y;
        }
    }

    // Repeat the final reduction tree in each warp. Broadcast lane zero
    // to preserve operand order even for lanes outside the first group.
    constexpr int warps = Block / kWarpSize;
    __shared__ float partial[warps];
    const float part = warp_reduce_sum(sum);
    if ((threadIdx.x & 31) == 0) partial[threadIdx.x / 32] = part;
    __syncthreads();
    const float total = warp_reduce_sum<warps>(partial[threadIdx.x % warps]);
    const float inv   = rsqrtf(__shfl_sync(kFullWarpMask, total, 0) / static_cast<float>(d) + eps);
    const int dst     = (2 * row + blockIdx.y) * pairs;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + Block * j;
        if (i < pairs) {
            const float2 a = __bfloat1622float2(input[j]);
            auto b         = __bfloat1622float2(weights[j]);
            if constexpr (Offset) {
                b.x += 1.f;
                b.y += 1.f;
            }
            out[dst + i]   = __floats2bfloat162_rn(a.x * inv * b.x, a.y * inv * b.y);
        }
    }
}

} // namespace ninferno::ops
