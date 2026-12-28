#pragma once

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

// Even blocks produce the normalized embedding, odd blocks produce
// the normalized hidden. Keep the offset RMSNorm pair order so the
// projection consumes the same rounded BF16 inputs.
template <int Block, int Passes>
__launch_bounds__(Block) __global__
    void mtp_norm_pack_kernel(const __nv_bfloat162* embedding, const __nv_bfloat162* hidden,
                              const __nv_bfloat162* e_gain, const __nv_bfloat162* h_gain,
                              __nv_bfloat162* out, int d, float eps) {
    const bool second = blockIdx.x & 1;
    const auto row    = blockIdx.x / 2;
    const int pairs   = d / 2;
    const auto* x     = (second ? hidden : embedding) + std::int64_t(row) * pairs;
    const auto* gain  = second ? h_gain : e_gain;
    auto* dest        = out + std::int64_t(blockIdx.x) * pairs;
    __nv_bfloat162 values[Passes], weights[Passes];
    float sum = 0.f;
#pragma unroll
    for (int k = 0; k < Passes; ++k) {
        const int c = threadIdx.x + k * Block;
        if (c < pairs) {
            values[k]      = x[c];
            weights[k]     = gain[c];
            const float2 a = __bfloat1622float2(values[k]);
            sum += a.x * a.x + a.y * a.y;
        }
    }
    __shared__ float warp_sums[Block / kWarpSize];
    __shared__ float inv_shared;
    const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
    if (threadIdx.x == 0) inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps);
    __syncthreads();
    const float inv = inv_shared;
#pragma unroll
    for (int k = 0; k < Passes; ++k) {
        const int c = threadIdx.x + k * Block;
        if (c < pairs) {
            const auto v = __bfloat1622float2(values[k]);
            const auto w = __bfloat1622float2(weights[k]);
            dest[c] = __floats2bfloat162_rn(v.x * inv * (1.0f + w.x), v.y * inv * (1.0f + w.y));
        }
    }
}


__global__ void mtp_pack_fc_input_kernel(const __nv_bfloat16* embedding_norm,
                                         const __nv_bfloat16* hidden_norm, __nv_bfloat16* out,
                                         std::int32_t rows) {
    const int row = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (row >= rows) { return; }

    const int token             = static_cast<int>(blockIdx.y);
    const std::int64_t in_idx   = static_cast<std::int64_t>(token) * rows + row;
    const std::int64_t out_base = static_cast<std::int64_t>(token) * (2 * rows);
    out[out_base + row]         = embedding_norm[in_idx];
    out[out_base + rows + row]  = hidden_norm[in_idx];
}

// q_rows = D*Hq, kv_rows = D*Hkv; a token's packed rows are [Q | K | Gate | V].
__global__ void mtp_split_attn_in_kernel(const __nv_bfloat16* attn_in, __nv_bfloat16* q,
                                         __nv_bfloat16* k, __nv_bfloat16* gate, __nv_bfloat16* v,
                                         std::int32_t tokens, std::int32_t q_rows,
                                         std::int32_t kv_rows) {
    const int kMtpAttnRows = 2 * (q_rows + kv_rows);
    const int kMtpQRows    = q_rows;
    const int kMtpKvRows   = kv_rows;
    const std::int64_t idx = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t n   = static_cast<std::int64_t>(kMtpAttnRows) * tokens;
    if (idx >= n) { return; }

    const int row             = static_cast<int>(idx % kMtpAttnRows);
    const int token           = static_cast<int>(idx / kMtpAttnRows);
    const __nv_bfloat16 value = attn_in[idx];

    if (row < kMtpQRows) {
        q[static_cast<std::int64_t>(token) * kMtpQRows + row] = value;
        return;
    }
    if (row < kMtpQRows + kMtpKvRows) {
        const int local                                          = row - kMtpQRows;
        k[static_cast<std::int64_t>(token) * kMtpKvRows + local] = value;
        return;
    }
    if (row < kMtpQRows + kMtpKvRows + kMtpQRows) {
        const int local                                            = row - kMtpQRows - kMtpKvRows;
        gate[static_cast<std::int64_t>(token) * kMtpQRows + local] = value;
        return;
    }

    const int local = row - kMtpQRows - kMtpKvRows - kMtpQRows;
    v[static_cast<std::int64_t>(token) * kMtpKvRows + local] = value;
}

} // namespace ninferno::ops
