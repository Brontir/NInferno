#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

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

template <class Pack>
__global__ void mtp_tail_kernel(const Pack* __restrict__ residual, const Pack* __restrict__ hidden,
                                Pack* __restrict__ last_residual, Pack* __restrict__ last_hidden,
                                int count, const std::int32_t* __restrict__ positions, int tokens,
                                std::int32_t* __restrict__ last_positions) {
    const int c       = blockIdx.x * blockDim.x + threadIdx.x;
    const bool second = blockIdx.y != 0;
    if (c < count) {
        auto* dst       = second ? last_hidden : last_residual;
        const auto* src = second ? hidden : residual;
        dst[c]          = src[c];
    }
    if (last_positions && !second && c < 3)
        last_positions[c] = positions[std::int64_t(c + 1) * tokens - 1];
}


} // namespace ninferno::ops
