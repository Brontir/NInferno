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

// Each thread moves a complete vector from both halves of a token.
__global__ void mtp_pack_vectors(const uint4* embedding, const uint4* hidden, uint4* dst,
                                 int vectors) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const auto offset             = static_cast<std::int64_t>(blockIdx.y) * vectors;
    const auto e                  = embedding[offset + j];
    const auto h                  = hidden[offset + j];
    dst[2 * offset + j]           = e;
    dst[2 * offset + vectors + j] = h;
}

// Each row traverses the two halves independently. Each thread copies
// exactly one vector. The four segment offsets are relative to the token.
__global__ void mtp_split_vectors(const uint4* input, uint4* q, uint4* k, uint4* gate, uint4* v,
                                  int nq, int nk) {
    const int j    = blockIdx.x * blockDim.x + threadIdx.x;
    const int half = nq + nk;
    if (j >= 2 * half) return;
    const auto token = static_cast<std::int64_t>(blockIdx.y);
    const auto value = input[2 * token * half + j];
    const int local  = j < half ? j : j - half;
    if (local < nq) {
        (j < half ? q : gate)[token * nq + local] = value;
    } else {
        (j < half ? k : v)[token * nk + (local - nq)] = value;
    }
}

} // namespace ninferno::ops
