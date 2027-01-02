#pragma once

#include "core/pdl.cuh"

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

// Keep the rounded residual until the final store. Storing each pair
// immediately can serialize the loads of later pairs on a wide row.
template <int D>
__launch_bounds__(D == 4096 ? 512 : 256) __global__
    void mtp_residual_norm_kernel(__nv_bfloat162* x, const __nv_bfloat162* branch,
                                  const __nv_bfloat162* weight, __nv_bfloat162* out, float eps) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Match the pair partition and reduction order of offset RMSNorm.
    constexpr int block = D == 4096 ? 512 : 256;
    static_assert(D % (2 * block) == 0);
    constexpr int passes = D / (2 * block);
    constexpr int warps  = block / kWarpSize;
    const int base       = blockIdx.x * (D / 2);
    __nv_bfloat162 rounded[passes], gains[passes];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < passes; ++i) {
        const int col = threadIdx.x + i * block;
        const auto a = x[base + col], b = branch[base + col];
        gains[i] = weight[col];
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        rounded[i] = __hadd2_rn(a, b);
#else
        rounded[i] = __floats2bfloat162_rn(__low2float(a) + __low2float(b),
                                           __high2float(a) + __high2float(b));
#endif
        const float2 v = __bfloat1622float2(rounded[i]);
        sum += v.x * v.x + v.y * v.y;
    }

    __shared__ float partial[warps];
    sum = warp_reduce_sum(sum);
    if (threadIdx.x % kWarpSize == 0) partial[threadIdx.x / kWarpSize] = sum;
    __syncthreads();
    const float total = warp_sum<warps>(partial[threadIdx.x % warps]);
    const float inv   = rsqrtf(total / static_cast<float>(D) + eps);
#pragma unroll
    for (int i = 0; i < passes; ++i) {
        const int col   = threadIdx.x + i * block;
        const auto v    = __bfloat1622float2(rounded[i]);
        const auto w    = __bfloat1622float2(gains[i]);
        x[base + col]   = rounded[i];
        out[base + col] = __floats2bfloat162_rn(v.x * inv * (1.0F + w.x), v.y * inv * (1.0F + w.y));
    }
}

// Even blocks produce the normalized embedding, odd blocks produce
// the normalized hidden. Keep the offset RMSNorm pair order so the
// projection consumes the same rounded BF16 inputs.
template <int Block, int Passes, bool Full>
__launch_bounds__(Block) __global__
    void mtp_norm_pack_kernel(const __nv_bfloat162* embedding, const __nv_bfloat162* hidden,
                              const __nv_bfloat162* e_gain, const __nv_bfloat162* h_gain,
                              __nv_bfloat162* out, int d, float eps) {
    const bool second = blockIdx.x & 1;
    const auto row    = blockIdx.x / 2;
    if constexpr (Full) d = 2 * Block * Passes;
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
    float inv;
    if constexpr (Full) {
        // Each warp reads the same row of partial sums. The XOR tree pairs
        // the same addends as lane zero of the original downward reduction.
        constexpr int warps = Block / kWarpSize;
        __shared__ float warp_sums[warps];
        sum = warp_reduce_sum(sum);
        if (threadIdx.x % kWarpSize == 0) warp_sums[threadIdx.x / kWarpSize] = sum;
        __syncthreads();
        const float block_sum = warp_sum<warps>(warp_sums[threadIdx.x % warps]);
        inv                   = rsqrtf(block_sum / static_cast<float>(d) + eps);
    } else {
        __shared__ float warp_sums[Block / kWarpSize];
        __shared__ float inv_shared;
        const float block_sum = block_reduce_sum<Block>(sum, warp_sums);
        if (threadIdx.x == 0) inv_shared = rsqrtf(block_sum / static_cast<float>(d) + eps);
        __syncthreads();
        inv = inv_shared;
    }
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

// Every 128-thread CTA transfers one 512-element tile. The tile
// lies entirely in one plane. Grid y selects Q/K versus gate/V.
template <int Block>
__global__ void mtp_split_tile_kernel(const uint2* __restrict__ input, uint2* __restrict__ q,
                                      uint2* __restrict__ k, uint2* __restrict__ gate,
                                      uint2* __restrict__ v, int q_packs, int kv_packs) {
    const int token            = blockIdx.z;
    const bool second          = blockIdx.y != 0;
    const int c                = blockIdx.x * Block + threadIdx.x;
    const bool kv              = c >= q_packs;
    auto* out                  = kv ? (second ? v : k) : (second ? gate : q);
    const int span             = kv ? kv_packs : q_packs;
    const int offset           = kv ? c - q_packs : c;
    out[token * span + offset] = input[(2 * token + int(second)) * (q_packs + kv_packs) + c];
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
