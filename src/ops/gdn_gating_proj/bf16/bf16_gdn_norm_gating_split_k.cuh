#pragma once

// The GDN input RMSNorm and a/b control projection as one MMA kernel whose grid splits K: a CTA
// takes 64 columns of every weight row and of every token (32 at most). A call is one round trip
// for the weights and x and one for the partial dots, whatever its width, where a CTA a head
// (bf16_gdn_norm_gating_simt.cuh) reads all of x for each head.
//
// The CTAs of a call, by index (gdn_split::Grid): the splits, which leave partial dots; the norms,
// which leave the tokens' RMS scales and write h, in the SIMT form's bytes; the folds, which add
// the dots up and write the gates. Splits and norms wait for nobody. A fold waits for all of them,
// and they started before it, so the grid ends whatever else holds the device, with a single place
// for a CTA on it. This counts on CTAs starting in the order of their index, which CUDA does not
// promise, and on nothing past it.
//
// The MMA's operands are FP16: a weight times the norm's gain, and x before its RMS scale, which
// multiplies the token's dots. Sixteen moves from x to the weights: BF16's eight bits are exact in
// FP16 from 2^-14 to 2^16, which leaves x the range up to 2^20. The splits follow D alone and are
// added in one order: a token's bytes are the same at every width of its call and on every board.
#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/rowsplit_mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/gdn_gating_proj/bf16/bf16_gdn_norm_gating_split_k.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninferno::ops::detail {

// The call as the kernel reads it. The a/b rows are BF16 (no scales) or Q8_G32_FP16 row-split rows,
// as in the SIMT form.
struct GdnSplitCall {
    const __nv_bfloat16 *x = nullptr, *norm = nullptr;             // [tokens][D], [D]
    const void *a = nullptr, *b = nullptr;                         // [H][D]
    const unsigned short *a_scales = nullptr, *b_scales = nullptr; // [H][D / 32]
    const float *a_log = nullptr, *bias = nullptr;                 // [H]
    __nv_bfloat16* h = nullptr;                                    // [tokens][D]
    float *g = nullptr, *beta = nullptr;                           // [tokens][H]
    // The partial dots, [tokens][lines][splits][32]: 32 rows of a token are a line, whose splits
    // lie side by side. Then the RMS scales, [tokens].
    float* partial   = nullptr;
    unsigned* ticket = nullptr; // counts the CTAs that are done; zero between calls
    int D = 0, H = 0, tokens = 0;
    float eps = 0.0F;
    gdn_split::Grid grid;

    __device__ __forceinline__ float* scales() const {
        return partial + std::int64_t(tokens) * gdn_split::lines_of(H) * grid.splits * 32;
    }

    // Counts the CTA, called by all of its threads: who sees the count sees what they stored. The
    // grid's last CTA turns the ticket back to zero.
    __device__ __forceinline__ void count() const {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicInc(ticket, static_cast<unsigned>(grid.ctas() - 1));
    }

    // Relaxed, not weak: ptxas takes weak memory for unchanged within a kernel and drops the loop
    // that waits for it.
    __device__ __forceinline__ int counted() const {
        unsigned done;
        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(done) : "l"(ticket));
        return static_cast<int>(done);
    }
};

__device__ __forceinline__ float2 gdn_bf16_pair(const int4& v, int p) {
    return bf16x2_bits_to_float2(reinterpret_cast<const unsigned*>(&v)[p]);
}

// Split CTA: the partial dots of 64 columns.
template <bool kQ8>
__device__ __forceinline__ void gdn_split_dots(const GdnSplitCall& c, unsigned char* smem,
                                               int split) {
    using namespace gdn_split;
    constexpr int kValues = kQ8 ? 16 : 8, kPerRow = kColumns / kValues; // of a 16-byte weight load
    constexpr int kLoads = (kMostRows * kPerRow + kThreads - 1) / kThreads; // a thread
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, k0 = split * kColumns,
              rows = 2 * c.H, lines = lines_of(c.H), token_tiles = (c.tokens + 7) / 8;
    auto* ws = reinterpret_cast<__half*>(smem); // [rows][kColumns], 16 x weight x gain
    auto* xs = ws + rows * kColumns;            // [8 token_tiles][kColumns], x / 16

    // Everything the CTA reads leaves at once.
    const int token = tid >> 3, eight = 8 * (tid & 7);
    const int4 xv = load_vec<int4>(c.x + std::int64_t(min(token, c.tokens - 1)) * c.D + k0 + eight);
    int4 wv[kLoads], gain[kLoads][kValues / 8];
    unsigned wscale[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int v = tid + i * kThreads, row = min(v / kPerRow, rows - 1),
                  r = row < c.H ? row : row - c.H, k = k0 + v % kPerRow * kValues;
        const void* w = row < c.H ? c.a : c.b;
        if constexpr (kQ8) {
            wv[i] = load_vec<int4>(static_cast<const signed char*>(w) + std::int64_t(r) * c.D + k);
            wscale[i] =
                (row < c.H ? c.a_scales : c.b_scales)[std::int64_t(r) * (c.D / 32) + k / 32];
        } else {
            wv[i] =
                load_vec<int4>(static_cast<const __nv_bfloat16*>(w) + std::int64_t(r) * c.D + k);
        }
#pragma unroll
        for (int j = 0; j < kValues / 8; ++j) gain[i][j] = load_vec<int4>(c.norm + k + 8 * j);
    }

    if (token < 8 * token_tiles) {
        int4 out;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 v = token < c.tokens ? gdn_bf16_pair(xv, p) : make_float2(0.0f, 0.0f);
            reinterpret_cast<__half2*>(&out)[p] = __floats2half2_rn(v.x * 0.0625f, v.y * 0.0625f);
        }
        *reinterpret_cast<int4*>(&xs[token * kColumns + gemm_swz64(token, eight)]) = out;
    }
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        const int v = tid + i * kThreads, row = v / kPerRow;
        if (row >= rows) continue;
#pragma unroll
        for (int j = 0; j < kValues / 8; ++j) {
            int4 out;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 n = gdn_bf16_pair(gain[i][j], p);
                float2 w;
                if constexpr (kQ8) {
                    // A code as FP32 by its bits (2^23 + 128 + code): the conversion is slower.
                    const unsigned word =
                        reinterpret_cast<const unsigned*>(&wv[i])[2 * j + p / 2] ^ 0x80808080U;
                    const float scale =
                        __half2float(__ushort_as_half(static_cast<unsigned short>(wscale[i])));
                    const auto value = [&](unsigned byte) {
                        const unsigned bits = __byte_perm(word, 0x4b000000U, 0x7550U | byte);
                        return (__uint_as_float(bits) - 8388736.0f) * scale;
                    };
                    w = make_float2(value(2 * (p & 1)), value(2 * (p & 1) + 1));
                } else {
                    w = gdn_bf16_pair(wv[i], p);
                }
                reinterpret_cast<__half2*>(&out)[p] =
                    __floats2half2_rn(w.x * fmaf(16.0f, n.x, 16.0f), w.y * fmaf(16.0f, n.y, 16.0f));
            }
            const int k = v % kPerRow * kValues + 8 * j;
            *reinterpret_cast<int4*>(&ws[row * kColumns + gemm_swz64(row, k)]) = out;
        }
    }
    __syncthreads();

    // The CTA's columns of every 16 rows by 8 tokens.
    const int a_row = lane & 15, a_col = lane >> 4 << 3, b_row = lane & 7, b_col = lane & 8;
    for (int tile = warp; tile < rows / 16 * token_tiles; tile += kWarps) {
        const int m = tile / token_tiles * 16, n = tile % token_tiles * 8;
        float d[4] = {};
#pragma unroll
        for (int k = 0; k < kColumns; k += 16) {
            unsigned a[4], b[2];
            const int ar = m + a_row, br = n + b_row;
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        smem_addr(&ws[ar * kColumns + gemm_swz64(ar, k + a_col)]));
            ldmatrix_x2(b[0], b[1], smem_addr(&xs[br * kColumns + gemm_swz64(br, k + b_col)]));
            mma_f16(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1]);
        }
        const int t = n + 2 * (lane & 3), row = m + (lane >> 2);
        const std::int64_t next = std::int64_t(lines) * c.grid.splits * 32; // the token after
        float* at = c.partial + (std::int64_t(t * lines + row / 32) * c.grid.splits + split) * 32 +
                    row % 32;
        if (t < c.tokens) {
            at[0] = d[0];
            at[8] = d[2];
        }
        if (t + 1 < c.tokens) {
            at[next]     = d[1];
            at[next + 8] = d[3];
        }
    }
    c.count();
}

// Norm CTA: two tokens' RMS scales and rows of h. The squares add up in the order of the SIMT form,
// whose 512 threads are two sums of each of these.
__device__ __forceinline__ void gdn_split_norms(const GdnSplitCall& c, unsigned char* smem,
                                                int first) {
    using namespace gdn_split;
    constexpr int kLoads = (kMostD / 8 + kThreads - 1) / kThreads;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto token = [&](int j) { return std::int64_t(min(first + j, c.tokens - 1)); };
    const auto at    = [&](int i) { return 8 * min(tid + i * kThreads, c.D / 8 - 1); };
    int4 nv[kLoads], xv[kNormTokens][kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        nv[i] = load_vec<int4>(c.norm + at(i));
#pragma unroll
        for (int j = 0; j < kNormTokens; ++j)
            xv[j][i] = load_vec<int4>(c.x + token(j) * c.D + at(i));
    }
    auto* sums     = reinterpret_cast<float*>(smem); // [kNormTokens][2][kWarps]
    float* inverse = sums + kNormTokens * 2 * kWarps;
#pragma unroll
    for (int j = 0; j < kNormTokens; ++j) {
        float square[2] = {};
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            if (tid + i * kThreads >= c.D / 8) continue;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 v = gdn_bf16_pair(xv[j][i], p);
                square[i & 1]  = fmaf(v.y, v.y, fmaf(v.x, v.x, square[i & 1]));
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const float sum = warp_reduce_sum(square[half]);
            if (lane == 0) sums[(2 * j + half) * kWarps + warp] = sum;
        }
    }
    __syncthreads();
    if (tid < kNormTokens) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 2 * kWarps; ++w) sum += sums[tid * 2 * kWarps + w];
        inverse[tid] = rsqrtf(sum / c.D + c.eps);
        if (first + tid < c.tokens) c.scales()[first + tid] = inverse[tid];
    }
    c.count();
#pragma unroll
    for (int j = 0; j < kNormTokens; ++j) {
        const float scale = inverse[j];
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            if (first + j >= c.tokens || tid + i * kThreads >= c.D / 8) continue;
            int4 out;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 n = gdn_bf16_pair(nv[i], p), v = gdn_bf16_pair(xv[j][i], p);
                reinterpret_cast<__nv_bfloat162*>(&out)[p] =
                    __floats2bfloat162_rn(v.x * scale * (1 + n.x), v.y * scale * (1 + n.y));
            }
            *reinterpret_cast<int4*>(c.h + token(j) * c.D + at(i)) = out;
        }
    }
}

// Fold CTA: a line of outputs for each half of its warps (kLines), once every part is there. A load
// takes four rows of a split, a warp's load four splits.
__device__ __forceinline__ void gdn_split_folds(const GdnSplitCall& c, unsigned char* smem,
                                                int fold) {
    using namespace gdn_split;
    constexpr int kHalf = kWarps / kLines, kSplitsALoad = 4 * kHalf,
                  kLoads = kMostD / kColumns / kSplitsALoad;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, lines = lines_of(c.H),
              rows = 2 * c.H, line = kLines * fold + warp / kHalf,
              part = 4 * (warp % kHalf) + (lane >> 3);
    const bool on  = line < lines * c.tokens;
    if (tid == 0) {
        while (c.counted() < c.grid.parts()) {}
    }
    __syncthreads();
    c.count();
    const auto* parts = reinterpret_cast<const float4*>(
                            c.partial + (std::int64_t(line) * c.grid.splits + part) * 32) +
                        (lane & 7);
    float4 v[kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        v[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (on && part + i * kSplitsALoad < c.grid.splits)
            v[i] = __ldcg(parts + i * kSplitsALoad * 8);
    }
    const float scale = on ? __ldcg(c.scales() + line / lines) : 0.0f;
    float* sum        = reinterpret_cast<float*>(&v[0]);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
#pragma unroll
        for (int i = 1; i < kLoads; ++i) sum[q] += reinterpret_cast<const float*>(&v[i])[q];
        sum[q] += __shfl_xor_sync(0xffffffffU, sum[q], 16);
        sum[q] += __shfl_xor_sync(0xffffffffU, sum[q], 8);
    }
    auto* dots = reinterpret_cast<float*>(smem); // [kWarps][32]
    if (lane < 8) *reinterpret_cast<float4*>(&dots[warp * 32 + 4 * lane]) = v[0];
    __syncthreads();
    const int row = line % lines * 32 + lane;
    if (on && warp % kHalf == 0 && row < rows) {
        float dot = 0.0f;
#pragma unroll
        for (int w = 0; w < kHalf; ++w) dot += dots[(warp + w) * 32 + lane];
        dot *= scale;
        const std::int64_t out = std::int64_t(line / lines) * c.H;
        if (row < c.H) {
            c.g[out + row] = -expf(c.a_log[row]) * softplus(dot + c.bias[row]);
        } else {
            c.beta[out + row - c.H] = sigmoid(dot);
        }
    }
}

// Four CTAs an SM, so that a board of 32 SMs holds a call of the 27B at once.
template <bool kQ8>
__global__ __launch_bounds__(gdn_split::kThreads,
                             4) void gdn_norm_gating_split_k_kernel(const GdnSplitCall c) {
    // A programmatic dependent (the GDN input projection, which reads h) may launch now: it waits
    // for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    extern __shared__ __align__(16) unsigned char smem[];
    const int index = blockIdx.x;
    if (index < c.grid.splits) {
        gdn_split_dots<kQ8>(c, smem, index);
    } else if (index < c.grid.parts()) {
        gdn_split_norms(c, smem, (index - c.grid.splits) * gdn_split::kNormTokens);
    } else {
        gdn_split_folds(c, smem, index - c.grid.parts());
    }
}

} // namespace ninferno::ops::detail
