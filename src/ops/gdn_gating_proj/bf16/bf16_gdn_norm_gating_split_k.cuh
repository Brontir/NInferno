#pragma once

// The GDN input RMSNorm and a/b control projection as one MMA kernel whose grid splits K: a CTA
// takes 64 columns of every weight row and of every token (up to 32). A call is one round trip
// for the weights and x and one for the partial dots, whatever its width, where a CTA a head
// (bf16_gdn_norm_gating_simt.cuh) reads all of x for each head.
//
// The CTAs of a call, by index (gdn_split::Grid): the splits, which leave partial dots; the norms,
// which leave the tokens' RMS scales and write h, in the SIMT form's bytes; the folds, which add
// the dots up and write the gates. Splits and norms wait for nobody. A fold waits for all of them,
// and they started before it, so the grid ends whatever else holds the device, with a single place
// for a CTA on it. This counts on CTAs starting in the order of their index, which CUDA does not
// promise, and on nothing past it. On a full pass fitting in L2, the folds run as an ordered
// second kernel instead. No polling, producer fences, ticket or completion order is needed.
//
// A wide call, a prompt's, is the same sums in tiles of 64 tokens, a pass of 1,024 at a time: a CTA
// takes every sixteenth split of a tile, one after another, in the order a fold adds them.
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
    // The partial dots, [tokens][lines][kept][32]: 32 rows of a token are a line, whose splits (a
    // wide call's chains of them) lie side by side. Then the RMS scales, [tokens].
    float* partial   = nullptr;
    unsigned* ticket = nullptr; // counts the CTAs that are done; zero between calls
    int D = 0, H = 0, tokens = 0;
    float eps = 0.0F;
    gdn_split::Grid grid;

    // The partial dots kept of an output (gdn_split::kept_of).
    template <bool kWide>
    __device__ __forceinline__ int kept() const {
        return kWide ? min(D / gdn_split::kColumns, gdn_split::kChains) : grid.splits;
    }

    template <bool kWide>
    __device__ __forceinline__ float* scales() const {
        return partial + std::int64_t(tokens) * gdn_split::lines_of(H) * kept<kWide>() * 32;
    }

    // Counts the CTA, called by all of its threads: who sees the count sees what they stored. The
    // grid's last CTA turns the ticket back to zero.
    __device__ __forceinline__ void count() const {
        __threadfence();
        __syncthreads();
        if (threadIdx.x == 0) atomicInc(ticket, static_cast<unsigned>(grid.ctas() - 1));
    }

    // A narrow producer publishes all the CTA's partials or scales. Its leader has
    // observed every store at the barrier, so only the leader needs a device fence.
    __device__ __forceinline__ void publish() const {
        __syncthreads();
        if (threadIdx.x == 0) {
            __threadfence();
            atomicInc(ticket, static_cast<unsigned>(grid.ctas() - 1));
        }
    }

    // Narrow folds publish no data to each other. The acquire observes the producers
    // through the ticket's chain of atomic increments. The final increment can wrap
    // only once every fold leader has already seen all producers. Share the acquire
    // with the rest of the CTA before reading the partials and scales.
    __device__ __forceinline__ void enter_fold() const {
        if (threadIdx.x == 0) {
            unsigned done;
            do {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];"
                             : "=r"(done)
                             : "l"(ticket)
                             : "memory");
            } while (done < static_cast<unsigned>(grid.parts()));
            atomicInc(ticket, static_cast<unsigned>(grid.ctas() - 1));
        }
        __syncthreads();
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

// What a split CTA reads, a thread's part: 64 columns of kTokens tokens, of every weight row and of
// the norm's gains.
template <bool kQ8, int kTokens, int RowLimit = gdn_split::kMostRows>
struct GdnSplitOperands {
    static constexpr int kColumns = gdn_split::kColumns, kThreads = gdn_split::kThreads;
    static constexpr int kValues = kQ8 ? 16 : 8, kPerRow = kColumns / kValues; // of a weight load
    static constexpr int kLoads      = (RowLimit * kPerRow + kThreads - 1) / kThreads;
    static constexpr int kTokenLoads = kTokens * kColumns / 8 / kThreads;

    int4 xv[kTokenLoads], wv[kLoads], gain[kLoads][kValues / 8];
    unsigned wscale[kLoads];

    // The split of the tokens from `first` on. Everything leaves at once.
    __device__ __forceinline__ void load(const GdnSplitCall& c, int tid, int rows, int split,
                                         int first) {
        const int k0 = split * kColumns;
#pragma unroll
        for (int i = 0; i < kTokenLoads; ++i) {
            const int v = tid + i * kThreads, token = first + (v >> 3), eight = 8 * (v & 7);
            xv[i] = load_vec<int4>(c.x + std::int64_t(min(token, c.tokens - 1)) * c.D + k0 + eight);
        }
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            const int v = tid + i * kThreads, row = min(v / kPerRow, rows - 1),
                      r = row < c.H ? row : row - c.H, k = k0 + v % kPerRow * kValues;
            const void* w = row < c.H ? c.a : c.b;
            if constexpr (kQ8) {
                wv[i] =
                    load_vec<int4>(static_cast<const signed char*>(w) + std::int64_t(r) * c.D + k);
                wscale[i] =
                    (row < c.H ? c.a_scales : c.b_scales)[std::int64_t(r) * (c.D / 32) + k / 32];
            } else {
                wv[i] = load_vec<int4>(static_cast<const __nv_bfloat16*>(w) +
                                       std::int64_t(r) * c.D + k);
            }
#pragma unroll
            for (int j = 0; j < kValues / 8; ++j) gain[i][j] = load_vec<int4>(c.norm + k + 8 * j);
        }
    }

    // Two weights of load i, eight j, pair p, before the norm's gain.
    __device__ __forceinline__ float2 weight(int i, int j, int p) const {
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
            return make_float2(value(2 * (p & 1)), value(2 * (p & 1) + 1));
        } else {
            return gdn_bf16_pair(wv[i], p);
        }
    }

    // Into the CTA's shared memory: `ws` [rows][kColumns], 16 x weight x gain, and `xs`
    // [held][kColumns], x / 16, zero past the call's last token.
    __device__ __forceinline__ void stage(const GdnSplitCall& c, int tid, int rows, __half* ws,
                                          __half* xs, int first, int held) const {
#pragma unroll
        for (int i = 0; i < kTokenLoads; ++i) {
            const int v = tid + i * kThreads, token = v >> 3, eight = 8 * (v & 7);
            if (token >= held) continue;
            int4 out;
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const float2 f =
                    first + token < c.tokens ? gdn_bf16_pair(xv[i], p) : make_float2(0.0f, 0.0f);
                reinterpret_cast<__half2*>(&out)[p] =
                    __floats2half2_rn(f.x * 0.0625f, f.y * 0.0625f);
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
                    const float2 n = gdn_bf16_pair(gain[i][j], p), w = weight(i, j, p);
                    reinterpret_cast<__half2*>(&out)[p] = __floats2half2_rn(
                        w.x * fmaf(16.0f, n.x, 16.0f), w.y * fmaf(16.0f, n.y, 16.0f));
                }
                const int k = v % kPerRow * kValues + 8 * j;
                *reinterpret_cast<int4*>(&ws[row * kColumns + gemm_swz64(row, k)]) = out;
            }
        }
    }
};

// The dots of a split's columns, 16 weight rows from m on by 8 tokens from n on: d[0] and d[1] of
// the lane's row for its two tokens, d[2] and d[3] of the row eight below.
__device__ __forceinline__ void gdn_split_tile(float (&d)[4], const __half* ws, const __half* xs,
                                               int m, int n) {
    constexpr int kColumns = gdn_split::kColumns;
    const int lane = threadIdx.x & 31, a_row = m + (lane & 15), a_col = lane >> 4 << 3,
              b_row = n + (lane & 7), b_col = lane & 8;
    d[0] = d[1] = d[2] = d[3] = 0.0f;
#pragma unroll
    for (int k = 0; k < kColumns; k += 16) {
        unsigned a[4], b[2];
        ldmatrix_x4(a[0], a[1], a[2], a[3],
                    smem_addr(&ws[a_row * kColumns + gemm_swz64(a_row, k + a_col)]));
        ldmatrix_x2(b[0], b[1], smem_addr(&xs[b_row * kColumns + gemm_swz64(b_row, k + b_col)]));
        mma_f16(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[0], b[1]);
    }
}

// Leaves a tile's dots, the split's or chain's of the `kept` ones of an output, at the lines of
// their tokens: `token` its first.
__device__ __forceinline__ void gdn_split_leave(const GdnSplitCall& c, const float (&d)[4],
                                                int split, int kept, int lines, int lane, int m,
                                                int token) {
    const int t = token + 2 * (lane & 3), row = m + (lane >> 2);
    const std::int64_t next = std::int64_t(lines) * kept * 32; // the token after
    float* at = c.partial + (std::int64_t(t * lines + row / 32) * kept + split) * 32 + row % 32;
    if (t < c.tokens) {
        at[0] = d[0];
        at[8] = d[2];
    }
    if (t + 1 < c.tokens) {
        at[next]     = d[1];
        at[next + 8] = d[3];
    }
}

// Split CTA: the partial dots of 64 columns.
template <bool kQ8>
__device__ __forceinline__ void gdn_split_dots(const GdnSplitCall& c, unsigned char* smem,
                                               int split) {
    using namespace gdn_split;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, rows = 2 * c.H,
              lines = lines_of(c.H), token_tiles = (c.tokens + 7) / 8;
    auto* ws = reinterpret_cast<__half*>(smem); // [rows][kColumns], 16 x weight x gain
    auto* xs = ws + rows * kColumns;            // [8 token_tiles][kColumns], x / 16
    GdnSplitOperands<kQ8, kMostTokens> operands;
    operands.load(c, tid, rows, split, 0);
    operands.stage(c, tid, rows, ws, xs, 0, 8 * token_tiles);
    __syncthreads();

    // The CTA's columns of every 16 rows by 8 tokens.
    for (int tile = warp; tile < rows / 16 * token_tiles; tile += kWarps) {
        const int m = tile / token_tiles * 16, n = tile % token_tiles * 8;
        float d[4];
        gdn_split_tile(d, ws, xs, m, n);
        gdn_split_leave(c, d, split, c.grid.splits, lines, lane, m, n);
    }
    c.publish();
}

// Split CTA of a wide call: the splits of a chain for a tile of tokens, one after another, the next
// one's operands on their way meanwhile. A sum starts at minus zero, which changes no addend.
template <bool kQ8, bool SeparateFold = false, int RowLimit = gdn_split::kMostRows>
__device__ __forceinline__ void gdn_split_chain(const GdnSplitCall& c, unsigned char* smem,
                                                int index) {
    using namespace gdn_split;
    constexpr int kTokenTiles = kTileTokens / 8, kTiles = RowLimit / 16 * kTokenTiles / kWarps;
    const int warp = threadIdx.x >> 5, rows = 2 * c.H, chains = c.kept<true>(),
              chain = index % chains, first = index / chains * kTileTokens;
    auto* ws            = reinterpret_cast<__half*>(smem);
    auto* xs            = ws + rows * kColumns;
    const auto row_of   = [&](int i) { return (warp + i * kWarps) / kTokenTiles * 16; };
    const auto token_of = [&](int i) { return (warp + i * kWarps) % kTokenTiles * 8; };
    float sum[kTiles][4];
#pragma unroll
    for (int i = 0; i < kTiles; ++i) sum[i][0] = sum[i][1] = sum[i][2] = sum[i][3] = -0.0f;
    GdnSplitOperands<kQ8, kTileTokens, RowLimit> now, next;
    now.load(c, threadIdx.x, rows, chain, first);
#pragma unroll 1
    for (int k0 = chain * kColumns; k0 < c.D; k0 += chains * kColumns) {
        const int after = k0 / kColumns + chains;
        if (after * kColumns < c.D) next.load(c, threadIdx.x, rows, after, first);
        now.stage(c, threadIdx.x, rows, ws, xs, first, kTileTokens);
        __syncthreads();
#pragma unroll
        for (int i = 0; i < kTiles; ++i) {
            if (row_of(i) >= rows) continue;
            float d[4];
            gdn_split_tile(d, ws, xs, row_of(i), token_of(i));
#pragma unroll
            for (int e = 0; e < 4; ++e) sum[i][e] += d[e];
        }
        __syncthreads();
        now = next;
    }
#pragma unroll
    for (int i = 0; i < kTiles; ++i) {
        if (row_of(i) < rows)
            gdn_split_leave(c, sum[i], chain, chains, lines_of(c.H), threadIdx.x & 31, row_of(i),
                            first + token_of(i));
    }
    if constexpr (!SeparateFold) c.count();
}

// Norm CTA: the RMS scales and rows of h of kTokens tokens. The squares add up in the order of the
// SIMT form, whose 512 threads are two sums of each of these.
template <bool kWide, bool SeparateFold = false>
__device__ __forceinline__ void gdn_split_norms(const GdnSplitCall& c, unsigned char* smem,
                                                int first) {
    using namespace gdn_split;
    constexpr int kTokens = kWide ? kWideNormTokens : kNormTokens,
                  kLoads  = (kMostD / 8 + kThreads - 1) / kThreads;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto token = [&](int j) { return std::int64_t(min(first + j, c.tokens - 1)); };
    const auto at    = [&](int i) { return 8 * min(tid + i * kThreads, c.D / 8 - 1); };
    int4 nv[kLoads], xv[kTokens][kLoads];
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
        nv[i] = load_vec<int4>(c.norm + at(i));
#pragma unroll
        for (int j = 0; j < kTokens; ++j) xv[j][i] = load_vec<int4>(c.x + token(j) * c.D + at(i));
    }
    auto* sums     = reinterpret_cast<float*>(smem); // [kTokens][2][kWarps]
    float* inverse = sums + kTokens * 2 * kWarps;
#pragma unroll
    for (int j = 0; j < kTokens; ++j) {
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
    if (tid < kTokens) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 2 * kWarps; ++w) sum += sums[tid * 2 * kWarps + w];
        inverse[tid] = rsqrtf(sum / c.D + c.eps);
        if (first + tid < c.tokens) c.scales<kWide>()[first + tid] = inverse[tid];
    }
    if constexpr (SeparateFold)
        __syncthreads(); // inverse is shared by all warps
    else if constexpr (kWide)
        c.count();
    else
        c.publish();
#pragma unroll
    for (int j = 0; j < kTokens; ++j) {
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

// A wide fold takes one line per warp. A narrow fold still takes a line per four warps,
// which also sum the splits every kChains apart before the pairwise reduction.
template <bool kWide, bool SeparateFold = false>
__device__ __forceinline__ void gdn_split_folds(const GdnSplitCall& c, unsigned char* smem,
                                                int fold) {
    using namespace gdn_split;
    if constexpr (kWide && !SeparateFold) {
        if (threadIdx.x == 0) {
            while (c.counted() < c.grid.parts()) {}
        }
        __syncthreads();
        c.count();
    }
    const auto read = [](const auto* ptr) {
        if constexpr (SeparateFold)
            return *ptr;
        else
            return __ldcg(ptr);
    };
    if constexpr (kWide) {
        // A wide pass has one line per warp. Keep the two shuffle pairs
        // and the four group sums below in the same order within each lane.
        static_assert(kWideLines == kWarps && kChains == 16);
        const int lane = threadIdx.x & 31, line = fold * kWarps + threadIdx.x / 32;
        const int lines = lines_of(c.H), t = line / lines, row = (line % lines) * 32 + lane;
        if (t >= c.tokens || row >= 2 * c.H) return;
        const int kept  = c.kept<true>();
        const float* at = c.partial + static_cast<std::int64_t>(line) * kept * 32 + lane;
        float dot       = 0.0F;
#pragma unroll
        for (int q = 0; q < kChains; q += 4) {
            const auto term = [&](int i) { return i < kept ? read(at + i * 32) : 0.0F; };
            dot += (term(q) + term(q + 2)) + (term(q + 1) + term(q + 3));
        }
        dot *= read(c.scales<true>() + t);
        const auto out = static_cast<std::int64_t>(t) * c.H;
        if (row < c.H)
            c.g[out + row] = -expf(c.a_log[row]) * softplus(dot + c.bias[row]);
        else
            c.beta[out + row - c.H] = sigmoid(dot);
    } else {
        constexpr int kHalf = kWarps / kLines, kPairs = 1, kLoads = kMostD / kColumns / kChains;
        static_assert(4 * kHalf == kChains);
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, lines = lines_of(c.H),
                  rows = 2 * c.H;
        int line[kPairs];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) line[p] = kLines * (kPairs * fold + p) + warp / kHalf;
        const int part = 4 * (warp % kHalf) + (lane >> 3);
        bool on[kPairs];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) on[p] = line[p] < lines * c.tokens;
        // The per-head parameters do not depend on the producers. Issue their loads
        // before waiting, from the warp which will write this line's gates.
        float a_log[kPairs], bias[kPairs];
#pragma unroll
        for (int p = 0; p < kPairs; ++p) {
            const int row   = line[p] % lines * 32 + lane;
            const bool gate = on[p] && warp % kHalf == 0 && row < c.H;
            a_log[p]        = gate ? c.a_log[row] : 0.0F;
            bias[p]         = gate ? c.bias[row] : 0.0F;
        }
        if constexpr (!SeparateFold) c.enter_fold();
        float4 v[kPairs][kLoads];
        float scale[kPairs];
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const auto* parts = reinterpret_cast<const float4*>(
                                c.partial + (std::int64_t(line[p]) * c.kept<kWide>() + part) * 32) +
                            (lane & 7);
#pragma unroll
        for (int i = 0; i < kLoads; ++i) {
            v[p][i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (on[p] && part + i * kChains < c.kept<kWide>())
                v[p][i] = read(parts + i * kChains * 8);
        }
        scale[p] = on[p] ? read(c.scales<kWide>() + line[p] / lines) : 0.0f;
    }
    auto* dots = reinterpret_cast<float*>(smem); // [kPairs][kWarps][32]
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        float* sum = reinterpret_cast<float*>(&v[p][0]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int i = 1; i < kLoads; ++i) sum[q] += reinterpret_cast<const float*>(&v[p][i])[q];
            sum[q] += __shfl_xor_sync(0xffffffffU, sum[q], 16);
            sum[q] += __shfl_xor_sync(0xffffffffU, sum[q], 8);
        }
        if (lane < 8)
            *reinterpret_cast<float4*>(&dots[(p * kWarps + warp) * 32 + 4 * lane]) = v[p][0];
    }
    __syncthreads();
#pragma unroll
    for (int p = 0; p < kPairs; ++p) {
        const int row = line[p] % lines * 32 + lane;
        if (!on[p] || warp % kHalf != 0 || row >= rows) continue;
        float dot = 0.0f;
#pragma unroll
        for (int w = 0; w < kHalf; ++w) dot += dots[(p * kWarps + warp + w) * 32 + lane];
        dot *= scale[p];
        const std::int64_t out = std::int64_t(line[p] / lines) * c.H;
        if (row < c.H) {
            c.g[out + row] = -expf(a_log[p]) * softplus(dot + bias[p]);
        } else {
            c.beta[out + row - c.H] = sigmoid(dot);
        }
    }
    }
}

template <bool kQ8, int RowLimit = gdn_split::kMostRows>
__global__ __launch_bounds__(gdn_split::kThreads,
                             2) void gdn_control_parts_kernel(const GdnSplitCall c) {
    using namespace gdn_split;
    extern __shared__ __align__(16) unsigned char smem[];
    const int index = blockIdx.x;
    if (index < c.grid.splits)
        gdn_split_chain<kQ8, true, RowLimit>(c, smem, index);
    else
        gdn_split_norms<true, true>(c, smem, (index - c.grid.splits) * kWideNormTokens);
}

__global__
__launch_bounds__(gdn_split::kThreads) void gdn_control_fold_kernel(const GdnSplitCall c) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    gdn_split_folds<true, true>(c, nullptr, blockIdx.x);
}

// Four CTAs an SM, so that a board of 32 SMs holds a call of the 27B at once; two of a wide call's,
// whose chains keep the next split's operands beside this one's.
template <bool kQ8, bool kWide, int RowLimit = gdn_split::kMostRows>
__global__
__launch_bounds__(gdn_split::kThreads,
                  (kWide ? 2 : 4)) void gdn_norm_gating_split_k_kernel(const GdnSplitCall c) {
    // A programmatic dependent (the GDN input projection, which reads h) may launch now: it waits
    // for this kernel before it reads, and streams its weights meanwhile.
    using namespace gdn_split;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    extern __shared__ __align__(16) unsigned char smem[];
    const int index = blockIdx.x;
    if (index < c.grid.splits) {
        if constexpr (kWide) {
            gdn_split_chain<kQ8, false, RowLimit>(c, smem, index);
        } else {
            gdn_split_dots<kQ8>(c, smem, index);
        }
    } else if (index < c.grid.parts()) {
        gdn_split_norms<kWide>(c, smem,
                               (index - c.grid.splits) * (kWide ? kWideNormTokens : kNormTokens));
    } else {
        gdn_split_folds<kWide>(c, smem, index - c.grid.parts());
    }
}

} // namespace ninferno::ops::detail
