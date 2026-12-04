// ninferno::ops - the Qwen4 PLE / engram Ops (contracts in ninferno/ops/qwen4_ple.h).
//
// qwen4_ple_embed / gather: a warp per (column, table row), each lane four values; the hash runs
// in every lane of the warp (no dependent load before the table read, which on a host-mapped
// table is a PCIe round trip). qwen4_ple_post: one cooperative kernel in phases split by grid
// barriers: (1) per (column, stream, 256-channel chunk) the partial sums the gate needs (sum k^2,
// sum r^2, sum k wk r wq, and a 64-channel share of sum v^2); (2) per (row, 256 channels) the gate
// and norm factors of the row and its three conv ancestors, then gated, u, the dilated conv (the
// ancestors' u recomputed from value, not stored), SiLU and the residual add, every load of a
// thread issued before its one store; (3) plain calls only, after a second barrier: the conv
// state's shift, so no block replaces a state another block still reads.
#include "ninferno/ops/qwen4_ple.h"

#include "core/device.h" // CUDA_CHECK
#include "core/device_class.h"

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

namespace cg = cooperative_groups;

void need(bool ok, const char* op, const std::string& what) {
    if (!ok) { throw std::invalid_argument(std::string(op) + ": " + what); }
}

void check_hash(const Qwen4PleHash& h, const char* op) {
    need(h.ngram >= 2 && h.ngram <= kQwen4PleMaxNgram, op,
         "ngram must be 2.." + std::to_string(kQwen4PleMaxNgram));
    need(h.heads_per_ngram >= 1 && h.heads() <= kQwen4PleMaxHeads, op,
         "heads must be 1.." + std::to_string(kQwen4PleMaxHeads));
    for (int i = 0; i < h.heads(); ++i) {
        need(h.head_vocab[i] > 0 &&
                 std::uint64_t(h.head_offsets[i]) + h.head_vocab[i] <= 0x80000000ULL,
             op, "head ranges must be non-empty and fit int32");
    }
}

// ---------------------------------------------------------------------------------------------
// hash

// The rows of one n-gram size n of a column whose window has already been cut (ctx: ngram tokens).
__host__ __device__ inline std::uint64_t ngram_mix(const Qwen4PleHash& h, const long long* ctx,
                                                   int n) {
    std::uint64_t mixed = std::uint64_t(ctx[0]) * h.multipliers[0];
    for (int j = 1; j < n; ++j) { mixed ^= std::uint64_t(ctx[j]) * h.multipliers[j]; }
    return mixed;
}

// set_input's window: an EOS (or a missing token) at or before s cuts everything from s on.
__host__ __device__ inline void cut_window(const Qwen4PleHash& h, const std::int32_t* in,
                                           long long* ctx) {
    ctx[0]   = in[0];
    bool cut = false;
    for (int s = 1; s < h.ngram; ++s) {
        const std::int32_t t = cut ? -1 : in[s];
        cut                  = cut || t < 0 || t == h.eos;
        ctx[s]               = cut ? h.eos : t;
    }
}

__host__ __device__ inline std::int32_t head_row(const Qwen4PleHash& h, const long long* ctx,
                                                 int head) {
    const int n = head / h.heads_per_ngram + 2;
    return std::int32_t(ngram_mix(h, ctx, n) % h.head_vocab[head] + h.head_offsets[head]);
}

// The row d steps back from row t of one sequence: >= 0 a row of the call, else -e, the walk left
// the call's rows e (>= 1) positions before the root. parents: this sequence's [T] or null (t - 1).
__device__ __forceinline__ int ancestor(const std::int32_t* parents, int t, int d) {
    if (parents == nullptr) { return t >= d ? t - d : -(d - t); }
    int cur = t;
    for (int i = 1; i <= d; ++i) {
        const int p = parents[cur];
        if (p < 0) { return -(d - i + 1); }
        cur = p;
    }
    return cur;
}

// The context (own token first, then 1 .. ngram-1 back) of column j.
__device__ __forceinline__ void column_context(const Qwen4PleHash& h, const Qwen4PleTokens& tk,
                                               int j, std::int32_t* in) {
    if (tk.context != nullptr) {
        for (int s = 0; s < h.ngram; ++s) { in[s] = tk.context[s + h.ngram * j]; }
        return;
    }
    const int T = tk.rows_per_sequence, b = j / T, t = j - b * T;
    const std::int32_t* tok  = tk.tokens + std::int64_t(b) * T;
    const std::int32_t* par  = tk.parents != nullptr ? tk.parents + std::int64_t(b) * T : nullptr;
    const int slot           = tk.slots != nullptr ? tk.slots[b] : b;
    const std::int32_t* hist = tk.history + std::int64_t(slot) * (h.ngram - 1);
    in[0]                    = tok[t];
    for (int s = 1; s < h.ngram; ++s) {
        const int a = ancestor(par, t, s);
        in[s]       = a >= 0 ? tok[a] : hist[-a - 1];
    }
}

__global__ void ple_rows_kernel(Qwen4PleHash h, Qwen4PleTokens tk, int columns,
                                std::int32_t* rows) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= columns) { return; }
    std::int32_t in[kQwen4PleMaxNgram];
    long long ctx[kQwen4PleMaxNgram];
    column_context(h, tk, j, in);
    cut_window(h, in, ctx);
    for (int head = 0, heads = (h.ngram - 1) * h.heads_per_ngram; head < heads; ++head) {
        rows[head + std::int64_t(heads) * j] = head_row(h, ctx, head);
    }
}

// ---------------------------------------------------------------------------------------------
// gather

enum class TableFormat { Iq4Nl, Q5_1, Q8, Bf16 };

struct TableView {
    const std::uint8_t* codes  = nullptr;
    const std::uint8_t* high   = nullptr;
    const std::uint8_t* scales = nullptr;
    std::int64_t q8_row_bytes  = 0; // Q8 RowSplit: padded K bytes a row
    std::int64_t rows          = 0;
};

// kvalues_iq4nl[q] by byte selection from four packed words (no table in memory).
__device__ __forceinline__ float iq4nl_value(unsigned q) {
    constexpr unsigned kW0 = 0xBFAD9881u; // -127 -104 -83 -65
    constexpr unsigned kW1 = 0xF6EADDCFu; // -49 -35 -22 -10
    constexpr unsigned kW2 = 0x26190D01u; // 1 13 25 38
    constexpr unsigned kW3 = 0x71594535u; // 53 69 89 113
    const unsigned lo      = __byte_perm(kW0, kW1, q & 7u);
    const unsigned hi      = __byte_perm(kW2, kW3, q & 7u);
    const unsigned b       = (q & 8u) ? hi : lo;
    return float(static_cast<signed char>(b & 0xffu));
}

__device__ __forceinline__ float half_at(const std::uint8_t* p, std::int64_t index) {
    return __half2float(__ushort_as_half(reinterpret_cast<const unsigned short*>(p)[index]));
}

// The four values 4 lane .. 4 lane + 3 of table row `row`, times scale.
template <TableFormat F>
__device__ __forceinline__ float4 decode4(const TableView& t, std::int64_t row, int lane,
                                          float scale) {
    float v[4];
    if constexpr (F == TableFormat::Bf16) {
        const uint2 w = *reinterpret_cast<const uint2*>(t.codes + (row * 128 + 4 * lane) * 2);
        v[0]          = __uint_as_float(w.x << 16);
        v[1]          = __uint_as_float(w.x & 0xffff0000u);
        v[2]          = __uint_as_float(w.y << 16);
        v[3]          = __uint_as_float(w.y & 0xffff0000u);
    } else if constexpr (F == TableFormat::Q8) {
        const std::int64_t blk = row * (t.q8_row_bytes / 32) + (lane >> 3);
        const unsigned w =
            *reinterpret_cast<const unsigned*>(t.codes + row * t.q8_row_bytes + 4 * lane);
        const float d = half_at(t.scales, blk);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __fmul_rn(float(static_cast<signed char>((w >> (8 * i)) & 0xffu)), d);
        }
    } else {
        const std::int64_t blk = row * 4 + (lane >> 3);
        const int p            = (4 * lane) & 31; // first value within the 32-value block
        const unsigned w       = *reinterpret_cast<const unsigned*>(t.codes + blk * 16 + (p & 15));
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned byte = (w >> (8 * i)) & 0xffu;
            unsigned q          = p < 16 ? (byte & 0xfu) : (byte >> 4);
            if constexpr (F == TableFormat::Iq4Nl) {
                v[i] = __fmul_rn(half_at(t.scales, blk), iq4nl_value(q));
            } else {
                const unsigned qh = reinterpret_cast<const unsigned*>(t.high)[blk];
                q |= ((qh >> (p + i)) & 1u) << 4;
                v[i] = __fadd_rn(__fmul_rn(float(q), half_at(t.scales, 2 * blk)),
                                 half_at(t.scales, 2 * blk + 1));
            }
        }
    }
    return make_float4(v[0] * scale, v[1] * scale, v[2] * scale, v[3] * scale);
}

// Row source: rows (I32 [heads, N]) or the hash of a token form.
struct RowSource {
    const std::int32_t* rows = nullptr;
    Qwen4PleHash hash{};
    Qwen4PleTokens tokens{};
    int heads = 0;
};

template <TableFormat F, bool Bf16Out>
__global__ void __launch_bounds__(256)
    ple_gather_kernel(RowSource src, TableView table, float scale, void* out, int columns) {
    const int item = int((blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (item >= columns * src.heads) { return; }
    const int j = item / src.heads, head = item - j * src.heads;
    std::int64_t row;
    if (src.rows != nullptr) {
        row = src.rows[item];
    } else {
        std::int32_t in[kQwen4PleMaxNgram];
        long long ctx[kQwen4PleMaxNgram];
        column_context(src.hash, src.tokens, j, in);
        cut_window(src.hash, in, ctx);
        row = head_row(src.hash, ctx, head);
    }
    const float4 v        = decode4<F>(table, row, lane, scale);
    const std::int64_t at = std::int64_t(item) * 128 + 4 * lane;
    if constexpr (Bf16Out) {
        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
        uint2 w;
        w.x = *reinterpret_cast<const unsigned*>(&a);
        w.y = *reinterpret_cast<const unsigned*>(&b);
        *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + at) = w;
    } else {
        *reinterpret_cast<float4*>(static_cast<float*>(out) + at) = v;
    }
}

TableView table_view(const Weight& w, TableFormat& format, const char* op) {
    need(w.k == kQwen4PleHeadDim && w.n > 0 && w.qdata != nullptr, op,
         "table must be a non-empty [rows, 128] weight");
    TableView t;
    t.codes  = static_cast<const std::uint8_t*>(w.qdata);
    t.high   = static_cast<const std::uint8_t*>(w.qhigh);
    t.scales = static_cast<const std::uint8_t*>(w.scales);
    t.rows   = w.n;
    switch (w.qtype) {
    case QType::GGML_IQ4_NL:
        need(w.layout == QuantLayout::GgmlPlanes && t.scales != nullptr, op,
             "IQ4_NL table must be GgmlPlanes");
        format = TableFormat::Iq4Nl;
        break;
    case QType::GGML_Q5_1:
        need(w.layout == QuantLayout::GgmlPlanes && t.scales != nullptr && t.high != nullptr, op,
             "Q5_1 table must be GgmlPlanes");
        format = TableFormat::Q5_1;
        break;
    case QType::Q8_G32_FP16:
        need(w.layout == QuantLayout::RowSplit && t.scales != nullptr && w.padded_shape[1] >= 128 &&
                 w.padded_shape[1] % 32 == 0,
             op, "Q8 table must be RowSplit");
        t.q8_row_bytes = w.padded_shape[1];
        format         = TableFormat::Q8;
        break;
    case QType::BF16:
        need(w.layout == QuantLayout::Contiguous || w.layout == QuantLayout::RowSplit, op,
             "BF16 table must be contiguous");
        format = TableFormat::Bf16;
        break;
    default:
        need(false, op, "table must be GGML_IQ4_NL, GGML_Q5_1, Q8_G32_FP16 or BF16");
    }
    return t;
}

void launch_gather(const RowSource& src, const Weight& table, float scale, Tensor& out, int columns,
                   cudaStream_t stream, const char* op) {
    TableFormat format{};
    const TableView view = table_view(table, format, op);
    need(out.data != nullptr && out.is_contiguous() &&
             (out.dtype == DType::BF16 || out.dtype == DType::FP32) &&
             out.ne[0] == src.heads * kQwen4PleHeadDim && out.ne[1] == columns &&
             aligned_to(out.data, 16),
         op, "out must be contiguous 16-byte-aligned BF16 or FP32 [heads * 128, N]");
    const std::int64_t threads = std::int64_t(columns) * src.heads * 32;
    const unsigned blocks      = unsigned((threads + 255) / 256);
    const bool bf16            = out.dtype == DType::BF16;
    auto go                    = [&](auto kernel) {
        kernel<<<blocks, 256, 0, stream>>>(src, view, scale, out.data, columns);
    };
    switch (format) {
    case TableFormat::Iq4Nl:
        bf16 ? go(ple_gather_kernel<TableFormat::Iq4Nl, true>)
             : go(ple_gather_kernel<TableFormat::Iq4Nl, false>);
        break;
    case TableFormat::Q5_1:
        bf16 ? go(ple_gather_kernel<TableFormat::Q5_1, true>)
             : go(ple_gather_kernel<TableFormat::Q5_1, false>);
        break;
    case TableFormat::Q8:
        bf16 ? go(ple_gather_kernel<TableFormat::Q8, true>)
             : go(ple_gather_kernel<TableFormat::Q8, false>);
        break;
    case TableFormat::Bf16:
        bf16 ? go(ple_gather_kernel<TableFormat::Bf16, true>)
             : go(ple_gather_kernel<TableFormat::Bf16, false>);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void check_tokens(const Qwen4PleHash& h, const Qwen4PleTokens& tk, int columns, const char* op) {
    need(columns >= 1, op, "N must be positive");
    need((tk.context != nullptr) != (tk.tokens != nullptr), op,
         "exactly one of the context and chain forms must be set");
    if (tk.tokens != nullptr) {
        need(tk.history != nullptr && tk.rows_per_sequence >= 1 && tk.sequences >= 1 &&
                 tk.rows_per_sequence * tk.sequences == columns,
             op, "chain form needs history and T * B == N");
    }
    (void)h;
}

// ---------------------------------------------------------------------------------------------
// post

constexpr int kPostThreads   = 256;
constexpr int kStreamChunks  = kQwen4PleHidden / kPostThreads;   // 8 chunks of 256 a stream
constexpr int kChannelBlocks = kQwen4PleStreams * kStreamChunks; // 32

struct PostArgs {
    const __nv_bfloat16* key;
    std::int64_t key_ld; // elements between columns
    const __nv_bfloat16* value;
    std::int64_t value_ld;
    const float* r_in;
    float* r_out;
    const float* norm_key;
    const float* norm_query;
    const float* norm_conv;
    const float* conv;
    float eps;
    float* state;
    std::int64_t slot_stride;
    const std::int32_t* slots;
    const std::int32_t* parents;
    float* normalized;
    float4* part; // [N][4 streams][8 chunks]: sum k^2, sum r^2, sum k wk r wq, share of sum v^2
    int T, B, N;
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); }
    return v;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// The gate and the norm factor of u (g / sqrt(g^2 mean(v^2) + eps)) of column j, stream s, from
// phase 1's partial sums (fixed order: the result is the same in every block and call).
__device__ __forceinline__ void row_gate(const PostArgs& a, int j, int s, float& gate, float& nsc) {
    const float inv_h = 1.0f / float(kQwen4PleHidden);
    const float4* p   = a.part + std::int64_t(j) * kChannelBlocks;
    float sk = 0, sr = 0, sd = 0, sv = 0;
    for (int i = 0; i < kStreamChunks; ++i) {
        const float4 v = p[s * kStreamChunks + i];
        sk += v.x;
        sr += v.y;
        sd += v.z;
    }
    for (int i = 0; i < kChannelBlocks; ++i) { sv += p[i].w; }
    const float rk = 1.0f / sqrtf(sk * inv_h + a.eps);
    const float rq = 1.0f / sqrtf(sr * inv_h + a.eps);
    const float sc = sd * rk * rq / sqrtf(float(kQwen4PleHidden));
    const float sg = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    gate           = sigmoid(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    nsc            = gate / sqrtf(gate * gate * (sv * inv_h) + a.eps);
}

__global__ void __launch_bounds__(kPostThreads) ple_post_kernel(PostArgs a) {
    __shared__ float4 red[kPostThreads / 32];
    __shared__ float gate_cache[4];
    __shared__ float nsc_cache[kQwen4PleConvHistory];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // Phase 1: the partial sums of every (column, stream, chunk).
    const int items1 = a.N * kChannelBlocks;
    for (int item = blockIdx.x; item < items1; item += gridDim.x) {
        const int j = item / kChannelBlocks, sq = item - j * kChannelBlocks;
        const int s = sq / kStreamChunks, q = sq - s * kStreamChunks;
        const int c   = s * kQwen4PleHidden + q * kPostThreads + tid;
        const float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        const float r = a.r_in[std::int64_t(j) * kQwen4PleChannels + c];
        float4 acc    = make_float4(k * k, r * r, (k * a.norm_key[c]) * (r * a.norm_query[c]), 0);
        if (tid < 64) {
            const float v = __bfloat162float(a.value[std::int64_t(j) * a.value_ld + sq * 64 + tid]);
            acc.w         = v * v;
        }
        acc.x = warp_sum(acc.x);
        acc.y = warp_sum(acc.y);
        acc.z = warp_sum(acc.z);
        acc.w = warp_sum(acc.w);
        if (lane == 0) { red[warp] = acc; }
        __syncthreads();
        if (tid == 0) {
            float4 t = red[0];
            for (int w = 1; w < kPostThreads / 32; ++w) {
                t.x += red[w].x;
                t.y += red[w].y;
                t.z += red[w].z;
                t.w += red[w].w;
            }
            a.part[item] = t;
        }
        __syncthreads();
    }

    cg::this_grid().sync();

    // Phase 2: one row of 256 channels an item. The row and its three conv ancestors get their
    // gate and norm factor from the partial sums (threads 0..3), then every thread loads its
    // channel of the four u (or the state's columns) at once: no load waits on a store.
    const bool tree  = a.parents != nullptr;
    const int items2 = kChannelBlocks * a.N;
    for (int item = blockIdx.x; item < items2; item += gridDim.x) {
        const int cb = item % kChannelBlocks, j = item / kChannelBlocks;
        const int b = j / a.T, t = j - b * a.T, s = cb / kStreamChunks;
        const std::int32_t* par = tree ? a.parents + std::int64_t(b) * a.T : nullptr;
        // rows[0] = t, rows[i] = the ancestor at 3 i (or -e: e positions before the call)
        int rows[4];
        rows[0] = t;
#pragma unroll
        for (int i = 1; i < 4; ++i) { rows[i] = ancestor(par, t, 3 * i); }
        if (tid < 4 && rows[tid] >= 0) {
            float g, n;
            row_gate(a, b * a.T + rows[tid], s, g, n);
            gate_cache[tid] = g;
            nsc_cache[tid]  = n;
        }
        __syncthreads();
        const int cin         = (cb - s * kStreamChunks) * kPostThreads + tid; // within the stream
        const int c           = s * kQwen4PleHidden + cin;
        const int slot        = a.slots != nullptr ? a.slots[b] : b;
        const float* st       = a.state + std::int64_t(slot) * a.slot_stride + c;
        const std::int64_t at = std::int64_t(j) * kQwen4PleChannels + c;
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] =
                rows[i] >= 0
                    ? __bfloat162float(a.value[std::int64_t(b * a.T + rows[i]) * a.value_ld + cin])
                    : st[std::int64_t(kQwen4PleConvHistory + rows[i]) * kQwen4PleChannels];
        }
        const float r_in = a.r_in[at];
        const float wn   = a.norm_conv[c];
        const float4 w   = reinterpret_cast<const float4*>(a.conv)[c];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (rows[i] >= 0) { x[i] = x[i] * nsc_cache[i] * wn; } // value -> u
        }
        const float v0 = __bfloat162float(a.value[std::int64_t(j) * a.value_ld + cin]);
        float y        = w.w * x[0];
        y              = fmaf(w.z, x[1], y);
        y              = fmaf(w.y, x[2], y);
        y              = fmaf(w.x, x[3], y);
        a.r_out[at]    = r_in + (v0 * gate_cache[0] + y * sigmoid(y));
        if (a.normalized != nullptr) { a.normalized[at] = x[0]; }
        __syncthreads();
    }
    if (tree) { return; }

    // Phase 3 (plain calls): each state becomes the last nine u of (state ++ rows), after every
    // read of it above.
    cg::this_grid().sync();
    const int items3 = kChannelBlocks * a.B;
    for (int item = blockIdx.x; item < items3; item += gridDim.x) {
        const int cb = item % kChannelBlocks, b = item / kChannelBlocks, s = cb / kStreamChunks;
        const int first = a.T - kQwen4PleConvHistory; // the row state column 0 takes (if >= 0)
        if (tid < kQwen4PleConvHistory && first + tid >= 0) {
            float g, n;
            row_gate(a, b * a.T + first + tid, s, g, n);
            nsc_cache[tid] = n;
        }
        __syncthreads();
        const int cin  = (cb - s * kStreamChunks) * kPostThreads + tid;
        const int c    = s * kQwen4PleHidden + cin;
        const int slot = a.slots != nullptr ? a.slots[b] : b;
        float* st      = a.state + std::int64_t(slot) * a.slot_stride + c;
        const float wn = a.norm_conv[c];
        // every source first (column T + m of the old state, or a row's u), then the nine stores
        float u[kQwen4PleConvHistory];
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) {
            const int row = first + m;
            u[m]          = row < 0
                                ? st[std::int64_t(a.T + m) * kQwen4PleChannels]
                                : __bfloat162float(a.value[std::int64_t(b * a.T + row) * a.value_ld + cin]) *
                             nsc_cache[m] * wn;
        }
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) {
            st[std::int64_t(m) * kQwen4PleChannels] = u[m];
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------------------------
// commit

__global__ void ple_commit_kernel(float* state, std::int64_t slot_stride, const std::int32_t* slots,
                                  const float* normalized, const std::int32_t* parents,
                                  const std::int32_t* tips, int T, const std::int32_t* tokens,
                                  std::int32_t* history, int entries) {
    const int b = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    const int tip = tips[b];
    if (tip < 0) { return; }
    const int slot          = slots != nullptr ? slots[b] : b;
    const std::int32_t* par = parents != nullptr ? parents + std::int64_t(b) * T : nullptr;
    if (c < kQwen4PleChannels) {
        float* st = state + std::int64_t(slot) * slot_stride + c;
        float old[kQwen4PleConvHistory], next[kQwen4PleConvHistory];
#pragma unroll
        for (int i = 0; i < kQwen4PleConvHistory; ++i) {
            old[i] = st[std::int64_t(i) * kQwen4PleChannels];
        }
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) {
            const int an = ancestor(par, tip, kQwen4PleConvHistory - 1 - m);
            float u      = 0;
            if (an >= 0) {
                u = normalized[(std::int64_t(b) * T + an) * kQwen4PleChannels + c];
            } else {
#pragma unroll
                for (int i = 0; i < kQwen4PleConvHistory; ++i) {
                    if (i == kQwen4PleConvHistory + an) { u = old[i]; }
                }
            }
            next[m] = u;
        }
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) {
            st[std::int64_t(m) * kQwen4PleChannels] = next[m];
        }
    }
    if (history != nullptr && blockIdx.x == 0 && threadIdx.x == 0) {
        std::int32_t* h = history + std::int64_t(slot) * entries;
        std::int32_t old[kQwen4PleMaxNgram - 1], next[kQwen4PleMaxNgram - 1];
        for (int e = 0; e < entries; ++e) { old[e] = h[e]; }
        for (int e = 0; e < entries; ++e) {
            const int an = ancestor(par, tip, e);
            next[e]      = an >= 0 ? tokens[std::int64_t(b) * T + an] : old[-an - 1];
        }
        for (int e = 0; e < entries; ++e) { h[e] = next[e]; }
    }
}

void need_f32(const Tensor& t, std::int64_t numel, const char* op, const char* name) {
    need(t.data != nullptr && t.dtype == DType::FP32 && t.is_contiguous() && t.numel() == numel, op,
         std::string(name) + " must be contiguous FP32 with " + std::to_string(numel) + " values");
}

void need_columns_bf16(const Tensor& t, int rows, int columns, const char* op, const char* name) {
    need(t.data != nullptr && t.dtype == DType::BF16 && t.ne[0] == rows && t.ne[1] == columns &&
             t.ne[2] == 1 && t.ne[3] == 1 && t.nb[0] == 2 && t.nb[1] % 16 == 0 &&
             t.nb[1] >= std::int64_t(rows) * 2 && aligned_to(t.data, 16),
         op,
         std::string(name) + " must be BF16 [" + std::to_string(rows) +
             ", N] with contiguous columns at a 16-byte stride");
}

} // namespace

void qwen4_ple_hash_rows(const Qwen4PleHash& hash, const std::int32_t* context,
                         std::int32_t* rows) {
    check_hash(hash, "qwen4_ple_hash_rows");
    long long ctx[kQwen4PleMaxNgram];
    cut_window(hash, context, ctx);
    for (int head = 0; head < hash.heads(); ++head) { rows[head] = head_row(hash, ctx, head); }
}

void qwen4_ple_rows(const Qwen4PleHash& hash, const Qwen4PleTokens& tokens, std::int32_t columns,
                    Tensor& rows, cudaStream_t stream) {
    constexpr const char* op = "qwen4_ple_rows";
    check_hash(hash, op);
    check_tokens(hash, tokens, columns, op);
    need(rows.data != nullptr && rows.dtype == DType::I32 && rows.is_contiguous() &&
             rows.numel() == std::int64_t(hash.heads()) * columns,
         op, "rows must be contiguous I32 [heads, N]");
    ple_rows_kernel<<<unsigned((columns + 127) / 128), 128, 0, stream>>>(
        hash, tokens, columns, static_cast<std::int32_t*>(rows.data));
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_ple_gather(const Tensor& rows, const Weight& table, float scale, Tensor& out,
                      cudaStream_t stream) {
    constexpr const char* op = "qwen4_ple_gather";
    need(rows.data != nullptr && rows.dtype == DType::I32 && rows.is_contiguous() &&
             rows.ne[0] >= 1 && rows.ne[0] <= kQwen4PleMaxHeads,
         op, "rows must be contiguous I32 [heads, N]");
    RowSource src;
    src.rows  = static_cast<const std::int32_t*>(rows.data);
    src.heads = rows.ne[0];
    launch_gather(src, table, scale, out, int(rows.numel() / rows.ne[0]), stream, op);
}

void qwen4_ple_embed(const Qwen4PleHash& hash, const Qwen4PleTokens& tokens, std::int32_t columns,
                     const Weight& table, float scale, Tensor& out, cudaStream_t stream) {
    constexpr const char* op = "qwen4_ple_embed";
    check_hash(hash, op);
    check_tokens(hash, tokens, columns, op);
    RowSource src;
    src.hash   = hash;
    src.tokens = tokens;
    src.heads  = hash.heads();
    launch_gather(src, table, scale, out, columns, stream, op);
}

std::size_t qwen4_ple_post_workspace_bytes(std::int32_t columns) {
    return std::size_t(columns) * kChannelBlocks * sizeof(float4);
}

void qwen4_ple_post(const Tensor& key, const Tensor& value, const Tensor& residual_in,
                    Tensor& residual_out, const Qwen4PleWeights& weights,
                    const Qwen4PleConvState& state, const Qwen4PleRound& round,
                    std::int32_t rows_per_sequence, std::int32_t sequences, const Tensor& workspace,
                    cudaStream_t stream) {
    constexpr const char* op = "qwen4_ple_post";
    const int T = rows_per_sequence, B = sequences;
    need(T >= 1 && B >= 1, op, "T and B must be positive");
    const int N = T * B;
    need_columns_bf16(key, kQwen4PleChannels, N, op, "key");
    need_columns_bf16(value, kQwen4PleHidden, N, op, "value");
    need_f32(residual_in, std::int64_t(kQwen4PleChannels) * N, op, "residual_in");
    need_f32(residual_out, std::int64_t(kQwen4PleChannels) * N, op, "residual_out");
    need(residual_in.data == residual_out.data ||
             !overlaps(residual_in.data, residual_in.bytes(), residual_out.data,
                       residual_out.bytes()),
         op, "residual_in and residual_out must be the same storage or disjoint");
    need_f32(weights.norm_key, kQwen4PleChannels, op, "norm_key");
    need_f32(weights.norm_query, kQwen4PleChannels, op, "norm_query");
    need_f32(weights.norm_conv, kQwen4PleChannels, op, "norm_conv");
    need_f32(weights.conv, std::int64_t(kQwen4PleConvKernel) * kQwen4PleChannels, op, "conv");
    // The shape pins the layout the artifact stores: a taps-major [8192, 4] is refused, not
    // misread.
    need(weights.conv.ne[0] == kQwen4PleConvKernel && weights.conv.ne[1] == kQwen4PleChannels, op,
         "conv must be [4, 8192] (conv[k + 4 c], channel-major)");
    need(aligned_to(weights.conv.data, 16), op, "conv must be 16-byte aligned");
    need(state.data != nullptr &&
             ((B == 1 && state.slots == nullptr) ||
              state.slot_stride >= std::int64_t(kQwen4PleChannels) * kQwen4PleConvHistory),
         op, "the conv state needs a plane of 8192 x 9 floats a slot");
    need((round.parents == nullptr) == (round.normalized == nullptr), op,
         "a round sets both parents and normalized");
    const bool tree = round.parents != nullptr;
    need(!tree || T <= kQwen4PleMaxRoundRows, op,
         "a round takes at most " + std::to_string(kQwen4PleMaxRoundRows) + " rows a sequence");
    need(workspace.data != nullptr && workspace.bytes() >= qwen4_ple_post_workspace_bytes(N) &&
             aligned_to(workspace.data, 16),
         op, "workspace must hold qwen4_ple_post_workspace_bytes(N)");

    PostArgs a{};
    a.key         = static_cast<const __nv_bfloat16*>(key.data);
    a.key_ld      = key.nb[1] / 2;
    a.value       = static_cast<const __nv_bfloat16*>(value.data);
    a.value_ld    = value.nb[1] / 2;
    a.r_in        = static_cast<const float*>(residual_in.data);
    a.r_out       = static_cast<float*>(residual_out.data);
    a.norm_key    = static_cast<const float*>(weights.norm_key.data);
    a.norm_query  = static_cast<const float*>(weights.norm_query.data);
    a.norm_conv   = static_cast<const float*>(weights.norm_conv.data);
    a.conv        = static_cast<const float*>(weights.conv.data);
    a.eps         = weights.eps;
    a.state       = state.data;
    a.slot_stride = state.slot_stride;
    a.slots       = state.slots;
    a.parents     = round.parents;
    a.normalized  = round.normalized;
    a.part        = static_cast<float4*>(workspace.data);
    a.T           = T;
    a.B           = B;
    a.N           = N;

    const int items1 = N * kChannelBlocks, items2 = items1;
    // every block of a cooperative grid resides at once: size it from the compiled kernel
    const int resident = kernel_resident_ctas_per_sm(reinterpret_cast<const void*>(ple_post_kernel),
                                                     kPostThreads, 0);
    const int capacity = resident * current_device_class().sms;
    need(capacity > 0, op, "the post kernel cannot reside on this device");
    const int blocks = std::max(1, std::min(std::max(items1, items2), capacity));

    cudaLaunchConfig_t config{};
    config.gridDim          = dim3(unsigned(blocks));
    config.blockDim         = dim3(kPostThreads);
    config.dynamicSmemBytes = 0;
    config.stream           = stream;
    cudaLaunchAttribute cooperative{};
    cooperative.id              = cudaLaunchAttributeCooperative;
    cooperative.val.cooperative = 1;
    config.attrs                = &cooperative;
    config.numAttrs             = 1;
    CUDA_CHECK(cudaLaunchKernelEx(&config, ple_post_kernel, a));
}

void qwen4_ple_commit(const Qwen4PleConvState& state, const Tensor& normalized,
                      const std::int32_t* parents, const std::int32_t* tips,
                      std::int32_t rows_per_sequence, std::int32_t sequences,
                      const std::int32_t* tokens, std::int32_t* history,
                      std::int32_t history_entries, cudaStream_t stream) {
    constexpr const char* op = "qwen4_ple_commit";
    const int T = rows_per_sequence, B = sequences;
    need(T >= 1 && B >= 1 && tips != nullptr, op, "T, B and tips are required");
    need_f32(normalized, std::int64_t(kQwen4PleChannels) * T * B, op, "normalized");
    need(state.data != nullptr, op, "the conv state is required");
    need(history == nullptr ||
             (tokens != nullptr && history_entries >= 1 && history_entries < kQwen4PleMaxNgram),
         op, "a token history needs tokens and 1..ngram-1 entries");
    const dim3 grid(unsigned(kQwen4PleChannels / 256), unsigned(B));
    ple_commit_kernel<<<grid, 256, 0, stream>>>(state.data, state.slot_stride, state.slots,
                                                static_cast<const float*>(normalized.data), parents,
                                                tips, T, tokens, history, history_entries);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops
