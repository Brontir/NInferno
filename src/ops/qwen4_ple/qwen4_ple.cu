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

#include "core/cooperative_launch.cuh"
#include "core/device.h" // CUDA_CHECK

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>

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
template <int N = 0>
__host__ __device__ inline void cut_window(const Qwen4PleHash& h, const std::int32_t* in,
                                           long long* ctx) {
    ctx[0]   = in[0];
    bool cut = false;
    for (int s = 1; s < (N ? N : h.ngram); ++s) {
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
template <int N = 0>
__device__ __forceinline__ void column_context(const Qwen4PleHash& h, const Qwen4PleTokens& tk,
                                               int j, std::int32_t* in) {
    const int size = N ? N : h.ngram;
    if (tk.context != nullptr) {
        for (int s = 0; s < size; ++s) { in[s] = tk.context[s + size * j]; }
        return;
    }
    const int T = tk.rows_per_sequence, b = j / T, t = j - b * T;
    const std::int32_t* tok  = tk.tokens + std::int64_t(b) * T;
    const std::int32_t* par  = tk.parents != nullptr ? tk.parents + std::int64_t(b) * T : nullptr;
    const int slot           = tk.slots != nullptr ? tk.slots[b] : b;
    const std::int32_t* hist = tk.history + std::int64_t(slot) * (size - 1);
    in[0]                    = tok[t];
    for (int s = 1; s < size; ++s) {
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
    int dim                    = 0; // values a row (a multiple of 32)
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

// The four values pos .. pos + 3 of table row `row` (pos % 4 == 0), times scale.
template <TableFormat F>
__device__ __forceinline__ float4 decode4(const TableView& t, std::int64_t row, int pos,
                                          float scale) {
    float v[4];
    if constexpr (F == TableFormat::Bf16) {
        const uint2 w = *reinterpret_cast<const uint2*>(t.codes + (row * t.dim + pos) * 2);
        v[0]          = __uint_as_float(w.x << 16);
        v[1]          = __uint_as_float(w.x & 0xffff0000u);
        v[2]          = __uint_as_float(w.y << 16);
        v[3]          = __uint_as_float(w.y & 0xffff0000u);
    } else if constexpr (F == TableFormat::Q8) {
        const std::int64_t blk = row * (t.q8_row_bytes / 32) + (pos >> 5);
        const unsigned w = *reinterpret_cast<const unsigned*>(t.codes + row * t.q8_row_bytes + pos);
        const float d = half_at(t.scales, blk);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = __fmul_rn(float(static_cast<signed char>((w >> (8 * i)) & 0xffu)), d);
        }
    } else {
        const std::int64_t blk = row * (t.dim / 32) + (pos >> 5);
        const int p            = pos & 31; // first value within the 32-value block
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

// Sixteen rows from a three-token window. Supplying the reciprocals at
// launch keeps dynamic 64-bit remainders out of the embedding kernel.
struct TrigramSource : RowSource {
    std::uint64_t reciprocal[16];
};

// The disk stage places each row exactly where it will be consumed. A
// packed plane is a sequence of 32-value blocks, so a partially filled warp
// can continue into the next row without fetching a row index.
template <TableFormat F>
__global__ void ple_staged_kernel(TableView table, float scale, __nv_bfloat16* out,
                                  std::int64_t packets) {
    const std::int64_t packet = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (packet >= packets) return;
    std::int64_t row = packet / 8;
    int pos          = static_cast<int>(packet % 8) * 4;
    if constexpr (F == TableFormat::Q8) {
        if (table.q8_row_bytes != table.dim) {
            const int per_row = table.dim / 4;
            row               = packet / per_row;
            pos               = static_cast<int>(packet % per_row) * 4;
        } else {
            table.q8_row_bytes = 32;
        }
    }
    table.dim    = 32;
    const auto v = decode4<F>(table, row, pos, scale);
    const auto a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    uint2 w;
    w.x                                         = *reinterpret_cast<const unsigned*>(&a);
    w.y                                         = *reinterpret_cast<const unsigned*>(&b);
    *reinterpret_cast<uint2*>(out + packet * 4) = w;
}

__device__ __forceinline__ std::int64_t trigram_row(const TrigramSource& src, int j, int head) {
    std::int32_t in[3];
    long long ctx[3];
    column_context<3>(src.hash, src.tokens, j, in);
    cut_window<3>(src.hash, in, ctx);
    const auto* m   = src.hash.multipliers;
    std::uint64_t x = std::uint64_t(ctx[0]) * m[0] ^ std::uint64_t(ctx[1]) * m[1];
    if (head >= 8) x ^= std::uint64_t(ctx[2]) * m[2];

    // floor((2^64 - 1) / v) underestimates 2^64 / v by at most one.
    // For x < 2^64 the high product is at most one below floor(x/v).
    // The uncorrected remainder is < 2v <= 2^32, so low words suffice.
    const unsigned q = unsigned(__umul64hi(x, src.reciprocal[head]));
    const unsigned v = src.hash.head_vocab[head];
    const unsigned r = unsigned(x) - q * v;
    return std::int64_t(src.hash.head_offsets[head]) + (r >= v ? r - v : r);
}

// Four heads of 160 values in five warps. Each thread loads one packet,
// avoiding another dependent table access for the last 32 channels.
template <TableFormat F>
__global__ void flash_gather_kernel(TrigramSource src, TableView table, float scale, void* out) {
    constexpr int packets  = 160 / 4;
    const int item         = int(blockIdx.x) * 4 + int(threadIdx.x) / packets;
    const int pos          = 4 * (int(threadIdx.x) % packets);
    table.dim              = 160;
    const auto row         = trigram_row(src, item / 16, item % 16);
    const float4 v         = decode4<F>(table, row, pos, scale);
    const std::int64_t at  = std::int64_t(item) * 160 + pos;
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b = __floats2bfloat162_rn(v.z, v.w);
    uint2 w;
    w.x = *reinterpret_cast<const unsigned*>(&a);
    w.y = *reinterpret_cast<const unsigned*>(&b);
    *reinterpret_cast<uint2*>(static_cast<__nv_bfloat16*>(out) + at) = w;
}

template <TableFormat F, bool Bf16Out, class Source = RowSource>
__global__ void __launch_bounds__(256)
    ple_gather_kernel(Source src, TableView table, float scale, void* out, int columns) {
    const int item = int((blockIdx.x * std::int64_t(blockDim.x) + threadIdx.x) >> 5);
    const int lane = threadIdx.x & 31;
    if (item >= columns * src.heads) { return; }
    std::int64_t row;
    if constexpr (std::is_same_v<Source, TrigramSource>) {
        const int j = item / 16, head = item % 16;
        row = trigram_row(src, j, head);
    } else if (src.rows != nullptr) {
        row = src.rows[item];
    } else {
        const int j = item / src.heads, head = item - j * src.heads;
        std::int32_t in[kQwen4PleMaxNgram];
        long long ctx[kQwen4PleMaxNgram];
        column_context(src.hash, src.tokens, j, in);
        cut_window(src.hash, in, ctx);
        row = head_row(src.hash, ctx, head);
    }
    // Four values a lane a pass of 128 (Qwen4's 128-value rows: one pass; Flash-Next's 160: a
    // second pass of 8 lanes).
    for (int pos = 4 * lane; pos < table.dim; pos += 128) {
        const float4 v        = decode4<F>(table, row, pos, scale);
        const std::int64_t at = std::int64_t(item) * table.dim + pos;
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
}

TableView table_view(const Weight& w, TableFormat& format, const char* op) {
    need(w.k >= 32 && w.k % 32 == 0 && w.k <= kQwen4PleMaxDim && w.n > 0 && w.qdata != nullptr, op,
         "table must be a non-empty [rows, D] weight, D a multiple of 32 up to " +
             std::to_string(kQwen4PleMaxDim));
    TableView t;
    t.dim    = w.k;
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
        need(w.layout == QuantLayout::RowSplit && t.scales != nullptr && w.padded_shape[1] >= w.k &&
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
                   cudaStream_t stream, const char* op, bool resident = false) {
    TableFormat format{};
    const TableView view = table_view(table, format, op);
    need(out.data != nullptr && out.is_contiguous() &&
             (out.dtype == DType::BF16 || out.dtype == DType::FP32) &&
             out.ne[0] == src.heads * view.dim && out.ne[1] == columns && aligned_to(out.data, 16),
         op, "out must be contiguous 16-byte-aligned BF16 or FP32 [heads * D, N]");
    const std::int64_t threads = std::int64_t(columns) * src.heads * 32;
    const unsigned blocks      = unsigned((threads + 255) / 256);
    const bool bf16            = out.dtype == DType::BF16;
    auto go                    = [&]<TableFormat F>() {
        if (bf16 && !src.rows && src.hash.ngram == 3 && src.heads == 16) {
            TrigramSource tri{src, {}};
            for (int h = 0; h < 16; ++h) {
                tri.reciprocal[h] = ~std::uint64_t{0} / src.hash.head_vocab[h];
            }
            // On mapped tables the extra traffic from warp boundaries
            // can cost more than the saved pass. Never infer residency
            // from the address or query it inside a captured graph.
            if (resident && view.dim == 160 && columns <= 32) {
                flash_gather_kernel<F><<<4 * columns, 160, 0, stream>>>(tri, view, scale, out.data);
                return;
            }
            ple_gather_kernel<F, true, TrigramSource>
                <<<blocks, 256, 0, stream>>>(tri, view, scale, out.data, columns);
        } else if (bf16) {
            ple_gather_kernel<F, true>
                <<<blocks, 256, 0, stream>>>(src, view, scale, out.data, columns);
        } else {
            ple_gather_kernel<F, false>
                <<<blocks, 256, 0, stream>>>(src, view, scale, out.data, columns);
        }
    };
    switch (format) {
    case TableFormat::Iq4Nl:
        go.template operator()<TableFormat::Iq4Nl>();
        break;
    case TableFormat::Q5_1:
        go.template operator()<TableFormat::Q5_1>();
        break;
    case TableFormat::Q8:
        go.template operator()<TableFormat::Q8>();
        break;
    case TableFormat::Bf16:
        go.template operator()<TableFormat::Bf16>();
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

constexpr int kPostThreads = 256;
// A stream's hidden values in chunks of 256 (Qwen4's 2048: 8, Flash-Next's 2560: 10), the four
// streams' chunks the channel blocks (32, 40); each block also takes 64 of the value's sum of
// squares (hidden / blocks = 64 at every hidden).
constexpr int kValueShare = kPostThreads / kQwen4PleStreams;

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
    float4* part; // [N][4 streams][chunks]: sum k^2, sum r^2, sum k wk r wq, share of sum v^2
    int T, B, N;
    int hidden;   // a stream's values
    int chunks;   // hidden / 256
    int blocks;   // 4 chunks
    int channels; // 4 hidden
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); }
    return v;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// Recording leaves state read-only. Each two-warp pair owns a 256-wide
// chunk. Recreate all eight original warp sums, then the chunk and
// stream sums in order. Retain the raw values for the record store.
template <int Chunks>
__global__ void record_stream(PostArgs a) {
    constexpr int Share = 2;
    const int j = blockIdx.x / 4, s = blockIdx.x % 4;
    const int q = threadIdx.x / (32 * Share), lane = threadIdx.x % 32;
    const int sub     = threadIdx.x / 32 % Share;
    constexpr int per = 8 / Share;
    const int start   = (s * Chunks + q) * 256;
    float val[per];
    __shared__ float4 red[Chunks * 8];
    __shared__ float2 scale;
#pragma unroll
    for (int w = 0; w < per; w++) {
        int stripe = sub * per + w, i = stripe * 32 + lane, c = start + i;
        float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        float r = a.r_in[std::int64_t(j) * a.channels + c];
        float v = __bfloat162float(a.value[std::int64_t(j) * a.value_ld + q * 256 + i]);
        val[w]  = v;
        float4 t =
            make_float4(warp_sum(k * k), warp_sum(r * r),
                        warp_sum((k * a.norm_key[c]) * (r * a.norm_query[c])), warp_sum(v * v));
        if (!lane) red[q * 8 + stripe] = t;
    }
    __syncthreads();
    if (threadIdx.x < Chunks) {
        const int base = threadIdx.x * 8;
        float4 t       = red[base];
        float pairs[4];
#pragma unroll
        for (int i = 1; i < 8; i++) {
            const float4 z = red[base + i];
            t.x += z.x;
            t.y += z.y;
            t.z += z.z;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) pairs[i] = red[base + 2 * i].w + red[base + 2 * i + 1].w;
        red[base]     = t;
        red[base + 1] = make_float4(pairs[0], pairs[1], pairs[2], pairs[3]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sk = 0, sr = 0, sd = 0, sv = 0;
#pragma unroll
        for (int i = 0; i < Chunks; i++) {
            float4 t = red[8 * i], v = red[8 * i + 1];
            sk += t.x;
            sr += t.y;
            sd += t.z;
            sv += v.x;
            sv += v.y;
            sv += v.z;
            sv += v.w;
        }
        const float inv_h = 1.0f / float(a.hidden);
        float gate, nsc;
        const float rk    = 1.0f / sqrtf(sk * inv_h + a.eps);
        const float rq    = 1.0f / sqrtf(sr * inv_h + a.eps);
        const float sc    = sd * rk * rq / sqrtf(float(a.hidden));
        const float sg    = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        gate              = sigmoid(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
        nsc               = gate / sqrtf(gate * gate * (sv * inv_h) + a.eps);
        scale             = make_float2(gate, nsc);
        a.part[4 * j + s] = make_float4(gate, nsc, 0, 0);
    }
    __syncthreads();
#pragma unroll
    for (int w = 0; w < per; w++) {
        int c            = start + (sub * per + w) * 32 + lane;
        auto at          = std::int64_t(j) * a.channels + c;
        float x          = val[w] * scale.y * a.norm_conv[c];
        a.normalized[at] = x;
    }
}

__global__ void recorded_taps(PostArgs a) {
    const int j = blockIdx.x / a.blocks, c = (blockIdx.x % a.blocks) * 256 + threadIdx.x;
    const int b = j / a.T, t = j - b * a.T, slot = a.slots ? a.slots[b] : b, s = c / a.hidden;
    const auto at    = std::int64_t(j) * a.channels + c;
    const auto* last = a.state + std::int64_t(slot) * a.slot_stride + c;
    const auto tap   = [&](int ago) {
        return t >= ago ? a.normalized[at - ago * a.channels] : last[(9 + t - ago) * a.channels];
    };
    const auto fw = reinterpret_cast<const float4*>(a.conv)[c];
    float y       = fw.w * a.normalized[at];
    y             = fmaf(fw.z, tap(3), y);
    y             = fmaf(fw.y, tap(6), y);
    y             = fmaf(fw.x, tap(9), y);
    float v       = __bfloat162float(a.value[std::int64_t(j) * a.value_ld + c - s * a.hidden]);
    a.r_out[at]   = a.r_in[at] + (v * a.part[4 * j + s].x + y * sigmoid(y));
}

// The gate and the norm factor of u (g / sqrt(g^2 mean(v^2) + eps)) of column j, stream s, from
// phase 1's partial sums (fixed order: the result is the same in every block and call).
template <int Chunks>
__device__ __forceinline__ void row_gate(const PostArgs& a, int j, int s, float& gate, float& nsc) {
    const int chunks  = Chunks ? Chunks : a.chunks;
    const int blocks  = Chunks ? kQwen4PleStreams * Chunks : a.blocks;
    const float inv_h = 1.0f / float(a.hidden);
    const float4* p   = a.part + std::int64_t(j) * blocks;
    float sk = 0, sr = 0, sd = 0, sv = 0;
    for (int i = 0; i < chunks; ++i) {
        const float4 v = p[s * chunks + i];
        sk += v.x;
        sr += v.y;
        sd += v.z;
    }
    for (int i = 0; i < blocks; ++i) { sv += p[i].w; }
    const float rk = 1.0f / sqrtf(sk * inv_h + a.eps);
    const float rq = 1.0f / sqrtf(sr * inv_h + a.eps);
    const float sc = sd * rk * rq / sqrtf(float(a.hidden));
    const float sg = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    gate           = sigmoid(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    nsc            = gate / sqrtf(gate * gate * (sv * inv_h) + a.eps);
}

template <bool Reuse, int Chunks = 0, bool Single = false>
__global__ void __launch_bounds__(kPostThreads) ple_post_kernel(PostArgs a) {
    // Not written into `a`: a changed argument goes to every thread's stack whole.
    const int chunks = Chunks ? Chunks : a.chunks;
    const int blocks = Chunks ? kQwen4PleStreams * Chunks : a.blocks;
    __shared__ float4 red[kPostThreads / 32];
    __shared__ float gate_cache[4];
    __shared__ float nsc_cache[kQwen4PleConvHistory];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // Phase 1: the partial sums of every (column, stream, chunk).
    const int items1 = a.N * blocks;
    for (int item = blockIdx.x; item < items1; item += gridDim.x) {
        const int j = item / blocks, sq = item - j * blocks;
        const int s = sq / chunks, q = sq - s * chunks;
        const int c   = s * a.hidden + q * kPostThreads + tid;
        const float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        const float r = a.r_in[std::int64_t(j) * a.channels + c];
        float4 acc    = make_float4(k * k, r * r, (k * a.norm_key[c]) * (r * a.norm_query[c]), 0);
        if (tid < kValueShare) {
            const float v =
                __bfloat162float(a.value[std::int64_t(j) * a.value_ld + sq * kValueShare + tid]);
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


    if constexpr (Single) {
        // No other block reads these planes for a one-row sequence.
        // Shift them here, before the next grid barrier or gate recomputation.
        for (int item = blockIdx.x; item < items1; item += gridDim.x) {
            const int j = item / blocks, sq = item - j * blocks, c = sq * kPostThreads + tid;

            const int stream  = sq / chunks;
            const int slot    = a.slots ? a.slots[j] : j;
            auto* st          = a.state + std::int64_t(slot) * a.slot_stride + c;
            const auto at     = std::int64_t(j) * a.channels + c;
            const float input = a.r_in[at];
            const float v0 =
                __bfloat162float(a.value[std::int64_t(j) * a.value_ld + c - stream * a.hidden]);
            const float wn = a.norm_conv[c];
            const float4 w = reinterpret_cast<const float4*>(a.conv)[c];
            float prev[kQwen4PleConvHistory];
#pragma unroll
            for (int i = 0; i < kQwen4PleConvHistory; ++i)
                prev[i] = st[std::int64_t(i) * a.channels];
            if (tid == 0) row_gate<Chunks>(a, j, stream, gate_cache[0], nsc_cache[0]);
            __syncthreads();
            const float u = v0 * nsc_cache[0] * wn;
            float y       = w.w * u;
            y             = fmaf(w.z, prev[6], y);
            y             = fmaf(w.y, prev[3], y);
            y             = fmaf(w.x, prev[0], y);
            a.r_out[at]   = input + (v0 * gate_cache[0] + y * sigmoid(y));
#pragma unroll
            for (int i = 0; i < kQwen4PleConvHistory - 1; ++i)
                st[std::int64_t(i) * a.channels] = prev[i + 1];
            st[std::int64_t(kQwen4PleConvHistory - 1) * a.channels] = u;
            __syncthreads();
        }
        return;
    }

    // On long calls, compute each gate once. Each stream owns its x/y/z
    // partials. Recycle the first pair after this stream's reduction. Only
    // w is read across streams and stays read-only throughout.
    const auto factors = [&](int j, int s) -> float4& {
        return a.part[static_cast<std::int64_t>(j) * blocks + s * chunks];
    };
    if constexpr (Reuse) {
        for (int j = blockIdx.x; j < a.N; j += gridDim.x) {
            if (tid < kQwen4PleStreams) {
                float g, n;
                row_gate<Chunks>(a, j, tid, g, n);
                auto& first = factors(j, tid);
                first.x     = g;
                first.y     = n;
            }
        }
        cg::this_grid().sync();
    }

    // Phase 2: one row of 256 channels per item.
    const bool tree  = a.parents != nullptr;
    const int items2 = blocks * a.N;
    for (int item = blockIdx.x; item < items2; item += gridDim.x) {
        const int cb = item % blocks, j = item / blocks;
        const int b = j / a.T, t = j - b * a.T, s = cb / chunks;
        const std::int32_t* par = tree ? a.parents + std::int64_t(b) * a.T : nullptr;
        // rows[0] = t, rows[i] = the ancestor at 3 i (or -e: e positions before the call)
        int rows[4];
        rows[0] = t;
#pragma unroll
        for (int i = 1; i < 4; ++i) { rows[i] = ancestor(par, t, 3 * i); }
        if constexpr (!Reuse) {
            if (tid < 4 && rows[tid] >= 0) {
                float g, n;
                row_gate<Chunks>(a, b * a.T + rows[tid], s, g, n);
                gate_cache[tid] = g;
                nsc_cache[tid]  = n;
            }
            __syncthreads();
        }
        const int cin         = (cb - s * chunks) * kPostThreads + tid; // within the stream
        const int c           = s * a.hidden + cin;
        const int slot        = a.slots != nullptr ? a.slots[b] : b;
        const float* st       = a.state + std::int64_t(slot) * a.slot_stride + c;
        const std::int64_t at = std::int64_t(j) * a.channels + c;
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] =
                rows[i] >= 0
                    ? __bfloat162float(a.value[std::int64_t(b * a.T + rows[i]) * a.value_ld + cin])
                    : st[std::int64_t(kQwen4PleConvHistory + rows[i]) * a.channels];
        }
        const float r_in = a.r_in[at];
        const float wn   = a.norm_conv[c];
        const float4 w   = reinterpret_cast<const float4*>(a.conv)[c];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (rows[i] >= 0) {
                const float n = Reuse ? factors(b * a.T + rows[i], s).y : nsc_cache[i];
                x[i]          = x[i] * n * wn;
            } // value -> u
        }
        const float v0 = __bfloat162float(a.value[std::int64_t(j) * a.value_ld + cin]);
        float y        = w.w * x[0];
        y              = fmaf(w.z, x[1], y);
        y              = fmaf(w.y, x[2], y);
        y              = fmaf(w.x, x[3], y);
        a.r_out[at]    = r_in + (v0 * (Reuse ? factors(j, s).x : gate_cache[0]) + y * sigmoid(y));
        if (a.normalized != nullptr) { a.normalized[at] = x[0]; }
        if constexpr (!Reuse) { __syncthreads(); }
    }
    if (a.normalized != nullptr) { return; }

    // Phase 3 (plain calls): each state becomes the last nine u of (state ++ rows), after every
    // read of it above.
    cg::this_grid().sync();
    const int items3 = blocks * a.B;
    for (int item = blockIdx.x; item < items3; item += gridDim.x) {
        const int cb = item % blocks, b = item / blocks, s = cb / chunks;
        const int first = a.T - kQwen4PleConvHistory; // the row state column 0 takes (if >= 0)
        if constexpr (!Reuse) {
            if (tid < kQwen4PleConvHistory && first + tid >= 0) {
                float g, n;
                row_gate<Chunks>(a, b * a.T + first + tid, s, g, n);
                nsc_cache[tid] = n;
            }
            __syncthreads();
        }
        const int cin  = (cb - s * chunks) * kPostThreads + tid;
        const int c    = s * a.hidden + cin;
        const int slot = a.slots != nullptr ? a.slots[b] : b;
        float* st      = a.state + std::int64_t(slot) * a.slot_stride + c;
        const float wn = a.norm_conv[c];
        // every source first (column T + m of the old state, or a row's u), then the nine stores
        float u[kQwen4PleConvHistory];
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) {
            const int row = first + m;
            u[m]          = row < 0
                                ? st[std::int64_t(a.T + m) * a.channels]
                                : __bfloat162float(a.value[std::int64_t(b * a.T + row) * a.value_ld + cin]) *
                             (Reuse ? factors(b * a.T + row, s).y : nsc_cache[m]) * wn;
        }
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) { st[std::int64_t(m) * a.channels] = u[m]; }
        if constexpr (!Reuse) { __syncthreads(); }
    }
}

template <int Chunks>
__global__ void ple_stream_kernel(PostArgs a) {
    const int j = blockIdx.x / 4, s = blockIdx.x % 4;
    const int q = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int start = (s * Chunks + q) * 256;
    // Keep the eight warp reductions and the left fold of their lane zeros
    // in the original order, but let one warp process the entire chunk.
    float sk = 0, sr = 0, sd = 0, sv[4] = {};
#pragma unroll
    for (int w = 0; w < 8; w++) {
        int c   = start + w * 32 + lane;
        float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        float r = a.r_in[std::int64_t(j) * a.channels + c];
        float x = warp_sum(k * k), y = warp_sum(r * r),
              z = warp_sum((k * a.norm_key[c]) * (r * a.norm_query[c]));
        sk += x;
        sr += y;
        sd += z;
        const float v =
            __bfloat162float(a.value[std::int64_t(j) * a.value_ld + q * 256 + w * 32 + lane]);
        sv[w / 2] += warp_sum(v * v);
    }
    __shared__ float4 sums[Chunks], squares[Chunks];
    if (lane == 0) {
        sums[q]    = make_float4(sk, sr, sd, 0);
        squares[q] = make_float4(sv[0], sv[1], sv[2], sv[3]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sk = 0, sr = 0, sd = 0, sv = 0;
#pragma unroll
        for (int i = 0; i < Chunks; i++) {
            sk += sums[i].x;
            sr += sums[i].y;
            sd += sums[i].z;
            const float4 v = squares[i];
            sv += v.x;
            sv += v.y;
            sv += v.z;
            sv += v.w;
        }
        const float inv_h = 1.0f / float(a.hidden);
        float gate, nsc;
        const float rk    = 1.0f / sqrtf(sk * inv_h + a.eps);
        const float rq    = 1.0f / sqrtf(sr * inv_h + a.eps);
        const float sc    = sd * rk * rq / sqrtf(float(a.hidden));
        const float sg    = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        gate              = sigmoid(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
        nsc               = gate / sqrtf(gate * gate * (sv * inv_h) + a.eps);
        a.part[j * 4 + s] = make_float4(gate, nsc, 0, 0);
    }
}

// Later tiles use only gates and values from this call. The first
// three warps stage all nine old planes before replacing any of them:
// a short cut can shift a plane between different dilation residues.
__global__ void ple_capture_sweep(PostArgs a, const __grid_constant__ Qwen4PleCuts cuts) {
    constexpr int width = 32, steps = 6;
    const auto& group = cuts.rows[blockIdx.z];
    const int first = group.begin, n = group.end[group.count - 1];
    const int r = threadIdx.x / width, lane = threadIdx.x % width;
    const int c = blockIdx.x * width + lane, s = c / a.hidden, i = c % a.hidden;
    const int start = blockIdx.y * 3 * steps;
    if (start >= n) return;
    __shared__ float initial[9][width];
    if (start == 0) {
#pragma unroll
        for (int j = 0; j < 3; j++)
            initial[r + 3 * j][lane] = group.history[0][(r + 3 * j) * a.channels + c];
        __syncthreads();
    }
    const float wn       = a.norm_conv[c];
    const float4 weights = reinterpret_cast<const float4*>(a.conv)[c];
    auto value           = [&](int t) {
        return __bfloat162float(a.value[std::int64_t(first + t) * a.value_ld + i]);
    };
    auto normalized = [&](int t) {
        if (t < 0) return initial[9 + t][lane];
        return value(t) * a.part[(first + t) * 4 + s].y * wn;
    };
    const int t = start + r;
    float x[steps + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) x[j] = normalized(t - 9 + 3 * j);
#pragma unroll
    for (int j = 0; j < steps; j++) {
        const int row = t + 3 * j;
        if (row < n) {
            const auto part = a.part[(first + row) * 4 + s];
            const float v   = value(row);
            x[j + 3]        = v * part.y * wn;
            float y         = weights.w * x[j + 3];
            y               = fmaf(weights.z, x[j + 2], y);
            y               = fmaf(weights.y, x[j + 1], y);
            y               = fmaf(weights.x, x[j], y);
            const auto at   = std::int64_t(first + row) * a.channels + c;
            a.r_out[at]     = a.r_in[at] + (v * part.x + y * sigmoid(y));
        }
    }
    if (start == 0) {
        for (int p = 0; p < group.count; p++) {
#pragma unroll
            for (int j = 0; j < 3; j++) {
                const int plane                          = r + 3 * j;
                group.history[p][plane * a.channels + c] = normalized(group.end[p] - 9 + plane);
            }
        }
    }
}

template <int Rows>
__global__ void ple_chain_sweep_kernel(PostArgs a) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.z, r = blockIdx.y % 3;
    const int t = blockIdx.y / 3 * (3 * Rows) + r;
    if (t >= a.T) return;
    const int s = c / a.hidden, i = c - s * a.hidden;
    const int slot = a.slots ? a.slots[b] : b;
    auto* hist     = a.state + std::int64_t(slot) * a.slot_stride + c;
    const float wn = a.norm_conv[c];
    const float4 w = reinterpret_cast<const float4*>(a.conv)[c];
    auto value     = [&](int row) {
        return __bfloat162float(a.value[std::int64_t(b * a.T + row) * a.value_ld + i]);
    };
    auto norm = [&](int row) { return value(row) * a.part[(b * a.T + row) * 4 + s].y * wn; };
    float x[Rows + 3];
#pragma unroll
    for (int l = 0; l < 3; l++) {
        x[l] = t < 3 ? hist[std::int64_t(r + 3 * l) * a.channels] : norm(t - 9 + 3 * l);
    }
#pragma unroll
    for (int l = 0; l < Rows; l++) {
        int row = t + l * 3;
        if (row < a.T) {
            const auto part = a.part[(b * a.T + row) * 4 + s];
            float v         = value(row);
            x[l + 3]        = v * part.y * wn;
            float y         = w.w * x[l + 3];
            y               = fmaf(w.z, x[l + 2], y);
            y               = fmaf(w.y, x[l + 1], y);
            y               = fmaf(w.x, x[l], y);
            const auto at   = std::int64_t(b * a.T + row) * a.channels + c;
            a.r_out[at]     = a.r_in[at] + (v * part.x + y * sigmoid(y));
        }
    }
    // Only the first tile reads these three planes. Their replacements
    // depend solely on values and factors from the tail, never on a residual.
    if (t < 3) {
#pragma unroll
        for (int m = 0; m < 3; m++) {
            int plane                              = r + 3 * m;
            hist[std::int64_t(plane) * a.channels] = norm(a.T - 9 + plane);
        }
    }
}


// A chain gives a closed-form source for every plane. Keep 128 channels
// together so every read of the old window precedes the in-place writes.
__global__ void ple_chain_commit_kernel(float* state, std::int64_t slot_stride,
                                        const std::int32_t* slots, const float* normalized,
                                        int channels, const std::int32_t* /*parents*/,
                                        const std::int32_t* tips, int T, const std::int32_t* tokens,
                                        std::int32_t* history, int entries) {
    static_assert(kQwen4PleConvHistory == 9);
    const int b   = blockIdx.y;
    const int tip = tips[b];
    if (tip < 0) return;
    const int slot     = slots ? slots[b] : b;
    const int distance = threadIdx.x / 32;
    const int c        = (blockIdx.x * 32 + threadIdx.x % 32) * 4;
    float* st          = state + slot * slot_stride + c;
    const float* end   = normalized + (std::int64_t(b) * T + tip) * channels + c;
    const float4 next =
        tip >= distance
            ? *reinterpret_cast<const float4*>(end - std::int64_t(distance) * channels)
            : *reinterpret_cast<const float4*>(st + std::int64_t(9 + tip - distance) * channels);
    __syncthreads();
    *reinterpret_cast<float4*>(st + std::int64_t(8 - distance) * channels) = next;
    if (history && blockIdx.x == 0 && threadIdx.x == 0) {
        static_assert(kQwen4PleMaxNgram == 3);
        auto* h   = history + std::int64_t(slot) * entries;
        auto* tok = tokens + std::int64_t(b) * T;
        if (entries == 2) h[1] = tip ? tok[tip - 1] : h[0];
        h[0] = tok[tip];
    }
}

__global__ void ple_commit_kernel(float* state, std::int64_t slot_stride, const std::int32_t* slots,
                                  const float* normalized, int channels,
                                  const std::int32_t* parents, const std::int32_t* tips, int T,
                                  const std::int32_t* tokens, std::int32_t* history, int entries) {
    const int b = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    const int tip = tips[b];
    if (tip < 0) { return; }
    const int slot          = slots != nullptr ? slots[b] : b;
    const std::int32_t* par = parents != nullptr ? parents + std::int64_t(b) * T : nullptr;
    if (c < channels) {
        float* st = state + std::int64_t(slot) * slot_stride + c;
        // A negative cursor counts positions before the root. Walk backwards once,
        // reading the entire window before overwriting any of this channel's state.
        float next[kQwen4PleConvHistory];
        int row = tip;
#pragma unroll
        for (int m = kQwen4PleConvHistory - 1; m >= 0; --m) {
            next[m] = row >= 0 ? normalized[(std::int64_t(b) * T + row) * channels + c]
                               : st[std::int64_t(kQwen4PleConvHistory + row) * channels];
            row     = par != nullptr && row >= 0 ? par[row] : row - 1;
        }
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) { st[std::int64_t(m) * channels] = next[m]; }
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

void qwen4_ple_hash_rows(const Qwen4PleHash& hash, const std::int32_t* context, std::int32_t* rows,
                         std::int32_t columns) {
    check_hash(hash, "qwen4_ple_hash_rows");
    if (columns < 0) throw std::invalid_argument("qwen4_ple_hash_rows: negative column count");
    for (int j = 0; j < columns; j++) {
        long long ctx[kQwen4PleMaxNgram];
        cut_window(hash, context, ctx);
        // All heads of a given order use the same mixed window.
        std::uint64_t mixed = std::uint64_t(ctx[0]) * hash.multipliers[0];
        int head            = 0;
        for (int i = 1; i < hash.ngram; i++) {
            mixed ^= std::uint64_t(ctx[i]) * hash.multipliers[i];
            for (int h = 0; h < hash.heads_per_ngram; ++h, ++head)
                rows[head] = std::int32_t(mixed % hash.head_vocab[head] + hash.head_offsets[head]);
        }
        context += hash.ngram;
        rows += hash.heads();
    }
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

void qwen4_ple_gather_staged(const Weight& table, std::int32_t heads, float scale, Tensor& out,
                             cudaStream_t stream) {
    constexpr const char* op = "qwen4_ple_gather_staged";
    TableFormat format{};
    const TableView view = table_view(table, format, op);
    need(heads >= 1 && heads <= kQwen4PleMaxHeads && out.data != nullptr && out.is_contiguous() &&
             out.dtype == DType::BF16 && out.ne[0] == heads * view.dim && out.ne[1] > 0 &&
             out.ne[2] == 1 && out.ne[3] == 1 && std::int64_t(out.ne[1]) * heads <= view.rows &&
             aligned_to(out.data, 16),
         op, "out must cover staged rows as aligned BF16 [heads * D, N]");
    const auto packets = out.numel() / 4;
    auto go            = [&](auto kernel) {
        kernel<<<static_cast<unsigned>((packets + 255) / 256), 256, 0, stream>>>(
            view, scale, static_cast<__nv_bfloat16*>(out.data), packets);
    };
    switch (format) {
    case TableFormat::Iq4Nl:
        go(ple_staged_kernel<TableFormat::Iq4Nl>);
        break;
    case TableFormat::Q5_1:
        go(ple_staged_kernel<TableFormat::Q5_1>);
        break;
    case TableFormat::Q8:
        go(ple_staged_kernel<TableFormat::Q8>);
        break;
    case TableFormat::Bf16:
        go(ple_staged_kernel<TableFormat::Bf16>);
        break;
    }
    CUDA_CHECK(cudaGetLastError());
}

void qwen4_ple_embed(const Qwen4PleHash& hash, const Qwen4PleTokens& tokens, std::int32_t columns,
                     const Weight& table, float scale, Tensor& out, cudaStream_t stream,
                     bool resident) {
    constexpr const char* op = "qwen4_ple_embed";
    check_hash(hash, op);
    check_tokens(hash, tokens, columns, op);
    RowSource src;
    src.hash   = hash;
    src.tokens = tokens;
    src.heads  = hash.heads();
    launch_gather(src, table, scale, out, columns, stream, op, resident);
}

std::size_t qwen4_ple_post_workspace_bytes(std::int32_t columns, std::int32_t hidden) {
    return std::size_t(columns) * (kQwen4PleStreams * hidden / kPostThreads) * sizeof(float4);
}

namespace {
struct PackedPost {
    float* state[8];
    int start[9];
};

// Keep each 256-channel sum in the order of its eight original
// warp sums. Each pair of warps stages half a chunk per warp.
template <int Chunks>
__global__ void packed_gate_kernel(PostArgs a) {
    const int row = blockIdx.x / 4, s = blockIdx.x % 4, warp = threadIdx.x / 32,
              lane  = threadIdx.x % 32;
    const int chunk = warp / 2, side = warp % 2;
    const int col = 128 * warp + lane;
    __shared__ float4 red[Chunks][8];
#pragma unroll
    for (int q = 0; q < 4; q++) {
        const int c = s * a.hidden + col + q * 32;
        float k     = __bfloat162float(a.key[std::int64_t(row) * a.key_ld + c]);
        float r     = a.r_in[std::int64_t(row) * a.channels + c];
        float v     = __bfloat162float(a.value[std::int64_t(row) * a.value_ld + col + q * 32]);
        float4 w    = {warp_sum(k * k), warp_sum(r * r),
                       warp_sum((k * a.norm_key[c]) * (r * a.norm_query[c])), warp_sum(v * v)};
        if (lane == 0) red[chunk][side * 4 + q] = w;
    }
    __syncthreads();
    __shared__ float4 partial[Chunks], squares[Chunks];
    if (threadIdx.x < Chunks) {
        const int i = threadIdx.x;
        float4 sum  = red[i][0];
#pragma unroll
        for (int j = 1; j < 8; j++) {
            sum.x += red[i][j].x;
            sum.y += red[i][j].y;
            sum.z += red[i][j].z;
        }
        partial[i] = sum;
        squares[i] = make_float4(red[i][0].w + red[i][1].w, red[i][2].w + red[i][3].w,
                                 red[i][4].w + red[i][5].w, red[i][6].w + red[i][7].w);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sk = 0, sr = 0, sd = 0, sv = 0;
#pragma unroll
        for (int i = 0; i < Chunks; i++) {
            sk += partial[i].x;
            sr += partial[i].y;
            sd += partial[i].z;
            sv += squares[i].x;
            sv += squares[i].y;
            sv += squares[i].z;
            sv += squares[i].w;
        }
        const float h  = 1.f / float(a.hidden);
        const float rk = 1.f / sqrtf(sk * h + a.eps), rq = 1.f / sqrtf(sr * h + a.eps);
        const float sc      = sd * rk * rq / sqrtf(float(a.hidden));
        const float sg      = sc > 0 ? 1.f : sc < 0 ? -1.f : 0.f;
        const float g       = sigmoid(sg * sqrtf(fmaxf(fabsf(sc), 1.e-6f)));
        a.part[row * 4 + s] = make_float4(g, g / sqrtf(g * g * (sv * h) + a.eps), 0.f, 0.f);
    }
}

// A group handles one residue of the stride-three convolution.
// Its three values form a shift register regardless of prompt length.
template <int Channels>
__global__ void packed_history_kernel(PostArgs a, const __grid_constant__ PackedPost rows) {
    const int b = blockIdx.y, c = blockIdx.x * Channels + threadIdx.x % Channels,
              r      = threadIdx.x / Channels;
    const int stream = c / a.hidden, i = c % a.hidden, first = rows.start[b],
              n          = rows.start[b + 1] - first;
    float* const history = rows.state[b] + c;
    const float wn       = a.norm_conv[c];
    const auto weight    = reinterpret_cast<const float4*>(a.conv)[c];
    float u = history[r * a.channels], v = history[(r + 3) * a.channels],
          w = history[(r + 6) * a.channels];
    for (int t = r; t < n; t += 3) {
        const auto factor = a.part[(first + t) * 4 + stream];
        float x           = __bfloat162float(a.value[std::int64_t(first + t) * a.value_ld + i]);
        float newest      = x * factor.y * wn;
        float z           = weight.w * newest;
        z                 = fmaf(weight.z, w, z);
        z                 = fmaf(weight.y, v, z);
        z                 = fmaf(weight.x, u, z);
        const auto at     = std::int64_t(first + t) * a.channels + c;
        a.r_out[at]       = a.r_in[at] + (x * factor.x + z * sigmoid(z));
        u                 = v;
        v                 = w;
        w                 = newest;
    }
    // When the prompt is not a multiple of three the writer and
    // reader of a history plane belong to different warp groups.
    __syncthreads();
    const int q                   = (r + 3 - (n % 3)) % 3;
    history[q * a.channels]       = u;
    history[(q + 3) * a.channels] = v;
    history[(q + 6) * a.channels] = w;
}
} // namespace

void qwen4_ple_post(const Tensor& key, const Tensor& value, const Tensor& residual_in,
                    Tensor& residual_out, const Qwen4PleWeights& weights,
                    const Qwen4PleConvState& state, const Qwen4PleRound& round,
                    std::int32_t rows_per_sequence, std::int32_t sequences, const Tensor& workspace,
                    cudaStream_t stream, std::span<const Qwen4PlePrompt> prompts) {
    constexpr const char* op = "qwen4_ple_post";
    const int T = rows_per_sequence, B = sequences;
    need(T >= 1 && B >= 1, op, "T and B must be positive");
    const int N      = T * B;
    const int hidden = value.ne[0], channels = kQwen4PleStreams * hidden;
    need(hidden > 0 && hidden % kPostThreads == 0, op, "value's rows must be a multiple of 256");
    need_columns_bf16(key, channels, N, op, "key");
    need_columns_bf16(value, hidden, N, op, "value");
    need_f32(residual_in, std::int64_t(channels) * N, op, "residual_in");
    need_f32(residual_out, std::int64_t(channels) * N, op, "residual_out");
    need(residual_in.data == residual_out.data ||
             !overlaps(residual_in.data, residual_in.bytes(), residual_out.data,
                       residual_out.bytes()),
         op, "residual_in and residual_out must be the same storage or disjoint");
    need_f32(weights.norm_key, channels, op, "norm_key");
    need_f32(weights.norm_query, channels, op, "norm_query");
    need_f32(weights.norm_conv, channels, op, "norm_conv");
    need_f32(weights.conv, std::int64_t(kQwen4PleConvKernel) * channels, op, "conv");
    // The shape pins the layout the artifact stores: a taps-major [4H, 4] is refused, not
    // misread.
    need(weights.conv.ne[0] == kQwen4PleConvKernel && weights.conv.ne[1] == channels, op,
         "conv must be [4, 4H] (conv[k + 4 c], channel-major)");
    need(aligned_to(weights.conv.data, 16), op, "conv must be 16-byte aligned");
    need(state.data != nullptr &&
             ((B == 1 && state.slots == nullptr) ||
              state.slot_stride >= std::int64_t(channels) * kQwen4PleConvHistory),
         op, "the conv state needs a plane of 4H x 9 floats a slot");
    need(round.parents == nullptr || round.normalized != nullptr, op,
         "a round with parents requires normalized");
    need(round.normalized == nullptr || T <= kQwen4PleMaxRoundRows, op,
         "a round takes at most " + std::to_string(kQwen4PleMaxRoundRows) + " rows a sequence");
    need(workspace.data != nullptr &&
             workspace.bytes() >= qwen4_ple_post_workspace_bytes(N, hidden) &&
             aligned_to(workspace.data, 16),
         op, "workspace must hold qwen4_ple_post_workspace_bytes(N, hidden)");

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
    if (!prompts.empty()) {
        need(B == 1 && (hidden == 2048 || hidden == 2560) && !a.parents && !a.normalized &&
                 prompts.size() >= 4 && prompts.size() <= 8,
             op, "expected four to eight independent text prompts");
        PackedPost packed{};
        int row = 0, first = 0;
        for (const auto& p : prompts) {
            need(p.history && p.columns >= 1 && p.columns <= 127, op,
                 "expected a history and 1..127 columns per prompt");
            packed.state[row]   = p.history;
            packed.start[row++] = first;
            first += p.columns;
        }
        need(first == N, op, "the prompt columns must cover the call");
        packed.start[row] = N;
        a.channels        = channels;
        a.hidden          = hidden;
        if (hidden == 2048)
            packed_gate_kernel<8><<<N * 4, 512, 0, stream>>>(a);
        else
            packed_gate_kernel<10><<<N * 4, 640, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        packed_history_kernel<32><<<dim3(channels / 32, row), 96, 0, stream>>>(a, packed);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    a.T           = T;
    a.B           = B;
    a.N           = N;
    a.hidden      = hidden;
    a.chunks      = hidden / kPostThreads;
    a.blocks      = kQwen4PleStreams * a.chunks;
    a.channels    = channels;

    if (state.cuts) {
        const auto& cuts = *state.cuts;
        need(B == 1 && hidden == 2048 && !state.slots && !a.parents && !a.normalized &&
                 cuts.count >= 1 && cuts.count <= 8,
             op, "expected one to eight plain Qwen4 prompt rows");
        int columns = 0, longest = 0;
        for (int b = 0; b < cuts.count; ++b) {
            const auto& group = cuts.rows[b];
            need(group.begin == columns && group.count >= 1 && group.count <= 3, op,
                 "invalid prompt capture range");
            int last = 0;
            for (int j = 0; j < group.count; j++) {
                need(group.history[j] && group.end[j] > last && group.end[j] <= last + 127, op,
                     "invalid prompt capture");
                last = group.end[j];
            }
            columns += last;
            longest = std::max(longest, last);
        }
        need(columns == T, op, "captured prompts must cover the input");
        ple_stream_kernel<8><<<N * 4, 256, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        ple_capture_sweep<<<dim3(channels / 32, (longest + 17) / 18, cuts.count), 96, 0, stream>>>(
            a, cuts);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    // No speculative record or tree. The first three residue classes
    // can publish all nine planes from the last nine values directly.
    if (T >= 128 && T <= 65535 / 3 * 18 && B <= 65535 && !a.parents && !a.normalized &&
        (a.chunks == 8 || a.chunks == 10)) {
        if (a.chunks == 8)
            ple_stream_kernel<8><<<N * 4, 256, 0, stream>>>(a);
        else
            ple_stream_kernel<10><<<N * 4, 320, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        constexpr int tile = 6;
        const int steps    = 3 * tile;
        const dim3 grid(channels / 128, 3 * ((T + steps - 1) / steps), B);
        ple_chain_sweep_kernel<tile><<<grid, 128, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int items1 = N * a.blocks, items2 = items1;
    // A verified row publishes every normalized feature. Its delayed
    // taps can read the entire record after the first launch, without
    // reconstructing neighboring gates or synchronizing a resident grid.
    if (a.normalized && !a.parents && T >= 4 && N >= 16 && N <= 256 &&
        (a.chunks == 8 || a.chunks == 10)) {
        if (a.chunks == 8)
            record_stream<8><<<4 * N, 512, 0, stream>>>(a);
        else
            record_stream<10><<<4 * N, 640, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        recorded_taps<<<items1, 256, 0, stream>>>(a);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // An extra grid barrier only amortizes over several waves of chunks.
    auto kernel = ple_post_kernel<false>;
    if (T == 1 && a.normalized == nullptr && a.parents == nullptr &&
        (a.chunks == 8 || a.chunks == 10)) {
        kernel = a.chunks == 8 ? ple_post_kernel<false, 8, true> : ple_post_kernel<false, 10, true>;
    } else if (items1 >= 4096) {
        kernel = ple_post_kernel<true>;
    } else if (a.chunks == 8) {
        kernel = ple_post_kernel<false, 8>;
    } else if (a.chunks == 10) {
        kernel = ple_post_kernel<false, 10>;
    }
    const int capacity =
        cooperative_ctas(reinterpret_cast<const void*>(kernel), kPostThreads, 0, stream);
    need(capacity > 0, op, "the post kernel cannot reside on this device");
    const int blocks = std::max(1, std::min(std::max(items1, items2), capacity));

    launch_cooperative(kernel, dim3(unsigned(blocks)), kPostThreads, 0, stream, a);
}

void qwen4_ple_commit(const Qwen4PleConvState& state, const Tensor& normalized,
                      const std::int32_t* parents, const std::int32_t* tips,
                      std::int32_t rows_per_sequence, std::int32_t sequences,
                      const std::int32_t* tokens, std::int32_t* history,
                      std::int32_t history_entries, cudaStream_t stream) {
    constexpr const char* op = "qwen4_ple_commit";
    const int T = rows_per_sequence, B = sequences;
    need(T >= 1 && B >= 1 && tips != nullptr, op, "T, B and tips are required");
    const std::int64_t channels = normalized.numel() / (std::int64_t(T) * B);
    need(channels > 0 && channels % 256 == 0 && channels * T * B == normalized.numel(), op,
         "normalized must be FP32 [4H, T, B], 4H a multiple of 256");
    need_f32(normalized, channels * T * B, op, "normalized");
    need(state.data != nullptr, op, "the conv state is required");
    need(history == nullptr ||
             (tokens != nullptr && history_entries >= 1 && history_entries < kQwen4PleMaxNgram),
         op, "a token history needs tokens and 1..ngram-1 entries");
    const auto addresses = reinterpret_cast<std::uintptr_t>(state.data) |
                           reinterpret_cast<std::uintptr_t>(normalized.data);
    // Nine source planes and nine destinations, with one plane of slack
    // each way. A wider chain can still avoid the parent walk while the
    // window fits in L2. Keep the old small-grid decision even without L2 data.
    constexpr auto window_bytes = 2 * (kQwen4PleConvHistory + 1) * sizeof(float);
    if (!parents && state.slot_stride % 4 == 0 && addresses % 16 == 0 &&
        (channels * B <= 256 * 128 || static_cast<std::uint64_t>(channels * B) <=
                                          class_l2_bytes(device_class()) / window_bytes)) {
        const dim3 grid(unsigned(channels / 128), unsigned(B));
        ple_chain_commit_kernel<<<grid, 9 * 32, 0, stream>>>(
            state.data, state.slot_stride, state.slots, static_cast<const float*>(normalized.data),
            int(channels), parents, tips, T, tokens, history, history_entries);
    } else {
        const dim3 grid(unsigned(channels / 256), unsigned(B));
        ple_commit_kernel<<<grid, 256, 0, stream>>>(
            state.data, state.slot_stride, state.slots, static_cast<const float*>(normalized.data),
            int(channels), parents, tips, T, tokens, history, history_entries);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops
