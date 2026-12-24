#pragma once

// The prompt kernel of Gemma 4's one-byte rows from sm_89: calls of more than 16 tokens outside the
// invariant route profile, heads of 256 and 512. E4M3 throughout, two thousand products an MMA
// (m16n8k32) with nothing widened:
//
//   scores   K's codes by Q in two digits. A BF16 value has eight significant bits, an E4M3 code
//            four: the value is its rounded code and the code of the rest, but for bits below
//            2^-10 of the row's unit. That unit is a power of two under which no K row can bring a
//            score's FP16 sum out of range (Cauchy-Schwarz). One digit would double what one-byte
//            rows cost the model in KLD.
//   weights  P in codes by V's codes: p times the key's V scale, whose logarithm joins the score.
//            The row's sum runs over the rounded weights, so a row whose weight sits on one key
//            returns that key's value exactly.
//   units    The largest weight is a code exactly: its rounding would weigh the most. Blackwell
//            adds the values of all tiles up in one unit a row, under which its largest weight so
//            far is 448; a larger one rescales the sums. An E4M3 MMA of Ada keeps some 13 bits of
//            an FP32 sum and drops the rest towards zero (#1662), which over a hundred tiles took
//            a percent off a row. Its FP16 sums are sound, so there a tile is summed in FP16, in
//            a unit of its own, and joins the row's FP32 sums by an FMA.
//   lengths  V's rows are of one length, as Gemma 4 norms them
//            (Gemma4AttentionEnvelope::unit_values): the codes' smallest step would swallow the
//            weight of a key whose row is far shorter than another's.
//   bytes    A key tile where a row sees nothing adds zeros and changes no unit: a row's bytes
//            depend on the row and its keys alone, whatever call it comes in and whatever stands
//            beside it.
//
// A warp owns 16 query rows over all of their keys (heads of 256), or two warps share them, half of
// the head dims each, and add their scores up (512). A CTA walks the keys in tiles of 32. Between
// two barriers a warp scores tile p, sends for the values of p and the keys of p + 1, and folds the
// values of p - 1 in; the other half of the warps scores last. So one warp of a scheduler has
// matrix products to run while the other turns scores into weights or waits for its copies.

#include "ops/common/fp8_e4m3.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninferno::ops {

template <int D>
struct Gemma4PromptTile {
    static_assert(D == 256 || D == 512);
    static constexpr int Halves  = D / 256; // warps that share 16 rows
    static constexpr int Warps   = 4 * Halves;
    static constexpr int Threads = Warps * 32;
    static constexpr int Rows    = 64;
    static constexpr int Keys    = 32;
    static constexpr int Codes   = Keys * D;
    // Two tiles of keys and two of values; a tile's K scales stay a step longer than its keys, so
    // there are four of them; and the scores of two tiles, FP16 pairs as the lanes hold them.
    static constexpr int KeysAt        = 0;
    static constexpr int ValuesAt      = 2 * Codes;
    static constexpr int KeyScalesAt   = 4 * Codes;
    static constexpr int ValueScalesAt = KeyScalesAt + 4 * Keys * 4;
    static constexpr int ScoresAt      = ValueScalesAt + 2 * Keys * 4;
    static constexpr int WarpScores    = 16 * Keys * 2;
    static constexpr int Bytes         = ScoresAt + 2 * Warps * WarpScores;
    // A thread copies the 16-byte chunks of one key of a tile: `KeyThreads` threads a key.
    static constexpr int KeyThreads = Threads / Keys;
    static constexpr int KeyCopies  = D / 16 / KeyThreads;
    static_assert(KeyThreads * KeyCopies * 16 == D);
};

namespace detail {

// Four values as E4M3 codes, the first in the low byte; past the range they saturate.
__device__ __forceinline__ unsigned gemma4_e4m3x4(float a, float b, float c, float d) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned codes;
    asm("{ .reg .b16 lo, hi; cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1; "
        "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3; mov.b32 %0, {lo, hi}; }"
        : "=r"(codes)
        : "f"(a), "f"(b), "f"(c), "f"(d));
    return codes;
#else
    return 0; // no kernel of an older build comes here
#endif
}

// E4M3 x E4M3 summed in FP16: C [16 x 8] as (rows gid, rows gid + 8).
__device__ __forceinline__ void gemma4_mma_fp8_acc16(unsigned (&c)[2], const unsigned (&a)[4],
                                                     unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

// cp.async to a shared address: 16 bytes past the L1, and 4; `bytes` 0 stores zeros and reads
// nothing.
__device__ __forceinline__ void gemma4_copy16(unsigned to, const void* from, int bytes) {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :
                 : "r"(to), "l"(from), "r"(bytes));
#endif
}

__device__ __forceinline__ void gemma4_copy4(unsigned to, const void* from, int bytes) {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :
                 : "r"(to), "l"(from), "r"(bytes));
#endif
}

// A barrier that warps may reach from different places of the code.
__device__ __forceinline__ void gemma4_meet() {
    asm volatile("barrier.cta.sync 0;\n" ::: "memory");
}

__device__ __forceinline__ float gemma4_rcp(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gemma4_log2(float x) {
    float y;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// The largest E4M3 value of a normal binade at or below x.
__device__ __forceinline__ float gemma4_e4m3_floor(float x) {
    return __uint_as_float(__float_as_uint(x) & 0xfff00000u);
}

__device__ __forceinline__ __half2 gemma4_half2(unsigned bits) {
    return *reinterpret_cast<const __half2*>(&bits);
}

__device__ __forceinline__ unsigned gemma4_hadd2(unsigned a, unsigned b) {
    const __half2 sum = __hadd2(gemma4_half2(a), gemma4_half2(b));
    return load_vec<unsigned>(&sum);
}

} // namespace detail

template <int D>
__launch_bounds__(Gemma4PromptTile<D>::Threads, D == 256 ? 2 : 1) __global__
    void gemma4_prompt_kernel(const Gemma4AttentionArgs args) {
    using Tile             = Gemma4PromptTile<D>;
    constexpr int Halves   = Tile::Halves;
    constexpr int Keys     = Tile::Keys;
    constexpr int Steps    = 8;                       // a warp's 256 dims, 32 an MMA of K
    constexpr int Chunks   = 16;                      // and 16 a chunk
    constexpr bool OneUnit = kGemma4BuildArch >= 120; // for all the tiles of a row
    const float NegInf     = -CUDART_INF_F;

    extern __shared__ __align__(1024) unsigned char gemma4_prompt_smem[];
    unsigned char* const smem = gemma4_prompt_smem;
    const unsigned base       = smem_addr(smem);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int tig  = lane & 3;
    const int half = Halves > 1 ? warp & 1 : 0;

    const int tokens     = args.tokens;
    const int group_log2 = 31 - __clz(args.q_heads / args.kv_heads);
    const int group_mask = (1 << group_log2) - 1;
    const int kv_head    = static_cast<int>(blockIdx.y);
    const int window     = args.window;
    const bool block     = args.block != 0;
    const int p0         = args.positions[0];
    // A padding column (positions repeating the last real one) is the last real column again.
    const int p_last = gemma4_call_end(args.positions, tokens) - 1;
    // The last rows see the most keys and go first.
    const int block_row =
        (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x)) * Tile::Rows;
    const int warp_row  = block_row + (warp / Halves) * 16;
    const auto position = [&](int row) { return min(p0 + (row >> group_log2), p_last); };
    const auto oldest   = [&](int p) { return window > 0 ? max(0, p - window + 1) : 0; };

    // The lane's rows, gid and gid + 8 of the warp's: the keys they see, what turns a sum of codes
    // into an exponent of two, and the digits of their Q as the MMA reads them.
    int first[2], last[2];
    float unit[2];
    unsigned digits[2][Steps][4];
    {
        float q[2][Chunks][4];
        float squares[2] = {0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row           = warp_row + gid + 8 * r;
            const int token         = row >> group_log2;
            const bool live         = token < tokens;
            first[r]                = live ? oldest(position(row)) : 0x7fffffff;
            last[r]                 = !live ? -1 : block ? p_last : position(row);
            const std::int64_t head = static_cast<std::int64_t>(token) * args.q_heads +
                                      (kv_head << group_log2) + (row & group_mask);
            const __nv_bfloat16* src = args.q + head * D + half * 256 + 4 * tig;
#pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                const uint2 v =
                    live ? __ldg(reinterpret_cast<const uint2*>(src + 16 * c)) : make_uint2(0u, 0u);
                unsigned bits[4];
                unpack_bf16x2_to_fp32_bits(v.x, bits[0], bits[1]);
                unpack_bf16x2_to_fp32_bits(v.y, bits[2], bits[3]);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    q[r][c][i] = __uint_as_float(bits[i]);
                    squares[r] = __fmaf_rn(q[r][c][i], q[r][c][i], squares[r]);
                }
            }
            squares[r] = warp_sum<4>(squares[r]);
        }
        if constexpr (Halves > 1) { // of the whole row
            float* const both = reinterpret_cast<float*>(smem);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (tig == 0) { both[warp * 16 + gid + 8 * r] = squares[r]; }
            }
            __syncthreads();
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                squares[r] =
                    both[(warp & ~1) * 16 + gid + 8 * r] + both[(warp | 1) * 16 + gid + 8 * r];
            }
            __syncthreads();
        }
        // |q| |k| bounds every partial sum of a score, and no row of codes is longer than
        // 448 sqrt(D).
        constexpr float kLength = 0.98f * 65504.0f / 448.0f;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float up = squares[r] > 0.0f
                                 ? exp2f(floorf(0.5f * log2f(kLength * kLength / D / squares[r])))
                                 : 1.0f;
            unit[r]        = args.scale_log2 / up;
#pragma unroll
            for (int c = 0; c < Chunks; ++c) {
                float x[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) { x[i] = q[r][c][i] * up; }
                const unsigned code = detail::gemma4_e4m3x4(x[0], x[1], x[2], x[3]);
                const float2 lo     = __half22float2(detail::e4m3x2_to_half2(code));
                const float2 hi     = __half22float2(detail::e4m3x2_to_half2(code >> 16));
                digits[0][c >> 1][r + 2 * (c & 1)] = code;
                digits[1][c >> 1][r + 2 * (c & 1)] =
                    detail::gemma4_e4m3x4(x[0] - lo.x, x[1] - lo.y, x[2] - hi.x, x[3] - hi.y);
            }
        }
    }

    // The keys some row of the CTA sees, in tiles; and those every row of the warp sees, whose
    // tiles need no mask.
    const int end_row  = min(block_row + Tile::Rows, tokens << group_log2) - 1;
    const int seen_lo  = oldest(position(block_row));
    const int seen_hi  = block ? p_last : position(end_row);
    const int tile0    = seen_lo / Keys;
    const int tiles    = seen_hi / Keys + 1;
    const bool whole   = warp_row + 15 <= end_row;
    const int clear_lo = whole ? oldest(position(warp_row + 15)) : 0x7fffffff;
    const int clear_hi = !whole ? -1 : block ? p_last : position(warp_row);

    // Where a tile's rows lie: in the cache's ring, its page pool or among the call's own rows. A
    // thread copies one key's chunks and looks up that row alone; rows nobody here sees are zeros.
    struct Row {
        unsigned at; // in rows, from the start of its plane
        bool own;
        bool seen;
    };

    const int binding         = detail::gemma4_kv_binding(args.kv, args.batch_row);
    const std::int32_t* table = detail::gemma4_kv_table(args.kv, binding);
    const auto plane = static_cast<unsigned>(detail::gemma4_kv_plane_offset(args.kv, binding) / D +
                                             static_cast<std::int64_t>(kv_head) * args.capacity);
    const auto own_plane = static_cast<unsigned>(kv_head * args.call_capacity);
    const int own_from   = args.call_k != nullptr ? p0 : 0x7fffffff;
    // The laps a ring has behind it: the keys of a CTA take in one end of its storage at most.
    const int lap      = seen_lo / args.capacity * args.capacity;
    const int own_lap  = args.call_k != nullptr ? p0 / args.call_capacity * args.call_capacity : 0;
    const int my_key   = tid / Tile::KeyThreads;
    const int my_chunk = tid % Tile::KeyThreads;
    const auto find    = [&](int tile) {
        const int key = tile * Keys + my_key;
        Row row;
        row.own  = key >= own_from;
        row.seen = key >= seen_lo && key <= seen_hi;
        if (table != nullptr) {
            row.at = plane + static_cast<unsigned>(detail::gemma4_kv_page_slot(table, key));
        } else {
            const int turn = row.own ? args.call_capacity : args.capacity;
            const int slot = key - (row.own ? own_lap : lap);
            row.at         = (row.own ? own_plane : plane) +
                     static_cast<unsigned>(slot >= turn ? slot - turn : slot);
        }
        return row;
    };
    // Sends for the values of a tile, whose row the thread has, and the keys of the next. The
    // chunks of a key lie XORed with its number: an ldmatrix reads one chunk of eight keys. All
    // the addresses come first: a copy holds its registers until it leaves the queue.
    const unsigned my_place = base + my_key * D;
    const auto codes_of     = [&](const Row& row, const void* cache, const void* own) {
        return static_cast<const std::uint8_t*>(row.own ? own : cache) +
               static_cast<std::size_t>(row.at) * D + my_chunk * 16;
    };
    const auto copy_codes = [&](unsigned to, const std::uint8_t* from, int bytes) {
#pragma unroll
        for (int i = 0; i < Tile::KeyCopies; ++i) {
            const int chunk = my_chunk + i * Tile::KeyThreads;
            const int place = Tile::KeyThreads == 8 ? (((my_chunk ^ my_key) & 7) << 4) + i * 128
                                                    : (chunk ^ (my_key & 7)) << 4;
            detail::gemma4_copy16(to + place, from + i * Tile::KeyThreads * 16, bytes);
        }
    };
    const auto stage_keys = [&](const Row& row, int tile) {
        copy_codes(my_place + Tile::KeysAt + (tile & 1) * Tile::Codes,
                   codes_of(row, args.cache_k, args.call_k), row.seen ? 16 : 0);
        if (my_chunk == 0) {
            detail::gemma4_copy4(base + Tile::KeyScalesAt + ((tile & 3) * Keys + my_key) * 4,
                                 (row.own ? args.call_k_scale : args.k_scale) + row.at,
                                 row.seen ? 4 : 0);
        }
    };
    const auto stage = [&](Row& row, int tile) {
        const std::uint8_t* const values = codes_of(row, args.cache_v, args.call_v);
        const float* const value_scales  = (row.own ? args.call_v_scale : args.v_scale) + row.at;
        const int seen                   = row.seen ? 16 : 0;
        row                              = find(tile + 1); // past the last tile: a row nobody sees
        copy_codes(my_place + Tile::ValuesAt + (tile & 1) * Tile::Codes, values, seen);
        if (my_chunk == 0) {
            detail::gemma4_copy4(base + Tile::ValueScalesAt + ((tile & 1) * Keys + my_key) * 4,
                                 value_scales, seen >> 2);
        }
        stage_keys(row, tile + 1);
        cp_commit();
    };

    // Four 8 x 16-byte matrices an ldmatrix: chunks c and c + 1 of two times eight keys; and the
    // same chunk of all 32 keys of V.
    const int lane8        = lane & 7;
    const unsigned keys_at = base + Tile::KeysAt + ((lane >> 4) * 8 + lane8) * D + half * 256 +
                             ((((lane >> 3) & 1) ^ lane8) << 4);
    const unsigned values_at =
        base + Tile::ValuesAt + ((lane >> 3) * 8 + lane8) * D + half * 256 + (lane8 << 4);
    const auto scores_at = [&](int tile, int of_warp) {
        return reinterpret_cast<uint4*>(smem + Tile::ScoresAt +
                                        ((tile & 1) * Tile::Warps + of_warp) * Tile::WarpScores) +
               lane;
    };
    const auto score = [&](int tile) {
        const unsigned at = keys_at + (tile & 1) * Tile::Codes;
        // Pairs of chunks in the order 0, 4, 1, 5, ...: a register's address serves two loads.
        const auto place = [&](int k) { return (at ^ ((k >> 1) << 5)) + (k & 1) * 128; };
        const auto step  = [](int k) { return (k >> 1) + (k & 1) * 4; };
        unsigned s[4][2]; // FP16 pairs of keys 8n + 2 tig and the next, rows gid and gid + 8
#pragma unroll
        for (int n = 0; n < 4; ++n) { s[n][0] = s[n][1] = 0u; }
        unsigned x[4], y[4];
        ldmatrix_x4(x[0], x[1], x[2], x[3], at);
        ldmatrix_x4(y[0], y[1], y[2], y[3], at + 16 * D);
#pragma unroll
        for (int k = 0; k < Steps; ++k) {
            // Three products of other sums stand between two of one, and a load goes out as soon as
            // its registers are free.
            const unsigned next = place(k + 1);
            detail::gemma4_mma_fp8_acc16(s[0], digits[0][step(k)], x[0], x[1]);
            detail::gemma4_mma_fp8_acc16(s[1], digits[0][step(k)], x[2], x[3]);
            detail::gemma4_mma_fp8_acc16(s[2], digits[0][step(k)], y[0], y[1]);
            detail::gemma4_mma_fp8_acc16(s[3], digits[0][step(k)], y[2], y[3]);
            detail::gemma4_mma_fp8_acc16(s[0], digits[1][step(k)], x[0], x[1]);
            detail::gemma4_mma_fp8_acc16(s[1], digits[1][step(k)], x[2], x[3]);
            if (k + 1 < Steps) { ldmatrix_x4(x[0], x[1], x[2], x[3], next); }
            detail::gemma4_mma_fp8_acc16(s[2], digits[1][step(k)], y[0], y[1]);
            detail::gemma4_mma_fp8_acc16(s[3], digits[1][step(k)], y[2], y[3]);
            if (k + 1 < Steps) { ldmatrix_x4(y[0], y[1], y[2], y[3], next + 16 * D); }
        }
        uint4* const to = scores_at(tile, warp);
        to[0]           = make_uint4(s[0][0], s[0][1], s[1][0], s[1][1]);
        to[32]          = make_uint4(s[2][0], s[2][1], s[3][0], s[3][1]);
    };

    // The rows' sums so far, in units of 2^exponent of the weights: of V's codes by P's (acc[2c +
    // i]: dim 16c + 2 gid + i of the warp's), and of P's codes over the V scales.
    float acc[2 * Chunks][4];
#pragma unroll
    for (int n = 0; n < 2 * Chunks; ++n) { acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f; }
    float sum[2]                 = {0.0f, 0.0f};
    float exponent[2]            = {-1e30f, -1e30f};
    constexpr float kCodeMaxLog2 = 8.807355f; // of 448, the largest code
    const auto fold              = [&]<bool Masked>(int tile) {
        unsigned s[4][2]; // as `score` left them; of two halves the sum, the same in both warps
        {
            const uint4* const x = scores_at(tile, warp - half);
            const uint4 u[2]     = {x[0], x[32]};
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                s[n][0] = n & 1 ? u[n >> 1].z : u[n >> 1].x;
                s[n][1] = n & 1 ? u[n >> 1].w : u[n >> 1].y;
            }
            if constexpr (Halves > 1) {
                const uint4 v[2] = {x[64], x[96]};
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s[n][0] = detail::gemma4_hadd2(s[n][0], n & 1 ? v[n >> 1].z : v[n >> 1].x);
                    s[n][1] = detail::gemma4_hadd2(s[n][1], n & 1 ? v[n >> 1].w : v[n >> 1].y);
                }
            }
        }
        // Keys 8n + 2 tig + j of the tile: the inverse V scale; log2 of the weight in codes, for
        // both rows; and the largest of a row.
        const float* const k_scales =
            reinterpret_cast<const float*>(smem + Tile::KeyScalesAt) + (tile & 3) * Keys + 2 * tig;
        const float* const v_scales = reinterpret_cast<const float*>(smem + Tile::ValueScalesAt) +
                                      (tile & 1) * Keys + 2 * tig;
        float inverse[4][2];
        float p[4][2][2];
        float top[2] = {NegInf, NegInf};
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float2 k       = load_vec<float2>(k_scales + 8 * n);
            const float2 v       = load_vec<float2>(v_scales + 8 * n);
            const float scale[2] = {fmaxf(v.x, 1e-30f), fmaxf(v.y, 1e-30f)}; // 0: an unseen row
            const float log2[2]  = {detail::gemma4_log2(scale[0]), detail::gemma4_log2(scale[1])};
            inverse[n][0]        = detail::gemma4_rcp(scale[0]);
            inverse[n][1]        = detail::gemma4_rcp(scale[1]);
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const __half2 pair = detail::gemma4_half2(s[n][r]);
                p[n][r][0]         = __fmaf_rn(__low2float(pair) * k.x, unit[r], log2[0]);
                p[n][r][1]         = __fmaf_rn(__high2float(pair) * k.y, unit[r], log2[1]);
                if constexpr (Masked) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int key = tile * Keys + 8 * n + 2 * tig + j;
                        if (key < first[r] || key > last[r]) { p[n][r][j] = NegInf; }
                    }
                }
                top[r] = fmaxf(top[r], fmaxf(p[n][r][0], p[n][r][1]));
            }
        }
        float most[2]; // of the tile
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            most[r] = warp_max<4>(top[r]);
            top[r]  = fmaxf(exponent[r], OneUnit ? most[r] : ceilf(most[r]));
        }
        if (__any_sync(0xffffffffu, top[0] != exponent[0] || top[1] != exponent[1])) {
            const float step[2] = {exp2_approx(exponent[0] - top[0]),
                                   exp2_approx(exponent[1] - top[1])};
#pragma unroll
            for (int n = 0; n < 2 * Chunks; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { acc[n][i] *= step[i >> 1]; }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                sum[r] *= step[r];
                exponent[r] = top[r];
            }
        }
        // The weights in units of 2^exponent, 448 of them or, of a tile summed apart, as many as
        // keep its FP16 sums in range: 448 codes of 130 and their rounding at most, and the tile's
        // largest weight a code.
        float up[2], down[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float unit_log2 = (OneUnit ? kCodeMaxLog2 : 0.0f) - exponent[r];
            float all             = 0.0f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    p[n][r][j] = exp2_approx(p[n][r][j] + unit_log2);
                    all += p[n][r][j];
                }
            }
            if constexpr (!OneUnit) {
                constexpr float kTiny = 1e-30f; // a tile the row does not see, of zeros
                const float largest   = fmaxf(exp2_approx(most[r] + unit_log2), kTiny);
                const float code      = detail::gemma4_e4m3_floor(
                    130.0f * largest * detail::gemma4_rcp(fmaxf(warp_sum<4>(all), kTiny)));
                up[r]   = code * detail::gemma4_rcp(largest);
                down[r] = largest * detail::gemma4_rcp(code);
            }
        }
        unsigned weights[4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float codes = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) { // a register has two keys of each of two eights
                float w[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w[j] = p[2 * h + (j >> 1)][r][j & 1];
                    if constexpr (!OneUnit) { w[j] *= up[r]; }
                }
                const unsigned code = detail::gemma4_e4m3x4(w[0], w[1], w[2], w[3]);
                const float2 lo     = __half22float2(detail::e4m3x2_to_half2(code));
                const float2 hi     = __half22float2(detail::e4m3x2_to_half2(code >> 16));
                codes               = __fmaf_rn(lo.x, inverse[2 * h][0], codes);
                codes               = __fmaf_rn(lo.y, inverse[2 * h][1], codes);
                codes               = __fmaf_rn(hi.x, inverse[2 * h + 1][0], codes);
                codes               = __fmaf_rn(hi.y, inverse[2 * h + 1][1], codes);
                weights[2 * h + r]  = code;
            }
            sum[r] = OneUnit ? sum[r] + codes : __fmaf_rn(codes, down[r], sum[r]);
        }
        const unsigned at = values_at + (tile & 1) * Tile::Codes;
        // Chunks in the order 0, 8, 1, 9, ... likewise.
        const auto load = [&](unsigned (&w)[4], int i) {
            ldmatrix_x4_t(w[0], w[1], w[2], w[3], (at ^ ((i >> 1) << 4)) + (i & 1) * 128);
        };
        [[maybe_unused]] unsigned o[2][2][2];
        [[maybe_unused]] const auto join = [&](int i, const unsigned (&from)[2][2]) {
            const int c = (i >> 1) + (i & 1) * 8;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                float (&to)[4] = acc[2 * c + k];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    const __half2 pair = detail::gemma4_half2(from[k][r]);
                    to[2 * r]          = __fmaf_rn(__low2float(pair), down[r], to[2 * r]);
                    to[2 * r + 1]      = __fmaf_rn(__high2float(pair), down[r], to[2 * r + 1]);
                }
            }
        };
        unsigned v[2][4];
        load(v[0], 0);
        load(v[1], 1);
#pragma unroll
        for (int i = 0; i < Chunks; ++i) { // a pair of dims lies in a halfword: the even, the odd
            unsigned (&w)[4]       = v[i & 1];
            const unsigned even[2] = {__byte_perm(w[0], w[1], 0x6420),
                                      __byte_perm(w[2], w[3], 0x6420)};
            const unsigned odd[2]  = {__byte_perm(w[0], w[1], 0x7531),
                                      __byte_perm(w[2], w[3], 0x7531)};
            if (i + 2 < Chunks) { load(w, i + 2); }
            if constexpr (OneUnit) {
                const int c   = (i >> 1) + (i & 1) * 8;
                float (&a)[4] = acc[2 * c];
                float (&b)[4] = acc[2 * c + 1];
                mma_fp8_e4m3(a[0], a[1], a[2], a[3], weights[0], weights[1], weights[2], weights[3],
                             even[0], even[1]);
                mma_fp8_e4m3(b[0], b[1], b[2], b[3], weights[0], weights[1], weights[2], weights[3],
                             odd[0], odd[1]);
            } else {
                // The sums of two chunks are out at a time: one joins its row's while the next is
                // on its way.
                if (i >= 2) { join(i - 2, o[i & 1]); }
#pragma unroll
                for (int k = 0; k < 2; ++k) { o[i & 1][k][0] = o[i & 1][k][1] = 0u; }
                detail::gemma4_mma_fp8_acc16(o[i & 1][0], weights, even[0], even[1]);
                detail::gemma4_mma_fp8_acc16(o[i & 1][1], weights, odd[0], odd[1]);
            }
        }
        if constexpr (!OneUnit) {
            join(Chunks - 2, o[0]);
            join(Chunks - 1, o[1]);
        }
    };

    Row row = find(tile0);
    stage_keys(row, tile0);
    cp_commit();
    // After barrier p the keys of tile p and the values of p - 1 are there. The late half of the
    // warps runs the same loop half a step ahead: it meets the others before it scores.
    const bool late = warp >= Tile::Warps / 2;
#pragma unroll 1
    for (int tile = late ? tile0 - 1 : tile0;; ++tile) {
        if (!late) {
            cp_wait<0>();
            detail::gemma4_meet();
        }
        if (tile >= tile0) {
            if (tile < tiles) { stage(row, tile); }
            if (tile > tile0) {
                const int key = (tile - 1) * Keys;
                if (key >= clear_lo && key + Keys - 1 <= clear_hi) {
                    fold.template operator()<false>(tile - 1);
                } else {
                    fold.template operator()<true>(tile - 1);
                }
            }
            if (tile == tiles) { break; }
        }
        if (late) {
            cp_wait<0>();
            detail::gemma4_meet();
        }
        const int next = late ? tile + 1 : tile;
        if (next < tiles) { score(next); }
    }

#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const int out_row  = warp_row + gid + 8 * r;
        const int token    = out_row >> group_log2;
        const float weight = 1.0f / warp_sum<4>(sum[r]);
        if (token >= tokens) { continue; }
        const std::int64_t head = static_cast<std::int64_t>(token) * args.q_heads +
                                  (kv_head << group_log2) + (out_row & group_mask);
        __nv_bfloat16* const to = args.out + head * D + half * 256 + 4 * tig;
#pragma unroll
        for (int c = 0; c < Chunks; ++c) {
            const float (&a)[4] = acc[2 * c];
            const float (&b)[4] = acc[2 * c + 1];
            store_vec(to + 16 * c,
                      make_uint2(pack_bf16x2(a[2 * r] * weight, b[2 * r] * weight),
                                 pack_bf16x2(a[2 * r + 1] * weight, b[2 * r + 1] * weight)));
        }
    }
}

} // namespace ninferno::ops
