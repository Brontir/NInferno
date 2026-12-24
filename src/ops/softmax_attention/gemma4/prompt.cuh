#pragma once

// The prompt kernel of Gemma 4's FP8 rows from sm_89 (which calls take it: prompt.h), heads of 256
// and 512. E4M3 throughout, two thousand products an MMA (m16n8k32) with nothing widened:
//
//   scores   K's codes by Q in two digits. A BF16 value has eight significant bits, an E4M3 code
//            four: the value is its rounded code and the code of the rest, but for bits below
//            2^-10 of the row's unit. That unit is a power of two under which no K row can bring a
//            score's FP16 sum out of range (Cauchy-Schwarz). One digit would double what one-byte
//            rows cost the model in KLD.
//   weights  P in codes by V's codes: p times the key's V scale, whose logarithm joins the score.
//            The row's sum runs over the rounded weights, so a row whose weight sits on one key
//            returns that key's value, up to the rounding of its sums (`blocks`).
//   units    The largest weight is a code exactly: its rounding would weigh the most. Blackwell
//            adds the values of many tiles up in one unit a row, under which its largest weight so
//            far is 448; a larger one rescales the sums. An E4M3 MMA of Ada keeps some 13 bits of
//            an FP32 sum and drops the rest towards zero (#1662), which over a hundred tiles took a
//            percent off a row. Its FP16 sums are sound, so there a tile is summed in FP16, in a
//            unit of its own, and joins the row's FP32 sums by an FMA.
//   lengths  V's rows are of one length, as Gemma 4 norms them
//            (Gemma4AttentionEnvelope::unit_values): the codes' smallest step would swallow the
//            weight of a key whose row is far shorter than another's.
//   bytes    A key tile where a row sees nothing adds zeros and changes no unit: a row's bytes
//            depend on the row and its keys alone, whatever call it comes in, of whatever width,
//            and whatever stands beside it.
//   blocks   A row's sums over every 2,048 keys of a full layer start from zero, are rounded to
//            FP16 and join in the order of the text. So the blocks of a few rows may run on as many
//            SMs (prompt_cut.h). FP16 keeps eleven bits of a sum, fewer below 2^-14: where one key
//            has all of a row's weight, that is the values under a thousandth of its largest.
//
// A warp owns 16 query rows over all of their keys (heads of 256), or two warps share them, half of
// the head dims each, and add their scores up (512). A CTA walks the keys in tiles of 32. Between
// two barriers a warp scores tile p, sends for the values of p and the keys of p + 1, and folds the
// values of p - 1 in; the other half of the warps scores last. So one warp of a scheduler has
// matrix products to run while the other turns scores into weights or waits for its copies. In a
// CTA of 16 rows, a few tokens' one, a warp does one of the two (Gemma4PromptShape::Roles).

#include "ops/common/fp8_e4m3.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/prompt_walk.cuh"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninferno::ops {

template <int D, int R>
struct Gemma4PromptTile : Gemma4PromptShape<D, R> {
    using Shape = Gemma4PromptShape<D, R>;
    // A tile's K scales stay a step longer than its keys, so there are four of them; and the scores
    // of two tiles, FP16 pairs as the lanes hold them.
    static constexpr int KeyScalesAt   = Shape::Staged;
    static constexpr int ValueScalesAt = KeyScalesAt + 4 * Shape::Keys * 4;
    static constexpr int ScoresAt      = ValueScalesAt + 2 * Shape::Keys * 4;
    static constexpr int WarpScores    = 16 * Shape::Keys * 2;
    static constexpr int Bytes         = ScoresAt + 2 * Shape::Folders * WarpScores;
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

// Sweep: a CTA may walk over more than one key block (Gemma4PromptBlocks).
template <int D, int R, bool Sweep>
__launch_bounds__(Gemma4PromptTile<D, R>::Threads, D == 256 ? 2 : 1) __global__
    void gemma4_prompt_kernel(const Gemma4AttentionArgs args, const detail::Gemma4PromptWork work) {
    using Tile             = Gemma4PromptTile<D, R>;
    using Walk             = detail::Gemma4PromptWalk<D, R>;
    constexpr int Halves   = Tile::Halves;
    constexpr int Keys     = Tile::Keys;
    constexpr int Steps    = 8;                       // a warp's 256 dims, 32 an MMA of K
    constexpr int Chunks   = Tile::Chunks;            // and 16 a chunk
    constexpr bool OneUnit = kGemma4BuildArch >= 120; // for all the tiles of a row
    const float NegInf     = -CUDART_INF_F;

    extern __shared__ __align__(1024) unsigned char gemma4_prompt_smem[];
    unsigned char* const smem = gemma4_prompt_smem;
    const unsigned base       = smem_addr(smem);

    const detail::Gemma4PromptPart part(work);
    const Walk walk(args, base, part.item, work.row_blocks, part.block);
    if (walk.tile0 >= walk.tiles) { return; } // a block past the item's keys
    const int warp = walk.warp, lane = walk.lane, gid = walk.gid, tig = walk.tig;
    const int half = walk.half;

    // The lane's rows, gid and gid + 8 of the warp's: the keys they see, what turns a sum of codes
    // into an exponent of two, and the digits of their Q as the MMA reads them.
    float unit[2];
    unsigned digits[2][Steps][4];
    {
        float q[2][Chunks][4];
        float squares[2] = {0.0f, 0.0f};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = walk.warp_row + gid + 8 * r;
            walk.query(row, q[r]);
#pragma unroll
            for (int i = 0; i < 4 * Chunks; ++i) {
                squares[r] = __fmaf_rn(q[r][i >> 2][i & 3], q[r][i >> 2][i & 3], squares[r]);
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

    // Sends for the values of a tile, whose row the thread has, and the keys of the next.
    const int my_key      = walk.my_key;
    const int my_chunk    = walk.my_chunk;
    const auto stage_keys = [&](const detail::Gemma4PromptRow& row, int tile) {
        walk.stage_keys(row, tile);
        if (my_chunk == 0) {
            detail::gemma4_copy4(base + Tile::KeyScalesAt + ((tile & 3) * Keys + my_key) * 4,
                                 walk.key_scale(row), row.seen ? 4 : 0);
        }
    };
    const auto stage = [&](detail::Gemma4PromptRow& row, int tile) {
        const std::uint8_t* const values = walk.codes_of(row, args.cache_v, args.call_v);
        const float* const value_scales  = walk.value_scale(row);
        const bool seen                  = row.seen;
        row = walk.find(tile + 1); // past the last tile: a row nobody sees
        walk.stage_values(values, seen, tile);
        if (my_chunk == 0) {
            detail::gemma4_copy4(base + Tile::ValueScalesAt + ((tile & 1) * Keys + my_key) * 4,
                                 value_scales, seen ? 4 : 0);
        }
        stage_keys(row, tile + 1);
        cp_commit();
    };

    const unsigned keys_at   = base + Tile::KeysAt + walk.keys_at();
    const unsigned values_at = base + Tile::ValuesAt + walk.values_at();
    const auto scores_at     = [&](int tile, int of_warp) {
        return reinterpret_cast<uint4*>(smem + Tile::ScoresAt +
                                            ((tile & 1) * Tile::Folders + of_warp) * Tile::WarpScores) +
               lane;
    };
    const auto score = [&](int tile) {
        const unsigned at = keys_at + (tile & 1) * Tile::Codes;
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
            const unsigned next = Walk::pair_place(at, k + 1);
            detail::gemma4_mma_fp8_acc16(s[0], digits[0][Walk::pair_of(k)], x[0], x[1]);
            detail::gemma4_mma_fp8_acc16(s[1], digits[0][Walk::pair_of(k)], x[2], x[3]);
            detail::gemma4_mma_fp8_acc16(s[2], digits[0][Walk::pair_of(k)], y[0], y[1]);
            detail::gemma4_mma_fp8_acc16(s[3], digits[0][Walk::pair_of(k)], y[2], y[3]);
            detail::gemma4_mma_fp8_acc16(s[0], digits[1][Walk::pair_of(k)], x[0], x[1]);
            detail::gemma4_mma_fp8_acc16(s[1], digits[1][Walk::pair_of(k)], x[2], x[3]);
            if (k + 1 < Steps) { ldmatrix_x4(x[0], x[1], x[2], x[3], next); }
            detail::gemma4_mma_fp8_acc16(s[2], digits[1][Walk::pair_of(k)], y[0], y[1]);
            detail::gemma4_mma_fp8_acc16(s[3], digits[1][Walk::pair_of(k)], y[2], y[3]);
            if (k + 1 < Steps) { ldmatrix_x4(y[0], y[1], y[2], y[3], next + 16 * D); }
        }
        uint4* const to = scores_at(tile, warp); // a folder of the same rows and dims
        to[0]           = make_uint4(s[0][0], s[0][1], s[1][0], s[1][1]);
        to[32]          = make_uint4(s[2][0], s[2][1], s[3][0], s[3][1]);
    };

    // The rows' sums so far: of V's codes by P's (acc[2c + i]: dim 16c + 2 gid + i of the warp's),
    // and of P's codes over the V scales.
    detail::Gemma4PromptSums sums;
    float (&acc)[detail::Gemma4PromptSums::Quads][4] = sums.acc;
    float (&sum)[2]                                  = sums.sum;
    float (&exponent)[2]                             = sums.exponent;
    constexpr float kCodeMaxLog2                     = 8.807355f; // of 448, the largest code
    constexpr float kDownLog2                        = 12.0f;     // before: sums into FP16's range
    const auto fold              = [&]<bool Masked>(int tile) {
        unsigned s[4][2]; // as `score` left them; of two halves the sum, the same in both warps
        {
            const uint4* const x = scores_at(tile, warp % Tile::Folders - half);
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
        // Keys 8n + 2 tig + j of the tile: log2 of the weight in codes, for both rows, and the
        // largest of a row.
        const float* const k_scales =
            reinterpret_cast<const float*>(smem + Tile::KeyScalesAt) + (tile & 3) * Keys + 2 * tig;
        const float* const v_scales = reinterpret_cast<const float*>(smem + Tile::ValueScalesAt) +
                                      (tile & 1) * Keys + 2 * tig;
        const auto v_scale = [&](int n) { // an unseen row's is 0
            const float2 v = load_vec<float2>(v_scales + 8 * n);
            return make_float2(fmaxf(v.x, 1e-30f), fmaxf(v.y, 1e-30f));
        };
        int first[2], last[2]; // the keys the rows see
        if constexpr (Masked) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                first[r] = walk.first_key(walk.warp_row + gid + 8 * r);
                last[r]  = walk.last_key(walk.warp_row + gid + 8 * r);
            }
        }
        float p[4][2][2];
        float top[2] = {NegInf, NegInf};
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float2 k      = load_vec<float2>(k_scales + 8 * n);
            const float2 v      = v_scale(n);
            const float log2[2] = {detail::gemma4_log2(v.x), detail::gemma4_log2(v.y)};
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
        float most[2], was[2], now[2]; // the tile's largest; the sums' unit before it and with it
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            most[r]     = warp_max<4>(top[r]);
            was[r]      = sums.unit(exponent[r]);
            exponent[r] = sums.grown(exponent[r], most[r]);
            now[r]      = sums.unit(exponent[r]);
        }
        if (__any_sync(0xffffffffu, now[0] != was[0] || now[1] != was[1])) {
            const float step[2] = {exp2_approx(was[0] - now[0]), exp2_approx(was[1] - now[1])};
#pragma unroll
            for (int n = 0; n < 2 * Chunks; ++n) {
#pragma unroll
                for (int i = 0; i < 4; ++i) { acc[n][i] *= step[i >> 1]; }
            }
#pragma unroll
            for (int r = 0; r < 2; ++r) { sum[r] *= step[r]; }
        }
        // The weights in the sums' unit, 448 codes of it or, of a tile summed apart, as many as
        // keep its FP16 sums in range: 448 codes of 130 and their rounding at most, and the tile's
        // largest weight a code.
        float up[2], down[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float unit_log2 = (OneUnit ? kCodeMaxLog2 : -kDownLog2) - now[r];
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
                const float2 u = v_scale(2 * h), v = v_scale(2 * h + 1); // no register to keep them
                codes               = __fmaf_rn(lo.x, detail::gemma4_rcp(u.x), codes);
                codes               = __fmaf_rn(lo.y, detail::gemma4_rcp(u.y), codes);
                codes               = __fmaf_rn(hi.x, detail::gemma4_rcp(v.x), codes);
                codes               = __fmaf_rn(hi.y, detail::gemma4_rcp(v.y), codes);
                weights[2 * h + r]  = code;
            }
            sum[r] = OneUnit ? sum[r] + codes : __fmaf_rn(codes, down[r], sum[r]);
        }
        const unsigned at = values_at + (tile & 1) * Tile::Codes;
        const auto load   = [&](unsigned (&w)[4], int i) {
            ldmatrix_x4_t(w[0], w[1], w[2], w[3], Walk::chunk_place(at, i));
        };
        [[maybe_unused]] unsigned o[2][2][2];
        [[maybe_unused]] const auto join = [&](int i, const unsigned (&from)[2][2]) {
            const int c = Walk::chunk_of(i);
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
                const int c   = Walk::chunk_of(i);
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

    const detail::Gemma4PromptBlocks<D, R, Sweep> blocks{work, part, walk};
    const int tile0 = walk.tile0, tiles = walk.tiles;
    detail::Gemma4PromptRow row = walk.find(tile0);
    stage_keys(row, tile0);
    cp_commit();
    sums.clear();
    const auto fold_any = [&](int tile) {
        if (walk.clear(tile)) {
            fold.template operator()<false>(tile);
        } else {
            fold.template operator()<true>(tile);
        }
    };
    // After barrier p the keys of tile p are there, and the values of p - 1.
    if constexpr (Tile::Roles) {
#pragma unroll 1
        for (int tile = tile0;; ++tile) {
            cp_wait<0>();
            __syncthreads();
            if (tile < tiles) { stage(row, tile); }
            if (warp < Tile::Folders) {
                if (tile < tiles) { score(tile); }
            } else if (tile > tile0) {
                fold_any(tile - 1);
            }
            if (tile == tiles) { break; }
        }
        if (warp < Tile::Folders) { return; }
        blocks.end(sums);
        return;
    }
    // The late half of the warps runs the same loop half a step ahead: it meets the others before
    // it scores.
    const bool late = warp >= Tile::Warps / 2;
#pragma unroll 1
    for (int tile = late ? tile0 - 1 : tile0;; ++tile) {
        if (!late) {
            cp_wait<0>();
            detail::gemma4_meet();
        }
        if (tile >= tile0) {
            if (tile < tiles) { stage(row, tile); }
            if (tile > tile0) { fold_any(tile - 1); }
            if (tile == tiles) { break; }
        }
        if (late) {
            cp_wait<0>();
            detail::gemma4_meet();
        }
        // One half before a barrier, the other after it: one has work while the other waits for the
        // sums of the blocks before.
        if (blocks.turns(tile)) {
            blocks.leave(sums, tile);
            sums.clear();
        }
        const int next = late ? tile + 1 : tile;
        if (next < tiles) { score(next); }
    }
    blocks.end(sums);
}

} // namespace ninferno::ops
