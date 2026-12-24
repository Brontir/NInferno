#pragma once

// The arithmetic of Gemma 4's prompt kernels over FP8 rows (prompt.cuh), a tile of 32 keys at a
// time. E4M3 throughout, two thousand products an MMA (m16n8k32) with nothing widened:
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
//            whichever kernel takes it and whatever stands beside it.
//   blocks   A row's sums over every 2,048 keys of a full layer start from zero, are rounded to
//            FP16 and join in the order of the text. So the blocks of a few rows may run on as many
//            SMs (prompt_cut.h). FP16 keeps eleven bits of a sum, fewer below 2^-14: where one key
//            has all of a row's weight, that is the values under a thousandth of its largest.
//
// The warps of prompt.cuh share sixteens of rows by halves of 256 dims: of a sixteen a lane has
// rows gid and gid + 8.

#include "ops/common/fp8_e4m3.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/gemma4/prompt_walk.cuh"

#include <cuda_fp16.h>
#include <math_constants.h>

namespace ninferno::ops::detail {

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

// The Q of the lane's rows, dims 16c + 4 tig + i of the warp's, and their squares' sum.
struct Gemma4PromptQuery {
    static constexpr int Chunks = 16;
    float q[2][Chunks][4];
    float square[2];

    template <typename Walk>
    __device__ __forceinline__ explicit Gemma4PromptQuery(const Walk& walk) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            walk.query(walk.warp_row + walk.gid + 8 * r, q[r]);
            square[r] = 0.0f;
#pragma unroll
            for (int i = 0; i < 4 * Chunks; ++i) {
                square[r] = __fmaf_rn(q[r][i >> 2][i & 3], q[r][i >> 2][i & 3], square[r]);
            }
            square[r] = warp_sum<4>(square[r]);
        }
    }
};

// One over the unit of a row's digits, by the square of its length over all dims: |q| |k| bounds
// every partial sum of a score, and no row of codes is longer than 448 sqrt(D).
template <int D>
__device__ __forceinline__ float gemma4_prompt_up(float square) {
    constexpr float kLength = 0.98f * 65504.0f / 448.0f;
    return square > 0.0f ? exp2f(floorf(0.5f * log2f(kLength * kLength / D / square))) : 1.0f;
}

// The digits of the lane's rows as the MMA reads them, 32 dims a step.
struct Gemma4PromptDigits {
    static constexpr int Steps = Gemma4PromptQuery::Chunks / 2;
    unsigned of[2][Steps][4];

    __device__ __forceinline__ void cut(const Gemma4PromptQuery& from, int r, float up) {
#pragma unroll
        for (int c = 0; c < Gemma4PromptQuery::Chunks; ++c) {
            float x[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) { x[i] = from.q[r][c][i] * up; }
            const unsigned code            = gemma4_e4m3x4(x[0], x[1], x[2], x[3]);
            const float2 lo                = __half22float2(e4m3x2_to_half2(code));
            const float2 hi                = __half22float2(e4m3x2_to_half2(code >> 16));
            of[0][c >> 1][r + 2 * (c & 1)] = code;
            of[1][c >> 1][r + 2 * (c & 1)] =
                gemma4_e4m3x4(x[0] - lo.x, x[1] - lo.y, x[2] - hi.x, x[3] - hi.y);
        }
    }
};

// The scores of `Eights` times eight keys, whose codes the lane reads from `at` on, by 256 dims: in
// s[n][r] a pair in FP16, of keys 8n + 2 tig and the next for the lane's row r.
template <typename Walk, int Eights>
__device__ __forceinline__ void gemma4_prompt_score(const Gemma4PromptDigits& digits, unsigned at,
                                                    unsigned (&s)[Eights][2]) {
    static_assert(Eights == 2 || Eights == 4);
    constexpr int Steps = Gemma4PromptDigits::Steps;
#pragma unroll
    for (int n = 0; n < Eights; ++n) { s[n][0] = s[n][1] = 0u; }
    unsigned x[2][4];
    if constexpr (Eights == 4) {
        // Three products of other sums stand between two of one, and a load goes out as soon as its
        // registers are free.
        const auto load = [&](unsigned (&to)[4], unsigned from) {
            ldmatrix_x4(to[0], to[1], to[2], to[3], from);
        };
        load(x[0], at);
        load(x[1], at + 16 * Walk::Shape::Dims);
#pragma unroll
        for (int k = 0; k < Steps; ++k) {
            const unsigned next     = Walk::pair_place(at, k + 1);
            const unsigned (&hi)[4] = digits.of[0][Walk::pair_of(k)];
            const unsigned (&lo)[4] = digits.of[1][Walk::pair_of(k)];
            gemma4_mma_fp8_acc16(s[0], hi, x[0][0], x[0][1]);
            gemma4_mma_fp8_acc16(s[1], hi, x[0][2], x[0][3]);
            gemma4_mma_fp8_acc16(s[2], hi, x[1][0], x[1][1]);
            gemma4_mma_fp8_acc16(s[3], hi, x[1][2], x[1][3]);
            gemma4_mma_fp8_acc16(s[0], lo, x[0][0], x[0][1]);
            gemma4_mma_fp8_acc16(s[1], lo, x[0][2], x[0][3]);
            if (k + 1 < Steps) { load(x[0], next); }
            gemma4_mma_fp8_acc16(s[2], lo, x[1][0], x[1][1]);
            gemma4_mma_fp8_acc16(s[3], lo, x[1][2], x[1][3]);
            if (k + 1 < Steps) { load(x[1], next + 16 * Walk::Shape::Dims); }
        }
    } else {
        const auto load = [&](int k) {
            unsigned (&to)[4] = x[k & 1];
            ldmatrix_x4(to[0], to[1], to[2], to[3], Walk::pair_place(at, k));
        };
        load(0);
        load(1);
#pragma unroll
        for (int k = 0; k < Steps; ++k) {
            const unsigned (&of)[4] = x[k & 1];
#pragma unroll
            for (int digit = 0; digit < 2; ++digit) {
                gemma4_mma_fp8_acc16(s[0], digits.of[digit][Walk::pair_of(k)], of[0], of[1]);
                gemma4_mma_fp8_acc16(s[1], digits.of[digit][Walk::pair_of(k)], of[2], of[3]);
            }
            if (k + 2 < Steps) { load(k + 2); }
        }
    }
}

// The scales of a tile's keys as a lane reads them, K's and V's of keys 8n + 2 tig and the next.
struct Gemma4PromptScales {
    const float* k_first; // of the lane's first key
    const float* v_first;

    __device__ __forceinline__ float2 k(int n) const { return load_vec<float2>(k_first + 8 * n); }

    __device__ __forceinline__ float2 v(int n) const { // a row nobody sees has 0
        const float2 v = load_vec<float2>(v_first + 8 * n);
        return make_float2(fmaxf(v.x, 1e-30f), fmaxf(v.y, 1e-30f));
    }
};

// The weights of a tile's keys for `Rows` of the lane's rows: first their exponents, then what the
// MMA multiplies by.
template <int Rows>
struct Gemma4PromptWeights {
    float log2[4][Rows][2]; // of keys 8n + 2 tig + j, times their V scale
    float most[Rows];       // the largest of a row

    unsigned codes[Rows][2]; // a register a sixteen of keys
    float unit[Rows];        // the sums' with this tile
    float down[Rows];        // of a tile summed apart: what takes its sums to that unit

    // One over V's scales. A warp that has the sums too has no registers to keep them.
    static constexpr bool Keeps = Rows == 1;
    float2 inverse[Keeps ? 4 : 1];

    // From the scores of a tile, s[n][r] as gemma4_prompt_score has them, over all dims. The rows
    // are the lane's `first` and up, whose digits have the units `units`.
    template <bool Masked, typename Walk>
    __device__ __forceinline__ void
    score(const Walk& walk, int tile, int first, const unsigned (&s)[4][Rows],
          const Gemma4PromptScales& scales, const float (&units)[Rows]) {
        const float NegInf = -CUDART_INF_F;
        int oldest[Rows], newest[Rows]; // the keys the rows see
        if constexpr (Masked) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const int row = walk.warp_row + walk.gid + 8 * (first + r);
                oldest[r]     = walk.first_key(row);
                newest[r]     = walk.last_key(row);
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) { most[r] = NegInf; }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const float2 k = scales.k(n), v = scales.v(n);
            const float of_v[2] = {gemma4_log2(v.x), gemma4_log2(v.y)};
            if constexpr (Keeps) { inverse[n] = make_float2(gemma4_rcp(v.x), gemma4_rcp(v.y)); }
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const __half2 pair = gemma4_half2(s[n][r]);
                float (&p)[2]      = log2[n][r];
                p[0]               = __fmaf_rn(__low2float(pair) * k.x, units[r], of_v[0]);
                p[1]               = __fmaf_rn(__high2float(pair) * k.y, units[r], of_v[1]);
                if constexpr (Masked) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int key = tile * Walk::Shape::Keys + 8 * n + 2 * walk.tig + j;
                        if (key < oldest[r] || key > newest[r]) { p[j] = NegInf; }
                    }
                }
                most[r] = fmaxf(most[r], fmaxf(p[0], p[1]));
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) { most[r] = warp_max<4>(most[r]); }
    }

    // Takes the largest into the total. Returns whether the unit of any of the warp's sums changes.
    __device__ __forceinline__ bool grow(Gemma4PromptTotal<Rows>& total) {
        float was[Rows];
        bool grew = false;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            was[r]            = total.unit(total.exponent[r]);
            total.exponent[r] = total.grown(total.exponent[r], most[r]);
            unit[r]           = total.unit(total.exponent[r]);
            grew              = grew || unit[r] != was[r];
        }
        if (!__any_sync(0xffffffffu, grew)) { return false; }
#pragma unroll
        for (int r = 0; r < Rows; ++r) { total.sum[r] *= exp2_approx(was[r] - unit[r]); }
        return true;
    }

    // The weights in the sums' unit, 448 codes of it or, of a tile summed apart, as many as keep
    // its FP16 sums in range: 448 codes of 130 and their rounding at most, and the tile's largest
    // weight a code. Their sum goes into the total.
    __device__ __forceinline__ void code(const Gemma4PromptScales& scales,
                                         Gemma4PromptTotal<Rows>& total) {
        constexpr bool OneUnit       = Gemma4PromptTotal<Rows>::Coded; // for all the tiles of a row
        constexpr float kCodeMaxLog2 = 8.807355f;                      // of 448, the largest code
        constexpr float kDownLog2    = 12.0f; // where a tile has its own: sums into FP16's range
        float up[Rows];
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const float unit_log2 = (OneUnit ? kCodeMaxLog2 : -kDownLog2) - unit[r];
            float all             = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float& p = log2[i >> 1][r][i & 1];
                p        = exp2_approx(p + unit_log2);
                all += p;
            }
            if constexpr (!OneUnit) {
                constexpr float kTiny = 1e-30f; // a tile the row does not see, of zeros
                const float largest   = fmaxf(exp2_approx(most[r] + unit_log2), kTiny);
                const float code      = gemma4_e4m3_floor(130.0f * largest *
                                                          gemma4_rcp(fmaxf(warp_sum<4>(all), kTiny)));
                up[r]                 = code * gemma4_rcp(largest);
                down[r]               = largest * gemma4_rcp(code);
            }
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (int h = 0; h < 2; ++h) { // a register has two keys of each of two eights
                float x[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = log2[2 * h + (j >> 1)][r][j & 1];
                    if constexpr (!OneUnit) { x[j] *= up[r]; }
                }
                const unsigned code = gemma4_e4m3x4(x[0], x[1], x[2], x[3]);
                const float2 lo     = __half22float2(e4m3x2_to_half2(code));
                const float2 hi     = __half22float2(e4m3x2_to_half2(code >> 16));
                const auto over     = [&](int n) {
                    if constexpr (Keeps) {
                        return inverse[n];
                    } else {
                        const float2 v = scales.v(n);
                        return make_float2(gemma4_rcp(v.x), gemma4_rcp(v.y));
                    }
                };
                const float2 u = over(2 * h), v = over(2 * h + 1);
                sum         = __fmaf_rn(lo.x, u.x, sum);
                sum         = __fmaf_rn(lo.y, u.y, sum);
                sum         = __fmaf_rn(hi.x, v.x, sum);
                sum         = __fmaf_rn(hi.y, v.y, sum);
                codes[r][h] = code;
            }
            if constexpr (OneUnit) {
                down[r] = 1.0f;
                total.sum[r] += sum;
            } else {
                total.sum[r] = __fmaf_rn(sum, down[r], total.sum[r]);
            }
        }
    }
};

// Adds a tile's values, which the lane reads from `at` on, by the codes of their weights (and the
// tile's `down`) to the sums, which are in the tile's unit already.
template <typename Walk, int Chunks>
__device__ __forceinline__ void gemma4_prompt_add(Gemma4PromptSums<Chunks>& sums, unsigned at,
                                                  const unsigned (&codes)[2][2],
                                                  const float (&down)[2]) {
    constexpr bool OneUnit = Gemma4PromptTotal<2>::Coded;
    const unsigned p[4]    = {codes[0][0], codes[1][0], codes[0][1], codes[1][1]};
    const auto load        = [&](unsigned (&to)[4], int i) {
        ldmatrix_x4_t(to[0], to[1], to[2], to[3], Walk::chunk_place(at, i));
    };
    [[maybe_unused]] unsigned o[2][2][2];
    [[maybe_unused]] const auto join = [&](int i) {
        const int c = Walk::chunk_of(i);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            float (&to)[4] = sums.acc[2 * c + k];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const __half2 pair = gemma4_half2(o[i & 1][k][r]);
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
        unsigned (&x)[4]       = v[i & 1];
        const unsigned even[2] = {__byte_perm(x[0], x[1], 0x6420), __byte_perm(x[2], x[3], 0x6420)};
        const unsigned odd[2]  = {__byte_perm(x[0], x[1], 0x7531), __byte_perm(x[2], x[3], 0x7531)};
        if (i + 2 < Chunks) { load(x, i + 2); }
        if constexpr (OneUnit) {
            float (&a)[4] = sums.acc[2 * Walk::chunk_of(i)];
            float (&b)[4] = sums.acc[2 * Walk::chunk_of(i) + 1];
            mma_fp8_e4m3(a[0], a[1], a[2], a[3], p[0], p[1], p[2], p[3], even[0], even[1]);
            mma_fp8_e4m3(b[0], b[1], b[2], b[3], p[0], p[1], p[2], p[3], odd[0], odd[1]);
        } else {
            // The sums of two chunks are out at a time: one joins its row's while the next is on
            // its way.
            if (i >= 2) { join(i - 2); }
#pragma unroll
            for (int k = 0; k < 2; ++k) { o[i & 1][k][0] = o[i & 1][k][1] = 0u; }
            gemma4_mma_fp8_acc16(o[i & 1][0], p, even[0], even[1]);
            gemma4_mma_fp8_acc16(o[i & 1][1], p, odd[0], odd[1]);
        }
    }
    if constexpr (!OneUnit) {
        join(Chunks - 2);
        join(Chunks - 1);
    }
}

} // namespace ninferno::ops::detail
