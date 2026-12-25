// The m8n8k4 HMMA fragments of Volta's weight formats (generic_volta_hmma.cu explains the layout):
// the dense decode / verify kernel there and the grouped MoE kernel (moe_volta_hmma.cu) read the
// same lane loads, scale groups and A fragments. The formats of the dense kernel alone (ggml's
// codebooks, IQ4_XS, IQ4_NL, Q3_K, Q2_K) come after them.
#pragma once

#include "ops/common/mma.cuh"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_w4a8.cuh"

#include <cuda_fp16.h>

#include <cstdint>

namespace ninferno::ops::detail::generic::volta {

inline constexpr int kWarps    = 4; // a CTA: four warps of eight rows
inline constexpr int kWarpRows = 8; // one weight row per fragment row
inline constexpr int kCtaRows  = kWarps * kWarpRows;
// The staged activation, per quad-pair: 16 groups of four values for each of NTok tokens, then 16
// halves of padding so the quad-pairs' fragment loads fall on different banks.
template <int NTok>
inline constexpr int kQuadStride = 16 * NTok * 4 + 16;

// Token t of group s sits at slot t ^ swizzle(s): a half-warp's staging stores (one token, sixteen
// groups) and its fragment loads (one group, eight tokens) each fall on distinct banks.
template <int NTok>
__device__ __forceinline__ int token_slot(int s, int t) {
    return t ^ (NTok == 8 ? (s >> 1) & 7 : s & 15);
}

__device__ __forceinline__ unsigned h2_bits(__half2 h) { return *reinterpret_cast<unsigned*>(&h); }

__device__ __forceinline__ __half2 bits_h2(unsigned u) { return *reinterpret_cast<__half2*>(&u); }

// Bits 0..3 and 16..19 of w with the f16 exponent of 1024 above them, (w & 0x000f000f) |
// 0x64006400, in one LOP3: with both constants immediate the compiler emitted two (a SASS LOP3
// takes one immediate; gate/up SwiGLU 256 -> 192 LOP3, 2272 -> 2208 instructions).
__device__ __forceinline__ unsigned nibbles_h2(unsigned w) {
    unsigned r;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(r) : "r"(w), "n"(0x000f000f), "r"(0x64006400U));
    return r;
}

// The f16 pair of biased codes (1024 + code, as nibbles_h2 makes them) less `bias_bits`: exact.
__device__ __forceinline__ unsigned biased_h2(unsigned bits, unsigned bias_bits) {
    return h2_bits(__hsub2(bits_h2(bits), bits_h2(bias_bits)));
}

__device__ __forceinline__ float half_bits_f32(unsigned bits) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
}

// Each format: load(a, row, sb, q) the lane's bytes of superblock sb; clear(); kGroups scale groups
// a lane's 64 values split into (16 / kGroups MMAs each); scale(q, g, ds, dm) of group g
// (w = ds code - dm); fragment(m, q) of MMA m (0..15) as two f16 pairs; dest_run(src), where the
// staged activation puts source run src (32 values) of the superblock: quad-pair D / 2, half D % 2.

// Q4_K / Q5_K: 144 / 176-byte blocks (d, dmin, twelve scale bytes, Q5_K's 32 high-bit bytes, 128
// nibble bytes). Quad-pair q: nibble bytes 32q .. 32q + 31 (low nibbles sub-block 2q, high 2q + 1).
template <int Bits>
struct HK45 {
    static constexpr int kBlockBytes = Bits == 4 ? 144 : 176;
    static constexpr int kGroups     = 2;
    static constexpr bool kMin       = true;
    // The operand is 1024 + code: the min takes 1024 d times the group's activation sum off.
    static constexpr float kBias = 1024.0F;
    uint4 head;
    uint4 qs[2];
    uint4 qh[2];

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::uint8_t* b =
            a.codes + (static_cast<std::int64_t>(row) * a.groups_per_row + sb) * kBlockBytes;
        head          = *reinterpret_cast<const uint4*>(b);
        const auto* p = reinterpret_cast<const uint4*>(b + (Bits == 4 ? 16 : 48) + 32 * q);
        qs[0]         = p[0];
        qs[1]         = p[1];
        if constexpr (Bits == 5) {
            qh[0] = reinterpret_cast<const uint4*>(b + 16)[0];
            qh[1] = reinterpret_cast<const uint4*>(b + 16)[1];
        }
    }

    __device__ __forceinline__ void clear() {
        head  = make_uint4(0, 0, 0, 0);
        qs[0] = qs[1] = make_uint4(0, 0, 0, 0);
        qh[0] = qh[1] = make_uint4(0, 0, 0, 0);
    }

    // Sub-block 2q + g's scale and min (ggml get_scale_min_k4) applied to d and dmin.
    __device__ __forceinline__ void scale(int q, int g, float& ds, float& dm) const {
        const int j       = 2 * q + g;
        const unsigned s0 = head.y, s4 = head.z, s8 = head.w;
        unsigned sc, mn;
        if (j < 4) {
            sc = (s0 >> (8 * j)) & 63U;
            mn = (s4 >> (8 * j)) & 63U;
        } else {
            const int jj = 8 * (j - 4);
            sc           = ((s8 >> jj) & 0x0fU) | (((s0 >> jj) >> 6 & 3U) << 4);
            mn           = ((s8 >> jj) >> 4 & 0x0fU) | (((s4 >> jj) >> 6 & 3U) << 4);
        }
        ds = half_bits_f32(head.x) * static_cast<float>(sc);
        dm = half_bits_f32(head.x >> 16) * static_cast<float>(mn);
    }

    // The group scale as its f16 base and integer factor (ds = d sc): a code times sc is exact in
    // f16 (at most 31 x 63), so a fragment scaled by sc, then by d, rounds once, as an f16 dequant.
    __device__ __forceinline__ void scale_parts(int q, int g, float& d, float& sc) const {
        float ds, dm;
        scale(q, g, ds, dm);
        d  = half_bits_f32(head.x);
        sc = d == 0.0F ? 0.0F : ds / d;
    }

    // MMA m: run m / 8 (0: low nibbles, sub-block 2q; 1: high, 2q + 1), code word m % 8.
    __device__ __forceinline__ void fragment(int m, int q, unsigned& a0, unsigned& a1) const {
        const int run = m >> 3, wd = m & 7;
        const unsigned words[8] = {qs[0].x, qs[0].y, qs[0].z, qs[0].w,
                                   qs[1].x, qs[1].y, qs[1].z, qs[1].w};
        const unsigned w        = words[wd] >> (4 * run);
        unsigned lo = nibbles_h2(w), hi = nibbles_h2(w >> 8);
        if constexpr (Bits == 5) {
            const unsigned hwords[8] = {qh[0].x, qh[0].y, qh[0].z, qh[0].w,
                                        qh[1].x, qh[1].y, qh[1].z, qh[1].w};
            const unsigned hb        = hwords[wd] >> (2 * q + run);
            lo |= (hb << 4) & 0x00100010U;
            hi |= (hb >> 4) & 0x00100010U;
        }
        a0 = lo;
        a1 = hi;
    }

    __device__ static constexpr int dest_run(int src) { return src; }
};

// Q4_K in fragment order (ggml_frag_v1, core/ggml_frag.cpp): the 16 head bytes as published, each
// 64-byte half of the codes a 4 x 4 transpose of its 4-byte words (fragment word (w, i) holds the
// published row i's word w). Quad-pair q's published rows 2 (q % 2) and 2 (q % 2) + 1 of half q / 2
// come from components 2 (q % 2) and + 1 of the half's four 16-byte words: the same codes in the
// same order as HK45<4>, so both layouts of a bank give the same sums.
struct HK4Frag : HK45<4> {
    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::uint8_t* b =
            a.codes + (static_cast<std::int64_t>(row) * a.groups_per_row + sb) * kBlockBytes;
        head          = *reinterpret_cast<const uint4*>(b);
        const auto* p = reinterpret_cast<const uint4*>(b + 16 + 64 * (q >> 1));
        const uint4 w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
        if (q & 1) {
            qs[0] = make_uint4(w0.z, w1.z, w2.z, w3.z);
            qs[1] = make_uint4(w0.w, w1.w, w2.w, w3.w);
        } else {
            qs[0] = make_uint4(w0.x, w1.x, w2.x, w3.x);
            qs[1] = make_uint4(w0.y, w1.y, w2.y, w3.y);
        }
    }
};

// ggml's 32-value blocks (Q4_0, Q4_1, Q5_0, Q5_1) as planes: 16 code bytes a block (byte j: value j
// low nibble, j + 16 high), Q5's 32 fifth bits a word, a binary16 d (Q4_0, Q5_0) or d and m (Q4_1,
// Q5_1) a block. Quad-pair q: blocks 8 sb + 2q and + 1 (K a multiple of 64). The operand is 1024 +
// code (the f16 bit trick, exact): the zero point and the 1024 come off the A fragment (kBias), and a
// min's m adds against the run's activation sum (w = d q + m: the sum's -dm is -(-m)).
template <int Bits, bool Min>
struct HG32 {
    static constexpr int kGroups = 2;
    static constexpr bool kMin   = Min; // Q4_1 / Q5_1 take the run sums
    static constexpr float kBias = 1024.0F + (Min ? 0.0F : (Bits == 4 ? 8.0F : 16.0F));
    uint4 c[2];
    unsigned qh[2];
    unsigned dm[2];

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        if (8 * sb + 2 * q >= a.k / 32) {
            clear();
            return;
        }
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + 8 * sb + 2 * q;
        const auto* p          = reinterpret_cast<const uint4*>(a.codes + blk * 16);
        c[0]                   = p[0];
        c[1]                   = p[1];
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            qh[b] = Bits == 5 ? reinterpret_cast<const unsigned*>(a.high)[blk + b] : 0U;
            dm[b] = Min ? reinterpret_cast<const unsigned*>(a.scales)[blk + b]
                        : reinterpret_cast<const unsigned short*>(a.scales)[blk + b];
        }
    }

    __device__ __forceinline__ void clear() {
        c[0] = c[1] = make_uint4(0, 0, 0, 0);
        qh[0] = qh[1] = dm[0] = dm[1] = 0;
    }

    __device__ __forceinline__ void scale(int, int g, float& ds, float& d_min) const {
        ds    = half_bits_f32(dm[g]);
        d_min = Min ? -half_bits_f32(dm[g] >> 16) : 0.0F;
    }

    // MMA m: block m / 8; within it, MMA j = m % 8 takes word j % 4's low (j < 4) or high nibbles:
    // values 16 (j / 4) + 4 (j % 4) .. + 3, as (v0, v2) and (v1, v3).
    __device__ __forceinline__ void fragment(int m, int, unsigned& a0, unsigned& a1) const {
        const int b = m >> 3, j = m & 7, nib = j >> 2;
        const unsigned words[4] = {c[b].x, c[b].y, c[b].z, c[b].w};
        const unsigned w        = words[j & 3] >> (4 * nib);
        unsigned lo = nibbles_h2(w), hi = nibbles_h2(w >> 8);
        if constexpr (Bits == 5) {
            const unsigned hb = qh[b] >> (16 * nib + 4 * (j & 3));
            lo |= ((hb & 1U) << 4) | ((hb & 4U) << 18);
            hi |= ((hb & 2U) << 3) | ((hb & 8U) << 17);
        }
        a0 = lo;
        a1 = hi;
    }

    __device__ static constexpr int dest_run(int src) { return src; }
};

using HQ40 = HG32<4, false>;
using HQ41 = HG32<4, true>;
using HQ50 = HG32<5, false>;
using HQ51 = HG32<5, true>;

// Q6_K planes: 128 ql then 64 qh bytes a superblock (codes), 16 int8 scales (high), binary16 d
// (scales). Quad-pair q: half h = q / 2, ql bytes 64 h + 32 (q % 2) .. + 31 (low nibbles quarter
// q % 2, high nibbles quarter q % 2 + 2), qh bytes 32 h .. + 31 (bit pairs 2 (q % 2) and
// 2 (q % 2) + 4). Scale groups of 16 values: group g = quarter q % 2 + 2 (g / 2), half g % 2.
struct HK6 {
    static constexpr int kGroups = 4;
    static constexpr bool kMin   = false;
    uint4 ql[2];
    uint4 qh[2];
    uint4 sc;
    unsigned d;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        const int h = q >> 1, qq = q & 1;
        const std::uint8_t* b = a.codes + blk * 192;
        const auto* l         = reinterpret_cast<const uint4*>(b + 64 * h + 32 * qq);
        const auto* e         = reinterpret_cast<const uint4*>(b + 128 + 32 * h);
        ql[0]                 = l[0];
        ql[1]                 = l[1];
        qh[0]                 = e[0];
        qh[1]                 = e[1];
        sc                    = *reinterpret_cast<const uint4*>(a.high + blk * 16);
        d                     = reinterpret_cast<const unsigned short*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        ql[0] = ql[1] = qh[0] = qh[1] = sc = make_uint4(0, 0, 0, 0);
        d                                  = 0;
    }

    __device__ __forceinline__ void scale(int q, int g, float& ds, float& dm) const {
        const unsigned words[4] = {sc.x, sc.y, sc.z, sc.w};
        const int i             = 8 * (q >> 1) + 2 * ((q & 1) + 2 * (g >> 1)) + (g & 1);
        const int v = static_cast<signed char>((words[i >> 2] >> (8 * (i & 3))) & 0xffU);
        ds          = half_bits_f32(d) * static_cast<float>(v);
        dm          = 0.0F;
    }

    // As HK45::scale_parts: d and the int8 scale. A code times the scale reaches 32 x 128, past f16's
    // exact integers (2048), so for the largest groups the product rounds once before d does.
    __device__ __forceinline__ void scale_parts(int q, int g, float& dd, float& sc) const {
        const unsigned words[4] = {this->sc.x, this->sc.y, this->sc.z, this->sc.w};
        const int i             = 8 * (q >> 1) + 2 * ((q & 1) + 2 * (g >> 1)) + (g & 1);
        dd = half_bits_f32(d);
        sc = static_cast<float>(static_cast<signed char>((words[i >> 2] >> (8 * (i & 3))) & 0xffU));
    }

    __device__ __forceinline__ void fragment(int m, int q, unsigned& a0, unsigned& a1) const {
        const int run = m >> 3, wd = m & 7;
        const unsigned lw[8] = {ql[0].x, ql[0].y, ql[0].z, ql[0].w,
                                ql[1].x, ql[1].y, ql[1].z, ql[1].w};
        const unsigned hw[8] = {qh[0].x, qh[0].y, qh[0].z, qh[0].w,
                                qh[1].x, qh[1].y, qh[1].z, qh[1].w};
        const unsigned w     = lw[wd] >> (4 * run);
        const unsigned hb    = hw[wd] >> (2 * (q & 1) + 4 * run);
        // Low four bits from ql, the two above from qh, under the exponent of 1024, then 1024 + 32
        // off (the zero point). Two LOP3s a pair (622 -> 595 loop instructions) measured 4 us
        // slower on the 128-CTA Q6_K add (GV100), so the plain expression stays.
        const unsigned lo =
            ((w & 0x000f000fU) | ((hb << 4) & 0x00300030U)) | 0x64006400U;
        const unsigned hi =
            (((w >> 8) & 0x000f000fU) | ((hb >> 4) & 0x00300030U)) | 0x64006400U;
        a0 = biased_h2(lo, 0x64206420U);
        a1 = biased_h2(hi, 0x64206420U);
    }

    // Source run 4 h + quarter goes to quad-pair 2 h + quarter % 2, half quarter / 2 of it.
    __device__ static constexpr int dest_run(int src) {
        return 4 * (src >> 2) + 2 * (src & 1) + ((src >> 1) & 1);
    }
};

// Q8 G32: int8 codes in row order (codes), a binary16 scale a group of 32 (scales). Quad-pair q:
// groups 8 sb + 2q and 8 sb + 2q + 1.
struct HQ8 {
    static constexpr int kGroups = 2;
    static constexpr bool kMin   = false;
    uint4 c[4];
    unsigned d[2];

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        // A row of K % 256 != 0 (K a multiple of 64: a quad-pair's two groups are both in it or
        // both past it) ends inside its last superblock: the quad-pairs past it hold zeros. The
        // bound is K's groups, not the stored row's (padded to 128 values, its padding never read).
        if (8 * sb + 2 * q >= a.k / 32) {
            clear();
            return;
        }
        const std::int64_t g = static_cast<std::int64_t>(row) * a.groups_per_row + 8 * sb + 2 * q;
        const auto* p        = reinterpret_cast<const uint4*>(a.codes + g * 32);
        c[0]                 = p[0];
        c[1]                 = p[1];
        c[2]                 = p[2];
        c[3]                 = p[3];
        const auto* s        = reinterpret_cast<const unsigned short*>(a.scales);
        d[0]                 = s[g];
        d[1]                 = s[g + 1];
    }

    __device__ __forceinline__ void clear() {
        c[0] = c[1] = c[2] = c[3] = make_uint4(0, 0, 0, 0);
        d[0] = d[1] = 0;
    }

    __device__ __forceinline__ void scale(int, int g, float& ds, float& dm) const {
        ds = half_bits_f32(d[g]);
        dm = 0.0F;
    }

    __device__ __forceinline__ void fragment(int m, int, unsigned& a0, unsigned& a1) const {
        const unsigned words[16] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w,
                                    c[2].x, c[2].y, c[2].z, c[2].w, c[3].x, c[3].y, c[3].z, c[3].w};
        const unsigned w         = words[m] ^ 0x80808080U; // code + 128
        // (byte 0, byte 2) and (byte 1, byte 3) under the 0x64 exponent byte, in one PRMT each
        // (the exponent bytes from the second operand); 1024 + 128 back.
        a0 = biased_h2(__byte_perm(w, 0x64646464U, 0x4240U), 0x64806480U);
        a1 = biased_h2(__byte_perm(w, 0x64646464U, 0x4341U), 0x64806480U);
    }

    __device__ static constexpr int dest_run(int src) { return src; }
};

// BF16 rows (the MoE router): K contiguous. Quad-pair q: values 64q .. 64q + 63 of the superblock
// (K a multiple of 64), converted to f16 pairs in the fragment; one scale group of 1.
struct HB16 {
    static constexpr int kGroups = 1;
    static constexpr bool kMin   = false;
    uint4 v[8];

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const int k0 = 256 * sb + 64 * q;
        if (k0 >= a.k) {
            clear();
            return;
        }
        const auto* p = reinterpret_cast<const uint4*>(a.codes + (static_cast<std::int64_t>(row) * a.k + k0) * 2);
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = p[i];
    }

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = make_uint4(0, 0, 0, 0);
    }

    __device__ __forceinline__ void scale(int, int, float& ds, float& dm) const {
        ds = 1.0F;
        dm = 0.0F;
    }

    // MMA m: values 4m .. 4m + 3, words 2m (v0, v1) and 2m + 1 (v2, v3) as (v0, v2), (v1, v3).
    __device__ __forceinline__ void fragment(int m, int, unsigned& a0, unsigned& a1) const {
        const uint4 u      = v[m >> 1];
        const unsigned w0  = (m & 1) ? u.z : u.x;
        const unsigned w1  = (m & 1) ? u.w : u.y;
        a0 = h2_bits(__floats2half2_rn(__uint_as_float(w0 << 16), __uint_as_float(w1 << 16)));
        a1 = h2_bits(__floats2half2_rn(__uint_as_float(w0 & 0xffff0000U),
                                       __uint_as_float(w1 & 0xffff0000U)));
    }

    __device__ static constexpr int dest_run(int src) { return src; }
};

// MXFP4: 32-value blocks of 16 code bytes (byte j: value 2j low nibble, 2j + 1 high) with an
// E8M0 scale byte each. Quad-pair q: blocks 8 sb + 2q and 8 sb + 2q + 1, contiguous (32 bytes). The
// operand is twice the E2M1 value, an f16 integer (0, 1, 2, 3, 4, 6, 8, 12 and their negatives):
// one PRMT a pair picks the f16 high bytes from a table (the low bytes are zero), the sign bit
// follows; the group's scale is half its E8M0 value.
struct HX4 {
    static constexpr int kGroups = 2;
    static constexpr bool kMin   = false;
    uint4 c[2];
    unsigned e[2];

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        // K a multiple of 64: a quad-pair's two blocks are both in the row or both past it.
        if (8 * sb + 2 * q >= a.k / 32) {
            clear();
            return;
        }
        const std::int64_t blk = static_cast<std::int64_t>(row) * (a.k / 32) + 8 * sb + 2 * q;
        const auto* p          = reinterpret_cast<const uint4*>(a.codes + blk * 16);
        c[0]                   = p[0];
        c[1]                   = p[1];
        e[0]                   = a.scales[blk];
        e[1]                   = a.scales[blk + 1];
    }

    __device__ __forceinline__ void clear() {
        c[0] = c[1] = make_uint4(0, 0, 0, 0);
        e[0] = e[1] = 0;
    }

    __device__ __forceinline__ void scale(int, int g, float& ds, float& dm) const {
        ds = 0.5F * e8m0_value(e[g]);
        dm = 0.0F;
    }

    // MMA m: block m / 8, code word (m / 2) % 4, its half m % 2: values v0..v3 as (v0, v2) and
    // (v1, v3), the activation staged with the middle two of every four swapped.
    __device__ __forceinline__ void fragment(int m, int, unsigned& a0, unsigned& a1) const {
        const unsigned words[8] = {c[0].x, c[0].y, c[0].z, c[0].w, c[1].x, c[1].y, c[1].z, c[1].w};
        const unsigned w        = words[m >> 1] >> (16 * (m & 1));
        constexpr unsigned kLo  = 0x42403C00U; // f16 high bytes of 0, 1, 2, 3
        constexpr unsigned kHi  = 0x4A484644U; // of 4, 6, 8, 12
        // The two sign bits of a pair to bits 15 and 31 in one multiply (FMA pipe, off the ALU
        // that the table lookups load): s x (2^12 + 2^20) puts bit 3 at 15 and bit 11 at 31, their
        // crossed copies meet at bit 23 (a carry into 24), outside the mask.
        a0 = __byte_perm(kLo, kHi, (w << 4) & 0x7070U) | ((w & 0x0808U) * 0x101000U & 0x80008000U);
        a1 = __byte_perm(kLo, kHi, w & 0x7070U) | ((w & 0x8080U) * 0x10100U & 0x80008000U);
    }

    __device__ static constexpr int dest_run(int src) { return src; }
};

// NVFP4: 16-value blocks of eight code bytes in row order (codes, k / 2 bytes a row), an E4M3
// scale byte each in the tiled layout (nvfp4_scale_offset), and a per-tensor divisor (row_scale,
// applied to the output). Quad-pair q: blocks 16 sb + 4q .. 16 sb + 4q + 3, 32 contiguous code
// bytes; their four scales are one aligned word (group & 3 = 0..3 sit side by side). The operand
// is HX4's (twice the E2M1 value, an exact f16 integer); the group's scale is half its E4M3
// value, so a weight is never rounded to f16 (#1165: NVFP4 on sm_70 otherwise runs the register
// MMA's emulated BF16 call, 6-15x its bus time on the GV100).
struct HNV4 {
    static constexpr int kGroups = 4;
    static constexpr bool kMin   = false;
    uint4 c[2];
    unsigned e;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        // K a multiple of 64: a quad-pair's four blocks are all in the row or all past it.
        if (8 * sb + 2 * q >= a.k / 32) {
            clear();
            return;
        }
        const int k0  = 256 * sb + 64 * q;
        const auto* p = reinterpret_cast<const uint4*>(
            a.codes + static_cast<std::int64_t>(row) * (a.k / 2) + k0 / 2);
        c[0] = p[0];
        c[1] = p[1];
        e    = *reinterpret_cast<const unsigned*>(a.scales + nvfp4_scale_offset(a, row, k0 / 16));
    }

    __device__ __forceinline__ void clear() {
        c[0] = c[1] = make_uint4(0, 0, 0, 0);
        e           = 0;
    }

    __device__ __forceinline__ void scale(int, int g, float& ds, float& dm) const {
        ds = 0.5F * e4m3_value((e >> (8 * g)) & 0xffU);
        dm = 0.0F;
    }

    // MMA m: block m / 4, code word m / 2, its half m % 2: the same pairs as HX4.
    __device__ __forceinline__ void fragment(int m, int q, unsigned& a0, unsigned& a1) const {
        HX4 x;
        x.c[0] = c[0];
        x.c[1] = c[1];
        x.fragment(m, q, a0, a1);
    }

    __device__ static __forceinline__ float row_scale(const GemmArgs& a, int row) {
        return Nvfp4Decoder::row_scale(a, row);
    }

    __device__ static constexpr int dest_run(int src) { return src; }
};

// ---- The dense tile's formats ----
// The tile (generic_volta_hmma.cu) takes a quad-pair's 64 values of a superblock as two blocks of
// 32, a block as four entries of eight values, two MMAs' A fragments each. Of a format F it uses
// load, clear, kGroups, kMin, kBias and row_scale as above, and
//   kTableWords, table(t, tid, n)   the 64-bit words of the table entries are looked up in, a CTA's
//                                   copy in shared memory, and thread tid of n's part of it;
//   State, begin(q, b, state)       what block b (0, 1) of quad-pair q works out once;
//   entry(q, b, e, t, state, v)     its entry e: (v0, v2), (v1, v3), (v4, v6), (v5, v7) as f16;
//   scales(q, b, h, state, ds, dm)  the scale and min of its half h (0 for one group a block).

// The fragments above.
template <class H>
struct Fragments : H {
    struct State {};

    static constexpr int kTableWords = 0;

    __device__ static __forceinline__ void table(uint2*, int, int) {}

    __device__ __forceinline__ void begin(int, int, State&) const {}

    __device__ __forceinline__ void entry(int q, int b, int e, const uint2*, const State&,
                                          unsigned (&v)[4]) const {
        this->fragment(2 * (4 * b + e), q, v[0], v[1]);
        this->fragment(2 * (4 * b + e) + 1, q, v[2], v[3]);
    }

    __device__ __forceinline__ void scales(int q, int b, int h, const State&, float& ds,
                                           float& dm) const {
        this->scale(q, b * (H::kGroups / 2) + h, ds, dm);
    }
};

// Four int8 values (bytes) as an MMA's two pairs.
__device__ __forceinline__ void int8_pairs(unsigned w, unsigned& a0, unsigned& a1) {
    const unsigned v = w ^ 0x80808080U; // code + 128
    a0               = biased_h2(__byte_perm(v, 0x64646464U, 0x4240U), 0x64806480U);
    a1               = biased_h2(__byte_perm(v, 0x64646464U, 0x4341U), 0x64806480U);
}

// A format through its int8 decoder C (generic_w4a8.cuh): IQ4_XS, IQ4_NL, Q3_K, Q2_K.
template <class C>
struct HInt8 {
    static constexpr int kSpan       = w4a8_span<C>();   // the blocks of a load
    static constexpr bool kHalves    = w4a8_halves<C>(); // a scale per 16 values
    static constexpr int kGroups     = kHalves ? 4 : 2;
    static constexpr bool kMin       = w4a8_half_min<C>(); // Q2_K: a min per 16 values
    static constexpr int kTableWords = 0;
    static_assert(!C::kMin && w4a8_stride<C>() == 1 && (kSpan == 1 || kSpan == 4) &&
                  w4a8_grid_words<C>() == 0);
    static constexpr int kLoads = kSpan == 1 ? 2 : 1;
    typename C::Raw raw[kLoads];

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
#pragma unroll
        for (int i = 0; i < kLoads; ++i)
            raw[i] = C::load(a, row, 8 * sb + (kSpan == 1 ? 2 * q + i : 4 * (q >> 1)));
    }

    // Scales of zero.
    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int i = 0; i < kLoads; ++i) raw[i] = typename C::Raw{};
    }

    __device__ static __forceinline__ void table(uint2*, int, int) {}

    struct State {
        unsigned w[8]; // values 4i .. 4i + 3, int8
        float ds[2], dm[2];
    };

    __device__ __forceinline__ void begin(int q, int b, State& s) const {
        uint4 lo, hi;
        float m0 = 0.0F, m1 = 0.0F;
        s.ds[1] = 0.0F;
        if constexpr (kMin) {
            C::decode(raw[0], 2 * (q & 1) + b, lo, hi, s.ds[0], s.ds[1], m0, m1);
        } else if constexpr (kSpan > 1) {
            C::decode(raw[0], 2 * (q & 1) + b, lo, hi, s.ds[0], s.ds[1]);
        } else {
            C::decode(raw[b], lo, hi, s.ds[0], s.ds[1]);
        }
        const unsigned w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) s.w[i] = w[i];
        s.dm[0] = -m0;
        s.dm[1] = -m1;
    }

    __device__ __forceinline__ void entry(int, int, int e, const uint2*, const State& s,
                                          unsigned (&v)[4]) const {
        int8_pairs(s.w[2 * e], v[0], v[1]);
        int8_pairs(s.w[2 * e + 1], v[2], v[3]);
    }

    __device__ __forceinline__ void scales(int, int, int h, const State& s, float& ds,
                                           float& dm) const {
        ds = s.ds[h];
        dm = s.dm[h];
    }
};

// ggml's codebooks: an entry's magnitudes by its index, then its eight sign bits.
//
// The table lies in the CTA's shared memory, where 32 lanes' lookups fall on the same banks: on a
// GV100 a warp's lookups of 16 bytes take an SM 10 clocks, of eight 5.6, of four 3.1. So an IQ2
// entry is not its eight f16 magnitudes but the four PRMT selectors that make the pairs from two
// words: an IQ2 magnitude is 8, 25 or 43. IQ3's have eight levels: four f16 of an entry of four.
struct BookSigns {
    unsigned s, s2; // bit 8 e + i: the sign of entry e's value i; s2 two bits on
};

// Four 7-bit fields as bytes, bit 7 the parity of the others (ggml's eighth sign).
__device__ __forceinline__ unsigned parity_signs(unsigned y) {
    const unsigned t = (y & 0x3fffU) | ((y << 2) & 0x3fff0000U);
    const unsigned s = (t & 0x007f007fU) | ((t << 1) & 0x7f007f00U);
    unsigned p       = s ^ (s >> 4);
    p ^= p >> 2;
    p ^= p >> 1;
    return s | ((p << 7) & 0x80808080U);
}

// The signs of values I and I + 2 of `w` (BookSigns::s and s2, a byte of each in the halves) onto
// a pair.
template <int I>
__device__ __forceinline__ unsigned sign_pair(unsigned pair, unsigned w) {
    return pair ^ ((w << (15 - I)) & 0x80008000U);
}

// B: C (the int8 decoder: its grid), kFour (an entry of four values, two to eight), kHalves (a
// scale per 16 values), the loads and, of block b, address(b, e, half) - eight times the index of
// entry e (kFour: of its half) - , signs(b) and scale(b, h).
template <class B>
struct HBook : B {
    using State                      = BookSigns;
    static constexpr int kGroups     = B::kHalves ? 4 : 2;
    static constexpr bool kMin       = false;
    static constexpr int kTableWords = B::kFour ? B::C::kGridWords : B::C::kGridWords / 2;

    // A grid word's magnitudes v0..v3 (8, 25, 43) as the selectors of (v0, v2) and (v1, v3): a
    // value's two nibbles take its f16's low byte from kLow (bytes 4..6) and its high from kHigh.
    static constexpr unsigned kHigh = 0x00514E48U, kLow = 0x00604000U;

    __device__ static __forceinline__ unsigned selectors(unsigned g) {
        unsigned out = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned m = (g >> (8 * i)) & 0xffU;
            const unsigned k = m == 8U ? 0U : m == 25U ? 1U : 2U;
            out |= ((4U + k) | (k << 4)) << (8 * (i >> 1) + 16 * (i & 1));
        }
        return out;
    }

    __device__ static __forceinline__ void table(uint2* t, int tid, int threads) {
        const std::uint32_t* g = B::C::grid();
        for (int i = tid; i < kTableWords; i += threads) {
            if constexpr (B::kFour) {
                unsigned a0, a1;
                int8_pairs(__ldg(g + i), a0, a1);
                t[i] = make_uint2(a0, a1);
            } else {
                t[i] = make_uint2(selectors(__ldg(g + 2 * i)), selectors(__ldg(g + 2 * i + 1)));
            }
        }
    }

    __device__ __forceinline__ void begin(int, int b, State& s) const {
        s.s  = this->signs(b);
        s.s2 = s.s >> 2;
    }

    __device__ __forceinline__ void entry(int, int b, int e, const uint2* t, const State& s,
                                          unsigned (&v)[4]) const {
        const auto at = [&](unsigned address) {
            return *reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(t) + address);
        };
        const unsigned w = __byte_perm(s.s, s.s2, (4U + e) << 8 | e);
        if constexpr (B::kFour) {
            const uint2 g = at(this->address(b, e, 0)), h = at(this->address(b, e, 1));
            v[0] = sign_pair<0>(g.x, w);
            v[1] = sign_pair<1>(g.y, w);
            v[2] = sign_pair<4>(h.x, w);
            v[3] = sign_pair<5>(h.y, w);
        } else {
            const uint2 g = at(this->address(b, e, 0));
            v[0]          = sign_pair<0>(__byte_perm(kHigh, kLow, g.x), w);
            v[1]          = sign_pair<1>(__byte_perm(kHigh, kLow, g.x >> 16), w);
            v[2]          = sign_pair<4>(__byte_perm(kHigh, kLow, g.y), w);
            v[3]          = sign_pair<5>(__byte_perm(kHigh, kLow, g.y >> 16), w);
        }
    }

    __device__ __forceinline__ void scales(int, int b, int h, const State&, float& ds,
                                           float& dm) const {
        ds = this->scale(b, h);
        dm = 0.0F;
    }
};

// Byte (or 16-bit field) i of w, times eight.
__device__ __forceinline__ unsigned byte_times8(unsigned w, int i) {
    return (i == 0 ? w << 3 : w >> (8 * i - 3)) & 0x7f8U;
}

// IQ2_XXS: 64 code bytes a superblock (a block: four index bytes, then four 7-bit signs and its
// four-bit scale), binary16 d.
struct BookIq2Xxs {
    using C                       = W4a8Iq2Xxs;
    static constexpr bool kFour   = false;
    static constexpr bool kHalves = false;
    uint4 r;
    unsigned d;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        r                      = *reinterpret_cast<const uint4*>(a.codes + blk * 64 + 16 * q);
        d                      = reinterpret_cast<const unsigned short*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        r = make_uint4(0, 0, 0, 0);
        d = 0;
    }

    __device__ __forceinline__ unsigned address(int b, int e, int) const {
        return byte_times8(b == 0 ? r.x : r.z, e);
    }

    __device__ __forceinline__ unsigned aux(int b) const { return b == 0 ? r.y : r.w; }

    __device__ __forceinline__ unsigned signs(int b) const { return parity_signs(aux(b)); }

    __device__ __forceinline__ float scale(int b, int) const {
        return half_bits_f32(d) * (0.5F + static_cast<float>(aux(b) >> 28)) * 0.25F;
    }
};

// IQ2_XS: a block's four 16-bit entries (nine index bits, seven of signs), a scale byte a block (a
// nibble a half), binary16 d.
struct BookIq2Xs {
    using C                       = W4a8Iq2Xs;
    static constexpr bool kFour   = false;
    static constexpr bool kHalves = true;
    uint4 r;
    unsigned sc, d;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        r                      = *reinterpret_cast<const uint4*>(a.codes + blk * 64 + 16 * q);
        sc                     = reinterpret_cast<const unsigned short*>(a.high + blk * 8)[q];
        d                      = reinterpret_cast<const unsigned short*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        r  = make_uint4(0, 0, 0, 0);
        sc = d = 0;
    }

    __device__ __forceinline__ unsigned words(int b, int i) const {
        return b == 0 ? (i == 0 ? r.x : r.y) : (i == 0 ? r.z : r.w);
    }

    __device__ __forceinline__ unsigned address(int b, int e, int) const {
        const unsigned w = words(b, e >> 1);
        return ((e & 1) ? w >> 13 : w << 3) & 0xff8U;
    }

    __device__ __forceinline__ unsigned signs(int b) const {
        // The four 7-bit fields side by side, as parity_signs takes them.
        const unsigned x = words(b, 0), y = words(b, 1);
        return parity_signs(((x >> 9) & 0x7fU) | ((x >> 18) & 0x3f80U) | ((y << 5) & 0x1fc000U) |
                            ((y >> 4) & 0xfe00000U));
    }

    __device__ __forceinline__ float scale(int b, int h) const {
        return half_bits_f32(d) * (0.5F + static_cast<float>((sc >> (8 * b + 4 * h)) & 0xfU)) *
               0.25F;
    }
};

// IQ2_S: 72 code bytes a superblock (a block's four index bytes at 4 b, its signs at 32 + 4 b, the
// index bits 8 and 9 of its entries at 64 + b), a scale byte a block (a nibble a half), binary16 d.
struct BookIq2S {
    using C                       = W4a8Iq2S;
    static constexpr bool kFour   = false;
    static constexpr bool kHalves = true;
    uint2 qs, sg;
    unsigned qh, sc, d;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        const std::uint8_t* c  = a.codes + blk * 72;
        qs                     = *reinterpret_cast<const uint2*>(c + 8 * q);
        sg                     = *reinterpret_cast<const uint2*>(c + 32 + 8 * q);
        qh                     = reinterpret_cast<const unsigned short*>(c + 64)[q];
        sc                     = reinterpret_cast<const unsigned short*>(a.high + blk * 8)[q];
        d                      = reinterpret_cast<const unsigned short*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        qs = sg = make_uint2(0, 0);
        qh = sc = d = 0;
    }

    __device__ __forceinline__ unsigned address(int b, int e, int) const {
        const int at = 8 * b + 2 * e; // the entry's two high bits, to bits 11 and 12
        return byte_times8(b == 0 ? qs.x : qs.y, e) |
               ((at <= 11 ? qh << (11 - at) : qh >> (at - 11)) & 0x1800U);
    }

    __device__ __forceinline__ unsigned signs(int b) const { return b == 0 ? sg.x : sg.y; }

    __device__ __forceinline__ float scale(int b, int h) const {
        return half_bits_f32(d) * (0.5F + static_cast<float>((sc >> (8 * b + 4 * h)) & 0xfU)) *
               0.25F;
    }
};

// IQ3_XXS: 64 index bytes a superblock (two an entry), a word a block of four 7-bit signs and its
// four-bit scale (high), binary16 d.
struct BookIq3Xxs {
    using C                       = W4a8Iq3Xxs;
    static constexpr bool kFour   = true;
    static constexpr bool kHalves = false;
    uint4 r;
    uint2 aux;
    unsigned d;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        r                      = *reinterpret_cast<const uint4*>(a.codes + blk * 64 + 16 * q);
        aux                    = *reinterpret_cast<const uint2*>(a.high + blk * 32 + 8 * q);
        d                      = reinterpret_cast<const unsigned short*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        r   = make_uint4(0, 0, 0, 0);
        aux = make_uint2(0, 0);
        d   = 0;
    }

    __device__ __forceinline__ unsigned address(int b, int e, int half) const {
        const unsigned w = b == 0 ? (e < 2 ? r.x : r.y) : (e < 2 ? r.z : r.w);
        return byte_times8(w, 2 * (e & 1) + half);
    }

    __device__ __forceinline__ unsigned word(int b) const { return b == 0 ? aux.x : aux.y; }

    __device__ __forceinline__ unsigned signs(int b) const { return parity_signs(word(b)); }

    __device__ __forceinline__ float scale(int b, int) const {
        return half_bits_f32(d) * (0.5F + static_cast<float>(word(b) >> 28)) * 0.5F;
    }
};

// IQ3_S: 104 code bytes a superblock (64 index bytes, two an entry; bit 8 of a block's eight
// indices at 64 + b; its signs at 72 + 4 b), a scale nibble a block (high), binary16 d.
struct BookIq3S {
    using C                       = W4a8Iq3S;
    static constexpr bool kFour   = true;
    static constexpr bool kHalves = false;
    uint2 r0, r1, sg;
    unsigned qh, ls, d;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        const std::uint8_t* c  = a.codes + blk * 104; // eight-byte aligned
        r0                     = reinterpret_cast<const uint2*>(c + 16 * q)[0];
        r1                     = reinterpret_cast<const uint2*>(c + 16 * q)[1];
        sg                     = *reinterpret_cast<const uint2*>(c + 72 + 8 * q);
        qh                     = reinterpret_cast<const unsigned short*>(c + 64)[q];
        ls                     = a.high[blk * 4 + q];
        d                      = reinterpret_cast<const unsigned short*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        r0 = r1 = sg = make_uint2(0, 0);
        qh = ls = d = 0;
    }

    __device__ __forceinline__ unsigned address(int b, int e, int half) const {
        const uint2 r = b == 0 ? r0 : r1;
        const int at  = 8 * b + 2 * e + half; // the index's bit 8, to bit 11
        return byte_times8(e < 2 ? r.x : r.y, 2 * (e & 1) + half) |
               ((at <= 11 ? qh << (11 - at) : qh >> (at - 11)) & 0x800U);
    }

    __device__ __forceinline__ unsigned signs(int b) const { return b == 0 ? sg.x : sg.y; }

    __device__ __forceinline__ float scale(int b, int) const {
        return half_bits_f32(d) *
               static_cast<float>(1 + 2 * static_cast<int>((ls >> (4 * b)) & 0xfU));
    }
};

// IQ1_S and IQ1_M: an entry's eight ternary values g by its 11-bit index. As f16 the values -2, 0
// and 2 differ in their two top bits alone, so an entry of the table is sixteen bits: values 0, 1,
// 4 and 5 in its low byte from the top down, 2, 3, 6 and 7 in its high one. Spread over the halves
// of a word they are the four pairs, a shift of two bits apart.
struct TernaryBook {
    static constexpr int kTableWords = 512;

    __device__ static __forceinline__ unsigned
    spread(unsigned g) { // kIq1sGrid: g + 1, a nibble each
        unsigned out = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const unsigned v = (g >> (4 * i)) & 3U;
            out |= (v == 0U ? 3U : v >> 1)
                   << (8 * ((i >> 1) & 1) + 6 - 2 * ((i & 1) + 2 * (i >> 2)));
        }
        return out;
    }

    __device__ static __forceinline__ void table(uint2* t, int tid, int threads) {
        for (int i = tid; i < 4 * kTableWords; i += threads) {
            reinterpret_cast<unsigned short*>(t)[i] =
                static_cast<unsigned short>(spread(__ldg(ggml_iq::kIq1sGrid + i)));
        }
    }

    // The pairs of the entry at `address`, twice its index.
    __device__ static __forceinline__ void pairs(const uint2* t, unsigned address,
                                                 unsigned (&v)[4]) {
        const unsigned g =
            *reinterpret_cast<const unsigned short*>(reinterpret_cast<const char*>(t) + address);
        const unsigned w = __byte_perm(g, 0U, 0x1404U);
        v[0]             = w & 0xc000c000U;
        v[1]             = (w << 2) & 0xc000c000U;
        v[2]             = (w << 4) & 0xc000c000U;
        v[3]             = (w << 6) & 0xc000c000U;
    }

    // Twice byte e of a block's index bytes, and three bits of h from bit 3 e (or 4 e) above it.
    template <int Step>
    __device__ static __forceinline__ unsigned address(unsigned bytes, unsigned h, int e) {
        const int at = Step * e;
        return ((e == 0 ? bytes << 1 : bytes >> (8 * e - 1)) & 0x1feU) |
               ((at <= 9 ? h << (9 - at) : h >> (at - 9)) & 0xe00U);
    }
};

// IQ1_S: 32 index bytes a superblock (a block's four at 4 b), a 16-bit word a block (three high
// bits of each of its four indices, a three-bit scale, the sign of the eighth every value of the
// block has on top), binary16 d.
struct HIq1S : TernaryBook {
    static constexpr int kGroups = 2;
    static constexpr bool kMin   = true; // the eighth, against the block's activation sum
    uint2 qs;
    unsigned qh, d;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        qs                     = reinterpret_cast<const uint2*>(a.codes + blk * 32)[q];
        qh                     = reinterpret_cast<const unsigned*>(a.high + blk * 16)[q];
        d                      = reinterpret_cast<const unsigned short*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        qs = make_uint2(0, 0);
        qh = d = 0;
    }

    struct State {
        unsigned h;
    };

    __device__ __forceinline__ void begin(int, int b, State& s) const {
        s.h = b == 0 ? qh & 0xffffU : qh >> 16;
    }

    __device__ __forceinline__ void entry(int, int b, int e, const uint2* t, const State& s,
                                          unsigned (&v)[4]) const {
        pairs(t, address<3>(b == 0 ? qs.x : qs.y, s.h, e), v);
    }

    __device__ __forceinline__ void scales(int, int, int, const State& s, float& ds,
                                           float& dm) const {
        ds = half_bits_f32(d) * (0.5F + static_cast<float>((s.h >> 12) & 7U)); // of 2 g
        dm = (s.h & 0x8000U) != 0 ? 0.25F * ds : -0.25F * ds;
    }
};

// IQ1_M: index bytes as IQ1_S, a nibble an entry (three high bits of its index, the sign of its own
// eighth), and four 16-bit words a superblock: a three-bit scale a half block (six bits a block)
// and a nibble of the binary16 d on top.
struct HIq1M : TernaryBook {
    static constexpr int kGroups = 4;
    static constexpr bool kMin   = false;
    uint2 qs, sc;
    unsigned qh;

    __device__ __forceinline__ void load(const GemmArgs& a, int row, int sb, int q) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + sb;
        qs                     = reinterpret_cast<const uint2*>(a.codes + blk * 32)[q];
        qh                     = reinterpret_cast<const unsigned*>(a.high + blk * 16)[q];
        sc                     = reinterpret_cast<const uint2*>(a.scales)[blk];
    }

    __device__ __forceinline__ void clear() {
        qs = sc = make_uint2(0, 0);
        qh      = 0;
    }

    struct State {
        unsigned h;
    };

    __device__ __forceinline__ void begin(int, int b, State& s) const {
        s.h = b == 0 ? qh & 0xffffU : qh >> 16;
    }

    __device__ __forceinline__ void entry(int, int b, int e, const uint2* t, const State& s,
                                          unsigned (&v)[4]) const {
        pairs(t, address<4>(b == 0 ? qs.x : qs.y, s.h, e), v);
        // The eighth of 2 g: a quarter.
        const unsigned eighth = ((s.h >> (4 * e)) & 8U) != 0 ? 0xb400b400U : 0x34003400U;
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = h2_bits(__hadd2(bits_h2(v[i]), bits_h2(eighth)));
    }

    __device__ __forceinline__ void scales(int q, int b, int h, const State&, float& ds,
                                           float& dm) const {
        const unsigned word = (q < 2 ? sc.x : sc.y) >> (16 * (q & 1) + 6 * b + 3 * h);
        ds = half_bits_f32(GgmlIq1MDecoder::d_bits(sc)) * (0.5F + static_cast<float>(word & 7U));
        dm = 0.0F;
    }
};

using HIQ4NL = HInt8<W4a8Ggml32<Ggml32::IQ4_NL>>;

// Pre: v holds the staged f16 halves (lo, hi) already, no conversion.
template <class F, int NTok, bool Pre = false>
__device__ __forceinline__ void stage_store(__half* act, float* sums, const uint2 (&v)[NTok / 2]) {
#pragma unroll
    for (int i = 0; i < NTok / 2; ++i) {
        const int task = static_cast<int>(threadIdx.x) + i * kWarps * 32;
        const int t    = task >> 6;
        const int g    = task & 63;
        const int run  = F::dest_run(g >> 3);
        const int dst  = run * 8 + (g & 7); // destination group, 0..63
        const int q = dst >> 4, s = dst & 15;
        // bf16 (v0, v1), (v2, v3) -> f16 (v0, v2), (v1, v3)
        const unsigned lo =
            Pre ? v[i].x : bf16x2_to_f16x2(__byte_perm(v[i].x, v[i].y, 0x5410U)); // v0, v2
        const unsigned hi =
            Pre ? v[i].y : bf16x2_to_f16x2(__byte_perm(v[i].x, v[i].y, 0x7632U)); // v1, v3
        *reinterpret_cast<uint2*>(act + q * kQuadStride<NTok> +
                                  (s * NTok + token_slot<NTok>(s, t)) * 4) = make_uint2(lo, hi);
        if constexpr (F::kMin) {
            // The eight groups of a run sit on eight neighbouring lanes (task & 7 = g & 7).
            const float2 l = __half22float2(bits_h2(lo));
            const float2 h = __half22float2(bits_h2(hi));
            float sum      = (l.x + h.x) + (l.y + h.y);
            sum += __shfl_xor_sync(0xffffffffU, sum, 1);
            sum += __shfl_xor_sync(0xffffffffU, sum, 2);
            sum += __shfl_xor_sync(0xffffffffU, sum, 4);
            if ((g & 7) == 0) sums[t * 8 + run] = sum;
        }
    }
}

} // namespace ninferno::ops::detail::generic::volta
