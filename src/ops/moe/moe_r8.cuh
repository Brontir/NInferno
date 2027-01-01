#pragma once

// The grouped R8 (W8A8 decode) kernel of the generic MoE Op: codebook experts (IQ2_XXS, IQ2_XS,
// IQ2_S, IQ3_XXS, IQ3_S), the K-quants (Q3_K, Q4_K, Q5_K, Q6_K) and the 32-value ggml blocks
// (Q4_0, Q4_1, Q5_0, Q5_1, IQ4_NL, IQ4_XS) at decode widths under an A8 expert policy
// (MoeWeights::expert_policy).
//
// It is the generic path's R8 (ops/generic/generic_r8.cuh, llama.cpp's MMVQ) with the MoE
// addressing of moe_gemm.cuh: blockIdx.y is a job (one expert and its slots, at most NT of them:
// kR8JobColumns), blockIdx.x a run of that expert's output rows.
// The activation is int8 per 32 values in the W4A8 quantizer's arithmetic (w4a8_quantize_block, as
// R8 does). A gate/up CTA reads its slots' rows of the x the router's CTAs quantized
// (GemmArgs::x_codes); a down CTA quantizes its slots' rows of the intermediate, while its first
// weight blocks are in flight. A warp owns kRows output rows (GateUp: each with its gate and up
// row), its lanes take whole 32-value blocks through the format's W4A8 codec (a codebook's grid
// staged below sm_80 or for paired gate rows, otherwise in L1), eight dp4a per block and
// slot, and one butterfly ends each row. A slot's result depends on its own activation only: its
// bytes do not change with T or the job.
//
// A short K (a down bank's expert width: K 512 of Q5_K is eight loads of two blocks) would leave
// most of a warp's lanes idle, so the warp splits into 32 / a.r8_lanes groups of a.r8_lanes lanes
// (8 or 16, the fewest that cover the row's loads; moe.cpp r8_lanes), each on its own kRows rows,
// and a CTA covers that many times more rows. A lane then holds the same one load per row as at 32
// lanes and the butterfly adds the same values (the lanes past the loads hold +0): the bytes do
// not depend on the split.

#include "ops/common/arch_limits.h"
#include "ops/common/companion_room.h"
#include "ops/generic/generic_r8.cuh"
#include "ops/moe/moe_gemm.cuh"
#include "ops/moe/moe_iq2_levels.cuh"

#include <cuda_bf16.h>

#include <cassert>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail::moe {

// The R8 codecs of a ggml_frag_v1 bank (core/ggml_frag.h): the published codec's decode over the
// same bytes, gathered from their fragment-order positions.
//   IQ3_XXS: sub-block ib's index bytes t = 0..7 sit at 32h + 8(t % 4) + 2(ib % 4) + t / 4
//            (h = ib / 4): four 2-byte loads, each holding bytes t and t + 4.
//   IQ2_S:   qs byte l of sub-block ib at 32h + 16(l % 2) + 2(ib % 4) + l / 2 and its sign byte
//            8 bytes further: two 2-byte loads each, holding bytes l and l + 2.
struct W4a8Iq3XxsFrag : generic::W4a8Iq3Xxs {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const int ib           = kb & 7;
        const auto* half       = reinterpret_cast<const unsigned short*>(
            a.codes + blk * 64 + 32 * (ib >> 2) + 2 * (ib & 3));
        const unsigned u0 = half[0], u1 = half[4], u2 = half[8], u3 = half[12];
        const unsigned lo = __byte_perm(u0, u1, 0x5140), hi = __byte_perm(u2, u3, 0x5140);
        return {make_uint2(__byte_perm(lo, hi, 0x5410), __byte_perm(lo, hi, 0x7632)),
                reinterpret_cast<const unsigned*>(a.high + blk * 32)[ib],
                reinterpret_cast<const unsigned short*>(a.scales)[blk]};
    }
};

//   Q4_K:    each 64-byte half of a superblock's 128 nibble bytes is 4 x 4-transposed by words
//            (new[16q + 4i + t] = old[16i + 4q + t]): sub-blocks 2p and 2p + 1 are the nibbles of
//            16-byte chunks i = 2(p % 2) and i + 1 of half p / 2, whose words q sit side by side
//            at 16q + 4i: four 8-byte loads.
//   Q4_0:    each whole 64-byte span of four blocks of a row is transposed the same way (block
//            kb % 4 = i, word q at 16q + 4i of its span); a row's last K/32 % 4 blocks stay
//            natural.
struct W4a8Q4KFrag : generic::W4a8Q45K<4> {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const std::uint8_t* b  = a.codes + blk * kBytes;
        const int p            = (kb & 7) >> 1;
        const std::uint8_t* q  = b + 16 + 64 * (p >> 1) + 8 * (p & 1);
        uint2 w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = *reinterpret_cast<const uint2*>(q + 16 * i);
        Raw r;
        r.head = *reinterpret_cast<const uint4*>(b);
        r.qa   = make_uint4(w[0].x, w[1].x, w[2].x, w[3].x);
        r.qb   = make_uint4(w[0].y, w[1].y, w[2].y, w[3].y);
        r.ha = r.hb = make_uint4(0, 0, 0, 0);
        r.j         = static_cast<unsigned>(kb & 7);
        return r;
    }
};

// The IQ2 codecs, their grid read as levels (moe_iq2_levels.cuh): an entry's eight codes are two
// byte permutes of {8, 25, 43, -8, -25, -43} by the entry's word with each value's sign in bit 2 of
// its nibble, and the grid takes half the bytes: below sm_80 of every CTA's shared memory, from
// sm_80 on of the L1 the weights stream through.
struct Iq2Codes {
    unsigned lo, hi; // values 0..3, 4..7
};

__device__ __forceinline__ Iq2Codes iq2_codes(unsigned levels, unsigned signs) {
    // Sign bit i to bit 4i + 2, by products whose shifted copies do not overlap.
    unsigned s         = (signs * 0x1001U) & 0x000f000fU;
    s                  = (s * 0x41U) & 0x03030303U;
    const unsigned sel = levels | ((s * 0x24U) & 0x44444444U);
    return {__byte_perm(0x002b1908U, 0x00d5e7f8U, sel),
            __byte_perm(0x002b1908U, 0x00d5e7f8U, sel >> 16)};
}

struct W4a8Iq2XxsLevels : generic::W4a8Iq2Xxs {
    static constexpr int kGridWords = 256;

    __device__ static __forceinline__ const std::uint32_t* grid() { return kIq2xxsLevels; }

    template <class G = generic::GlobalGrid>
    __device__ static __forceinline__ void decode(const Raw& r, uint4& lo, uint4& hi, float& scale,
                                                  float& min, G grid_src = {}) {
        Iq2Codes w[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            w[l] = iq2_codes(grid_src(kIq2xxsLevels, (r.q.x >> (8 * l)) & 0xffU),
                             generic::ksigns_byte((r.q.y >> (7 * l)) & 127U));
        }
        lo    = make_uint4(w[0].lo, w[0].hi, w[1].lo, w[1].hi);
        hi    = make_uint4(w[2].lo, w[2].hi, w[3].lo, w[3].hi);
        scale = generic::half_bits(r.d) * (0.5F + static_cast<float>(r.q.y >> 28)) * 0.25F;
        min   = 0.0F;
    }
};

struct W4a8Iq2XsLevels : generic::W4a8Iq2Xs {
    static constexpr int kGridWords = 512;

    __device__ static __forceinline__ const std::uint32_t* grid() { return kIq2xsLevels; }

    template <class G = generic::GlobalGrid>
    __device__ static __forceinline__ void decode(const Raw& r, uint4& lo, uint4& hi, float& scale,
                                                  float& scale_hi, G grid_src = {}) {
        Iq2Codes w[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned e = ((l < 2 ? r.q.x : r.q.y) >> (16 * (l & 1))) & 0xffffU;
            w[l] = iq2_codes(grid_src(kIq2xsLevels, e & 511U), generic::ksigns_byte(e >> 9));
        }
        lo    = make_uint4(w[0].lo, w[0].hi, w[1].lo, w[1].hi);
        hi    = make_uint4(w[2].lo, w[2].hi, w[3].lo, w[3].hi);
        scale = generic::half_bits(r.d) * (0.5F + static_cast<float>(r.sc & 0xfU)) * 0.25F;
        scale_hi =
            generic::half_bits(r.d) * (0.5F + static_cast<float>((r.sc >> 4) & 0xfU)) * 0.25F;
    }
};

struct W4a8Iq2SLevels : generic::W4a8Iq2S {
    static constexpr int kGridWords = 1024;

    __device__ static __forceinline__ const std::uint32_t* grid() { return kIq2sLevels; }

    template <class G = generic::GlobalGrid>
    __device__ static __forceinline__ void decode(const Raw& r, uint4& lo, uint4& hi, float& scale,
                                                  float& scale_hi, G grid_src = {}) {
        Iq2Codes w[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const unsigned e = ((r.qs >> (8 * l)) & 0xffU) | (((r.qh >> (2 * l)) & 3U) << 8);
            w[l]             = iq2_codes(grid_src(kIq2sLevels, e), (r.sg >> (8 * l)) & 0xffU);
        }
        lo    = make_uint4(w[0].lo, w[0].hi, w[1].lo, w[1].hi);
        hi    = make_uint4(w[2].lo, w[2].hi, w[3].lo, w[3].hi);
        scale = generic::half_bits(r.d) * (0.5F + static_cast<float>(r.sc & 0xfU)) * 0.25F;
        scale_hi =
            generic::half_bits(r.d) * (0.5F + static_cast<float>((r.sc >> 4) & 0xfU)) * 0.25F;
    }
};

struct W4a8Iq2SFrag : W4a8Iq2SLevels {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const int ib           = kb & 7;
        const std::uint8_t* cb = a.codes + blk * 72;
        const auto* half =
            reinterpret_cast<const unsigned short*>(cb + 32 * (ib >> 2) + 2 * (ib & 3));
        // Halfwords 0 / 8: qs bytes (0, 2) / (1, 3); 4 / 12: the same sign bytes.
        return {__byte_perm(half[0], half[8], 0x5140), __byte_perm(half[4], half[12], 0x5140),
                cb[64 + ib], a.high[blk * 8 + ib],
                reinterpret_cast<const unsigned short*>(a.scales)[blk]};
    }
};

// What a codec's int8 codes stand above the weights' (0 for most): a slot's sums start that many
// times its codes' sum below zero.
template <class C>
__host__ __device__ constexpr int moe_r8_bias() {
    if constexpr (requires { C::kBias; }) {
        return C::kBias;
    } else {
        return 0;
    }
}

// A CTA's first loads are in flight while it stages its activation, so load() only loads. What a
// codec makes of the loaded words themselves, once a load, is ready(), called when the load's
// blocks are summed: with a shift or a division in load() every thread waited for its weights
// before it staged (generic::W4a8Q3K, W4a8Iq3S, W4a8Nvfp4).
template <class C>
__device__ __forceinline__ auto moe_r8_ready(const generic::GemmArgs& a,
                                             const typename C::Raw& raw) {
    if constexpr (requires { C::ready(a, raw); }) {
        return C::ready(a, raw);
    } else {
        return raw;
    }
}

struct W4a8Iq3SHeld : generic::W4a8Iq3S {
    struct Raw {
        generic::W4a8Iq3S::Raw raw; // dls: d alone
        unsigned ls;                // the superblock's scale word
        unsigned shift;             // of the block's nibble
    };

    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const int ib           = kb & 7;
        const std::uint8_t* cb = a.codes + blk * 104;
        return {{*reinterpret_cast<const uint2*>(cb + 8 * ib),
                 *reinterpret_cast<const unsigned*>(cb + 72 + 4 * ib), cb[64 + ib],
                 reinterpret_cast<const unsigned short*>(a.scales)[blk]},
                reinterpret_cast<const unsigned*>(a.high)[blk],
                static_cast<unsigned>(4 * ib)};
    }

    __device__ static __forceinline__ auto ready(const generic::GemmArgs&, const Raw& r) {
        generic::W4a8Iq3S::Raw out = r.raw;
        out.dls |= ((r.ls >> r.shift) & 0xfU) << 16;
        return out;
    }
};

// A constant the compiler keeps in a register: an instruction takes one immediate, and ptxas wrote
// the second one anew before each use.
template <unsigned Bits>
__device__ __forceinline__ unsigned held_constant() {
    unsigned bits;
    asm("mov.b32 %0, %1;" : "=r"(bits) : "n"(Bits));
    return bits;
}

// The bytes of `lo` and `hi` that the four nibbles of `s` name; a nibble with its top bit set gives
// eight copies of its byte's top bit (prmt; __byte_perm leaves that mode undocumented).
__device__ __forceinline__ unsigned signed_perm(unsigned lo, unsigned hi, unsigned s) {
    unsigned out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(s));
    return out;
}

// A block of E2M1 codes as int8 bytes: twice their value, plus kE2m1Bias. Value v is nibble v of
// the block, so half a word is four selectors as it stands, sign bits on top: a permute of the
// biased positive values gives zero for the negative codes, one of the negative values (the signs
// flipped) zero for the positive ones. The bias leaves a slot's sum with its codes'
// (moe_r8_body.inc). generic::e2m1x2_s8 takes twelve instructions a word for these five.
inline constexpr int kE2m1Bias = 16;

__device__ __forceinline__ void e2m1x2_block(const uint4& q, uint4& lo, uint4& hi) {
    const auto four = [](unsigned c, unsigned flipped) { // the nibbles of c's low half
        return signed_perm(0x13121110U, 0x1c181614U, c) |
               signed_perm(0x0d0e0f10U, 0x04080a0cU, flipped);
    };
    const auto eight = [&](unsigned w, unsigned& first, unsigned& second) {
        const unsigned flipped = w ^ 0x88888888U;
        first                  = four(w, flipped);
        second                 = four(w >> 16, flipped >> 16);
    };
    eight(q.x, lo.x, lo.y);
    eight(q.y, lo.z, lo.w);
    eight(q.z, hi.x, hi.y);
    eight(q.w, hi.z, hi.w);
}

struct W4a8Mxfp4Nibbles : generic::W4a8Mxfp4 {
    static constexpr int kBias = kE2m1Bias;

    __device__ static __forceinline__ void decode(const Raw& r, uint4& lo, uint4& hi, float& scale,
                                                  float& min) {
        e2m1x2_block(r.qs, lo, hi);
        scale = 0.5F * generic::e8m0_value(r.e);
        min   = 0.0F;
    }
};

struct W4a8Nvfp4Held : generic::W4a8Nvfp4 {
    static constexpr int kBias = kE2m1Bias;

    // Raw::row: the row's divisor, its reciprocal once ready.
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * (a.k / 32) + kb;
        Raw r;
        r.qs  = *reinterpret_cast<const uint4*>(a.codes + blk * 16);
        r.s   = *reinterpret_cast<const unsigned short*>(a.scales +
                                                         generic::nvfp4_scale_offset(a, row, 2 * kb));
        r.row = a.divisors != nullptr ? a.divisors[row / a.divisor_rows] : 0.0F;
        return r;
    }

    // One instruction from sm_89 on; the library's branches below it were a third of the block's.
    // There the code's exponent and mantissa are read as a binary32's, 120 places low (a subnormal
    // code as a subnormal number), and one multiplication makes every finite code exact.
    __device__ static __forceinline__ float block_scale(unsigned byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        return e4m3(byte);
#else
        return __uint_as_float(((byte & 0x80U) << 24) | ((byte & 0x7fU) << 20)) * 0x1p120F;
#endif
    }

    __device__ static __forceinline__ Raw ready(const generic::GemmArgs& a, Raw r) {
        r.row = a.divisors != nullptr ? 1.0F / r.row : a.inverse_divisor;
        return r;
    }

    __device__ static __forceinline__ void decode(const Raw& r, uint4& lo, uint4& hi, float& scale,
                                                  float& scale_hi) {
        e2m1x2_block(r.qs, lo, hi);
        scale    = 0.5F * block_scale(r.s & 0xffU) * r.row;
        scale_hi = 0.5F * block_scale(r.s >> 8) * r.row;
    }
};

// The W4A8 tiles' NVFP4: the same loads, the published codes.
struct W4a8Nvfp4Rows : generic::W4a8Nvfp4 {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        return W4a8Nvfp4Held::load(a, row, kb);
    }

    __device__ static __forceinline__ Raw ready(const generic::GemmArgs& a, const Raw& r) {
        return W4a8Nvfp4Held::ready(a, r);
    }
};

// The codecs below make their codes at the top of their bytes: there the bias of the published
// codes (Q4_0 8, Q5_0 16, Q6_K 32, Q3_K 4) is the flip of the top bit, where the published codec's
// __vsub4 is four instructions a word from sm_75 on. The int8 codes are 16, 8, 4 and 32 times the
// published codec's, the scales take the inverse, and a row's sum has the same bits.

// Q4_0 and Q5_0, value v of a block nibble v / 16 of byte v % 16.
template <generic::Ggml32 F>
struct W4a8TopNibbles : generic::W4a8Ggml32<F> {
    static_assert(F == generic::Ggml32::Q4_0 || F == generic::Ggml32::Q5_0);
    using Raw = typename generic::W4a8Ggml32<F>::Raw;

    // Four codes: nibbles `low` places below the codes' own, their fifth bits (Q5_0) in `fifth`.
    __device__ static __forceinline__ unsigned word(unsigned nibbles, unsigned fifth,
                                                    unsigned top) {
        if constexpr (F == generic::Ggml32::Q4_0) {
            return (nibbles & 0xf0f0f0f0U) ^ top;
        } else {
            return (nibbles & 0x78787878U) | (((fifth & 0xfU) * 0x10204080U & 0x80808080U) ^ top);
        }
    }

    __device__ static __forceinline__ void decode(const Raw& r, uint4& lo, uint4& hi, float& scale,
                                                  float& min) {
        constexpr int kUp   = F == generic::Ggml32::Q4_0 ? 4 : 3;
        const unsigned top  = held_constant<0x80808080U>();
        const auto low_half = [&](unsigned q, int w) {
            return word(q << kUp, r.qh >> (4 * w), top);
        };
        const auto high_half = [&](unsigned q, int w) {
            return word(q >> (4 - kUp), r.qh >> (16 + 4 * w), top);
        };
        lo    = make_uint4(low_half(r.qs.x, 0), low_half(r.qs.y, 1), low_half(r.qs.z, 2),
                           low_half(r.qs.w, 3));
        hi    = make_uint4(high_half(r.qs.x, 0), high_half(r.qs.y, 1), high_half(r.qs.z, 2),
                           high_half(r.qs.w, 3));
        scale = generic::half_bits(r.dm) * (F == generic::Ggml32::Q4_0 ? 0.0625F : 0.125F);
        min   = 0.0F;
    }
};

struct W4a8Q40Frag : W4a8TopNibbles<generic::Ggml32::Q4_0> {
    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + kb;
        Raw r;
        if (kb < (a.groups_per_row & ~3)) {
            const auto* span =
                reinterpret_cast<const unsigned*>(a.codes + (blk - (kb & 3)) * 16) + (kb & 3);
            r.qs = make_uint4(span[0], span[4], span[8], span[12]);
        } else {
            r.qs = *reinterpret_cast<const uint4*>(a.codes + blk * 16);
        }
        r.qh = 0U;
        r.dm = reinterpret_cast<const unsigned short*>(a.scales)[blk];
        return r;
    }
};

// Q6_K, the four blocks of half a superblock in one load: they share the half's 32 qh bytes, its
// scales and d, which the published codec's two loads of two blocks (the stride of the W4A8 tile)
// read once each: a third of a warp's loads and 11 registers a row set.
struct W4a8Q6KHalf {
    static constexpr bool kMin    = false;
    static constexpr bool kHalves = true;
    static constexpr int kSpan    = 4;

    struct Raw {
        uint4 la[2], lb[2]; // ql bytes 64h + 32u .. + 15, + 16 .. + 31 of u = 0, 1
        uint4 ha, hb;       // qh bytes 32h .. + 15, + 16 .. + 31
        uint2 sc;           // scales 8h .. 8h + 7
        unsigned d;
    };

    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const int h            = (kb >> 2) & 1;
        const std::uint8_t* cb = a.codes + blk * 192;
        const auto* ql         = reinterpret_cast<const uint4*>(cb + 64 * h);
        const auto* qh         = reinterpret_cast<const uint4*>(cb + 128 + 32 * h);
        Raw r;
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            r.la[u] = ql[2 * u];
            r.lb[u] = ql[2 * u + 1];
        }
        r.ha = qh[0];
        r.hb = qh[1];
        r.sc = *reinterpret_cast<const uint2*>(a.high + blk * 16 + 8 * h);
        r.d  = reinterpret_cast<const unsigned short*>(a.scales)[blk];
        return r;
    }

    __device__ static __forceinline__ unsigned word(unsigned l, unsigned h, int s, unsigned top) {
        const unsigned low = s < 2 ? l << 2 : l >> 2;
        return (low & 0x3c3c3c3cU) | (((h << (6 - 2 * s)) & 0xc0c0c0c0U) ^ top);
    }

    __device__ static __forceinline__ uint4 codes(const uint4& l, const uint4& h, int s,
                                                  unsigned top) {
        return make_uint4(word(l.x, h.x, s, top), word(l.y, h.y, s, top), word(l.z, h.z, s, top),
                          word(l.w, h.w, s, top));
    }

    __device__ static __forceinline__ float sub_scale(const Raw& r, int i) {
        const unsigned w = i < 4 ? r.sc.x : r.sc.y;
        const int sc     = static_cast<signed char>((w >> (8 * (i & 3))) & 0xffU);
        return generic::half_bits(r.d) * static_cast<float>(sc) * 0.25F;
    }

    __device__ static __forceinline__ void decode(const Raw& r, int s, uint4& lo, uint4& hi,
                                                  float& scale, float& scale_hi) {
        const unsigned top = held_constant<0x80808080U>();
        lo                 = codes(r.la[s & 1], r.ha, s, top);
        hi                 = codes(r.lb[s & 1], r.hb, s, top);
        scale              = sub_scale(r, 2 * s);
        scale_hi           = sub_scale(r, 2 * s + 1);
    }
};

// Q3_K, half a superblock in one load: its blocks share the half's qs bytes and its nibbles of the
// superblock's hmask bytes. The top bit of a code is hmask's, inverted.
struct W4a8Q3KHalf {
    static constexpr bool kMin    = false;
    static constexpr bool kHalves = true;
    static constexpr int kSpan    = 4;

    struct Raw {
        uint4 qa, qb;    // qs bytes 32h .. + 15, + 16 .. + 31
        uint4 ma, mb;    // hmask bytes 0 .. 15, 16 .. 31
        unsigned low[2]; // the superblock's 6-bit scales: their low nibbles
        unsigned high;   // and their high pairs
        unsigned d;
        unsigned sh; // 4h
    };

    __device__ static __forceinline__ Raw load(const generic::GemmArgs& a, int row, int kb) {
        const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (kb >> 3);
        const std::uint8_t* cb = a.codes + blk * 96;
        const auto* hm         = reinterpret_cast<const uint4*>(cb);
        const auto* sw         = reinterpret_cast<const unsigned*>(a.high + blk * 12);
        Raw r;
        r.sh           = 4U * (static_cast<unsigned>(kb >> 2) & 1U);
        const auto* qs = reinterpret_cast<const uint4*>(cb + 32 + 8 * r.sh);
        r.qa           = qs[0];
        r.qb           = qs[1];
        r.ma           = hm[0];
        r.mb           = hm[1];
        r.low[0]       = sw[0];
        r.low[1]       = sw[1];
        r.high         = sw[2];
        r.d            = reinterpret_cast<const unsigned short*>(a.scales)[blk];
        return r;
    }

    __device__ static __forceinline__ unsigned word(unsigned q, unsigned m, int s, unsigned up) {
        const unsigned low = s < 3 ? q << (5 - 2 * s) : q >> 1;
        return (low & 0x60606060U) | (~(m << up) & 0x80808080U);
    }

    __device__ static __forceinline__ uint4 codes(const uint4& q, const uint4& m, int s,
                                                  unsigned up) {
        return make_uint4(word(q.x, m.x, s, up), word(q.y, m.y, s, up), word(q.z, m.z, s, up),
                          word(q.w, m.w, s, up));
    }

    // Scale i of the half's eight: a nibble of low[i / 4]'s byte i % 4 and a pair of high's.
    __device__ static __forceinline__ float sub_scale(const Raw& r, int i) {
        const unsigned at = 8U * static_cast<unsigned>(i & 3) + r.sh;
        const unsigned sc = ((r.low[i >> 2] >> at) & 0xfU) |
                            (((r.high >> (at + 2U * static_cast<unsigned>(i >> 2))) & 3U) << 4);
        return generic::half_bits(r.d) * static_cast<float>(static_cast<int>(sc) - 32) * 0.03125F;
    }

    __device__ static __forceinline__ void decode(const Raw& r, int s, uint4& lo, uint4& hi,
                                                  float& scale, float& scale_hi) {
        const unsigned up = 7U - static_cast<unsigned>(s) - r.sh;
        lo                = codes(r.qa, r.ma, s, up);
        hi                = codes(r.qb, r.mb, s, up);
        scale             = sub_scale(r, 2 * s);
        scale_hi          = sub_scale(r, 2 * s + 1);
    }
};

// The fused combine (GemmArgs::combine_tickets): every CTA of a run of rows [r0, r1) counts
// itself in once its y stores are made visible; the run's last one adds, for each token and row,
// the token's experts in rank order with combine_kernel's arithmetic (fmaf by the routing weight
// from zero, then the residual), so the bytes are the separate combine's. It sets the ticket back
// to zero for the next call.
__device__ __forceinline__ void fused_combine_tail(const GemmArgs& a, int r0, int r1) {
    // Every thread's y stores before the CTA counts itself in (no static shared flag: the barrier
    // reduces it; a function-local __shared__ of a template cost each sm_89 kernel 48 KiB at -rdc
    // device link).
    __threadfence();
    __syncthreads();
    int mine = 0;
    if (threadIdx.x == 0) {
        mine = atomicAdd(a.combine_tickets + blockIdx.x, 1) + 1 == *a.job_total;
        if (mine) {
            a.combine_tickets[blockIdx.x] = 0;
            __threadfence();
        }
    }
    if (__syncthreads_or(mine) == 0) return;
    const CombineArgs& c = a.combine;
    const auto* y        = static_cast<const __nv_bfloat16*>(c.y);
    const int width      = r1 - r0;
    for (int task = static_cast<int>(threadIdx.x); task < c.tokens * width;
         task += static_cast<int>(blockDim.x)) {
        const int t          = task / width;
        const int h          = r0 + (task - t * width);
        const int* slots     = c.slot_of + static_cast<std::int64_t>(t) * c.top_k;
        const float* weights = c.weights + static_cast<std::int64_t>(t) * c.top_k;
        auto* out =
            static_cast<__nv_bfloat16*>(c.out) + static_cast<std::int64_t>(t) * c.hidden + h;
        float acc = 0.0F;
        for (int k = 0; k < c.top_k; ++k) {
            const float v =
                __bfloat162float(__ldcg(y + static_cast<std::int64_t>(slots[k]) * c.hidden + h));
            acc = fmaf(weights[k], v, acc);
        }
        if (c.add_residual) acc += __bfloat162float(*out);
        *out = __float2bfloat16_rn(acc);
    }
}

// The slots whose activation and sums a CTA of the kernel of `slots` slots holds in shared memory
// and registers: at most kR8NearSlots of a gate/up's, whose others are read from the router's rows.
__host__ __device__ constexpr int moe_r8_near_slots(int slots, Stage stage) {
    return stage != Stage::Down && slots > kR8NearSlots ? kR8NearSlots : slots;
}

// Where a CTA's copy of a codebook codec's grid starts in its shared memory: after the activation
// it quantizes for `slots` slots, 8-byte aligned (SharedGrid::pair).
template <class C>
__host__ __device__ constexpr std::int64_t moe_r8_grid_offset(int slots, std::int64_t k) {
    return (generic::r8_smem_bytes(slots, k, C::kMin) + 7) & ~std::int64_t{7};
}

// A codebook's grid copied into a CTA's shared memory, up to sixteen words a thread in flight. The
// loads carry no test of the grid's end: with one, ptxas put every store right behind its own load,
// and a grid of 8 KiB (IQ2_S) was sixteen round trips one after another (RTX 2080 Ti, four slots,
// 12 warps an SM: a quarter of the stage's time).
template <int Words, int Threads>
__device__ __forceinline__ void stage_grid(std::uint32_t* dst, const std::uint32_t* grid, int tid) {
    static_assert(Words % Threads == 0, "every thread copies the same number of words");
    constexpr int kWords  = Words / Threads;
    constexpr int kAtOnce = kWords < 16 ? kWords : 16;
    static_assert(kWords % kAtOnce == 0);
#pragma unroll 1
    for (int turn = 0; turn < kWords; turn += kAtOnce) {
        std::uint32_t word[kAtOnce];
#pragma unroll
        for (int j = 0; j < kAtOnce; ++j) word[j] = __ldg(grid + tid + (turn + j) * Threads);
#pragma unroll
        for (int j = 0; j < kAtOnce; ++j) dst[tid + (turn + j) * Threads] = word[j];
    }
}

// A job's activation as the router's CTAs quantized it (GemmArgs::x_codes) in a CTA's shared
// memory, a slot's row in its own block order (r8_x_slot), its loads in flight together. By
// cp.async from sm_80 on, a block at a time: unrolled over the slots, the copies' addresses took up
// to 26 registers a thread more than the rest of the kernel (IQ2_S, two slots: 72 to 96, seven CTAs
// an SM to five). Complete at the CTA's next barrier.
template <bool Sums, int NT, int Threads>
__device__ __forceinline__ void stage_activation(const GemmArgs& a, int col0, int count, int blocks,
                                                 int tid, uint4* lo, uint4* hi, float* scale,
                                                 float* sum) {
    int token[NT];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        // The kernel of one slot is a one-token call's (launch_moe_r8_schedule): its token is 0,
        // and the load that would say so waits behind the weights' (RTX 3060: the stage 2 to 5 %).
        token[n] = NT > 1 && n < count ? a.packed_token[col0 + n] : 0;
    }
    // Block `task` of the slots' rows, one row after the other: its place in the router's.
    const auto source = [&](int task) {
        int at = token[0] * blocks + task;
#pragma unroll
        for (int n = 1; n < NT; ++n) {
            if (task >= n * blocks) at = (token[n] - n) * blocks + task;
        }
        return at;
    };
    const int tasks = count * blocks;
#if NINFERNO_HAS_CP_ASYNC
#    pragma unroll 1
    for (int task = tid; task < tasks; task += Threads) {
        const int at = source(task);
        cp_async<16>(lo + task, a.x_codes + at * 32);
        cp_async<16>(hi + task, a.x_codes + at * 32 + 16);
        cp_async<4>(scale + task, a.x_scales + at);
        if constexpr (Sums) cp_async<4>(sum + task, a.x_sums + at);
    }
    cp_commit();
    cp_wait<0>();
#else
    constexpr int kAtOnce = Threads >= NT * 128 ? 1 : Threads >= NT * 32 ? NT * 128 / Threads : 4;
#    pragma unroll 1
    for (int first = tid; first < tasks; first += kAtOnce * Threads) {
        uint4 codes_lo[kAtOnce], codes_hi[kAtOnce];
        float block_scale[kAtOnce], block_sum[kAtOnce];
#    pragma unroll
        for (int j = 0; j < kAtOnce; ++j) {
            const int task = first + j * Threads;
            if (task >= tasks) break;
            const int at      = source(task);
            const auto* codes = reinterpret_cast<const uint4*>(a.x_codes + at * 32);
            codes_lo[j]       = codes[0];
            codes_hi[j]       = codes[1];
            block_scale[j]    = a.x_scales[at];
            block_sum[j]      = Sums ? a.x_sums[at] : 0.0F;
        }
#    pragma unroll
        for (int j = 0; j < kAtOnce; ++j) {
            const int task = first + j * Threads;
            if (task >= tasks) break;
            lo[task]    = codes_lo[j];
            hi[task]    = codes_hi[j];
            scale[task] = block_scale[j];
            if constexpr (Sums) sum[task] = block_sum[j];
        }
    }
#endif
}

// A short R8 down activation has at most half a warp of 32-value
// blocks per slot. Four lanes share each block, so both slots fit in
// one CTA pass. The high and low halves retain the existing slot order.
template <bool Sums>
__device__ __forceinline__ void stage_short_down(const GemmArgs& a, int col0, int count,
                                                 int x_blocks, int tid, uint4* x_lo, uint4* x_hi,
                                                 float* x_scale, float* x_sum) {
    const auto* x   = static_cast<const __nv_bfloat16*>(a.x);
    const int tasks = count * x_blocks;

    const int task  = tid / 4;
    const int part  = tid & 3;
    const auto mask = __ballot_sync(0xffffffffu, task < tasks);
    if (task < tasks) {
        const auto v = load_vec<uint4>(x + static_cast<std::int64_t>(col0) * a.ldx + tid * 8);
        const unsigned raw[4] = {v.x, v.y, v.z, v.w};
        float vals[8];
        float amax = 0.0F;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            vals[2 * p]     = __uint_as_float(raw[p] << 16);
            vals[2 * p + 1] = __uint_as_float(raw[p] & 0xffff0000u);
            amax            = fmaxf(amax, fmaxf(fabsf(vals[2 * p]), fabsf(vals[2 * p + 1])));
        }
        amax            = fmaxf(amax, __shfl_xor_sync(mask, amax, 2, 4));
        amax            = fmaxf(amax, __shfl_xor_sync(mask, amax, 1, 4));
        const float inv = amax > 0.0F ? 127.0F / amax : 0.0F;
        unsigned words[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            unsigned word = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int q = max(-127, min(127, __float2int_rn(vals[4 * i + j] * inv)));
                word |= (static_cast<unsigned>(q) & 0xffu) << (8 * j);
            }
            words[i] = word;
        }
        auto* plane = part < 2 ? x_lo : x_hi;
        store_vec(reinterpret_cast<uint2*>(plane + task) + (part & 1),
                  make_uint2(words[0], words[1]));
        int sum = 0;
        if constexpr (Sums) {
            sum = __dp4a(static_cast<int>(words[0]), 0x01010101, 0);
            sum = __dp4a(static_cast<int>(words[1]), 0x01010101, sum);
            sum += __shfl_xor_sync(mask, sum, 2, 4);
            sum += __shfl_xor_sync(mask, sum, 1, 4);
        }
        if (part == 0) {
            const float scale = amax / 127.0F;
            x_scale[task]     = scale;
            if constexpr (Sums) x_sum[task] = scale * static_cast<float>(sum);
        }
    }
}

// Below sm_80 an SM must have the registers for four CTAs, 128 a thread at four warps: ptxas gave
// Q6_K at eight slots 133, a CTA fewer (RTX 2080 Ti, the stage 7 to 20 % behind the kernel of four
// slots). From sm_80 on every kernel is within them by itself, and on sm_120a the bound is taken as
// leave to use them all (IQ2_S at eight slots: 80 registers without it, 93 with).
#if NINFERNO_BUILD_ARCH < 80
#    define NINFERNO_MOE_R8_BOUNDS(S) __launch_bounds__(S::kThreads, 4)
#else
#    define NINFERNO_MOE_R8_BOUNDS(S) __launch_bounds__(S::kThreads)
#endif

// Two sets of rows and staged activations, as in the one-tile
// SwiGLU latency rule. More resident warps help only where there
// is bandwidth left. Missing board facts keep the ordinary kernel.
inline bool iq2_gate_tail_pays() {
    try {
        return generic::dram_bytes_per_sm_cycle() >= generic::kRmmaLatencySwiGluBytes;
    } catch (const std::exception&) { return false; }
}

// A full warp per row and a whole number of row tiles. Keep the two
// most common activation slots near on wide jobs and the tail sums in
// contiguous shared words, one per thread.
template <class Base, int NT>
struct Iq2GateSlots : Base {
    static_assert(NT == 8);
    static constexpr int kIq2XsSharedNear = 2;
    static constexpr std::size_t kExtraBytes =
        2 * (NT - kIq2XsSharedNear) * Base::kRows * Base::kThreads * sizeof(float);
};

// Two activation rows for the common short jobs. A staged fragment
// grid shares the CTA's space with those rows, never with partial sums.
template <class Base, int NT>
struct Iq2GateRows : Base {
    static_assert(NT == 8);
    static constexpr int kIq2GateNear = 2;
};

template <class C, class S, int NT, Stage St>
__global__ NINFERNO_MOE_R8_BOUNDS(S) void moe_r8_kernel(GemmArgs a) {
    constexpr bool kRelocated = false;
    constexpr bool kShortDown = false;
#include "ops/moe/moe_r8_body.inc"
}

template <class C, class S, int NT, Stage St>
__global__ NINFERNO_MOE_R8_BOUNDS(S) void relocated_moe_r8(GemmArgs a) {
    constexpr bool kRelocated = true;
    constexpr bool kShortDown = false;
#include "ops/moe/moe_r8_body.inc"
}

template <class C, class S, int NT, bool Relocated>
__global__ NINFERNO_MOE_R8_BOUNDS(S) void short_down_moe_r8(GemmArgs a) {
    constexpr Stage St        = Stage::Down;
    constexpr bool kRelocated = Relocated;
    constexpr bool kShortDown = true;
    static_assert(NT <= 2 && S::kThreads >= 128);
#include "ops/moe/moe_r8_body.inc"
}

#if NINFERNO_BUILD_ARCH == 120
template <class C>
struct R8GatePair;

// Two complete K rounds. One wave of 128 copies holds two router
// rows. Both four-slot folds keep their existing reduction order.
struct Iq2SFullGate : generic::R8Schedule<4, 1> {
    static constexpr int kSerialGateRows = 2;
};
#endif

template <class C, class S, int NT, Stage St>
void launch_moe_r8_slots(const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    constexpr bool kPre = St != Stage::Down;
    if (kPre && (args.x_codes == nullptr ||
                 args.x_group != generic::w4a8_span<C>() * generic::w4a8_stride<C>())) {
        throw std::logic_error("moe R8: a gate/up stage without the router's rows in its order");
    }
    const std::size_t staged = (requires { C::kR8GatePair; } || generic::r8_stage_grid())
                                   ? sizeof(std::uint32_t) * generic::r8_grid_words<C>()
                                   : 0;
    const int slots = moe_r8_near_slots(NT, St), k = kPre ? args.x_ld : args.w.k;
    const std::size_t smem =
        staged + static_cast<std::size_t>(staged > 0 ? moe_r8_grid_offset<C>(slots, k)
                                                     : generic::r8_smem_bytes(slots, k, C::kMin));
    const pdl::LaunchConfig launch{grid, dim3(S::kThreads), smem, stream};
#if NINFERNO_BUILD_ARCH == 120
    // Three and four slots currently arrive unpaired. Wider jobs
    // arrive paired. Let the same kernel serve both at a full K.
    if constexpr (St == Stage::GateUp && S::kThreads == 128 && S::kRows == 1 &&
                  ((NT == 4 && std::is_same_v<C, W4a8Iq2SFrag>) ||
                   (NT == 8 && std::is_same_v<C, R8GatePair<W4a8Iq2SFrag>>))) {
        if (args.r8_lanes == 32 && k == 2 * 32 * 32 && args.w.k == k &&
            args.rows % S::kRowsPerCta == 0 && args.expert_codes == nullptr) {
            using Pair = R8GatePair<W4a8Iq2SFrag>;
            const auto bytes =
                sizeof(std::uint32_t) * generic::r8_grid_words<C>() +
                static_cast<std::size_t>(moe_r8_grid_offset<C>(Iq2SFullGate::kSerialGateRows, k));
            CUDA_CHECK(pdl::launch({grid, dim3(S::kThreads), bytes, stream}, args.pdl != 0, false,
                                   moe_r8_kernel<Pair, Iq2SFullGate, 8, St>, args));
            return;
        }
    }
#endif
    if constexpr (St == Stage::GateUp && NT == 8 && S::kThreads == 128 && S::kRows == 1 &&
                  std::is_same_v<C, W4a8Iq2SFrag>) {
        // With a staged 4 KiB grid, reducing the near activation rows from four
        // to two buys space for more CTAs. A full warp owns each complete row.
        if (staged != 0 && args.r8_lanes == 32 && args.rows % S::kRowsPerCta == 0) {
            using Tile = Iq2GateRows<S, NT>;
            const auto bytes =
                staged + static_cast<std::size_t>(moe_r8_grid_offset<C>(Tile::kIq2GateNear, k));
            const pdl::LaunchConfig compact{grid, dim3(S::kThreads), bytes, stream};
            if (args.expert_codes != nullptr) {
                CUDA_CHECK(pdl::launch(compact, args.pdl != 0, false,
                                       relocated_moe_r8<C, Tile, NT, St>, args));
            } else {
                CUDA_CHECK(pdl::launch(compact, args.pdl != 0, false,
                                       moe_r8_kernel<C, Tile, NT, St>, args));
            }
            return;
        }
    }
    if constexpr (St == Stage::GateUp && NT == 8 && S::kThreads == 128 && S::kRows == 1 &&
                  std::is_same_v<C, W4a8Iq2XsLevels>) {
        if (staged == 0 && args.r8_lanes == 32 && args.rows % S::kRowsPerCta == 0 &&
            args.expert_codes == nullptr) {
            using Tile = Iq2GateSlots<S, NT>;
            const auto bytes =
                Tile::kExtraBytes +
                static_cast<std::size_t>(moe_r8_grid_offset<C>(Tile::kIq2XsSharedNear, k));
            // Do not limit a 64-register schedule by the shared sums.
            // Eight CTAs must fit in shared memory even when register
            // pressure or the weight walk ends up allowing fewer.
            constexpr int kBlocks  = kRegistersPerSm / (S::kThreads * 64);
            constexpr auto kBudget = kSharedBytesPerSm / kBlocks / 512 * 512;
            if (bytes <= kStaticSharedBytesPerBlock &&
                bytes + kSharedBytesReservedPerBlock <= kBudget && iq2_gate_tail_pays()) {
                CUDA_CHECK(pdl::launch({grid, dim3(S::kThreads), bytes, stream}, args.pdl != 0,
                                       false, moe_r8_kernel<C, Tile, NT, St>, args));
                return;
            }
        }
    }
    if constexpr (St == Stage::Down && NT <= 2 && S::kThreads >= 128) {
        // Keep the larger calls on their existing register allocation.
        if (k <= 16 * 32 && args.ldx == k) {
            if (args.expert_codes != nullptr) {
                CUDA_CHECK(pdl::launch(launch, args.pdl != 0, false,
                                       short_down_moe_r8<C, S, NT, true>, args));
            } else {
                CUDA_CHECK(pdl::launch(launch, args.pdl != 0, false,
                                       short_down_moe_r8<C, S, NT, false>, args));
            }
            return;
        }
    }
    if (args.expert_codes != nullptr) {
        CUDA_CHECK(pdl::launch(launch, args.pdl != 0, false, relocated_moe_r8<C, S, NT, St>, args));
    } else {
        CUDA_CHECK(pdl::launch(launch, args.pdl != 0, false, moe_r8_kernel<C, S, NT, St>, args));
    }
}

template <class C, class S, Stage St>
void launch_moe_r8_schedule(int slots, const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if (slots <= 1) return launch_moe_r8_slots<C, S, 1, St>(args, grid, stream);
    if (slots <= 2) return launch_moe_r8_slots<C, S, 2, St>(args, grid, stream);
    if (slots <= 4) return launch_moe_r8_slots<C, S, 4, St>(args, grid, stream);
    if (slots <= kR8JobColumns)
        return launch_moe_r8_slots<C, S, kR8JobColumns, St>(args, grid, stream);
    throw std::invalid_argument("moe R8: a job of more than kR8JobColumns slots");
}

template <class C, Stage St>
void launch_moe_r8_stage(int schedule, int slots, const GemmArgs& args, dim3 grid,
                         cudaStream_t stream) {
    switch (schedule) {
#define NINFERNO_MOE_R8_CASE(I, W, R)                                                              \
    case I:                                                                                        \
        launch_moe_r8_schedule<C, generic::R8Schedule<W, R>, St>(slots, args, grid, stream);       \
        return;
        NINFERNO_MOE_R8_SCHEDULES(NINFERNO_MOE_R8_CASE)
#undef NINFERNO_MOE_R8_CASE
    default:
        throw std::invalid_argument("moe R8: unknown schedule");
    }
}

template <class C>
void launch_moe_r8(Stage stage, int schedule, int slots, const GemmArgs& args, dim3 grid,
                   cudaStream_t stream) {
    switch (stage) {
    case Stage::GateUp:
        launch_moe_r8_stage<C, Stage::GateUp>(schedule, slots, args, grid, stream);
        return;
    case Stage::Down:
        launch_moe_r8_stage<C, Stage::Down>(schedule, slots, args, grid, stream);
        return;
    case Stage::Up:
        launch_moe_r8_stage<C, Stage::Up>(schedule, slots, args, grid, stream);
        return;
    case Stage::Half:
        launch_moe_r8_stage<C, Stage::Half>(schedule, slots, args, grid, stream);
        return;
    case Stage::Router:
        break;
    }
    throw std::invalid_argument("moe R8: the router runs on the register MMA");
}

// A 32-lane gate/up warp handles one output row. At each XOR step
// keep one operand of the pair and send the other to the partner lane.
// The first split separates gate and up, later splits distribute slots.
// This keeps the original addition tree for each value. The final XOR
// joins one gate sum with its up sum for the activation.
template <class C>
struct R8GatePair : C {
    static constexpr bool kR8GatePair = true;

    template <int First, int M, int Near, int Far>
    __device__ static __forceinline__ void
    fold(const GemmArgs& a, int lane, int row, int gate_row, int up_row, int col, int count,
         const float (&acc)[2][1][Near], const float (&far_acc)[Far][2][1]) {
        static_assert(M == 1 || M == 2 || M == 4);
        static_assert((First == 0 && M <= Near) || (First == Near && M <= Far));
        constexpr unsigned mask = 0xffffffffU;
        float v[M];
        const bool high = (lane & 16) != 0;
#pragma unroll
        for (int j = 0; j < M; ++j) {
            float gate = 0.0F, up = 0.0F;
            if constexpr (First == 0) {
                gate = acc[0][0][j];
                up   = acc[1][0][j];
            } else if (First + j < count) {
                gate = far_acc[j][0][0];
                up   = far_acc[j][1][0];
            }
            const float mine = high ? up : gate, send = high ? gate : up;
            v[j] = mine + __shfl_xor_sync(mask, send, 16);
        }
#pragma unroll
        for (int size = M; size > 1; size >>= 1) {
            const int d      = 8 * size / M;
            const bool right = (lane & d) != 0;
#pragma unroll
            for (int j = 0; j < size / 2; ++j) {
                const float mine = right ? v[j + size / 2] : v[j];
                const float send = right ? v[j] : v[j + size / 2];
                v[j]             = mine + __shfl_xor_sync(mask, send, d);
            }
        }
#pragma unroll
        for (int d = 8 / M; d > 0; d >>= 1) v[0] += __shfl_xor_sync(mask, v[0], d);
        const float up      = __shfl_xor_sync(mask, v[0], 16);
        constexpr int width = 16 / M;
        const int n         = First + lane / width;
        if (lane < 16 && lane % width == 0 && n < count) {
            const float value =
                moe_activation(a, v[0] + moe_bias(a, gate_row), up + moe_bias(a, up_row));
            static_cast<__nv_bfloat16*>(
                a.out_bf16)[static_cast<std::int64_t>(col + n) * a.ldo + row] =
                __float2bfloat16_rn(value);
        }
    }
};

template <class C>
bool can_pair_moe_r8(const GemmArgs& args) {
    // All four row warps can reuse a small codebook. Keep the existing
    // route when it would no longer fit next to the staged activations.
    constexpr auto table = sizeof(std::uint32_t) * generic::r8_grid_words<C>();
    return args.r8_lanes == 32 &&
           (table == 0 ||
            moe_r8_grid_offset<C>(kR8NearSlots, args.x_ld) + table <= kStaticSharedBytesPerBlock);
}

template <class C>
void launch_paired_moe_r8(Stage stage, int schedule, int slots, const GemmArgs& args, dim3 grid,
                          cudaStream_t stream) {
    // A one-slot call has no slots to distribute across lanes.
    if (stage == Stage::GateUp && slots > 1 && can_pair_moe_r8<C>(args)) {
        return launch_moe_r8_stage<R8GatePair<C>, Stage::GateUp>(schedule, slots, args, grid,
                                                                 stream);
    }
    launch_moe_r8<C>(stage, schedule, slots, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
