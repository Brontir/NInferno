#pragma once

// The weight codecs of the wide tile (generic_wide.cuh): a weight row's superblock as FP16, from
// the raw bytes of its planes, in registers.
//
// A lane multiplies a quarter of every superblock, sixteen K steps of four values: four runs of
// four steps. What a codec states:
//   kOrder         which quarter (WideOrder; the activation lies alike);
//   kPlanes        a superblock's bytes in the planes of the call's weight;
//   kAhead         whether its calls gain by asking the L2 for the next superblock, as timed
//                  (wide_asks_ahead);
//   kTable         bytes of its table in the CTA's shared memory, which tables() fills; none, 0;
//   Head, head     what a superblock is scaled by, as it lies in the planes of the call's weight;
//   largest        a bound of the superblock's weights over 64 (kWideWeightBound), one number for
//                  the four lanes that share a row;
//   Scales, scales the scales of the lane's blocks times `by`, a power of two, in FP16;
//   Run, run       the bytes of a run's codes; `before` holds the run before an odd one, which a
//                  codec takes what the two share from;
//   weights        a step's four weights: the MMA's operand words of the row.
// The lane is its column c, 0 .. 3.
//
// A code becomes FP16 with no conversion: the byte b under the exponent of 1024 is 1024 + b, and
// FP16 subtracts from it exactly. So every weight is rounded once, in the FMA that scales it (its
// scale and its block's min are rounded to FP16 before).

#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_wide_shape.h"
#include "ops/generic/ggml_iq_tables.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::wide {

extern __shared__ __align__(128) std::uint8_t wide_smem[];

template <class T>
__device__ __forceinline__ T shared_load(unsigned offset) {
    return *reinterpret_cast<const T*>(wide_smem + offset);
}

__device__ __forceinline__ __half2 half2_of(unsigned bits) {
    return *reinterpret_cast<const __half2*>(&bits);
}

__device__ __forceinline__ unsigned bits_of(__half2 v) {
    return *reinterpret_cast<const unsigned*>(&v);
}

__device__ __forceinline__ float half_value(unsigned bits) {
    return __half2float(*reinterpret_cast<const __half*>(&bits));
}

__device__ __forceinline__ __half2 both(unsigned pair, bool second) {
    const __half2 v  = half2_of(pair);
    const __half one = second ? __high2half(v) : __low2half(v);
    return __halves2half2(one, one);
}

// Bytes 0 and 1, or 2 and 3, of a word as FP32: 1024 + a byte is an FP16 (code_pairs), and no
// integer conversion is needed, which a GeForce does eight lanes at a time.
__device__ __forceinline__ float2 two_bytes(unsigned word, bool high) {
    const __half2 v = half2_of(__byte_perm(word, 0x64646464U, high ? 0x4342U : 0x4140U));
    return __half22float2(__hadd2(v, half2_of(0xe400e400U)));
}

// The word at `at` of superblock `block` in a plane of `bytes` a superblock. A plane has fewer than
// 2^32 bytes (supports_wide), so an address takes one register beside the plane's own.
template <class T>
__device__ __forceinline__ T plane_load(const std::uint8_t* plane, unsigned block, unsigned bytes,
                                        unsigned at = 0) {
    return *reinterpret_cast<const T*>(plane + (block * bytes + at));
}

// Four codes of 0 .. 255 in a word's bytes, less Bias, as two FP16 pairs.
template <int Bias>
__device__ __forceinline__ void code_pairs(unsigned codes, __half2 (&pair)[2]) {
    constexpr unsigned kLess = (0xe400U + Bias) * 0x10001U; // -(1024 + Bias) twice
    pair[0] = __hadd2(half2_of(__byte_perm(codes, 0x64646464U, 0x4140U)), half2_of(kLess));
    pair[1] = __hadd2(half2_of(__byte_perm(codes, 0x64646464U, 0x4342U)), half2_of(kLess));
}

// The codes less Bias times a block's scale.
template <int Bias>
__device__ __forceinline__ void scaled(unsigned codes, __half2 scale, unsigned (&out)[2]) {
    __half2 pair[2];
    code_pairs<Bias>(codes, pair);
    out[0] = bits_of(__hmul2(pair[0], scale));
    out[1] = bits_of(__hmul2(pair[1], scale));
}

// The same plus what the block's min leaves: `block` holds the scale, then that rest.
template <int Bias>
__device__ __forceinline__ void scaled_rest(unsigned codes, unsigned block, unsigned (&out)[2]) {
    const __half2 scale = both(block, false), rest = both(block, true);
    __half2 pair[2];
    code_pairs<Bias>(codes, pair);
    out[0] = bits_of(__hfma2(pair[0], scale, rest));
    out[1] = bits_of(__hfma2(pair[1], scale, rest));
}

__device__ __forceinline__ unsigned two_halves(float first, float second) {
    return bits_of(__floats2half2_rn(first, second));
}

// The codec's table: past the outputs of the CTA's warps.
__device__ __forceinline__ unsigned table_word(unsigned offset) {
    return shared_load<unsigned>(kWideOutputBytes + offset);
}

struct PlaneBytes {
    unsigned codes, high, scales;
};

struct NoTable {
    static constexpr int kTable  = 0;
    static constexpr bool kAhead = false;

    __device__ __forceinline__ static void tables(int /*thread*/) {}
};

// Q4_K, Q5_K: a superblock of 16 bytes of head (d, dmin, eight 6-bit scales and mins), Q5_K's 32
// bytes of fifth bits, 128 bytes of nibbles. A lane's two blocks are the nibbles of 32 bytes.
template <int Bits>
struct Q45K : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Halves;
    static constexpr bool kAhead      = true;
    static constexpr unsigned kHigh   = Bits == 5 ? 32 : 0;
    static constexpr unsigned kBytes  = 16 + kHigh + 128;
    static constexpr PlaneBytes kPlanes{kBytes, 0, 0};
    static constexpr int kMiddle = Bits == 5 ? 16 : 8;

    using Head = uint4;

    struct Scales {
        unsigned block[2]; // of blocks 2c and 2c + 1: the scale, and kMiddle scales less the min
    };

    struct Run {
        uint2 low, high;
    };

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return plane_load<uint4>(a.codes, block, kBytes);
    }

    // Weights of at most 63 d 15 (Q5_K 31), and 63 dmin.
    __device__ __forceinline__ static float largest(const Head& h) {
        const float2 d = __half22float2(half2_of(h.x));
        return fmaxf((Bits == 5 ? 32.0F : 16.0F) * fabsf(d.x), fabsf(d.y));
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        // The lane's two bytes of the scales, and of the mins, to one word: blocks 4 .. 7 have
        // their high two bits above those of blocks 0 .. 3.
        const bool last     = c > 1;
        const unsigned pick = (c & 1) != 0 ? 0x7632U : 0x5410U;
        const unsigned low = __byte_perm(h.y, h.z, pick), all = last ? low >> 2 : low;
        const unsigned nibbles =
            (__byte_perm(h.w, h.w >> 4, pick) & 0x0f0f0f0fU) | (all & 0x30303030U);
        const unsigned codes = last ? nibbles : all & 0x3f3f3f3fU;
        const float2 dd      = __half22float2(half2_of(h.x));
        const float2 s = two_bytes(codes, false), m = two_bytes(codes, true);
        const float d = dd.x * by, dmin = -by * dd.y;
        const float s0 = d * s.x, s1 = d * s.y;
        const float r0 = fmaf(s0, kMiddle, dmin * m.x), r1 = fmaf(s1, kMiddle, dmin * m.y);
        // Q4_K's second block keeps its nibbles where they lie, sixteenfold.
        return {two_halves(s0, r0), two_halves(Bits == 4 ? s1 * 0.0625F : s1, r1)};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        Run r;
        r.low = plane_load<uint2>(a.codes, block, kBytes, 16 + kHigh + 32 * c + 8 * u);
        if constexpr (Bits == 5) {
            // The fifth bits of the lane's blocks to bits 4 and 5 of every byte.
            const uint2 h = plane_load<uint2>(a.codes, block, kBytes, 16 + 8 * u);
            r.high        = c > 1 ? make_uint2(h.x >> (2 * c - 4), h.y >> (2 * c - 4))
                                  : make_uint2(h.x << (4 - 2 * c), h.y << (4 - 2 * c));
        }
        return r;
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int /*u*/,
                                                   int step, unsigned (&out)[2]) {
        const unsigned low = (step & 1) != 0 ? r.low.y : r.low.x;
        if constexpr (Bits == 5) {
            const unsigned high = (step & 1) != 0 ? r.high.y : r.high.x;
            const unsigned code = step < 2
                                      ? (low & 0x0f0f0f0fU) | (high & 0x10101010U)
                                      : ((low >> 4) & 0x0f0f0f0fU) | ((high >> 1) & 0x10101010U);
            scaled_rest<16>(code, s.block[step >> 1], out);
        } else if (step < 2) {
            scaled_rest<8>(low & 0x0f0f0f0fU, s.block[0], out);
        } else {
            scaled_rest<128>(low & 0xf0f0f0f0U, s.block[1], out);
        }
    }
};

// The quarter orders' lane has values 16 (c % 2) .. + 15 of the four blocks of half c / 2, whose
// codes share their bytes.

// NVFP4: 128 bytes of E2M1 codes a superblock (codes), two consecutive values a byte, and an E4M3
// scale a 16 values (scales) in tiles of 128 rows by four groups (nvfp4_scale_offset). A run is a
// group, and the four of a lane are a tile's: one word.
struct Nvfp4 : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Straight;
    static constexpr PlaneBytes kPlanes{128, 0, 0}; // the scales do not follow the rows

    struct Head {
        unsigned scales;
        float unit; // the row's inverse divisor
    };

    struct Scales {
        unsigned pair[2]; // of runs 0 and 1, and of 2 and 3
    };

    using Run = uint2;

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        const unsigned superblocks = static_cast<unsigned>(a.k) / kWideStageK;
        const unsigned row = block / superblocks, s = block - row * superblocks;
        const auto at =
            nvfp4_scale_offset(a, static_cast<int>(row), static_cast<int>(16 * s + 4 * c));
        return {*reinterpret_cast<const unsigned*>(a.scales + at),
                Nvfp4Decoder::row_scale(a, static_cast<int>(row))};
    }

    // Weights of at most 6 x 448 units.
    __device__ __forceinline__ static float largest(const Head& h) { return 42.0F * fabsf(h.unit); }

    __device__ __forceinline__ static float scale_value(unsigned byte) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
        __nv_fp8_e4m3 value;
        value.__x = static_cast<__nv_fp8_storage_t>(byte);
        return static_cast<float>(value);
#else
        return e4m3_value(byte);
#endif
    }

    // Halved: the codes are twice their values.
    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        const float unit = 0.5F * h.unit * by;
        const auto of    = [&](int g) { return unit * scale_value((h.scales >> (8 * g)) & 255U); };
        return {two_halves(of(0), of(1)), two_halves(of(2), of(3))};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return plane_load<uint2>(a.codes, block, 128, 32 * c + 8 * u);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned word = step < 2 ? r.x : r.y, four = (step & 1) != 0 ? word >> 16 : word;
        // Twice an E2M1 value is 0, 1, 2, 3, 4, 6, 8 or 12, whose FP16 has a low byte of zero: a
        // byte permute picks the high ones, and the nibble's top bit is the sign.
        const unsigned high   = __byte_perm(0x42403c00U, 0x4a484644U, four & 0x7777U);
        const unsigned two[2] = {
            __byte_perm(high, 0U, 0x1404U) | ((four & 0x8U) << 12) | ((four & 0x80U) << 24),
            __byte_perm(high, 0U, 0x3424U) | ((four & 0x800U) << 4) | ((four & 0x8000U) << 16)};
        const __half2 scale = both(s.pair[u >> 1], (u & 1) != 0);
        out[0]              = bits_of(__hmul2(half2_of(two[0]), scale));
        out[1]              = bits_of(__hmul2(half2_of(two[1]), scale));
    }
};

// Q6_K: 128 bytes of nibbles and 64 of high bit pairs a superblock (codes), 16 int8 scales (high),
// an FP16 d (scales).
struct Q6K : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Eighths;
    static constexpr bool kAhead      = true;
    static constexpr PlaneBytes kPlanes{192, 16, 2};

    struct Head {
        uint2 scale; // the half's eight
        unsigned d;
    };

    struct Scales {
        unsigned pair[2]; // of the four blocks
    };

    struct Run {
        uint2 low, high;
    };

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<uint2>(a.high, block, 16, 8 * (c >> 1)),
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    // Weights of at most 128 d 32.
    __device__ __forceinline__ static float largest(const Head& h) {
        return 64.0F * fabsf(half_value(h.d));
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        const float d   = half_value(h.d) * by;
        const int shift = 8 * (c & 1);
        const auto of   = [&](unsigned w, int at) {
            return d * static_cast<float>(static_cast<signed char>(w >> (shift + at)));
        };
        return {two_halves(of(h.scale.x, 0), of(h.scale.x, 16)),
                two_halves(of(h.scale.y, 0), of(h.scale.y, 16))};
    }

    // Blocks u % 2 and + 2 of the half: the nibbles of the same bytes. All four have their high
    // bits in the same bytes, block j at bit 2j.
    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& before) {
        const unsigned at = 16 * (c & 1) + 8 * (u >> 1);
        return {plane_load<uint2>(a.codes, block, 192, 64 * (c >> 1) + 32 * (u & 1) + at),
                (u & 1) != 0 ? before.high
                             : plane_load<uint2>(a.codes, block, 192, 128 + 32 * (c >> 1) + at)};
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned low  = (step & 1) != 0 ? r.low.y : r.low.x;
        const unsigned high = (step & 1) != 0 ? r.high.y : r.high.x;
        const bool odd      = (u & 1) != 0;
        const unsigned code =
            step < 2 ? (low & 0x0f0f0f0fU) | ((odd ? high << 2 : high << 4) & 0x30303030U)
                     : ((low >> 4) & 0x0f0f0f0fU) | ((odd ? high >> 2 : high) & 0x30303030U);
        scaled<32>(code, both(s.pair[step >> 1], odd), out);
    }
};

// Q3_K: 32 bytes of hmask then 64 of two-bit codes a superblock (codes), twelve bytes of 6-bit
// scales (high) and an FP16 d (scales). Block 4h + j of 32 values has bits 2j of bytes 32h .. + 31
// and bit 4h + j of the hmask bytes, and is less 4.
struct Q3K : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Quarters;
    static constexpr bool kAhead      = true;
    static constexpr PlaneBytes kPlanes{96, 12, 2};

    struct Head {
        unsigned low[2], high, d; // the half's scales: their low four bits, their high two
    };

    struct Scales {
        unsigned pair[2];
    };

    struct Run {
        unsigned low, high;
    };

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        const int nibble = 4 * (c >> 1);
        return {{plane_load<unsigned>(a.high, block, 12) >> nibble,
                 plane_load<unsigned>(a.high, block, 12, 4) >> nibble},
                plane_load<unsigned>(a.high, block, 12, 8) >> nibble,
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    // Weights of at most 32 d 4.
    __device__ __forceinline__ static float largest(const Head& h) {
        return 2.0F * fabsf(half_value(h.d));
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        const float d = half_value(h.d) * by;
        // The scale of block j: byte 2j + c % 2 of the half's eight.
        const auto of = [&](int j) {
            const int at      = 8 * (2 * (j & 1) + (c & 1));
            const unsigned lo = (h.low[j >> 1] >> at) & 15U;
            const unsigned hi = (h.high >> (at + 2 * (j >> 1))) & 3U;
            return d * (static_cast<float>(lo | (hi << 4)) - 32.0F);
        };
        return {two_halves(of(0), of(1)), two_halves(of(2), of(3))};
    }

    // The hmask bit of block j of the half to bit j of every byte.
    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        const unsigned at = 16 * (c & 1) + 4 * u;
        return {plane_load<unsigned>(a.codes, block, 96, 32 + 32 * (c >> 1) + at),
                plane_load<unsigned>(a.codes, block, 96, at) >> (4 * (c >> 1))};
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int /*u*/,
                                                   int step, unsigned (&out)[2]) {
        const unsigned high = step < 2 ? r.high << (2 - step) : r.high >> (step - 2);
        scaled<4>(((r.low >> (2 * step)) & 0x03030303U) | (high & 0x04040404U),
                  both(s.pair[step >> 1], (step & 1) != 0), out);
    }
};

// Q2_K: 64 bytes of two-bit codes a superblock (codes, as Q3_K's), a byte of a scale (low nibble)
// and a min (high nibble) a 16 values (high), FP16 d and dmin (scales).
struct Q2K : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Quarters;
    static constexpr PlaneBytes kPlanes{64, 16, 4};

    struct Head {
        uint2 scale;
        unsigned d;
    };

    struct Scales {
        unsigned block[4]; // the scale, and two scales less the min
    };

    using Run = unsigned;

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<uint2>(a.high, block, 16, 8 * (c >> 1)),
                plane_load<unsigned>(a.scales, block, 4)};
    }

    // Weights of at most 15 d 3, and 15 dmin.
    __device__ __forceinline__ static float largest(const Head& h) {
        return fmaxf(fabsf(half_value(h.d & 0xffffU)), 0.25F * fabsf(half_value(h.d >> 16)));
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        const float d = half_value(h.d & 0xffffU) * by, dmin = -by * half_value(h.d >> 16);
        Scales out;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const unsigned w = (j < 2 ? h.scale.x : h.scale.y) >> (16 * (j & 1) + 8 * (c & 1));
            const float s    = d * static_cast<float>(w & 15U);
            out.block[j] = two_halves(s, fmaf(s, 2.0F, dmin * static_cast<float>((w >> 4) & 15U)));
        }
        return out;
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return plane_load<unsigned>(a.codes, block, 64, 32 * (c >> 1) + 16 * (c & 1) + 4 * u);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int /*u*/,
                                                   int step, unsigned (&out)[2]) {
        scaled_rest<2>((r >> (2 * step)) & 0x03030303U, s.block[step], out);
    }
};

// The FP16 d of a superblock's eight blocks of 32 values, where each has its own.
struct BlockScales {
    using Head = uint4;

    struct Scales {
        unsigned pair; // of blocks 2c and 2c + 1
    };

    __device__ __forceinline__ static float largest_d(const Head& h) {
        const unsigned w[4] = {h.x, h.y, h.z, h.w};
        float most          = 0.0F;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 d = __half22float2(half2_of(w[i] & 0x7fff7fffU));
            most           = fmaxf(most, fmaxf(d.x, d.y));
        }
        return most;
    }

    __device__ __forceinline__ static Scales pair_of(int c, const Head& h, float by) {
        const float2 d =
            __half22float2(half2_of(c > 1 ? (c == 3 ? h.w : h.z) : (c == 1 ? h.y : h.x)));
        return {two_halves(d.x * by, d.y * by)};
    }
};

// Q8_0 (q8_g32): 256 int8 codes a superblock (codes), an FP16 d a block (scales).
struct Q8 : NoTable, BlockScales {
    static constexpr WideOrder kOrder = WideOrder::Straight;
    static constexpr PlaneBytes kPlanes{256, 0, 16};

    using Run = uint4;

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return plane_load<uint4>(a.scales, block, 16);
    }

    __device__ __forceinline__ static float largest(const Head& h) { return 2.0F * largest_d(h); }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        return pair_of(c, h, by);
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return plane_load<uint4>(a.codes, block, 256, 64 * c + 16 * u);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned w = step == 0 ? r.x : step == 1 ? r.y : step == 2 ? r.z : r.w;
        scaled<128>(w ^ 0x80808080U, both(s.pair, u >= 2), out);
    }
};

// Q4_0: a block is 16 bytes of nibbles (codes: value j the low one of byte j, value 16 + j the
// high one) and an FP16 d (scales). A value is a nibble less 8.
struct Q40 : NoTable, BlockScales {
    static constexpr WideOrder kOrder = WideOrder::Nibbles;
    static constexpr PlaneBytes kPlanes{128, 0, 16};

    using Run = uint2;

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return plane_load<uint4>(a.scales, block, 16);
    }

    __device__ __forceinline__ static float largest(const Head& h) { return 0.125F * largest_d(h); }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        return pair_of(c, h, by);
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return plane_load<uint2>(a.codes, block, 128, 32 * c + 8 * u);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned w = (step & 1) != 0 ? r.y : r.x;
        scaled<8>((step < 2 ? w : w >> 4) & 0x0f0f0f0fU, both(s.pair, u >= 2), out);
    }
};

// PRMT whole: a selector's top bit copies the byte's sign over the byte. __byte_perm masks it off.
__device__ __forceinline__ unsigned byte_or_sign(unsigned a, unsigned b, unsigned selectors) {
    unsigned picked;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(picked) : "r"(a), "r"(b), "r"(selectors));
    return picked;
}

// ggml's kvalues_iq4nl of the four nibbles of a halfword, plus 128. The table's first eight values
// are below zero and the rest above, so two permutes pick the size of either half, and the one the
// nibble's top bit is not of gives the sign of a size, zero.
__device__ __forceinline__ unsigned iq4nl_codes(unsigned nibbles) {
    const unsigned below = byte_or_sign(0x4153687fU, 0x0a162331U, nibbles);
    const unsigned above = byte_or_sign(0x26190d01U, 0x71594535U, nibbles ^ 0x88888888U);
    return 0x80808080U + above - below;
}

__device__ __forceinline__ unsigned halfword(const uint2& run, int step) {
    const unsigned w = step < 2 ? run.x : run.y;
    return (step & 1) != 0 ? w >> 16 : w;
}

// IQ4_NL: Q4_0's blocks, a nibble the index of its value.
struct Iq4Nl : Q40 {
    static constexpr WideOrder kOrder = WideOrder::Pairs;

    __device__ __forceinline__ static float largest(const Head& h) { return 2.0F * largest_d(h); }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        scaled<128>(iq4nl_codes(halfword(r, step)), both(s.pair, u >= 2), out);
    }
};

// IQ4_XS: IQ4_NL's codes, the low four bits of a superblock's eight scales (high), its FP16 d under
// the scales' two high bits (scales).
struct Iq4Xs : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Pairs;
    static constexpr PlaneBytes kPlanes{128, 4, 4};

    struct Head {
        unsigned low, d;
    };

    using Scales = BlockScales::Scales;
    using Run    = uint2;

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<unsigned>(a.high, block, 4), plane_load<unsigned>(a.scales, block, 4)};
    }

    // Weights of at most 32 d 127.
    __device__ __forceinline__ static float largest(const Head& h) {
        return 64.0F * fabsf(half_value(h.d & 0xffffU));
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        const float d      = half_value(h.d & 0xffffU) * by;
        const unsigned low = h.low >> (8 * c), high = h.d >> (16 + 4 * c);
        const auto of = [&](int g) {
            return d *
                   (static_cast<float>(((low >> (4 * g)) & 15U) | (((high >> (2 * g)) & 3U) << 4)) -
                    32.0F);
        };
        return {two_halves(of(0), of(1))};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return plane_load<uint2>(a.codes, block, 128, 32 * c + 8 * u);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        scaled<128>(iq4nl_codes(halfword(r, step)), both(s.pair, u >= 2), out);
    }
};

// A grid codec's four magnitudes are a word of its table, bytes of 1 .. 127, their signs a bit a
// value: plus 128, as code_pairs takes them.
template <class Codec, int Words>
struct Grid {
    static constexpr WideOrder kOrder = WideOrder::Straight;
    static constexpr int kTable       = 4 * Words;
    static constexpr bool kAhead      = true;

    __device__ __forceinline__ static void tables(int thread) {
        auto* const to = reinterpret_cast<std::uint32_t*>(wide_smem + kWideOutputBytes);
        for (int i = thread; i < Words; i += kWideThreads) to[i] = Codec::grid(i);
    }

    // Bit 0 of byte i: bit i of the four.
    __device__ __forceinline__ static unsigned sign_bytes(unsigned signs) {
        return ((signs & 0xfU) * 0x00204081U) & 0x01010101U;
    }

    // -x is ~x + 1, and a byte that is not zero carries nothing into the next.
    __device__ __forceinline__ static unsigned with_signs(unsigned magnitudes, unsigned signs) {
        const unsigned minus = sign_bytes(signs);
        return (magnitudes ^ (minus * 0xffU) ^ 0x80808080U) + minus;
    }

    // Of odd magnitudes -x is x ^ 0xfe.
    __device__ __forceinline__ static unsigned odd_with_signs(unsigned magnitudes, unsigned signs) {
        return magnitudes ^ (sign_bytes(signs) * 0xfeU) ^ 0x80808080U;
    }
};

// IQ3_XXS: a superblock's 64 indices into ggml's iq3xxs_grid (codes); a word a 32-value block of
// four groups of seven signs under the block's 4-bit ls (high); an FP16 d (scales). A group has
// eight values, the eighth sign makes its minus signs even. A value is d (2 ls + 1) / 4 times its
// magnitude.
struct Iq3Xxs : Grid<Iq3Xxs, 256> {
    static constexpr PlaneBytes kPlanes{64, 32, 2};

    struct Head {
        uint2 blocks; // the words of blocks 2c and 2c + 1
        unsigned d;
    };

    struct Scales {
        unsigned pair, signs[2]; // of the two blocks
    };

    using Run = unsigned;

    __device__ __forceinline__ static std::uint32_t grid(int i) { return ggml_iq::kIq3xxsGrid[i]; }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<uint2>(a.high, block, 32, 8 * c),
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    // Weights of at most 31 / 4 d 62.
    __device__ __forceinline__ static float largest(const Head& h) {
        return 8.0F * fabsf(half_value(h.d));
    }

    // A bit a value of a block's word.
    __device__ __forceinline__ static unsigned all_signs(unsigned word) {
        const unsigned seven = (word & 0x7fU) | ((word << 1) & 0x7f00U) |
                               ((word << 2) & 0x7f0000U) | ((word << 3) & 0x7f000000U);
        unsigned odd = seven ^ (seven >> 4);
        odd ^= odd >> 2;
        odd ^= odd >> 1;
        return seven | ((odd & 0x01010101U) << 7);
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        const float d  = 0.25F * half_value(h.d) * by;
        const float2 s = two_bytes((h.blocks.x >> 27) | ((h.blocks.y >> 27) << 8) | 0x0101U, false);
        return {two_halves(d * s.x, d * s.y), {all_signs(h.blocks.x), all_signs(h.blocks.y)}};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return plane_load<unsigned>(a.codes, block, 64, 16 * c + 4 * u);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned at    = (step == 0 ? r << 2 : r >> (8 * step - 2)) & 0x3fcU;
        const unsigned signs = s.signs[u >> 1] >> (16 * (u & 1) + 4 * step);
        scaled<128>(with_signs(table_word(at), signs), both(s.pair, u >= 2), out);
    }
};

// IQ3_S: 104 bytes a superblock (codes): the low bytes of its 64 indices into ggml's iq3s_grid,
// whose magnitudes are odd, eight bytes of the indices' ninth bits, 32 of signs; a word of eight
// 4-bit ls (high); an FP16 d (scales). A value is d (2 ls + 1) times its magnitude.
struct Iq3S : Grid<Iq3S, 512> {
    static constexpr PlaneBytes kPlanes{104, 4, 2};

    struct Head {
        unsigned ls, ninth, d;
    };

    struct Scales {
        unsigned pair, ninth; // of blocks 2c and 2c + 1
    };

    struct Run {
        unsigned low, signs;
    };

    __device__ __forceinline__ static std::uint32_t grid(int i) { return ggml_iq::kIq3sGrid[i]; }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<unsigned>(a.high, block, 4),
                plane_load<std::uint16_t>(a.codes, block, 104, 64 + 2 * c),
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    // Weights of at most 31 d 15.
    __device__ __forceinline__ static float largest(const Head& h) {
        return 8.0F * fabsf(half_value(h.d));
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        const float d     = half_value(h.d) * by;
        const unsigned ls = h.ls >> (8 * c);
        const float2 s    = two_bytes(((ls << 1) & 0x1eU) | ((ls << 5) & 0x1e00U) | 0x0101U, false);
        return {two_halves(d * s.x, d * s.y), h.ninth};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return {plane_load<unsigned>(a.codes, block, 104, 16 * c + 4 * u),
                plane_load<std::uint16_t>(a.codes, block, 104, 72 + 8 * c + 2 * u)};
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned at = ((step == 0 ? r.low << 2 : r.low >> (8 * step - 2)) & 0x3fcU) |
                            (((s.ninth >> (4 * u + step)) & 1U) << 10);
        scaled<128>(odd_with_signs(table_word(at), r.signs >> (4 * step)), both(s.pair, u >= 2),
                    out);
    }
};

} // namespace ninferno::ops::detail::generic::wide
