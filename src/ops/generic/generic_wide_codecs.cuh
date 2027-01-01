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
//   kAllRuns       whether the body of the kernel's loop holds a superblock's four runs at 64
//                  columns and fewer too, as timed (generic_wide.cuh, kPairsOfRuns);
//   kOneRun        a 32-column tile keeps one run of activations (generic_wide.cuh, kHeld);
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

#include "ops/common/fp8_e4m3.cuh"
#include "ops/common/native_nvfp4.h"
#include "ops/generic/generic_gemm.cuh"
#include "ops/generic/generic_ring_e4m3.cuh"
#include "ops/generic/generic_wide_shape.h"
#include "ops/generic/ggml_iq_tables.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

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

struct PlaneBytes {
    unsigned codes, high, scales;
};

struct NoTable {
    static constexpr bool kOneRun     = false;
    static constexpr int kTable    = 0;
    static constexpr bool kAhead   = false;
    static constexpr bool kAllRuns = true;
    static constexpr bool kShort   = false; // ShortRows
    static constexpr bool kRowNumbers = false; // Nvfp4

    __device__ __forceinline__ static void tables(int /*thread*/) {}
};

// Q4_K, Q5_K: a superblock of 16 bytes of head (d, dmin, eight 6-bit scales and mins), Q5_K's 32
// bytes of fifth bits, 128 bytes of nibbles. A lane's two blocks are the nibbles of 32 bytes.
template <int Bits>
struct Q45K : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Halves;
    static constexpr bool kAhead      = true;
    static constexpr bool kAllRuns    = Bits == 5;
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
    static constexpr bool kAllRuns    = false;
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

// Codec C of weights whose rows end inside a superblock, at a whole quarter of it (K of gpt-oss,
// 2880). A superblock's number counts quarters, for a row may begin at any, and has kTail where it
// is a row's last. What the row lacks of that one has scales of zero, and its codes are read from
// the quarter the row has: no byte past the row.
template <class C>
struct ShortRows : C {
    static constexpr bool kShort    = true;
    static constexpr unsigned kTail = 0x80000000U;
    static_assert(C::kPlanes.scales == 16 && C::kPlanes.high == 0 && C::kTable == 0);

    using Head = typename C::Head;
    using Run  = typename C::Run;

    template <class Args>
    __device__ __forceinline__ static int quarters(const Args& a, unsigned block) {
        return (block & kTail) != 0U ? a.k / kWideQuarterK % 4 : 4;
    }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int /*c*/, unsigned block) {
        const int have = quarters(a, block);
        unsigned v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v[i] = plane_load<unsigned>(a.scales, (block & ~kTail) + min(i, have - 1), 4);
            if (i >= have) v[i] = 0U;
        }
        return make_uint4(v[0], v[1], v[2], v[3]);
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        const unsigned quarter = (block & ~kTail) + (c < quarters(a, block) ? c : 0);
        return plane_load<Run>(a.codes, quarter, C::kPlanes.codes / 4, C::kPlanes.codes / 16 * u);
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
    static constexpr bool kAllRuns    = false;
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

// A grid codec's four magnitudes are two FP16 pairs of its table, and a sign flips the top bit of
// the scaled value: nothing is converted, and FP16 rounds either sign alike. The table takes twice
// the shared memory of ggml's words of four bytes.
template <class Codec, int Entries>
struct Grid {
    static constexpr bool kOneRun     = false;
    static constexpr WideOrder kOrder = WideOrder::Straight;
    static constexpr int kTable       = 8 * Entries;
    static constexpr bool kAhead      = true;
    static constexpr bool kShort      = false;
    static constexpr bool kAllRuns    = true;
    static constexpr bool kRowNumbers = false;

    __device__ __forceinline__ static void tables(int thread) {
        auto* const to = reinterpret_cast<uint2*>(wide_smem + kWideOutputBytes);
        for (int i = thread; i < Entries; i += kWideThreads) {
            __half2 pair[2];
            code_pairs<0>(Codec::grid(i), pair);
            to[i] = make_uint2(bits_of(pair[0]), bits_of(pair[1]));
        }
    }

    // The signs of sixteen values, a bit each, so that those of values 2p and 2p + 1 lie at bits
    // 2p and 2p + 16: a shift puts both on the signs of an FP16 pair.
    __device__ __forceinline__ static unsigned sign_pairs(unsigned signs) {
        return (signs & 0xffffU) | ((signs << 15) & 0xffff0000U);
    }

    // The four weights of `step` from the table's entry at byte `at`.
    __device__ __forceinline__ static void signed_weights(unsigned at, unsigned pairs_of_signs,
                                                          __half2 scale, int step,
                                                          unsigned (&out)[2]) {
        const uint2 pairs = shared_load<uint2>(kWideOutputBytes + at);
        out[0]            = bits_of(__hmul2(half2_of(pairs.x), scale)) ^
                 ((pairs_of_signs << (15 - 4 * step)) & 0x80008000U);
        out[1] = bits_of(__hmul2(half2_of(pairs.y), scale)) ^
                 ((pairs_of_signs << (13 - 4 * step)) & 0x80008000U);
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
        const unsigned at = (step == 0 ? r << 3 : r >> (8 * step - 3)) & 0x7f8U;
        signed_weights(at, sign_pairs(s.signs[u >> 1] >> (16 * (u & 1))), both(s.pair, u >= 2),
                       step, out);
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
        // The run's ninth bits, a byte each; then the indices of two steps, a halfword each.
        const unsigned ninth = (((s.ninth >> (4 * u)) & 15U) * 0x00204081U) & 0x01010101U;
        const unsigned two   = __byte_perm(r.low, ninth, step < 2 ? 0x5140U : 0x7362U) << 3;
        signed_weights((step & 1) != 0 ? two >> 16 : two & 0xffffU, sign_pairs(r.signs),
                       both(s.pair, u >= 2), step, out);
    }
};

// The signs of sixteen values, a bit each, whose seven-bit halves lie in bits 0 .. 6 and 8 .. 14:
// an eighth sign makes its group's minus signs even.
__device__ __forceinline__ unsigned with_eighth_signs(unsigned seven) {
    unsigned odd = seven ^ (seven >> 4);
    odd ^= odd >> 2;
    odd ^= odd >> 1;
    return seven | ((odd & 0x0101U) << 7);
}

// IQ2_XXS: a 32-value block is four indices into ggml's iq2xxs_grid, eight magnitudes each, then a
// word as IQ3_XXS's, signs under ls (codes); an FP16 d (scales). A value is d (2 ls + 1) / 8 times
// its magnitude. An entry of the table is half an entry of the grid, here as below.
struct Iq2Xxs : Grid<Iq2Xxs, 512> {
    static constexpr bool kOneRun = true;
    static constexpr PlaneBytes kPlanes{64, 0, 2};

    struct Head {
        uint4 blocks; // the indices and the word of block 2c, then of 2c + 1
        unsigned d;
    };

    struct Scales {
        unsigned pair, indices[2], signs[2]; // of the two blocks
    };

    using Run = unsigned; // nothing: the head has the codes

    __device__ __forceinline__ static std::uint32_t grid(int i) { return ggml_iq::kIq2xxsGrid[i]; }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<uint4>(a.codes, block, 64, 16 * c),
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    // Weights of at most 31 / 8 d 43.
    __device__ __forceinline__ static float largest(const Head& h) {
        return 4.0F * fabsf(half_value(h.d));
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        const float d  = 0.125F * half_value(h.d) * by;
        const float2 s = two_bytes((h.blocks.y >> 27) | ((h.blocks.w >> 27) << 8) | 0x0101U, false);
        return {two_halves(d * s.x, d * s.y),
                {h.blocks.x, h.blocks.z},
                {Iq3Xxs::all_signs(h.blocks.y), Iq3Xxs::all_signs(h.blocks.w)}};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& /*a*/, int /*c*/, unsigned /*block*/,
                                              int /*u*/, const Run& /*before*/) {
        return 0U;
    }

    __device__ __forceinline__ static void weights(const Run& /*r*/, const Scales& s, int u,
                                                   int step, unsigned (&out)[2]) {
        const unsigned index = (s.indices[u >> 1] >> (8 * (2 * (u & 1) + (step >> 1)))) & 255U;
        signed_weights(16U * index + 8U * (step & 1), sign_pairs(s.signs[u >> 1] >> (16 * (u & 1))),
                       both(s.pair, u >= 2), step, out);
    }
};

// What IQ2_XS and IQ2_S share: a 4-bit ls a run of 16 values, eight bytes a superblock (high), and
// an FP16 d (scales). A value is d (2 ls + 1) / 8 times its magnitude.
template <class Codec, int Entries>
struct RunScales : Grid<Codec, Entries> {
    static constexpr bool kOneRun = true;
    struct Scales {
        unsigned pair[2], more; // of runs 0 and 1, 2 and 3; what else the head has
    };

    // Weights of at most 31 / 8 d 43.
    template <class Head>
    __device__ __forceinline__ static float largest(const Head& h) {
        return 4.0F * fabsf(half_value(h.d));
    }

    __device__ __forceinline__ static Scales run_scales(unsigned ls, unsigned half, float by,
                                                        unsigned more) {
        const float d        = 0.125F * half_value(half) * by;
        const unsigned bytes = ((ls << 1) & 0x1eU) | ((ls << 5) & 0x1e00U) |
                               ((ls << 9) & 0x1e0000U) | ((ls << 13) & 0x1e000000U) | 0x01010101U;
        const float2 low = two_bytes(bytes, false), high = two_bytes(bytes, true);
        return {{two_halves(d * low.x, d * low.y), two_halves(d * high.x, d * high.y)}, more};
    }

    __device__ __forceinline__ static __half2 scale_of(const Scales& s, int u) {
        return both(s.pair[u >> 1], (u & 1) != 0);
    }
};

// IQ2_XS: a superblock's 32 halfwords (codes), eight values each: nine bits of an index into ggml's
// iq2xs_grid under seven signs.
struct Iq2Xs : RunScales<Iq2Xs, 1024> {
    static constexpr PlaneBytes kPlanes{64, 8, 2};

    struct Head {
        unsigned ls, d;
    };

    struct Run {
        unsigned two, signs; // its two halfwords; sign_pairs of its values
    };

    __device__ __forceinline__ static std::uint32_t grid(int i) { return ggml_iq::kIq2xsGrid[i]; }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<std::uint16_t>(a.high, block, 8, 2 * c),
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        return run_scales(h.ls, h.d, by, 0U);
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        const unsigned two = plane_load<unsigned>(a.codes, block, 64, 16 * c + 4 * u);
        return {two, sign_pairs(with_eighth_signs(((two >> 9) & 0x7fU) | ((two >> 17) & 0x7f00U)))};
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned index = (r.two >> (16 * (step >> 1))) & 0x1ffU;
        signed_weights(16U * index + 8U * (step & 1), r.signs, scale_of(s, u), step, out);
    }
};

// IQ2_S: 72 bytes a superblock (codes): the low bytes of its 32 indices into ggml's iq2s_grid,
// eight values each, 32 bytes of signs, a bit a value, and eight bytes of the indices' bits 8
// and 9.
struct Iq2S : RunScales<Iq2S, 2048> {
    static constexpr PlaneBytes kPlanes{72, 8, 2};

    struct Head {
        unsigned ls, high, d;
    };

    struct Run {
        unsigned low, signs;
    };

    __device__ __forceinline__ static std::uint32_t grid(int i) { return ggml_iq::kIq2sGrid[i]; }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<std::uint16_t>(a.high, block, 8, 2 * c),
                plane_load<std::uint16_t>(a.codes, block, 72, 64 + 2 * c),
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        return run_scales(h.ls, h.d, by, h.high);
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return {plane_load<std::uint16_t>(a.codes, block, 72, 8 * c + 2 * u),
                plane_load<std::uint16_t>(a.codes, block, 72, 32 + 8 * c + 2 * u)};
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const int group = step >> 1;
        const unsigned index =
            ((r.low >> (8 * group)) & 255U) | (((s.more >> (4 * u + 2 * group)) & 3U) << 8);
        signed_weights(16U * index + 8U * (step & 1), sign_pairs(r.signs), scale_of(s, u), step,
                       out);
    }
};

// What IQ1_S and IQ1_M share: a value is d (2 ls + 1) (g + delta), g of -1, 0 or 1 from ggml's
// iq1s_grid and delta +- 1 / 8. So under one scale and one delta there are three values. They are
// scaled once, and the table's entry holds the byte permutes that pick among them: a grid entry's
// eight values are four selectors of sixteen bits.
template <class Codec>
struct Ternary : Grid<Codec, 2048> {
    // Codes 0 and 1 in `low`, 2 in `high`'s lower half.
    struct Values {
        unsigned low, high;
    };

    __device__ __forceinline__ static void tables(int thread) {
        auto* const to = reinterpret_cast<uint2*>(wide_smem + kWideOutputBytes);
        for (int i = thread; i < 2048; i += kWideThreads) {
            const unsigned grid = ggml_iq::kIq1sGrid[i]; // a nibble a code
            // A code c is the bytes 2c and 2c + 1.
            const auto selectors = [](unsigned four) {
                const unsigned bytes = (four & 0xfU) | ((four & 0xf0U) << 4) |
                                       ((four & 0xf00U) << 8) | ((four & 0xf000U) << 12);
                return bytes * 0x22U + 0x10101010U;
            };
            to[i] = make_uint2(selectors(grid & 0xffffU), selectors(grid >> 16));
        }
    }

    // `unit` is an eighth of the scale.
    __device__ __forceinline__ static Values values(float unit, bool minus) {
        const float delta = minus ? -unit : unit;
        return {two_halves(delta - 8.0F * unit, delta), two_halves(delta + 8.0F * unit, 0.0F)};
    }

    // Weights of at most 15 * 9 / 8 d.
    template <class Head>
    __device__ __forceinline__ static float largest(const Head& h) {
        return 0.265625F * fabsf(half_value(h.d));
    }

    __device__ __forceinline__ static void pick(unsigned index, int step, const Values& v,
                                                unsigned (&out)[2]) {
        const unsigned two = shared_load<unsigned>(kWideOutputBytes + 8U * index + 4U * (step & 1));
        out[0]             = __byte_perm(v.low, v.high, two);
        out[1]             = __byte_perm(v.low, v.high, two >> 16);
    }
};

// IQ1_S: the low bytes of a superblock's 32 indices, eight values each (codes), a halfword a
// 32-value block: three more bits of each of its four indices, ls in bits 12 .. 14, the delta's
// sign in bit 15 (high); an FP16 d (scales).
struct Iq1S : Ternary<Iq1S> {
    static constexpr PlaneBytes kPlanes{32, 16, 2};

    struct Head {
        uint2 low;      // the indices of blocks 2c and 2c + 1
        unsigned words; // their halfwords
        unsigned d;
    };

    struct Scales {
        Values block[2];
        uint2 low;
        unsigned words;
    };

    using Run = unsigned; // nothing: the head has the codes

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        return {plane_load<uint2>(a.codes, block, 32, 8 * c),
                plane_load<unsigned>(a.high, block, 16, 4 * c),
                plane_load<std::uint16_t>(a.scales, block, 2)};
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        const float d = 0.125F * half_value(h.d) * by;
        const float2 s =
            two_bytes(((h.words >> 11) & 0xeU) | ((h.words >> 19) & 0xe00U) | 0x0101U, false);
        return {{values(d * s.x, (h.words & 0x8000U) != 0U),
                 values(d * s.y, (h.words & 0x80000000U) != 0U)},
                h.low,
                h.words};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& /*a*/, int /*c*/, unsigned /*block*/,
                                              int /*u*/, const Run& /*before*/) {
        return 0U;
    }

    __device__ __forceinline__ static void weights(const Run& /*r*/, const Scales& s, int u,
                                                   int step, unsigned (&out)[2]) {
        const int group     = 2 * (u & 1) + (step >> 1);
        const unsigned low  = ((u < 2 ? s.low.x : s.low.y) >> (8 * group)) & 255U;
        const unsigned high = (s.words >> (16 * (u >> 1) + 3 * group)) & 7U;
        pick(low | (high << 8), step, s.block[u >> 1], out);
    }
};

// IQ1_M: the indices' low bytes as IQ1_S's (codes); a nibble an index: three more bits and its
// delta's sign (high, 16 bytes a superblock); four halfwords: a 3-bit ls a 16 values in their bits
// 0 .. 11, and an FP16 d in their top nibbles (scales).
struct Iq1M : Ternary<Iq1M> {
    static constexpr PlaneBytes kPlanes{32, 16, 8};

    struct Head {
        uint2 low;
        unsigned nibbles; // of the quarter's eight indices
        unsigned ls, d;
    };

    struct Scales {
        Values run[4]; // for a delta of + 1 / 8
        uint2 low;
        unsigned nibbles;
    };

    using Run = unsigned; // nothing: the head has the codes

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        const auto w = plane_load<uint2>(a.scales, block, 8);
        return {plane_load<uint2>(a.codes, block, 32, 8 * c),
                plane_load<unsigned>(a.high, block, 16, 4 * c),
                ((c < 2 ? w.x : w.y) >> (16 * (c & 1))) & 0xfffU,
                ((w.x >> 12) & 0xfU) | ((w.x >> 24) & 0xf0U) | ((w.y >> 4) & 0xf00U) |
                    ((w.y >> 16) & 0xf000U)};
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        const float d        = 0.125F * half_value(h.d) * by;
        const unsigned bytes = ((h.ls << 1) & 0xeU) | ((h.ls << 6) & 0xe00U) |
                               ((h.ls << 11) & 0xe0000U) | ((h.ls << 16) & 0xe000000U) |
                               0x01010101U;
        const float2 a = two_bytes(bytes, false), b = two_bytes(bytes, true);
        return {{values(d * a.x, false), values(d * a.y, false), values(d * b.x, false),
                 values(d * b.y, false)},
                h.low,
                h.nibbles};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& /*a*/, int /*c*/, unsigned /*block*/,
                                              int /*u*/, const Run& /*before*/) {
        return 0U;
    }

    // Under a delta of - 1 / 8 a code c has the value of 2 - c, negated.
    __device__ __forceinline__ static void weights(const Run& /*r*/, const Scales& s, int u,
                                                   int step, unsigned (&out)[2]) {
        const int group       = 2 * (u & 1) + (step >> 1);
        const unsigned low    = ((u < 2 ? s.low.x : s.low.y) >> (8 * group)) & 255U;
        const unsigned nibble = s.nibbles >> (16 * (u >> 1) + 4 * group);
        const unsigned two    = shared_load<unsigned>(
            kWideOutputBytes + 8U * (low | ((nibble & 7U) << 8)) + 4U * (step & 1));
        const bool minus    = (nibble & 8U) != 0U;
        const unsigned mine = minus ? 0x64646464U - two : two, sign = minus ? 0x80008000U : 0U;
        out[0] = __byte_perm(s.run[u].low, s.run[u].high, mine) ^ sign;
        out[1] = __byte_perm(s.run[u].low, s.run[u].high, mine >> 16) ^ sign;
    }
};

// The published int4 weights of AWQ, GPTQ and compressed-tensors: 128 bytes of codes a superblock,
// two consecutive values a byte (codes), a zero point (high, a byte under 128) and an FP16 scale
// (scales) a group of Group values. A value is its group's scale times the code less the zero. A
// byte's second value keeps its bits where they lie, sixteenfold, and has a scale and a zero of its
// own.
template <int Group>
struct U4Zp : NoTable {
    static_assert(Group == 32 || Group == 64 || Group == 128);
    static constexpr WideOrder kOrder = WideOrder::Straight;
    static constexpr PlaneBytes kPlanes{128, 256 / Group, 512 / Group};
    static constexpr int kGroups = Group == 32 ? 2 : 1; // of a lane

    struct Head {
        unsigned scale, zero; // of the lane's groups
    };

    struct Scales {
        unsigned less[kGroups], scale[kGroups]; // of a byte's two values
    };

    using Run = uint2;

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        if constexpr (Group == 32) {
            return {plane_load<unsigned>(a.scales, block, kPlanes.scales, 4 * c),
                    plane_load<std::uint16_t>(a.high, block, kPlanes.high, 2 * c)};
        } else {
            const int g = Group == 64 ? c : c >> 1;
            return {plane_load<std::uint16_t>(a.scales, block, kPlanes.scales, 2 * g),
                    plane_load<std::uint8_t>(a.high, block, kPlanes.high, g)};
        }
    }

    // A weight is at most its scale times 15 or the zero. The four lanes of a row hold its groups.
    __device__ __forceinline__ static float largest(const Head& h) {
        const float2 zero = two_bytes(h.zero, false);
        float most        = fabsf(half_value(h.scale & 0xffffU)) * fmaxf(zero.x, 15.0F);
        if constexpr (kGroups == 2) {
            most = fmaxf(most, fabsf(half_value(h.scale >> 16)) * fmaxf(zero.y, 15.0F));
        }
        most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
        most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
        return 0.015625F * most;
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        const float2 zero = two_bytes(h.zero, false);
        Scales out;
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const float z = g == 0 ? zero.x : zero.y;
            const float s = half_value((h.scale >> (16 * g)) & 0xffffU) * by;
            out.less[g]   = two_halves(-1024.0F - z, -1024.0F - 16.0F * z);
            out.scale[g]  = two_halves(s, 0.0625F * s);
        }
        return out;
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        return plane_load<uint2>(a.codes, block, 128, 32 * c + 8 * u);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const int g      = kGroups == 2 ? u >> 1 : 0;
        const unsigned w = step < 2 ? r.x : r.y;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            // 1024 and the byte's low four bits, 1024 and its high ones.
            const unsigned two =
                __byte_perm(w, 0x64646464U, 0x4040U + 0x101U * (2 * (step & 1) + i)) & 0xfff0ff0fU;
            out[i] =
                bits_of(__hmul2(__hadd2(half2_of(two), half2_of(s.less[g])), half2_of(s.scale[g])));
        }
    }
};

// NVFP4: 128 bytes of E2M1 codes a superblock, two consecutive values a byte (codes), an E4M3 scale
// a 16 values (scales), a group's word of a lane's four runs where nvfp4_scale_offset has it, and a
// divisor a row. Its scales lie by the row, so a superblock's number keeps the row apart
// (kRowNumbers): the row times kNumbers, and the superblock of the row, or its quarter if Short.
// Short: of rows that end inside a superblock, as ShortRows.
// Paired: two neighbouring runs fit together below 96 columns. Their code bytes use the
// native E2M1 instruction or one table of FP16 pairs, one entry per thread.
template <bool Short, bool Paired = false>
struct Nvfp4 : NoTable {
    using AsShort                     = Nvfp4<true>;
    static constexpr WideOrder kOrder = WideOrder::Straight;
    static constexpr PlaneBytes kPlanes{128, 0, 16};
    static constexpr bool kShort       = Short;
    static constexpr bool kRowNumbers  = true;
    static constexpr unsigned kNumbers = 4096;
    static constexpr unsigned kTail    = 0x80000000U;

    struct Head {
        unsigned scales;
        float unit; // of the row
    };

    struct Scales {
        unsigned pair[2]; // of runs 0 and 1, 2 and 3
    };

    using Run                   = std::conditional_t<Paired, uint4, uint2>;
    static constexpr int kTable = Paired && !kNativeNvfp4 ? 256 * sizeof(unsigned) : 0;

    __device__ __forceinline__ static void tables(int thread) {
        static_assert(kWideThreads == 256);
        auto* const to = reinterpret_cast<unsigned*>(wide_smem + kWideOutputBytes);
        to[thread]     = bits_of(e2m1x2_to_half2(thread));
    }

    template <class Args>
    __device__ __forceinline__ static int quarters(const Args& a, unsigned block) {
        return Short && (block & kTail) != 0U ? a.k / kWideQuarterK % 4 : 4;
    }

    __device__ __forceinline__ static unsigned row_of(unsigned block) {
        return (block & ~kTail) / kNumbers;
    }

    __device__ __forceinline__ static unsigned quarter_of(unsigned block) {
        return block % kNumbers * (Short ? 1U : 4U);
    }

    template <class Args>
    __device__ __forceinline__ static const std::uint8_t* codes_at(const Args& a, unsigned block) {
        return a.codes + static_cast<std::size_t>(row_of(block)) * static_cast<unsigned>(a.k / 2) +
               quarter_of(block) * (kPlanes.codes / 4);
    }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int c, unsigned block) {
        const int row  = static_cast<int>(row_of(block));
        const int have = quarters(a, block);
        const int at   = 4 * (static_cast<int>(quarter_of(block)) + (c < have ? c : 0));
        const unsigned scales =
            *reinterpret_cast<const unsigned*>(a.scales + nvfp4_scale_offset(a, row, at));
        return {c < have ? scales : 0U, Nvfp4Decoder::row_scale(a, row)};
    }

    __device__ __forceinline__ static float scale_value(unsigned scales, int u) {
        if constexpr (!Paired) {
            const unsigned byte = (scales >> (8 * u)) & 255U;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
            return e4m3_scale(byte);
#else
            return e4m3_value(byte);
#endif
        }
        const unsigned word = scales >> (16 * (u >> 1));
        __half2 h           = e4m3x2_to_half2(word);
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 890
        // The bit conversion widens a reserved code to +/-480. Restore NaN in that half.
        const unsigned codes = __byte_perm(word, 0U, 0x1404U) & 0x7f007f00U;
        const unsigned bad   = (codes + 0x01000100U) & 0x80008000U;
        h                    = half2_of(bits_of(h) | (bad - (bad >> 6)));
#endif
        return u & 1 ? __high2float(h) : __low2float(h);
    }

    // Weights of at most 6 scales. The four lanes of a row hold a quarter of its scales each.
    __device__ __forceinline__ static float largest(const Head& h) {
        float most = 0.0F;
#pragma unroll
        for (int u = 0; u < 4; ++u) most = fmaxf(most, scale_value(h.scales, u));
        most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 1));
        most = fmaxf(most, __shfl_xor_sync(0xffffffffU, most, 2));
        return 0.125F * most * fabsf(h.unit);
    }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& h, float by) {
        const float unit = h.unit * by;
        return {{two_halves(scale_value(h.scales, 0) * unit, scale_value(h.scales, 1) * unit),
                 two_halves(scale_value(h.scales, 2) * unit, scale_value(h.scales, 3) * unit)}};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& before) {
        const unsigned quarter = c < quarters(a, block) ? c : 0;
        if constexpr (Paired) {
            if (u & 1) return make_uint4(before.z, before.w, 0U, 0U);
        }
        return *reinterpret_cast<const Run*>(codes_at(a, block) + quarter * 32 + 8 * u);
    }

    // The high bytes of a halfword's four values in FP16, whose low bytes are zeros: one permute
    // picks among 0, 0.5, 1, 1.5, 2, 3, 4 and 6, another among their negatives, a third between
    // the two by the nibble's top bit.
    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int u, int step,
                                                   unsigned (&out)[2]) {
        const unsigned nibbles = halfword(make_uint2(r.x, r.y), step);
        if constexpr (Paired) {
            const auto one = [](unsigned byte) {
                if constexpr (kNativeNvfp4) return e2m1x2_to_half2(byte);
                const auto* const table =
                    reinterpret_cast<const unsigned*>(wide_smem + kWideOutputBytes);
                return half2_of(table[byte & 255U]);
            };
            const __half2 by = both(s.pair[u >> 1], (u & 1) != 0);
            out[0]           = bits_of(__hmul2(one(nibbles), by));
            out[1]           = bits_of(__hmul2(one(nibbles >> 8), by));
            return;
        }
        const unsigned pick    = nibbles & 0x7777U;
        const unsigned high    = __byte_perm(__byte_perm(0x3e3c3800U, 0x46444240U, pick),
                                             __byte_perm(0xbebcb880U, 0xc6c4c2c0U, pick),
                                             ((nibbles & 0x8888U) >> 1) | 0x3210U);
        const __half2 scale    = both(s.pair[u >> 1], (u & 1) != 0);
        out[0]                 = bits_of(__hmul2(half2_of(__byte_perm(high, 0U, 0x1404U)), scale));
        out[1]                 = bits_of(__hmul2(half2_of(__byte_perm(high, 0U, 0x3424U)), scale));
    }
};

// BF16 values, 512 bytes a superblock (codes), and one FP32, the largest magnitude of the matrix
// (scales). In the unit it gives, an FP16 holds a value's eight significant bits down to 2^-19 of
// the largest. Numbers of a superblock and Short as in Nvfp4.
template <bool Short>
struct Bf16 : NoTable {
    using AsShort                     = Bf16<true>;
    static constexpr WideOrder kOrder = WideOrder::Lines;
    static constexpr PlaneBytes kPlanes{512, 0, 0};
    static constexpr bool kShort       = Short;
    static constexpr bool kRowNumbers  = true;
    static constexpr unsigned kNumbers = 4096;
    static constexpr unsigned kTail    = 0x80000000U;

    struct Head {
        float peak;
    };

    struct Scales {
        float by;
    };

    struct Run {
        uint4 first, second;
    };

    template <class Args>
    __device__ __forceinline__ static const std::uint8_t* codes_at(const Args& a, unsigned block) {
        const unsigned number = block & ~kTail;
        return a.codes +
               static_cast<std::size_t>(number / kNumbers) * static_cast<unsigned>(a.k * 2) +
               number % kNumbers * (Short ? kPlanes.codes / 4 : kPlanes.codes);
    }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int /*c*/, unsigned /*block*/) {
        return {*reinterpret_cast<const float*>(a.scales)};
    }

    __device__ __forceinline__ static float largest(const Head& h) { return h.peak / 64.0F; }

    __device__ __forceinline__ static Scales scales(int /*c*/, const Head& /*h*/, float by) {
        return {by};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        const bool has = !Short || (block & kTail) == 0U || u < a.k / kWideQuarterK % 4;
        const auto* from =
            reinterpret_cast<const uint4*>(codes_at(a, block) + (has ? u : 0) * 128 + 32 * c);
        Run r{from[0], from[1]};
        if (!has) r.first = r.second = make_uint4(0U, 0U, 0U, 0U);
        return r;
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int /*u*/,
                                                   int step, unsigned (&out)[2]) {
        const uint4& v      = step < 2 ? r.first : r.second;
        const unsigned w[2] = {(step & 1) != 0 ? v.z : v.x, (step & 1) != 0 ? v.w : v.y};
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            out[i] = two_halves(__uint_as_float(w[i] << 16) * s.by,
                                __uint_as_float(w[i] & 0xffff0000U) * s.by);
        }
    }
};

// FP8 (E4M3): 256 codes a superblock (codes) and FP32 or BF16 multipliers (scales), one a row or
// one a block of 128 rows by 128 values (Of). A code's seven low bits, a place down in an FP16's
// high byte, are its value over 256, the subnormal ones too. Numbers of a superblock and Short as
// in Nvfp4.
enum class Fp8Scale : std::uint8_t { RowBf16, RowF32, Block128 };

template <Fp8Scale Of, bool Short>
struct Fp8 : NoTable {
    static constexpr WideOrder kOrder = WideOrder::Straight;
    static constexpr PlaneBytes kPlanes{256, 0, 0};
    static constexpr bool kShort       = Short;
    static constexpr bool kRowNumbers  = true;
    static constexpr unsigned kNumbers = 4096;
    static constexpr unsigned kTail    = 0x80000000U;

    using AsShort = Fp8<Of, true>;
    using Head    = float2; // of values 0 .. 127 and 128 .. 255
    using Run     = uint4;

    struct Scales {
        unsigned twice;
    };

    template <class Args>
    __device__ __forceinline__ static const std::uint8_t* codes_at(const Args& a, unsigned block) {
        const unsigned number = block & ~kTail;
        return a.codes + static_cast<std::size_t>(number / kNumbers) * static_cast<unsigned>(a.k) +
               number % kNumbers * (Short ? kPlanes.codes / 4 : kPlanes.codes);
    }

    template <class Args>
    __device__ __forceinline__ static Head head(const Args& a, int /*c*/, unsigned block) {
        const unsigned number = block & ~kTail, row = number / kNumbers;
        if constexpr (Of == Fp8Scale::Block128) {
            const int column         = static_cast<int>(number % kNumbers);
            const int at             = Short ? column / 2 : 2 * column;
            const auto* const scales = reinterpret_cast<const float*>(a.scales) +
                                       static_cast<std::int64_t>(row >> 7) * a.scale_tiles;
            return make_float2(scales[at], scales[min(at + 1, a.scale_tiles - 1)]);
        } else {
            const float scale =
                Of == Fp8Scale::RowF32
                    ? reinterpret_cast<const float*>(a.scales)[row]
                    : __uint_as_float(static_cast<unsigned>(
                                          reinterpret_cast<const std::uint16_t*>(a.scales)[row])
                                      << 16);
            return make_float2(scale, scale);
        }
    }

    // A weight is at most 448 scales.
    __device__ __forceinline__ static float largest(const Head& h) {
        return 7.0F * fmaxf(fabsf(h.x), fabsf(h.y));
    }

    __device__ __forceinline__ static Scales scales(int c, const Head& h, float by) {
        const float scale = (c > 1 ? h.y : h.x) * (256.0F * by);
        return {two_halves(scale, scale)};
    }

    template <class Args>
    __device__ __forceinline__ static Run run(const Args& a, int c, unsigned block, int u,
                                              const Run& /*before*/) {
        const bool has = !Short || (block & kTail) == 0U || c < a.k / kWideQuarterK % 4;
        const Run r =
            *reinterpret_cast<const uint4*>(codes_at(a, block) + (has ? c : 0) * 64 + 16 * u);
        return has ? r : make_uint4(0U, 0U, 0U, 0U);
    }

    __device__ __forceinline__ static void weights(const Run& r, const Scales& s, int /*u*/,
                                                   int step, unsigned (&out)[2]) {
        const unsigned w = step == 0 ? r.x : step == 1 ? r.y : step == 2 ? r.z : r.w;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned high = __byte_perm(w, 0U, i == 0 ? 0x1404U : 0x3424U);
            const unsigned half = ((high >> 1) & 0x3f803f80U) | (high & 0x80008000U);
            out[i]              = bits_of(__hmul2(half2_of(half), half2_of(s.twice)));
        }
    }
};

using Fp8RowBf16  = Fp8<Fp8Scale::RowBf16, false>;
using Fp8RowF32   = Fp8<Fp8Scale::RowF32, false>;
using Fp8Block128 = Fp8<Fp8Scale::Block128, false>;

} // namespace ninferno::ops::detail::generic::wide
