#pragma once

// The activation of the int8 ring tile (generic_ring.cuh): its codes, their layout, and the
// launches that quantize it before the tile. (A tile of a few tokens quantizes its own, OwnBlock
// there: the same bytes.)
//
//   int8 (RingTile::planes 1): a scale a block of 32 values, codes rint(x 127 / amax).
//   16 bits (planes 2): a scale a superblock of 256 values and two int8 columns a token, the bytes
//       of q = rint(x 32639 / amax) = 256 h + l, both signed. A value is off by 1 / 65278 of its
//       superblock's largest at most, half a BF16 unit of the values down to 1 / 128 of it. The
//       tile adds the superblocks up as integers, in a unit it takes from the token's scales
//       (ExactSums).
//
// A code is the low bits of fma(x, inverse, 1.5 x 2^23), whose last place is one: a single rounding
// to the nearest even, the host's std::fma to the bit.

#include "ops/generic/generic_ring_shape.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::ring {

// The call's scratch: the quantized activation (of a tile that quantizes its own none), `columns`
// int8 columns (RingTile; a token's planes side by side), and the sums the CTAs leave one another.
//   codes   [columns, K] int8. A column's 256 values of a superblock are 16 chunks of 16 bytes,
//           chunk 4j + c the eight values of the first block of pair j (the codec's kPair) that
//           lane column c takes (its kOrder), then of its second: the two words of an int8 MMA's B
//           operand.
//   scales  FP32. int8: [K / 32, columns]. 16 bits: [K / 256, columns / 2], a token's amax / 32639
//           of the superblock; a NaN where it holds an infinity or a NaN.
//   sums    BF16 [K / 256, columns, 2, mins], of the codec's groups with a min (kMins a
//           superblock, 8 or 16), each in two parts; null for none. int8: the scale times the sum
//           of the codes as a BF16, then what that rounding left (sum_parts). 16 bits: the sum of
//           the codes in multiples of 64, then what is left, both exact.
//   parts   [ctas, rows / 16, columns / 8, 32] four words: what a CTA leaves of the tile its share
//           begins in.
struct Activation {
    std::uint8_t* codes = nullptr;
    float* scales       = nullptr;
    std::uint16_t* sums = nullptr;
    uint4* parts        = nullptr;
};

// How a codec takes its activation: kPair, kOrder and kMins (generic_ring_codecs.cuh).
struct ActivationLayout {
    int pair, order, mins;
};

// A word of a part that has not come. No sum is left as it (generic_ring.cuh leave_words).
inline constexpr unsigned kMissing = 0xffffffffU;
// A NaN of a superblock that is not finite, above every scale as bits.
inline constexpr unsigned kNotFinite = 0x7fffffffU;

__device__ __forceinline__ uint4 missing_words() {
    return make_uint4(kMissing, kMissing, kMissing, kMissing);
}

__device__ __forceinline__ void wait_for_producer() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void release_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" :::);
#endif
}

inline constexpr float kRound        = 12582912.0F; // 1.5 x 2^23
inline constexpr unsigned kRoundBits = 0x4B400000U;

__device__ __forceinline__ unsigned code_bits(float x, float inverse) {
    return __float_as_uint(__fmaf_rn(x, inverse, kRound));
}

// Byte `at` of four words, as a word.
__device__ __forceinline__ unsigned bytes_of(const unsigned (&w)[4], unsigned at) {
    const unsigned two = at | ((at + 4U) << 4);
    return __byte_perm(__byte_perm(w[0], w[1], two), __byte_perm(w[2], w[3], two), 0x5410);
}

// The sum of a word's four signed bytes.
__device__ __forceinline__ int byte_sum(unsigned word) {
    int sum;
    asm("dp4a.s32.s32 %0, %1, %2, %3;\n" : "=r"(sum) : "r"(word), "r"(0x01010101U), "r"(0));
    return sum;
}

// BF16 bits of v, rounded; of an integer of eight bits at most, exact.
__device__ __forceinline__ std::uint16_t bf16_bits(float v) {
    const __nv_bfloat16 rounded = __float2bfloat16_rn(v);
    return *reinterpret_cast<const std::uint16_t*>(&rounded);
}

__device__ __forceinline__ std::uint16_t bf16_bits(int v) {
    return static_cast<std::uint16_t>(__float_as_uint(static_cast<float>(v)) >> 16);
}

// v in two BF16: v rounded, then what the rounding left, itself rounded. Sixteen bits of v, where
// one BF16 keeps eight: the min term of a K-quant is two to three times its output (a group's min
// is its smallest weight, half the group's range), so one BF16 a sum costs 0.3 % of the output and
// two 0.0005 %.
struct SumParts {
    std::uint16_t first, rest;
};

// The product and the remainder are rounded each by itself, never fused into one FMA: the launch,
// the tile that quantizes its own activation and the host's reference write the same bytes.
__device__ __forceinline__ SumParts sum_parts(float scale, int sum) {
    const float v             = __fmul_rn(scale, static_cast<float>(sum));
    const __nv_bfloat16 first = __float2bfloat16_rn(v);
    return {*reinterpret_cast<const std::uint16_t*>(&first),
            bf16_bits(__fsub_rn(v, __bfloat162float(first)))};
}

// The 32 BF16 values of block b of a token, in FP32.
__device__ __forceinline__ void load_block(const __nv_bfloat16* token, int b, uint4 (&x)[4]) {
    const auto* from = reinterpret_cast<const uint4*>(token) + b * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = from[i];
}

__device__ __forceinline__ void values_of(const uint4 (&x)[4], float (&v)[32]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned u[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j]     = __uint_as_float(u[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000U);
        }
    }
}

// Where block b of a stage lies in a column's 16 chunks for a codec of that kPair: in chunks
// `chunk` + c, a lane column c each, the first or the second eight bytes. And the two words lane
// column c multiplies of its eight words of codes (the codec's kOrder).
struct BlockPlace {
    int chunk, second;
};

__device__ __forceinline__ BlockPlace place_of(int pair, int b) {
    return pair == 1 ? BlockPlace{(b >> 1) * 4, b & 1}
                     : BlockPlace{((b >> 2) * 2 + (b & 1)) * 4, (b >> 1) & 1};
}

__device__ __forceinline__ uint2 lane_words(const unsigned (&w)[8], int order, int c) {
    return order == 1 ? make_uint2(w[2 * c], w[2 * c + 1]) : make_uint2(w[c], w[4 + c]);
}

// Hands the sums of a block's codes, of its first and of its last sixteen, to put(group, sum) as
// the groups with a min of block b of a superblock: one of eight, or two of sixteen.
template <class Put>
__device__ __forceinline__ void group_sums(const int (&halves)[2], int b, int mins,
                                           const Put& put) {
    if (mins == 8) {
        put(b, halves[0] + halves[1]);
    } else if (mins == 16) {
        put(2 * b, halves[0]);
        put(2 * b + 1, halves[1]);
    }
}

// A block of 32 values in int8: its codes, four a word, its scale, the sums of its first and of its
// last sixteen codes.
struct QuantizedBlock {
    unsigned words[8];
    float scale;
    int halves[2];
};

__device__ __forceinline__ QuantizedBlock quantize_block(const uint4 (&x)[4]) {
    float v[32], amax = 0.0F;
    values_of(x, v);
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float inverse = amax > 0.0F ? 127.0F / amax : 0.0F;
    QuantizedBlock out{.scale = amax / 127.0F, .halves = {}};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        unsigned total = 0;
#pragma unroll
        for (int i = 4 * half; i < 4 * half + 4; ++i) {
            unsigned q[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                q[j] = code_bits(v[4 * i + j], inverse);
                total += q[j];
            }
            out.words[i] = bytes_of(q, 0);
        }
        out.halves[half] = static_cast<int>(total - 16U * kRoundBits);
    }
    return out;
}

// int8: a thread quantizes one 32-value block of a token, and the grid's threads set the `parts`
// parts missing. (Both quantizers are templates so that every file may include them.)
template <int Threads = kRingQuantizeThreads>
__global__ __launch_bounds__(Threads) void ring_quantize_kernel(const __nv_bfloat16* x, int ldx,
                                                                int k, int tokens, int columns,
                                                                ActivationLayout layout,
                                                                Activation out, int parts) {
    wait_for_producer();
    release_dependents();
    const int task = static_cast<int>(blockIdx.x) * Threads + threadIdx.x;
    for (int i = task; i < parts; i += gridDim.x * Threads) out.parts[i] = missing_words();
    const int blocks = k / 32;
    if (task >= blocks * tokens) return;
    const int token = task / blocks, b = task - token * blocks;
    uint4 in[4];
    load_block(x + static_cast<std::size_t>(token) * ldx, b, in);
    const QuantizedBlock q = quantize_block(in);
    const int stage = b >> 3, block = b & 7;
    const BlockPlace at = place_of(layout.pair, block);
    std::uint8_t* to    = out.codes + static_cast<std::size_t>(token) * k + stage * kRingStageK +
                       at.chunk * 16 + at.second * 8;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        *reinterpret_cast<uint2*>(to + 16 * c) = lane_words(q.words, layout.order, c);
    }
    out.scales[static_cast<std::size_t>(b) * columns + token] = q.scale;
    group_sums(q.halves, block, layout.mins, [&](int group, int sum) {
        auto* of = out.sums + (static_cast<std::size_t>(stage) * columns + token) * 2 * layout.mins;
        const SumParts parts    = sum_parts(q.scale, sum);
        of[group]               = parts.first;
        of[layout.mins + group] = parts.rest;
    });
}

// 16 bits: the same, with a scale a superblock, on whose largest value its eight threads agree.
// Magnitudes are compared as bits: infinities and NaNs come last. The threads of a pair of blocks
// exchange words, so that each writes whole chunks.
template <int Threads = kRingQuantizeThreads>
__global__ __launch_bounds__(Threads) void ring_quantize_exact_kernel(const __nv_bfloat16* x,
                                                                      int ldx, int k, int tokens,
                                                                      int columns,
                                                                      ActivationLayout layout,
                                                                      Activation out, int parts) {
    wait_for_producer();
    release_dependents();
    const int task = static_cast<int>(blockIdx.x) * Threads + threadIdx.x, blocks = k / 32;
    // The threads past the last block quantize zeros and write nothing.
    const bool own  = task < blocks * tokens;
    const int token = own ? task / blocks : 0, b = own ? task - token * blocks : 0;
    uint4 in[4] = {};
    if (own) load_block(x + static_cast<std::size_t>(token) * ldx, b, in);
    for (int i = task; i < parts; i += gridDim.x * Threads) out.parts[i] = missing_words();
    float v[32];
    values_of(in, v);
    unsigned largest = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) largest = max(largest, __float_as_uint(v[i]) & 0x7fffffffU);
#pragma unroll
    for (int d = 1; d < 8; d *= 2) largest = max(largest, __shfl_xor_sync(0xffffffffU, largest, d));
    // A superblock below 2^-110 is zeros: 32639 / amax stays finite and amax / 32639 normal.
    const bool finite = largest < 0x7f800000U, zeros = !finite || largest < 0x08800000U;
    const float amax    = __uint_as_float(largest);
    const float inverse = zeros ? 0.0F : 32639.0F / amax;
    const int stage = b >> 3, block = b & 7;
    if (own && block == 0) {
        out.scales[static_cast<std::size_t>(stage) * (columns / 2) + token] =
            !finite ? __uint_as_float(kNotFinite)
            : zeros ? 0.0F
                    : amax / 32639.0F;
    }
    // The high byte of a code is its second once half a low byte is added.
    unsigned words[2][8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned low[4], high[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            low[j]  = code_bits(v[4 * i + j], inverse);
            high[j] = low[j] + 128U;
        }
        words[0][i] = bytes_of(high, 1);
        words[1][i] = bytes_of(low, 0);
    }
    const BlockPlace at = place_of(layout.pair, block);
#pragma unroll
    for (int plane = 0; plane < 2; ++plane) {
        const int column = 2 * token + plane;
        // The first block's thread takes chunks 0 and 1 of the pair's four, the second's 2 and 3.
        auto* to = reinterpret_cast<uint4*>(out.codes + static_cast<std::size_t>(column) * k +
                                            stage * kRingStageK) +
                   at.chunk + 2 * at.second;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint2 low  = lane_words(words[plane], layout.order, i);
            const uint2 high = lane_words(words[plane], layout.order, i + 2);
            const uint2 mine = at.second != 0 ? high : low, other = at.second != 0 ? low : high;
            const uint2 got   = make_uint2(__shfl_xor_sync(0xffffffffU, other.x, layout.pair),
                                           __shfl_xor_sync(0xffffffffU, other.y, layout.pair));
            const uint2 first = at.second != 0 ? got : mine, second = at.second != 0 ? mine : got;
            if (own) to[i] = make_uint4(first.x, first.y, second.x, second.y);
        }
        int halves[2] = {0, 0};
#pragma unroll
        for (int i = 0; i < 8; ++i) halves[i >> 2] += byte_sum(words[plane][i]);
        group_sums(halves, block, layout.mins, [&](int group, int sum) {
            if (!own) return;
            auto* of =
                out.sums + (static_cast<std::size_t>(stage) * columns + column) * 2 * layout.mins;
            const int rest          = ((sum + 32) & 63) - 32;
            of[group]               = bf16_bits(sum - rest);
            of[layout.mins + group] = bf16_bits(rest);
        });
    }
}

} // namespace ninferno::ops::detail::generic::ring
