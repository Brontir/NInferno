#pragma once

// The activation of the int8 ring tile (generic_ring.cuh): its codes, their layout, and the
// launches that quantize it before a tile that does not itself (ring_direct; OwnBlock there: the
// same bytes).
//
//   int8 (RingTile::planes 1): a scale a block of 32 values, codes rint(x 127 / amax).
//   16 bits (planes 2): a scale S a superblock of 256 values and two int8 columns a token, the
//       bytes of q = rint(x / S) = 256 h + l, both signed. S is a whole number of 2^-24, the least
//       that keeps |q| to 32639, so the tile adds the superblocks up as integers (ExactSums). A
//       value is off by 1 / 65278 of its superblock's largest at most, half a BF16 unit of the
//       values down to 1 / 128 of it, or by 2^-25.
//
// A code is the low bits of fma(x, inverse, 1.5 x 2^23), whose last place is one: a single rounding
// to the nearest even, the host's std::fma to the bit.

#include "ops/generic/generic_ring_shape.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <climits>
#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::ring {

// The call's scratch: the quantized activation (of a tile that quantizes its own none), `columns`
// int8 columns (RingTile; a token's planes side by side), and the sums the CTAs leave one another.
//   codes   [columns, K] int8. A column's 256 values of a superblock are 16 chunks of 16 bytes,
//           chunk 4j + c the eight values of the first block of pair j (the codec's kPair) that
//           lane column c takes (its kOrder), then of its second: the two words of an int8 MMA's B
//           operand.
//   scales  int8: FP32 [K / 32, columns]. 16 bits: int32 [K / 256, columns / 2] (WideBlock).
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

// The 32 BF16 values of block b of a token, and values in FP32.
__device__ __forceinline__ void load_block(const __nv_bfloat16* token, int b, uint4 (&x)[4]) {
    const auto* from = reinterpret_cast<const uint4*>(token) + b * 4;
#pragma unroll
    for (int i = 0; i < 4; ++i) x[i] = from[i];
}

template <int Fours>
__device__ __forceinline__ void values_of(const uint4 (&x)[Fours], float (&v)[8 * Fours]) {
#pragma unroll
    for (int i = 0; i < Fours; ++i) {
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

// A block of 32 values in 16 bits, or half or a quarter: its codes 256 h + l as the bytes h and l
// of two columns, the sums of each over sixteen values, and its superblock's scale, of which
// kScalePlace is one; negative for a superblock with a value of kValueLimit or more, an infinity or
// a NaN.
template <int Values>
struct WideBlock {
    unsigned words[2][Values / 4];
    int sums[2][(Values + 15) / 16];
    int scale;
};

inline constexpr float kScalePlace = 0x1p-24F;
inline constexpr float kValueLimit = 4.0e6F; // a scale is below 2^31 places

// The larger magnitude; a NaN if either is.
__device__ __forceinline__ float larger_magnitude(float a, float b) {
#if __CUDA_ARCH__ >= 800
    float m;
    asm("max.NaN.f32 %0, %1, %2;\n" : "=f"(m) : "f"(a), "f"(fabsf(b)));
    return m;
#else // compiled, never run: ring_refusal admits no call before sm_80
    const float y = fabsf(b);
    return y > a || y != y ? y : a;
#endif
}

// Of the calling thread's values. The threads of a superblock are the lanes from a multiple of
// their number on.
template <int Values>
__device__ __forceinline__ WideBlock<Values> quantize_wide_block(const uint4 (&x)[Values / 8]) {
    float v[Values], amax = 0.0F;
    values_of(x, v);
    if constexpr (Values == 8) {
        // The entire warp contributes. Absolute BF16 bits sort by magnitude,
        // with NaNs above infinity. Both select the sentinel scale below.
        unsigned peak[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) peak[i] = __float_as_uint(v[i]) & 0x7fffffffU;
#pragma unroll
        for (int step = 4; step; step /= 2) {
#pragma unroll
            for (int i = 0; i < step; ++i) peak[i] = max(peak[i], peak[i + step]);
        }
#if __CUDA_ARCH__ >= 800
        amax = __uint_as_float(__reduce_max_sync(0xffffffffU, peak[0]));
#else
        for (int step = 1; step < 32; step *= 2)
            peak[0] = max(peak[0], __shfl_xor_sync(0xffffffffU, peak[0], step));
        amax = __uint_as_float(peak[0]);
#endif
    } else {
#pragma unroll
        for (int i = 0; i < Values; ++i) amax = larger_magnitude(amax, v[i]);
#pragma unroll
        for (int d = 1; d < kRingStageK / Values; d *= 2) {
            amax = larger_magnitude(amax, __shfl_xor_sync(0xffffffffU, amax, d));
        }
    }
    // The least whole number of places that holds amax in 32639 steps, or the next.
    WideBlock<Values> out{.sums = {}};
    const bool finite = amax < kValueLimit;
    out.scale = finite ? static_cast<int>(amax * (1.0F / kScalePlace / 32639.0F)) + 1 : INT_MIN;
    const float inverse = finite ? 1.0F / kScalePlace / static_cast<float>(out.scale) : 0.0F;
    // Half a low byte more in the constant rounds the high byte; the low one gets it back.
    const auto code = [&](int i) {
        return __float_as_uint(__fmaf_rn(v[i], inverse, kRound + 128.0F));
    };
#pragma unroll
    for (int i = 0; i < Values / 4; ++i) {
        const unsigned first = __byte_perm(code(4 * i), code(4 * i + 1), 0x5410);
        const unsigned last  = __byte_perm(code(4 * i + 2), code(4 * i + 3), 0x5410);
        out.words[0][i]      = __byte_perm(first, last, 0x7531);
        out.words[1][i]      = __byte_perm(first, last, 0x6420) ^ 0x80808080U;
#pragma unroll
        for (int plane = 0; plane < 2; ++plane) {
            out.sums[plane][i / 4] += byte_sum(out.words[plane][i]);
        }
    }
    return out;
}

// The sum of a group's codes in a plane into the superblock's group sums `of`: a multiple of 64,
// and in the second `mins` what is left.
__device__ __forceinline__ void put_wide_sum(int group, int sum, int mins, std::uint16_t* of) {
    const int rest   = ((sum + 32) & 63) - 32;
    of[group]        = bf16_bits(sum - rest);
    of[mins + group] = bf16_bits(rest);
}

// A warp loads and quantizes a superblock. Each lane holds eight consecutive
// BF16 values. The absolute-value bit pattern of any NaN is larger than
// infinity. Both must produce the existing sentinel scale.
template <int Mins, int Threads = 4 * kRingQuantizeThreads>
__global__ __launch_bounds__(Threads) void ring_quantize_exact_kernel(const __nv_bfloat16* x,
                                                                      int ldx, int k, int tokens,
                                                                      int columns,
                                                                      ActivationLayout layout,
                                                                      Activation out, int parts) {
    wait_for_producer();
    release_dependents();
    constexpr unsigned mask = 0xffffffffU;
    const int s             = static_cast<int>(blockIdx.x) * (Threads / 32) + threadIdx.x / 32;
    const int stages        = k / kRingStageK;
    const bool own          = s < stages * tokens;
    const int token = s / stages, stage = s - token * stages;
    const int lane = threadIdx.x & 31, block = lane >> 2, sub = lane & 3;
    uint4 packet[1]{};
    if (own) {
        const auto y = ldx == k ? static_cast<std::size_t>(s) * kRingStageK
                                : static_cast<std::size_t>(token) * ldx + stage * kRingStageK;
        packet[0]    = reinterpret_cast<const uint4*>(x + y)[lane];
    }
    // Four threads per old thread: the original CTA count covers all
    // signal words at one per thread. An input warp is wholly live or idle.
    const std::size_t task = static_cast<std::size_t>(blockIdx.x) * Threads + threadIdx.x;
    if (task < static_cast<std::size_t>(parts)) out.parts[task] = missing_words();
    if (!own) return;
    const auto q = quantize_wide_block<8>(packet);
    // Only groups with 64 columns have more than one pass.
    constexpr int width = kRingMaxColumns / 2;
    const int each = columns / 2, pass = columns == kRingMaxColumns ? token / width : 0,
              mine = token - width * pass;
    const auto at  = static_cast<std::size_t>(pass) * stages + stage;
    if (lane == 0) out.scales[at * each + mine] = __int_as_float(q.scale);
    const auto where = place_of(layout.pair, block);
    const int col    = layout.order == 1 ? sub : (sub & 1) * 2 + (sub >> 1);
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        uint2 value = make_uint2(q.words[p][0], q.words[p][1]);
        if (layout.order != 1) {
            // Order zero pairs word j in the lower half with word 4+j.
            // Send only the word owned by the lane two rows away.
            const unsigned take = __shfl_xor_sync(mask, sub < 2 ? value.y : value.x, 2);
            if (sub < 2)
                value.y = take;
            else
                value.x = take;
        }
        auto* to = out.codes + static_cast<std::size_t>(2 * token + p) * k + stage * kRingStageK +
                   (where.chunk + col) * 16 + where.second * 8;
        *reinterpret_cast<uint2*>(to) = value;
        if constexpr (Mins != 0) {
            int sum = q.sums[p][0];
            sum += __shfl_xor_sync(mask, sum, 1);
            if (Mins == 8) sum += __shfl_xor_sync(mask, sum, 2);
            constexpr int stride = Mins == 8 ? 4 : 2;
            if (lane % stride == 0) {
                auto* of = out.sums + (at * columns + 2 * mine + p) * 2 * Mins;
                put_wide_sum(lane / stride, sum, Mins, of);
            }
        }
    }
}

// The tile's grid already needs one thread per four uint4 sentinels. With at
// least one sentinel per input value the activation occupies at most half
// those threads, even when four lanes quantize each block. Keep the same grid.
[[nodiscard]] constexpr bool packet_fits(int k, int tokens, int parts) {
    return static_cast<long long>(k) * tokens <= parts;
}

// One 16-byte input packet per lane. Two words per packet go to the
// existing MMA layout. For order zero the low and high words of a chunk
// come from different packets, so exchange them within the four lanes.
template <int Threads, bool Linear>
__global__ __launch_bounds__(Threads) void ring_packet_kernel(const __nv_bfloat16* x, int ldx,
                                                              int k, int tokens, int columns,
                                                              ActivationLayout layout,
                                                              Activation out, int parts) {
    wait_for_producer();
    release_dependents();
    const int threads = Linear ? static_cast<int>(blockDim.x) : Threads;
    const int task    = static_cast<int>(blockIdx.x) * threads + threadIdx.x;
    const int blocks  = k / 32;
    const int id = task / 4, lane = task % 4;
    const bool own  = id < blocks * tokens;
    const int token = id / blocks, b = id - token * blocks;
    uint4 packet[1]{};
    if (own) {
        const auto* src = x + (Linear ? static_cast<std::size_t>(id) * 32
                                      : static_cast<std::size_t>(token) * ldx + b * 32);
        packet[0]       = reinterpret_cast<const uint4*>(src)[lane];
    }
    for (int i = task; i < parts; i += gridDim.x * threads) out.parts[i] = missing_words();
    if (!own) return;

    // K is a multiple of 256. Every warp doing the exchange is complete.
    float v[8], magnitude[8];
    values_of(packet, v);
#pragma unroll
    for (int j = 0; j < 8; ++j) magnitude[j] = fabsf(v[j]);
#pragma unroll
    for (int step = 4; step; step /= 2) {
#pragma unroll
        for (int j = 0; j < step; ++j) { magnitude[j] = fmaxf(magnitude[j], magnitude[j + step]); }
    }
    float largest       = fmaxf(magnitude[0], 0.0F);
    largest             = fmaxf(largest, __shfl_xor_sync(0xffffffffU, largest, 1));
    largest             = fmaxf(largest, __shfl_xor_sync(0xffffffffU, largest, 2));
    const float inverse = largest > 0.0F ? 127.0F / largest : 0.0F;
    const float scale   = largest / 127.0F;
    unsigned words[2], sum = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        unsigned q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] = code_bits(v[4 * i + j], inverse);
            if constexpr (!Linear) sum += q[j];
        }
        words[i] = bytes_of(q, 0);
    }
    const int stage = b >> 3, block = b & 7;
    if constexpr (Linear) {
        // With consecutive rows, adjacent pairs and natural word order,
        // two consecutive blocks own one interleaved 64-byte strip.
        auto* to = out.codes + static_cast<std::size_t>(id >> 1) * 64 + (id & 1) * 8 + lane * 16;
        *reinterpret_cast<uint2*>(to) = make_uint2(words[0], words[1]);
        if (lane == 0) out.scales[static_cast<std::size_t>(b) * columns + token] = scale;
        return;
    }
    const BlockPlace at = place_of(layout.pair, block);
    auto* to            = out.codes + static_cast<std::size_t>(token) * k + stage * kRingStageK +
               at.chunk * 16 + at.second * 8 + lane * 16;
    uint2 value = make_uint2(words[0], words[1]);
    if (layout.order != 1) {
        const unsigned a  = __shfl_sync(0xffffffffU, words[0], lane / 2, 4);
        const unsigned b1 = __shfl_sync(0xffffffffU, words[1], lane / 2, 4);
        const unsigned c  = __shfl_sync(0xffffffffU, words[0], lane / 2 + 2, 4);
        const unsigned d  = __shfl_sync(0xffffffffU, words[1], lane / 2 + 2, 4);
        value             = (lane & 1) ? make_uint2(b1, d) : make_uint2(a, c);
    }
    *reinterpret_cast<uint2*>(to) = value;
    if (lane == 0) out.scales[static_cast<std::size_t>(b) * columns + token] = scale;
    if (layout.mins == 0) return;

    // As in quantize_block, the unsigned sum includes one rounding
    // constant per value. Remove sixteen from each half before group_sums.
    sum += __shfl_xor_sync(0xffffffffU, sum, 1);
    const unsigned other = __shfl_xor_sync(0xffffffffU, sum, 2);
    if (lane != 0) return;
    const int halves[2] = {static_cast<int>(sum - 16U * kRoundBits),
                           static_cast<int>(other - 16U * kRoundBits)};
    group_sums(halves, block, layout.mins, [&](int group, int total) {
        auto* of = out.sums + (static_cast<std::size_t>(stage) * columns + token) * 2 * layout.mins;
        const SumParts p        = sum_parts(scale, total);
        of[group]               = p.first;
        of[layout.mins + group] = p.rest;
    });
}

// Keep the PDL launch and the host-oracle test on the same grid.
struct Quantizer {
    decltype(&ring_quantize_kernel<>) kernel;
    int ctas, threads;
};

inline Quantizer quantizer(int planes, int ldx, int k, int tokens, int parts,
                           ActivationLayout layout, int sms) {
    constexpr int threads = kRingQuantizeThreads;
    const int ctas        = ring_quantizer_ctas(k, tokens, parts);
    if (planes != 1) {
        const auto kernel = layout.mins == 8    ? ring_quantize_exact_kernel<8>
                            : layout.mins == 16 ? ring_quantize_exact_kernel<16>
                                                : ring_quantize_exact_kernel<0>;
        return {kernel, ctas, 4 * threads};
    }
    // A block of four warps at a time. Spread the input over the SMs,
    // keeping the active input lanes in a single CTA per SM. A few
    // extra blocks may clear signals only. Twelve warps use at most
    // a quarter of the resident threads on the supported architectures.
    constexpr int unit = 128, limit = 3 * unit;
    const int lanes = k / 8 * tokens;
    if (ldx == k && layout.pair == 1 && layout.order == 1 && layout.mins == 0 &&
        lanes <= limit * sms) {
        const int wide = lanes <= unit * sms ? unit : (lanes <= 2 * unit * sms ? 2 * unit : limit);
        const int signals = (parts + 3) / 4;
        const int count   = lanes > signals ? lanes : signals;
        return {ring_packet_kernel<limit, true>, (count + wide - 1) / wide, wide};
    }
    // With exchange and sum work, keep the input within two small
    // blocks per SM, and within half the signal grid.
    if (lanes <= 2 * threads * sms && packet_fits(k, tokens, parts))
        return {ring_packet_kernel<threads, false>, ctas, threads};
    return {ring_quantize_kernel<>, ctas, threads};
}

} // namespace ninferno::ops::detail::generic::ring
