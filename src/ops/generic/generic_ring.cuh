#pragma once

// The int8 ring tile (Family::RingMma): block-quantized weights times int8 or 16-bit activations at
// the speculative-verify widths, 5 to 64 tokens (16-bit: to 32).
//
// At these widths a call takes as long as its weight takes to read: without its arithmetic the
// kernel runs no shorter (lab, RTX 3060 at eight tokens: 166.6 against 166.0 us). So the tile reads
// the weight once, in whole DRAM sectors, and keeps every SM reading to the end.
//   - The work is a row of units, a tile of weight rows by a pair of superblocks of K or by one,
//     and share i of g is units [i U / g, (i + 1) U / g) (ring_grid): a CTA each, as many an SM
//     as its share of the DRAM feeds (ring_running_ctas), all resident.
//   - A CTA's warps are two halves (RingTile). The two of a pair of superblocks add up in shared
//     memory at a tile's end.
//   - Shared memory is a ring of two slots. cp.async fills one with the raw weight blocks and the
//     quantized activation of the next unit while the MMAs run on the other, on across the tiles.
//   - The codes are decoded after ldmatrix, in registers (generic_ring_codecs.cuh): the weight
//     crosses shared memory once.
//
// Arithmetic. An int8 MMA gives a group's dot product exactly. What becomes of it is the sums'
// part:
//   FloatSums, int8 activations: FP32 adds it times the scales of the group and of the activation's
//     block. The mins of a K-quant are a second matrix product, the groups' negated mins times the
//     activation's group sums, on BF16 MMAs of 16 groups.
//   ExactSums, 16-bit activations, two int8 columns a token: a superblock's products add up to one
//     FP32 value, which is a function of its bytes alone, and the superblocks add up in fixed
//     point. So an output's bytes do not depend on the order of the additions, on where the CTAs'
//     shares cut a tile, on the call's width or on the board.
//
// A tile cut by the end of a share is finished by the CTA of the share it began in; the others
// leave their sums in global memory. A word of them is its own signal: the parts hold kMissing
// before the call, which no sum is left as, and the reader takes a word once it holds anything
// else. The reader adds them in K order, so the bytes do not depend on which came first, and it
// waits for CTAs of a smaller index alone, which started before it (ring_kernel).
//
// Who quantizes. A launch before the tile (generic_ring_quantize.cuh), which also sets the parts.
// Or, of eight int8 columns (ring_direct), the tile itself: each CTA the stages it multiplies, and
// the call is one launch. The codes are the same bytes. Its parts are the arena's signals
// (ArenaPage), which hold kMissing between calls: the reader sets back what it took.
//
// Launch order. The quantizer waits for the kernel that wrote x, then lets the tile start: the tile
// copies its first weights before it waits for the kernel ahead of it. It lets the next kernel
// start when its last unit is multiplied, which like every dependent waits for it before it reads
// or writes.
//
// Standalone but for CUDA's headers: the launch (generic_ring_launch.cuh) and the lab harness
// instantiate the same templates. `Args` is the call: the codec's a.codes, a.high, a.scales, a.k
// and a.row(r), and a.tokens, a.x, a.ldx and a.store(r, lane, sums), which writes one lane's
// outputs (generic_ring_launch.cuh CallArgs).

#include "ops/generic/generic_ring_codecs.cuh"
#include "ops/generic/generic_ring_quantize.cuh"
#include "ops/generic/generic_ring_shape.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail::generic::ring {

// c = a b over 32 values of K, and over 16. Not volatile: the compiler schedules them.
__device__ __forceinline__ void mma_s8_k32(int (&c)[4], const unsigned (&a)[4], unsigned b0,
                                           unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
        "{%10,%10,%10,%10};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_s8_k16(int (&c)[4], unsigned a0, unsigned a1, unsigned b) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5}, {%6}, "
        "{%7,%7,%7,%7};\n"
        : "=r"(c[0]), "=r"(c[1]), "=r"(c[2]), "=r"(c[3])
        : "r"(a0), "r"(a1), "r"(b), "r"(0));
}

// c += a b over 16 values of K.
__device__ __forceinline__ void mma_bf16_k16(float (&c)[4], const unsigned (&a)[4], unsigned b0,
                                             unsigned b1) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, "
        "{%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// Leaves four sums for another CTA at `p`, and reads what is there of them. Relaxed, not weak:
// ptxas takes weak memory for unchanged within a kernel and drops the loop that waits for them, asm
// volatile or not.
__device__ __forceinline__ void leave_words(uint4* p, uint4 words) {
    const auto sent = [](unsigned v) { return v == kMissing ? kMissing - 1U : v; }; // a NaN's
    asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1,%2,%3,%4};\n" ::"l"(p), "r"(sent(words.x)),
                 "r"(sent(words.y)), "r"(sent(words.z)), "r"(sent(words.w)));
}

__device__ __forceinline__ uint4 load_words(const uint4* p) {
    uint4 v;
    asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ bool any_missing(uint4 v) {
    return v.x == kMissing || v.y == kMissing || v.z == kMissing || v.w == kMissing;
}

template <class C>
[[nodiscard]] constexpr RingCodec shared_of() {
    return {C::kRow, C::kMins, C::kTable};
}

// The shared memory of a tile (ring_shared_bytes), in bytes from ring_smem: the codec's tables, a
// weight stage a slot and half, an activation stage a slot and superblock of the unit, the second
// half's sums, the tops of the tokens' scales.
template <class C, int Columns, int Rows, int Superblocks, int Planes>
struct TileMemory {
    static constexpr RingCodec kCodec  = shared_of<C>();
    static constexpr RingTile kTile    = {Columns, Rows, Superblocks, Planes};
    static constexpr int kHalfRows   = Rows * Superblocks / 2; // the weight rows a half multiplies
    static constexpr int kWeight     = kHalfRows * C::kRow;
    static constexpr int kActivation   = ring_activation_bytes(kCodec, kTile);
    static constexpr int kActivationAt = C::kTable + 4 * kWeight;
    static constexpr int kSumsAt       = kActivationAt + 2 * Superblocks * kActivation;
    static constexpr int kTopsAt       = kSumsAt + (Superblocks - 1) * 4 * Rows * Columns;
    static constexpr int kWarps        = kTile.threads() / 32;
    // Within an activation stage, past its codes.
    static constexpr int kScalesAt    = Columns * kRingStageK;
    static constexpr int kGroupSumsAt = kScalesAt + Columns * ring_scale_bytes(Planes);
    // The 16-byte copies of a stage's scales and of its group sums.
    static constexpr int kScaleCopies = Columns * ring_scale_bytes(Planes) / 16;
    static constexpr int kSumCopies   = Columns * ring_sum_bytes(kCodec) / 16;

    // A column's chunk of codes there: odd columns' swapped by four, two bank groups of the LDS.
    __device__ __forceinline__ static int chunk_at(int column, int chunk) {
        return column * kRingStageK + ((chunk ^ ((column & 1) << 2)) << 4);
    }

    static_assert(kWeight % 128 == 0 && C::kTable % 128 == 0,
                  "the chunks' swizzle is an XOR of the address");
    static_assert(kTopsAt + ring_tops_bytes(kTile) == ring_shared_bytes(kCodec, kTile));
};

// A stage of the half's in shared memory: its weight and its activation.
struct Stage {
    unsigned weight, activation;
};

// The int8 products of a stage, for the eight columns of each n: add(n, b, scales, d, e) gets the
// lane's dot products of rows q (0, 1) and q + 8 (2, 3) at columns 8n + 2c (0, 2) and 8n + 2c + 1
// over block b of the superblock, with the block's scales: d over all of its values, or d over the
// first sixteen and e over the rest where the codec's groups are sixteen.
template <class C, class M, class Add>
__device__ __forceinline__ void multiply(const Stage& at, const Lane& l, typename C::St& state,
                                         const Add& add) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned codes[2][4];
        typename C::Scale scales[2][2][2];
        C::pair(at.weight, M::kHalfRows, l, j, state, codes, scales);
        const int block = C::kPair == 1 ? 2 * j : 4 * (j >> 1) + (j & 1);
#pragma unroll
        for (int n = 0; n < M::kTile.columns / 8; ++n) {
            const uint4 b =
                shared_load<uint4>(at.activation + M::chunk_at(n * 8 + l.q, j * 4 + l.c));
            const unsigned v[2][2] = {{b.x, b.y}, {b.z, b.w}};
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                int d[4], e[4] = {};
                if constexpr (C::kGroup == 32) {
                    mma_s8_k32(d, codes[g], v[g][0], v[g][1]);
                } else {
                    mma_s8_k16(d, codes[g][0], codes[g][1], v[g][0]);
                    mma_s8_k16(e, codes[g][2], codes[g][3], v[g][1]);
                }
                add(n, block + g * C::kPair, scales[g], d, e);
            }
        }
    }
}

// A lane's sums of a tile, FP32: an int8 column a token.
template <class C, class M>
struct FloatSums {
    static constexpr int kTiles  = M::kTile.columns / 8;
    static constexpr int kTokens = 2 * kTiles; // of a lane

    // As `multiply` has them.
    float sum[kTiles][4] = {};

    // The unit of a group's codes in row i.
    __device__ __forceinline__ static float unit_of(const typename C::St& state, int i,
                                                    typename C::Scale scale) {
        if constexpr (std::is_same_v<typename C::Scale, int>) {
            return state.d[i] * static_cast<float>(scale);
        } else {
            return scale;
        }
    }

    __device__ __forceinline__ void add_superblock(const Stage& at, const Lane& l,
                                                   typename C::St& state) {
        multiply<C, M>(
            at, l, state,
            [&](int n, int block, const typename C::Scale(&scales)[2][2], const int (&d)[4],
                const int (&e)[4]) {
                const float2 xs =
                    shared_load<float2>(at.activation + M::kScalesAt +
                                        4 * (block * M::kTile.columns + n * 8 + 2 * l.c));
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float x = (i & 1) != 0 ? xs.y : xs.x;
                    const float w = unit_of(state, i >> 1, scales[0][i >> 1]);
                    if constexpr (C::kGroup == 32) {
                        sum[n][i] = fmaf(w * x, static_cast<float>(d[i]), sum[n][i]);
                    } else {
                        const float w1 = unit_of(state, i >> 1, scales[1][i >> 1]);
                        sum[n][i]      = fmaf(
                            x, fmaf(w1, static_cast<float>(e[i]), w * static_cast<float>(d[i])),
                            sum[n][i]);
                    }
                }
            });
        // The mins times the activation's group sums, a BF16 matrix product, then -dmin. Neither
        // operand may be rounded to a BF16's eight bits: a K-quant's min term is two to three
        // times its output. So the mins are the integers, and a sum comes in two BF16 (sum_parts):
        // an MMA takes eight groups' sums in both parts, or one part of sixteen groups'.
        if constexpr (C::kMins != 0) {
            constexpr int kNext    = C::kMins == 16 ? 4 : 0;
            const unsigned mins[4] = {C::whole_min2(state, 0, l.c), C::whole_min2(state, 1, l.c),
                                      C::whole_min2(state, 0, l.c + kNext),
                                      C::whole_min2(state, 1, l.c + kNext)};
#pragma unroll
            for (int n = 0; n < kTiles; ++n) {
                const unsigned b =
                    at.activation + M::kGroupSumsAt + (n * 8 + l.q) * 4 * C::kMins + 4 * l.c;
                float least[4] = {};
#pragma unroll
                for (int i = 0; i < C::kMins / 8; ++i) {
                    mma_bf16_k16(least, mins, shared_load<unsigned>(b + 32 * i),
                                 shared_load<unsigned>(b + 32 * i + 16));
                }
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    sum[n][i] = fmaf(state.dmin[i >> 1], least[i], sum[n][i]);
            }
        }
    }

    __device__ __forceinline__ void finish() {}

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int n = 0; n < kTiles; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0F;
    }

    // The sums of n as words for another thread, and another's added to them.
    __device__ __forceinline__ uint4 words(int n) const {
        return make_uint4(__float_as_uint(sum[n][0]), __float_as_uint(sum[n][1]),
                          __float_as_uint(sum[n][2]), __float_as_uint(sum[n][3]));
    }

    __device__ __forceinline__ void add_words(int n, uint4 w) {
        sum[n][0] += __uint_as_float(w.x);
        sum[n][1] += __uint_as_float(w.y);
        sum[n][2] += __uint_as_float(w.z);
        sum[n][3] += __uint_as_float(w.w);
    }

    // The lane's i-th token, and its output in row q + 8 half.
    __device__ __forceinline__ static int token(const Lane& l, int i) {
        return (i >> 1) * 8 + 2 * l.c + (i & 1);
    }

    __device__ __forceinline__ float value(const Lane&, int i, int half) const {
        return sum[i >> 1][2 * half + (i & 1)];
    }
};

// A lane's sums of a tile in fixed point: a token is two int8 columns, the bytes h and l of its
// codes 256 h + l.
//
// A superblock's dot product c is one FP32 value: the integer sums of its products, a group's
// scale in them, and one rounding of each step after them; where a group has a d of its own, FP32
// adds the blocks in K order. Its part of the output, c times the activation's scale, goes into two
// int32 words: whole units of the token (take_units, the power of two at its largest value) and the
// rest in 2^-22 of one. The words hold the sums exactly, 256 superblocks of them, while a
// superblock's weights are 8192 in the mean at most.
//
// Why two. One word would need the matrix's largest value to place its unit, and a large value in
// the matrix or in a token would take the small outputs' bits: over 39 matrices of Qwen 27B and
// Gemma 12B with activations of a run its part of the relative error is up to 2.4e-3, of the
// two words 1.9e-5, under the 7e-5 of the 16-bit codes.
template <class C, class M>
struct ExactSums {
    static constexpr int kTiles   = M::kTile.columns / 8;
    static constexpr int kTokens  = kTiles;     // of a lane
    static constexpr float kParts = 4194304.0F; // 2^22, of a unit
    static constexpr int kWarps   = M::kWarps;
    static constexpr int kShare   = kWarps > kTiles ? kWarps / kTiles : 1; // the warps of a four
    // A wider tile has no registers left to hold its units in.
    static constexpr bool kHeld = kTiles <= 5;

    // Rows q (0, 1) and q + 8 (2, 3) at token 4n + c: units, and the rest.
    int sum[kTiles][4] = {};
    float held[kHeld ? kTiles : 1] = {}; // token 4n + c's unit

    // The tokens' units: 2^15 times the power of two at the largest of a token's scales, all of
    // them read here. A warp takes four tokens, or a share of their superblocks where there are
    // warps enough, or several fours. Called beside the first stage's copies, which take as long to
    // come.
    __device__ __forceinline__ void take_units(const float* scales, int superblocks, int warp,
                                               int lane, int c) {
        const auto larger = [](uint4 a, uint4 b) { // as bits: no scale is negative, a NaN is last
            return make_uint4(max(a.x, b.x), max(a.y, b.y), max(a.z, b.z), max(a.w, b.w));
        };
#pragma unroll
        for (int i = 0; i < kTiles * kShare; i += kWarps) {
            const int four = (i + warp) / kShare;
            uint4 top      = {0, 0, 0, 0};
            if (four < kTiles) {
                const auto* from = reinterpret_cast<const uint4*>(scales) + four;
                for (int s = (warp % kShare) * 32 + lane; s < superblocks; s += kShare * 32) {
                    top = larger(top, from[static_cast<std::size_t>(s) * kTiles]);
                }
            }
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                top = larger(top, make_uint4(__shfl_xor_sync(0xffffffffU, top.x, d),
                                             __shfl_xor_sync(0xffffffffU, top.y, d),
                                             __shfl_xor_sync(0xffffffffU, top.z, d),
                                             __shfl_xor_sync(0xffffffffU, top.w, d)));
            }
            if (lane == 0 && four < kTiles) {
                *reinterpret_cast<uint4*>(ring_smem + M::kTopsAt + (i + warp) * 16) = top;
            }
        }
        __syncthreads();
        if constexpr (kHeld) {
#pragma unroll
            for (int n = 0; n < kTiles; ++n) held[n] = unit_of(n, c);
        }
    }

    // Token 4n + c's unit from the warps' tops. Of a token with an infinity or a NaN it is a NaN,
    // and so are the outputs.
    __device__ __forceinline__ static float unit_of(int n, int c) {
        unsigned top = 0;
#pragma unroll
        for (int i = 0; i < kShare; ++i) {
            top = max(top, shared_load<unsigned>(M::kTopsAt + (n * kShare + i) * 16 + 4 * c));
        }
        return __uint_as_float(top < kNotFinite ? min((top >> 23) + 15, 253U) << 23 : kNotFinite);
    }

    __device__ __forceinline__ float unit(int n, int c) const {
        if constexpr (kHeld) return held[n];
        return unit_of(n, c);
    }

    __device__ __forceinline__ void add_superblock(const Stage& at, const Lane& l,
                                                   typename C::St& state) {
        using Scale           = typename C::Scale;
        constexpr bool kOneD  = std::is_same_v<Scale, int>; // St::d, the scales integers
        int dot[kTiles][4]    = {};                         // of h (0, 2) and of l (1, 3)
        float dots[kTiles][2] = {};                         // of 256 h + l, where not kOneD
        multiply<C, M>(
            at, l, state,
            [&](int n, int, const Scale(&scales)[2][2], const int (&d)[4], const int (&e)[4]) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    if constexpr (!kOneD) {
                        dots[n][i] =
                            fmaf(scales[0][i], static_cast<float>(256 * d[2 * i] + d[2 * i + 1]),
                                 dots[n][i]);
                    } else {
#pragma unroll
                        for (int byte = 2 * i; byte < 2 * i + 2; ++byte) {
                            dot[n][byte] += scales[0][i] * d[byte];
                            if constexpr (C::kGroup == 16) {
                                dot[n][byte] += scales[1][i] * e[byte];
                            }
                        }
                    }
                }
            });
        // The mins and the activation's sums are integers, and so are their products. An MMA takes
        // eight groups' sums in both parts, or one part of sixteen groups'.
        unsigned mins[4] = {};
        if constexpr (C::kMins != 0) {
            constexpr int kNext = C::kMins == 16 ? 4 : 0;
            mins[0]             = C::whole_min2(state, 0, l.c);
            mins[1]             = C::whole_min2(state, 1, l.c);
            mins[2]             = C::whole_min2(state, 0, l.c + kNext);
            mins[3]             = C::whole_min2(state, 1, l.c + kNext);
        }
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
            // One over a power of two; of a NaN, no matter what.
            const float per_unit = __uint_as_float((254U << 23) - __float_as_uint(unit(n, l.c)));
            const float scale =
                shared_load<float>(at.activation + M::kScalesAt + 4 * (n * 4 + l.c)) * per_unit;
            float least[4] = {}; // the mins' products
            const unsigned b =
                at.activation + M::kGroupSumsAt + (n * 8 + l.q) * 4 * C::kMins + 4 * l.c;
#pragma unroll
            for (int i = 0; i < C::kMins / 8; ++i) {
                mma_bf16_k16(least, mins, shared_load<unsigned>(b + 32 * i),
                             shared_load<unsigned>(b + 32 * i + 16));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float c = dots[n][i];
                if constexpr (kOneD) {
                    c = fmaf(static_cast<float>(dot[n][2 * i]), 256.0F,
                             static_cast<float>(dot[n][2 * i + 1]));
                }
                if constexpr (C::kMins != 0) {
                    c = fmaf(state.d[i], c,
                             state.dmin[i] * fmaf(least[2 * i], 256.0F, least[2 * i + 1]));
                } else if constexpr (kOneD) {
                    c *= state.d[i];
                }
                const float units = fmaf(c, scale, kRound);
                const float rest  = fmaf(c, scale, kRound - units);
                sum[n][2 * i] += integer_of(units);
                sum[n][2 * i + 1] += integer_of(fmaf(rest, kParts, kRound));
            }
        }
    }

    // The integer v holds past kRound.
    __device__ __forceinline__ static int integer_of(float v) {
        return static_cast<int>(__float_as_uint(v) - kRoundBits);
    }

    __device__ __forceinline__ void finish() {}

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int n = 0; n < kTiles; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0;
    }

    // As words the sums are 2^31 higher: kMissing is one no sum comes near.
    __device__ __forceinline__ uint4 words(int n) const {
        const auto word = [](int v) { return static_cast<unsigned>(v) + 0x80000000U; };
        return make_uint4(word(sum[n][0]), word(sum[n][1]), word(sum[n][2]), word(sum[n][3]));
    }

    __device__ __forceinline__ void add_words(int n, uint4 w) {
        const auto add = [](int& v, unsigned word) {
            v = static_cast<int>(static_cast<unsigned>(v) + word + 0x80000000U);
        };
        add(sum[n][0], w.x);
        add(sum[n][1], w.y);
        add(sum[n][2], w.z);
        add(sum[n][3], w.w);
    }

    __device__ __forceinline__ static int token(const Lane& l, int i) { return i * 4 + l.c; }

    __device__ __forceinline__ float value(const Lane& l, int i, int half) const {
        return fmaf(static_cast<float>(sum[i][2 * half + 1]), 1.0F / kParts,
                    static_cast<float>(sum[i][2 * half])) *
               unit(i, l.c);
    }
};

// The block of a stage's activation a thread quantizes where the tile does (ring_direct), block
// `thread` % 8 of token `thread` / 8: loaded beside the stage's copies and quantized into shared
// memory after the products of the unit before.
template <class C, class M>
struct OwnBlock {
    uint4 x[4];
    int stage = -1; // of x, in shared memory; none

    template <class Args>
    __device__ __forceinline__ void load(const Args& a, int s, unsigned to, int thread) {
        const int token = min(thread >> 3, a.tokens - 1), block = s * 8 + (thread & 7);
        const auto* from =
            reinterpret_cast<const uint4*>(static_cast<const __nv_bfloat16*>(a.x) +
                                           static_cast<std::size_t>(token) * a.ldx + block * 32);
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = from[i];
        stage = static_cast<int>(to);
    }

    __device__ __forceinline__ void quantize(int thread) {
        if (stage < 0) return;
        std::uint8_t* to = ring_smem + stage;
        const int column = thread >> 3, block = thread & 7;
        const QuantizedBlock q = quantize_block(x);
        const BlockPlace at    = place_of(C::kPair, block);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            *reinterpret_cast<uint2*>(to + M::chunk_at(column, at.chunk + c) + at.second * 8) =
                lane_words(q.words, C::kOrder, c);
        }
        *reinterpret_cast<float*>(to + M::kScalesAt + 4 * (block * M::kTile.columns + column)) =
            q.scale;
        group_sums(q.halves, block, C::kMins, [&](int group, int sum) {
            auto* of =
                reinterpret_cast<std::uint16_t*>(to + M::kGroupSumsAt) + column * 2 * C::kMins;
            const SumParts parts = sum_parts(q.scale, sum);
            of[group]            = parts.first;
            of[C::kMins + group] = parts.rest;
        });
        stage = -1;
    }
};

// The tile RingTile{Columns, Rows, Superblocks, Planes} of codec C. A lane holds the sums of its
// half's rows 16 warp + q and that + 8.
//
// A CTA waits at the end of its share, for the shares its last tile goes on in, and those are the
// CTAs' of smaller index: CTA b takes share g - 1 - b. They started before it and leave their sums
// before they wait themselves, so the grid ends whatever else holds the device, with a single place
// on it (the other way around a CTA waits for one that may have no place yet: a kernel beside the
// graph or a second ring on a parallel branch could stop both). This counts on CTAs starting in the
// order of their index, which CUDA does not promise, and on nothing past it. check_ring_cuts
// (test_generic_linear.cpp) runs every cut with all SMs but one held by other kernels.
//
// The launch bound names the CTAs an SM of the build's architecture holds (ring_held_ctas): the
// compiler keeps the registers that fit them, so the law that counts an SM's CTAs asks no kernel
// for its registers (sm_89, Q3_K: the tile of eight columns that quantizes its own activation took
// 133 and 145 registers a thread, three CTAs an SM where four were counted; 122 and 126 now).
template <class C, int Columns, int Rows, int Superblocks, int Planes, bool Direct, class Args>
__global__
__launch_bounds__(2 * Rows * Superblocks,
                  ring_held_ctas(shared_of<C>(), RingTile{Columns, Rows, Superblocks, Planes},
                                 ring_sm_bytes(kRingBuildArch))) void ring_kernel(Args a,
                                                                                  Activation x,
                                                                                  RingGrid grid) {
    using M                     = TileMemory<C, Columns, Rows, Superblocks, Planes>;
    using Sums                  = std::conditional_t<Planes == 1, FloatSums<C, M>, ExactSums<C, M>>;
    constexpr bool kPair        = Superblocks == 2;
    constexpr int kTiles        = Columns / 8;
    constexpr int kHalfThreads  = Rows * Superblocks;
    constexpr int kActivationBy = kPair ? kHalfThreads : 2 * kHalfThreads; // the threads a stage
    // Whose sums a reader takes at once: a wider tile has no registers for two shares'.
    constexpr int kShares = kTiles > 2 ? 1 : 8 / kTiles;

    const int thread = static_cast<int>(threadIdx.x), half = thread >= kHalfThreads ? 1 : 0;
    const Lane l = lane_of(thread - half * kHalfThreads);
    // The half's part of a unit: its superblock, or its first row.
    const int block_at = kPair ? half : 0, row_at = kPair ? 0 : half * M::kHalfRows;
    const int mine        = static_cast<int>(gridDim.x - 1 - blockIdx.x); // the CTA's share
    const int superblocks = a.k / kRingStageK;
    // The first unit of share i, and the share that holds a unit.
    const auto units = static_cast<unsigned>(grid.tiles * grid.steps);
    const auto share = [&](int i) {
        return static_cast<int>(static_cast<unsigned>(i) * units / gridDim.x);
    };
    const auto share_of = [&](int unit) {
        return static_cast<int>((static_cast<unsigned>(unit + 1) * gridDim.x - 1) / units);
    };
    const int first = share(mine), end = share(mine + 1);
    const auto stage_of = [&](int slot) {
        return Stage{static_cast<unsigned>(C::kTable + (2 * slot + half) * M::kWeight),
                     static_cast<unsigned>(M::kActivationAt +
                                           (Superblocks * slot + block_at) * M::kActivation)};
    };

    C::tables(thread, 2 * kHalfThreads);
    AsyncCopies copies;
    // The copies of a unit into a slot: an odd K ends with the first superblock of a pair.
    const auto load_weight = [&](int tile, int step, int slot) {
        const int s = Superblocks * step + block_at;
        if (s < superblocks) {
            C::stage(copies, a, tile * Rows + row_at, s, stage_of(slot).weight, l.tid,
                     M::kHalfRows);
        }
    };
    // 16-byte copies: a column's 16 chunks, then the stage's scales, then its group sums. The
    // columns past the last token's repeat it.
    static_assert(!Direct || kActivationBy == Columns * 8, "a thread a block of a stage");
    OwnBlock<C, M> own;
    const auto load_activation = [&](int step, int slot) {
        const int s = Superblocks * step + block_at;
        if (s >= superblocks) return;
        const unsigned to = stage_of(slot).activation;
        if constexpr (Direct) {
            own.load(a, s, to, thread % kActivationBy);
            return;
        }
        constexpr int kChunks = Columns * 16;
        for (int i = thread % kActivationBy; i < kChunks + M::kScaleCopies + M::kSumCopies;
             i += kActivationBy) {
            if (i < kChunks) {
                const int t = i >> 4, chunk = i & 15, last = a.tokens * Planes - 1;
                copies.copy16_cached(to + M::chunk_at(t, chunk),
                                     x.codes + static_cast<std::size_t>(min(t, last)) * a.k +
                                         s * kRingStageK + chunk * 16);
                continue;
            }
            const auto stage = static_cast<std::size_t>(s);
            const int f = i - kChunks, g = f - M::kScaleCopies;
            const void* from = x.scales + (stage * M::kScaleCopies + f) * 4;
            if (g >= 0) from = x.sums + (stage * M::kSumCopies + g) * 8;
            copies.copy16_cached(to + M::kScalesAt + f * 16, from);
        }
    };

    Sums sums;
    const auto shared_sums = [&](int n) {
        return reinterpret_cast<uint4*>(ring_smem + M::kSumsAt) + (l.warp * kTiles + n) * 32 +
               l.lane;
    };
    const auto parts_of = [&](int i, int n) {
        const int warp = row_at / 16 + l.warp;
        return x.parts + static_cast<std::size_t>((i * (Rows / 16) + warp) * kTiles + n) * 32 +
               l.lane;
    };
    // Ends a tile whose units of this share are done: into the outputs with the sums of the shares
    // it goes on in, or for the CTA it began in. The first half of a pair speaks for both.
    const auto close = [&](int tile) {
        const int begin = tile * grid.steps;
        if (!kPair || half == 0) {
            if constexpr (kPair) {
#pragma unroll
                for (int n = 0; n < kTiles; ++n) sums.add_words(n, *shared_sums(n));
            }
            if (begin < first) {
#pragma unroll
                for (int n = 0; n < kTiles; ++n) leave_words(parts_of(mine, n), sums.words(n));
            } else {
                // Every sum of the shares it goes on in is asked for at once, or of as many as the
                // registers hold: one trip to L2 a try, not one a share. Past the last share it
                // asks for the last again: a load under a condition waits for the tests of the
                // loads before it.
                const int last = share_of(begin + grid.steps - 1);
                for (int i = mine + 1; i <= last; i += kShares) {
                    uint4 left[kShares][kTiles];
                    bool missing;
                    do {
                        missing = false;
#pragma unroll
                        for (int j = 0; j < kShares; ++j) {
#pragma unroll
                            for (int n = 0; n < kTiles; ++n) {
                                left[j][n] = load_words(parts_of(min(i + j, last), n));
                            }
                        }
#pragma unroll
                        for (int j = 0; j < kShares; ++j) {
#pragma unroll
                            for (int n = 0; n < kTiles; ++n) missing |= any_missing(left[j][n]);
                        }
                    } while (missing);
#pragma unroll
                    for (int j = 0; j < kShares; ++j) {
                        if (i + j > last) break;
#pragma unroll
                        for (int n = 0; n < kTiles; ++n) {
                            sums.add_words(n, left[j][n]);
                            if constexpr (Direct) *parts_of(i + j, n) = missing_words();
                        }
                    }
                }
                a.store(tile * Rows + row_at + l.warp * 16 + l.q, l, sums);
            }
        }
        sums.clear();
    };

    int tile = first / grid.steps, step = first - tile * grid.steps;
    // The weight does not depend on the quantizer: the first unit's loads while that still runs.
    load_weight(tile, step, 0);
    wait_for_producer();
    load_activation(step, 0);
    copies.commit();
    if constexpr (Planes == 2) { sums.take_units(x.scales, superblocks, thread >> 5, l.lane, l.c); }
    if constexpr (Direct) own.quantize(thread % kActivationBy);

    int closing = -1; // the tile to close
    for (int unit = first;; ++unit) {
        const int slot       = (unit - first) & 1;
        const bool tile_ends = step == grid.steps - 1;
        const bool closes    = tile_ends || unit == end - 1;
        const int next_tile = tile_ends ? tile + 1 : tile, next_step = tile_ends ? 0 : step + 1;
        copies.wait();
        __syncthreads();
        if (unit + 1 < end) {
            load_weight(next_tile, next_step, slot ^ 1);
            load_activation(next_step, slot ^ 1);
        }
        copies.commit();
        // Not after the wait above, where the other dense kernels let the next one start: Gemma 4
        // 12B Q4_K_M on an RTX 5090, ms a round of 1 / 2 / 4 / 8 sequences: here 7.18 / 7.60 / 9.50
        // / 12.94, there 7.39 / 7.86 / 10.40 / 12.94.
        if (unit == end) release_dependents();
        if (closing >= 0) {
            close(closing);
            closing = -1;
            // This unit closes a tile too: a pair's sums come where the last ones were read.
            if (kPair && closes) __syncthreads();
        }
        if (unit == end) break;

        const int s = Superblocks * step + block_at;
        if (s < superblocks) {
            const Stage at = stage_of(slot);
            typename C::St state;
            C::begin(a, tile * Rows + row_at, s, at.weight, M::kHalfRows, l, state);
            sums.add_superblock(at, l, state);
        }
        if constexpr (Direct) own.quantize(thread % kActivationBy);
        if (closes) {
            sums.finish();
            if (kPair && half == 1) {
#pragma unroll
                for (int n = 0; n < kTiles; ++n) *shared_sums(n) = sums.words(n);
            }
            closing = tile;
        }
        tile = next_tile;
        step = next_step;
    }
}

} // namespace ninferno::ops::detail::generic::ring
