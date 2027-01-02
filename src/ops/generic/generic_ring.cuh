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
//     FP32 value, which is a function of its bytes alone, and the superblocks add up as integers
//     of absolute places. So an output's bytes do not depend on the order of the additions, on
//     where the CTAs' shares cut a tile, on the call's width or on the board.
//
// A tile cut by the end of a share is finished by the CTA of the share it began in; the others
// leave it their sums in global memory, whose words are kMissing before the call. FP32 sums each
// have a place, and a word is its own signal: no sum is left as kMissing, the reader takes a word
// once it holds anything else, and adds them in K order. Exact sums are added in memory, to one
// integer that counts them. Either way the reader waits for CTAs of a smaller index alone, which
// started before it (ring_kernel).
//
// Who quantizes. The tile itself (ring_direct): each CTA the stages it multiplies, and the call is
// one launch. Or a launch before the tile (generic_ring_quantize.cuh). The codes are the same
// bytes. The memory a tile leaves sums in is the arena's signals (ArenaPage), which hold kMissing
// between calls, where the reader sets back what it took (ring_sets_back): in a tile of the first
// kind and in one of 16 bits (to ring_sets_back_columns), of which a prompt has one every 32
// tokens. Before the others the quantizer sets that memory.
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

#include <climits>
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

// The same for whole sums of 64 bits, added to what is there.
__device__ __forceinline__ void add_sum(long long* p, long long v) {
    asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;\n" ::"l"(p), "l"(v));
}

__device__ __forceinline__ long long load_sum(const long long* p) {
    long long v;
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];\n" : "=l"(v) : "l"(p));
    return v;
}

__device__ __forceinline__ bool any_missing(uint4 v) {
    return v.x == kMissing || v.y == kMissing || v.z == kMissing || v.w == kMissing;
}

// A codec's work (generic_ring_launch.cuh, by NINFERNO_RING_CODECS).
template <class C>
struct WorkOf;

template <class C>
[[nodiscard]] constexpr RingCodec shared_of() {
    return {C::kRow, C::kMins, C::kTable, WorkOf<C>::value};
}

// The shared memory of a tile (ring_shared_bytes), in bytes from ring_smem: the codec's tables, a
// weight stage a slot and half, an activation stage a slot and superblock of the unit, the second
// half's sums, a 16-bit tile's largest scales.
template <class C, int Columns, int Rows, int Superblocks, int Planes>
struct TileMemory {
    static constexpr RingCodec kCodec = shared_of<C>();
    static constexpr RingTile kTile   = {Columns, Rows, Superblocks, Planes};
    static constexpr int kHalfRows    = Rows * Superblocks / 2; // the weight rows a half multiplies
    static constexpr int kWeight      = kHalfRows * C::kRow;
    static constexpr int kActivation  = ring_activation_bytes(kCodec, kTile);
    static constexpr int kActivationAt = C::kTable + 4 * kWeight;
    static constexpr int kSlots        = ring_slots(kCodec, kTile); // of the activation
    static constexpr bool kDirect      = ring_direct(kCodec, kTile);
    static constexpr bool kPastL1      = ring_past_l1(kCodec, kTile);
    static constexpr bool kMarks       = ring_marks(kCodec, WorkOf<C>::value, kTile);
    static constexpr bool kShortReads  = ring_short_reads(kCodec, kTile);
    static constexpr bool kSetsBack    = ring_sets_back(kTile, false);
    static constexpr int kSpare        = ring_spare_registers(kCodec, WorkOf<C>::value, kTile);
    static constexpr int kSumsAt       = kActivationAt + kSlots * Superblocks * kActivation;
    static constexpr int kMostAt       = kSumsAt + (Superblocks - 1) * 4 * Rows * Columns;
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

    // The largest scale so far of a 16-bit token's superblocks `block` of the units, whatever the
    // tile: the activation is the call's. The thread that has the token's scale of a stage keeps
    // it, in the units' order (ring_kernel); ExactSums::finish reads it.
    __device__ __forceinline__ static unsigned* most_scale(int block, int token) {
        return reinterpret_cast<unsigned*>(ring_smem + kMostAt) + block * (Columns / 2) + token;
    }

    static_assert(kWeight % 128 == 0 && C::kTable % 128 == 0,
                  "the chunks' swizzle is an XOR of the address");
    static_assert(kMostAt + ring_most_bytes(kTile) == ring_shared_bytes(kCodec, kTile));
};

// A stage of the half's in shared memory: its weight and its activation.
struct Stage {
    unsigned weight, activation;
};

// Whether a codec's 16-bit tiles that quantize their own activation wait with a block pair's loads
// (multiply): C::kDirectWaits, false where a codec says nothing.
template <class C, class = void>
struct DirectWaits : std::false_type {};

template <class C>
struct DirectWaits<C, std::void_t<decltype(C::kDirectWaits)>>
    : std::bool_constant<C::kDirectWaits> {};

// The int8 products of a stage, for the eight columns of each n: add(n, b, scales, d, e) gets the
// lane's dot products of rows q (0, 1) and q + 8 (2, 3) at columns 8n + 2c (0, 2) and 8n + 2c + 1
// over block b of the superblock, with the block's scales: d over all of its values, or d over the
// first sixteen and e over the rest where the codec's groups are sixteen.
template <class C, class M, class Add>
__device__ __forceinline__ void multiply(const Stage& at, const Lane& l, typename C::St& state,
                                         const Add& add) {
    // A 16-bit tile of kRingWaitColumns columns and more that quantizes its own activation, of a
    // codec that asks for it (C::kDirectWaits), loads the activation of kRingWaitTiles tiles at a
    // time. Left to itself the compiler issues every load of a block pair before its first
    // product, a tile's chunk in four registers that nothing reads yet, and keeps in the frame
    // what the unit loop carries: reads of the frame at every unit, for which the one CTA of an SM
    // waits with all its warps, the tile's own reads of the activation filling L1 meanwhile. RTX
    // 4070 Ti SUPER, a 3840x15360 matrix, the tile of 128 rows: 3 to 6 reads a unit at 56 and 64
    // columns without the wait, none with it, and the call 7.4 and 7.9 % shorter at 30 and 32
    // tokens of Q4_K, 6.9 and 6.0 % at 28 and 32 of Q4_0 (an RTX 4090 3 %; an RTX 3090 and an
    // RTX 5070 Ti, whose tiles had none, within 1.7 %).
    //   So a chunk's address waits for a product kRingWaitTiles tiles back: `wait` is one of its
    // sums and-ed with the block's row in the grid, a zero the compiler does not know (a ring's
    // grid has one row). A tile that keeps nothing in the frame loses to the wait (the same board,
    // IQ3_XXS's and IQ4_XS's tiles of 64 columns: 3 to 5 %), so a codec asks for it;
    // tools/kernel_facts/frame_reads.py counts the reads.
    constexpr int kAhead = M::kTile.planes == 2 && M::kDirect &&
                                   M::kTile.columns >= kRingWaitColumns && DirectWaits<C>::value
                               ? kRingWaitTiles
                               : 0;
    const unsigned none  = kAhead != 0 ? blockIdx.y : 0U;
    unsigned wait        = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        unsigned codes[2][4];
        typename C::Scale scales[2][2][2];
        C::pair(at.weight + wait, M::kHalfRows, l, j, state, codes, scales);
        const int block = C::kPair == 1 ? 2 * j : 4 * (j >> 1) + (j & 1);
#pragma unroll
        for (int n = 0; n < M::kTile.columns / 8; ++n) {
            const uint4 b =
                shared_load<uint4>(at.activation + M::chunk_at(n * 8 + l.q, j * 4 + l.c) + wait);
            const unsigned v[2][2] = {{b.x, b.y}, {b.z, b.w}};
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                int d[4], e[4] = {};
                if constexpr (C::kGroup == 32) {
                    mma_s8_k32(d, codes[g], v[g][0], v[g][1]);
                } else if constexpr (C::kOrder == 1) {
                    // A group is in the operands of two of the four lane columns: the others
                    // multiply zeros.
                    const unsigned one   = l.c < 2 ? ~0U : 0U;
                    const unsigned a0[4] = {codes[g][0] & one, codes[g][1] & one, codes[g][2] & one,
                                            codes[g][3] & one};
                    const unsigned a1[4] = {codes[g][0] & ~one, codes[g][1] & ~one,
                                            codes[g][2] & ~one, codes[g][3] & ~one};
                    mma_s8_k32(d, a0, v[g][0], v[g][1]);
                    mma_s8_k32(e, a1, v[g][0], v[g][1]);
                } else {
                    mma_s8_k16(d, codes[g][0], codes[g][1], v[g][0]);
                    mma_s8_k16(e, codes[g][2], codes[g][3], v[g][1]);
                }
                add(n, block + g * C::kPair, scales[g], d, e);
                if constexpr (kAhead != 0) {
                    if (g == 1 && (n + 1) % kAhead == 0) wait = static_cast<unsigned>(d[0]) & none;
                }
            }
        }
    }
}

// A lane's sums of a tile, FP32: an int8 column a token.
template <class C, class M>
struct FloatSums {
    static constexpr int kTiles  = M::kTile.columns / 8;
    static constexpr int kTokens = 2 * kTiles; // of a lane
    // Whether the lane's two rows are stored together (CallArgs::store).
    static constexpr bool kRowsTogether = true;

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

    __device__ __forceinline__ void finish(const Stage&, const Lane&, bool, int, int) {}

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

    // Leaves the sums of share `mine` where the CTA the tile began in looks for them: parts_of(i)
    // are the calling lane's four words of share i, those of the next n 32 further.
    template <class Parts, class Owner>
    __device__ __forceinline__ void leave(const Parts& parts_of, int /*lane*/, int mine,
                                          const Owner&) const {
        uint4* const part = parts_of(mine);
#pragma unroll
        for (int n = 0; n < kTiles; ++n) leave_words(part + 32 * n, words(n));
    }

    // Adds those of shares mine + 1 to `last`, in K order, and sets them back where it is to
    // (Reset). As many shares as the registers hold are asked for at once: one trip to L2 a try,
    // not one a share. Past the last share it asks for the last again: a load under a condition
    // waits for the tests of the loads before it.
    template <bool Reset, class Parts>
    __device__ __forceinline__ void gather(const Parts& parts_of, int /*lane*/, int mine,
                                           int last) {
        constexpr int kShares = 8 / kTiles;
        for (int i = mine + 1; i <= last; i += kShares) {
            uint4 left[kShares][kTiles];
            uint4* part[kShares];
#pragma unroll
            for (int j = 0; j < kShares; ++j) part[j] = parts_of(min(i + j, last));
            bool missing;
            do {
                missing = false;
#pragma unroll
                for (int j = 0; j < kShares; ++j) {
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) left[j][n] = load_words(part[j] + 32 * n);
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
                    add_words(n, left[j][n]);
                    if constexpr (Reset) part[j][32 * n] = missing_words();
                }
            }
        }
    }

    // The lane's first token, how far its i-th is from there, and its output in row q + 8 half.
    __device__ __forceinline__ static int first_token(const Lane& l) { return 2 * l.c; }

    __device__ __forceinline__ static constexpr int ahead(int i) { return (i >> 1) * 8 + (i & 1); }

    __device__ __forceinline__ float value(const Lane&, int i, int half) const {
        return sum[i >> 1][2 * half + (i & 1)];
    }
};

// A lane's sums of a tile in fixed point: a token is two int8 columns, the bytes h and l of its
// codes 256 h + l.
//
// A superblock's dot product c is one FP32 value: the integer sums of its products, a group's
// scale in them, and one rounding of each step after them; where a group has a d of its own, FP32
// adds the blocks in K order. Rounded to a whole number of 2^-6 and times the superblock's scale S,
// a whole number of 2^-24, it goes into an int64: one instruction, and no rounding of the sum in
// any order, so any thread and any CTA may add any part of it. The two roundings do not show beside
// the codes' (39 matrices of Qwen 27B and Gemma 12B with a run's activations, off by 6.4e-5 with
// them and without).
//
// What it holds:
//   c     is below 2^31 places: weights of 4 in the mean.
//   S     is below 2^31 places: values of kValueLimit. A token with one past that, an infinity or a
//         NaN has NaNs for outputs.
//   sum   is below 2^62, as the largest |c| times the largest S times the superblocks is (finish).
//   parts of a tile cut over CTAs add up in 56 bits (packed), a part below 2^51 places. An output
//         of 2^21 or more is a NaN.
// An output past any of these is a NaN, never another number. One beside it in the lane, or whose
// partial sums alone are past them, may be.
template <class C, class M>
struct ExactSums {
    static constexpr int kTiles      = M::kTile.columns / 8;
    static constexpr int kTokens     = kTiles; // of a lane
    static constexpr float kDotPlace = 0x1p-6F;
    // Whether the lane's two rows are stored together (CallArgs::store). Past kRingMaxColumns their
    // values, residuals and addresses are more registers than the sums leave, and the unit loop
    // paid for them: 10 to 37 % more issue cycles in a quarter of those tiles' kernels.
    static constexpr bool kRowsTogether = M::kTile.columns <= kRingMaxColumns;

    // Rows q and q + 8 at token 4n + c.
    long long sum[kTiles][2] = {};
    // The largest |c| of a token's superblocks in the lane's two rows, a NaN for a NaN. Their
    // largest S is the token's whatever the lane, and the CTA keeps it in a word of its shared
    // memory (TileMemory::most_scale): in a register a token beside this one, with the verdict in
    // a third, it left the tiles of 32 and of 64 columns none (Q4_K 17408x5120 at 16 and at 32
    // tokens: 7 and 9 % slower on an RTX 5070 Ti; at 32 tokens 26 % on an RTX 3090).
    float most_dot[kTiles] = {};
    // What a token's two sums are once they are none, by finish() or the other half's: past all a
    // sum holds whatever is added to it (plus), and what words() has for them.
    static constexpr long long kNone = LLONG_MIN;

    // a + b modulo 2^64: a sum that is none wraps with a part added to it, and stays none.
    __device__ __forceinline__ static long long plus(long long a, long long b) {
        return static_cast<long long>(static_cast<unsigned long long>(a) +
                                      static_cast<unsigned long long>(b));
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
                        if constexpr (C::kGroup == 16) {
                            dots[n][i] =
                                fmaf(scales[1][i],
                                     static_cast<float>(256 * e[2 * i] + e[2 * i + 1]), dots[n][i]);
                        }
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
            const int scale = shared_load<int>(at.activation + M::kScalesAt + 4 * (n * 4 + l.c));
            float least[4]  = {}; // the mins' products
            const unsigned b =
                at.activation + M::kGroupSumsAt + (n * 8 + l.q) * 4 * C::kMins + 4 * l.c;
#pragma unroll
            for (int i = 0; i < C::kMins / 8; ++i) {
                mma_bf16_k16(least, mins, shared_load<unsigned>(b + 32 * i),
                             shared_load<unsigned>(b + 32 * i + 16));
            }
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float c; // in places
                if constexpr (kOneD) {
                    c             = fmaf(static_cast<float>(dot[n][2 * i]), 256.0F,
                                         static_cast<float>(dot[n][2 * i + 1]));
                    const float d = state.d[i] / kDotPlace;
                    if constexpr (C::kMins != 0) {
                        c = fmaf(d, c,
                                 state.dmin[i] / kDotPlace *
                                     fmaf(least[2 * i], 256.0F, least[2 * i + 1]));
                    } else {
                        c *= d;
                    }
                } else {
                    static_assert(C::kMins == 0);
                    c = dots[n][i] / kDotPlace;
                }
                most_dot[n] = larger_magnitude(most_dot[n], c);
                sum[n][i] += static_cast<long long>(__float2int_rn(c)) * scale;
            }
        }
    }

    // Judges the lane's sums of a tile after its last unit of the share: the half's superblock
    // `block` of the units, `superblocks` in the weight's K. A token's two are good where it has a
    // scale in every superblock, none of its |c| is 2^31, where the conversion saturates, or a
    // NaN, and its largest |c| times its largest S times the superblocks is below 2^62; else they
    // are none from here on.
    //   The largest S is the CTA's of the units before, whose barriers are behind. Where a launch
    // quantized, the stage of this unit (`staged`: the half has one) is not in it yet and is read
    // here. A scale of a later superblock, or of another tile's unit, may be in it: the token's
    // own all the same, so a NaN for it is one past the bound over the whole K.
    //   A superblock without a scale has 2^31 for one, the largest number there is, and the |c|
    // count for 2^31 at least: 2^62 between them.
    __device__ __forceinline__ void finish(const Stage& at, const Lane& l, bool staged, int block,
                                           int superblocks) {
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
            const float reach = most_dot[n] < 0x1p31F
                                    ? fmaxf(most_dot[n] * static_cast<float>(superblocks), 0x1p31F)
                                    : __int_as_float(0x7f800000);
            const int token   = n * 4 + l.c;
            unsigned scale    = *M::most_scale(block, token);
            if (staged && !M::kDirect) {
                scale = max(scale, shared_load<unsigned>(at.activation + M::kScalesAt + 4 * token));
            }
            if (!(reach * static_cast<float>(scale) < 0x1p62F)) sum[n][0] = sum[n][1] = kNone;
        }
    }

    __device__ __forceinline__ void clear() {
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
            sum[n][0] = sum[n][1] = 0;
            most_dot[n]           = 0.0F;
        }
    }

    static constexpr long long kReach = 1LL << 51; // 2^21

    __device__ __forceinline__ static bool holds(long long v) {
        return static_cast<unsigned long long>(v) + kReach < 2ULL * kReach;
    }

    // A share adds its sums to those of the CTA the tile began in, owner(), as whole numbers of 64
    // bits: that CTA waits for one number, whatever the shares.
    template <class Parts, class Owner>
    __device__ __forceinline__ void leave(const Parts& parts_of, int lane, int /*mine*/,
                                          const Owner& owner) const {
        uint4* const part = parts_of(owner());
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) add_sum(sum_at(part + 32 * n, lane, i), packed(n, i));
        }
    }

    template <bool Reset, class Parts>
    __device__ __forceinline__ void gather(const Parts& parts_of, int lane, int mine, int last) {
        const int others = last - mine; // to kRingMostShares
        if (others == 0) return;
        uint4* const part = parts_of(mine);
        long long left[kTiles][2];
        bool missing;
        do {
            missing = false;
#pragma unroll
            for (int n = 0; n < kTiles; ++n) {
#pragma unroll
                for (int i = 0; i < 2; ++i) left[n][i] = load_sum(sum_at(part + 32 * n, lane, i));
            }
#pragma unroll
            for (int n = 0; n < kTiles; ++n) {
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    left[n][i] += 1; // it was -1, kMissing twice
                    missing |= (static_cast<int>(left[n][i]) & 15) != others;
                }
            }
        } while (missing);
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                add_packed(n, i, left[n][i]);
                if constexpr (Reset) *sum_at(part + 32 * n, lane, i) = -1;
            }
        }
    }

    // Sets share `mine` of the memory back, once its sums are in the outputs: before, a tile of 80
    // columns on sm_120a has no register left for it.
    template <class Parts>
    __device__ __forceinline__ void set_back(const Parts& parts_of, int lane, int mine) const {
        uint4* const part = parts_of(mine);
#pragma unroll
        for (int n = 0; n < kTiles; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) *sum_at(part + 32 * n, lane, i) = -1;
        }
    }

    // Sum i of the lane whose four words of a part are at `part`: a warp's first sums lie side by
    // side, then its second.
    __device__ __forceinline__ static long long* sum_at(uint4* part, int lane, int i) {
        return reinterpret_cast<long long*>(part - lane) + 32 * i + lane;
    }

    // A share's sum for the CTA that ends the tile: 2^8 times it, plus 1, or 17 where it is none.
    // Fifteen add up to 2^8 times theirs, with their number in the last four bits and that of the
    // ones without a sum in the four before.
    __device__ __forceinline__ long long packed(int n, int i) const {
        return holds(sum[n][i]) ? sum[n][i] * 256 + 1 : 17;
    }

    __device__ __forceinline__ void add_packed(int n, int i, long long v) {
        sum[n][i] = (v & 0xf0) == 0 ? plus(sum[n][i], v >> 8) : 1LL << 62;
    }

    // The two sums of n for the other half of a pair, and its own added to them. No half's sum
    // reaches 2^62, so the first is -2^63 only where finish() left it for none.
    __device__ __forceinline__ uint4 words(int n) const {
        const auto low  = [](long long v) { return static_cast<unsigned>(v); };
        const auto high = [](long long v) { return static_cast<unsigned>(v >> 32); };
        return make_uint4(low(sum[n][0]), high(sum[n][0]), low(sum[n][1]), high(sum[n][1]));
    }

    __device__ __forceinline__ void add_words(int n, uint4 w) {
        const auto whole = [](unsigned low, unsigned high) {
            return static_cast<long long>((static_cast<unsigned long long>(high) << 32) | low);
        };
        // None in a half is none in both: with the other's sum it wraps past all a sum holds,
        // but two of them would add up to 0.
        const bool none = whole(w.x, w.y) == kNone;
        sum[n][0]       = none ? kNone : plus(sum[n][0], whole(w.x, w.y));
        sum[n][1]       = none ? kNone : plus(sum[n][1], whole(w.z, w.w));
    }

    __device__ __forceinline__ static int first_token(const Lane& l) { return l.c; }

    __device__ __forceinline__ static constexpr int ahead(int i) { return 4 * i; }

    __device__ __forceinline__ float value(const Lane&, int i, int half) const {
        // 2^32 high + low, low an int32: two conversions of 32 bits, one of 64 waits for the FP64
        // unit. A sum of 2^31 places or fewer is rounded once.
        constexpr float kPlace = kDotPlace * kScalePlace;
        const auto low         = static_cast<int>(sum[i][half]);
        const int high         = static_cast<int>(sum[i][half] >> 32) - (low >> 31);
        const float v =
            fmaf(static_cast<float>(high), 0x1p32F * kPlace, static_cast<float>(low) * kPlace);
        return holds(sum[i][half]) ? v : __uint_as_float(0x7fffffffU);
    }
};

// N registers of a thread that the loop between begin and end leaves free (ring_spare_registers).
//
// ptxas first orders a loop's instructions and then gives its values their registers. It starts as
// many loads and MMAs ahead of their use as the kernel's registers hold by its count, and the count
// comes out short: a load of 128 bits wants four registers from a multiple of four on, and between
// those that come and go some stay empty. What finds none goes to the thread's frame in local
// memory, and that is what the loop only reads: its addresses, one load each, every unit. The frame
// is not in L1 beside the tile's shared memory, and the weights stream through the L2, so a read
// waits for the DRAM as they do (a call of Q2_K with five of them: +31 %, RTX 3090).
//
// These values are live through the loop as ptxas counts, for they are used behind it, and nothing
// in it reads them: it starts N registers' worth less ahead. They cost the loop nothing: each is a
// number of the thread that ptxas works out anew where it is used, so none has a register or a
// place in the frame. The use is behind a test that is false in every call.
//
// tools/kernel_facts/frame_reads.py counts the loop's reads and writes of the frame in the SASS,
// and ninferno_frame_reads_test holds every kernel to its list, and under a compiler the lists are
// not of the family to a mean: that is the test to fail where a new ptxas counts otherwise.
template <int N>
struct SpareRegisters {
    int value[N > 0 ? N : 1];

    __device__ __forceinline__ void begin(int thread) {
#pragma unroll
        for (int i = 0; i < N; ++i) {
            asm volatile("mov.b32 %0, %1;" : "=r"(value[i]) : "r"(thread + i));
        }
    }

    __device__ __forceinline__ void end(bool never, uint4* to) const {
        if (N == 0 || !never) return;
#pragma unroll
        for (int i = 0; i < N; ++i) to[i].x = static_cast<unsigned>(value[i]);
    }
};

// What a thread quantizes of a stage's activation where the tile does (ring_direct): the pieces
// thread, thread + Threads.. of its tokens' superblocks, a piece a block of 32 values, or half a
// one where the stage has half as many blocks as threads. Loaded beside the stage's copies and
// quantized into shared memory after the products of the unit before.
template <class C, class M, int Threads>
struct OwnBlock {
    static constexpr int kPlanes = M::kTile.planes, kTokens = M::kTile.columns / kPlanes;
    static constexpr int kValues = kPlanes == 2 && kTokens * kRingStageK == 16 * Threads ? 16 : 32;
    static constexpr int kPieces = kRingStageK / kValues;                       // of a superblock
    static constexpr int kMine   = (kTokens * kPieces + Threads - 1) / Threads; // of a thread

    uint4 x[kMine][kValues / 8];
    int stage = -1; // of x, in shared memory; none

    // Whether the thread has a p-th piece: at 12 tokens a quarter of them has none.
    __device__ __forceinline__ static bool takes(int thread, int p) {
        return kTokens * kPieces % Threads == 0 || thread + p * Threads < kTokens * kPieces;
    }

    template <class Args>
    __device__ __forceinline__ void load(const Args& a, int s, unsigned to, int thread) {
        stage = static_cast<int>(to);
#pragma unroll
        for (int p = 0; p < kMine; ++p) {
            if (!takes(thread, p)) return;
            const int task = thread + p * Threads, token = min(task / kPieces, a.tokens - 1);
            const auto* from = reinterpret_cast<const uint4*>(
                static_cast<const __nv_bfloat16*>(a.x) + static_cast<std::size_t>(token) * a.ldx +
                s * kRingStageK + task % kPieces * kValues);
#pragma unroll
            for (int i = 0; i < kValues / 8; ++i) x[p][i] = from[i];
        }
    }

    // `block`: the superblock of the units that the thread's stages are.
    __device__ __forceinline__ void quantize(int thread, int block) {
        if (stage < 0) return;
        std::uint8_t* to = ring_smem + stage;
        stage            = -1;
#pragma unroll
        for (int p = 0; p < kMine; ++p) {
            if (!takes(thread, p)) return;
            quantize_piece(to, (thread + p * Threads) / kPieces, thread % kPieces, x[p], block);
        }
    }

    // Before the first stage: no scale yet of the tokens whose scales the thread writes.
    __device__ __forceinline__ static void begin(int thread, int block) {
        if constexpr (kPlanes == 2) {
            if (thread % kPieces != 0) return;
#pragma unroll
            for (int p = 0; p < kMine; ++p) {
                if (!takes(thread, p)) return;
                *M::most_scale(block, (thread + p * Threads) / kPieces) = 0;
            }
        }
    }

    __device__ __forceinline__ static void quantize_piece(std::uint8_t* to, int token, int piece,
                                                          const uint4 (&from)[kValues / 8],
                                                          int block) {
        auto* sums = reinterpret_cast<std::uint16_t*>(to + M::kGroupSumsAt);
        if constexpr (kPlanes == 1) {
            const QuantizedBlock q = quantize_block(from);
            put_codes(to, token, piece, q.words);
            *reinterpret_cast<float*>(to + M::kScalesAt + 4 * (piece * M::kTile.columns + token)) =
                q.scale;
            group_sums(q.halves, piece, C::kMins, [&](int group, int sum) {
                auto* of             = sums + token * 2 * C::kMins;
                const SumParts parts = sum_parts(q.scale, sum);
                of[group]            = parts.first;
                of[C::kMins + group] = parts.rest;
            });
        } else {
            const auto q = quantize_wide_block<kValues>(from);
#pragma unroll
            for (int plane = 0; plane < 2; ++plane) {
                const int column = 2 * token + plane;
                auto* of         = sums + column * 2 * C::kMins;
                put_codes(to, column, piece, q.words[plane]);
                if constexpr (kValues == 32) {
                    group_sums(q.sums[plane], piece, C::kMins,
                               [&](int group, int sum) { put_wide_sum(group, sum, C::kMins, of); });
                } else if constexpr (C::kMins == 16) {
                    put_wide_sum(piece, q.sums[plane][0], 16, of);
                } else if constexpr (C::kMins == 8) {
                    const int sum =
                        q.sums[plane][0] + __shfl_xor_sync(0xffffffffU, q.sums[plane][0], 1);
                    if (piece % 2 == 0) put_wide_sum(piece / 2, sum, 8, of);
                }
            }
            if (piece == 0) {
                *reinterpret_cast<int*>(to + M::kScalesAt + 4 * token) = q.scale;
                // The one thread that has the token's scale of the half's stages.
                unsigned* most = M::most_scale(block, token);
                *most          = max(*most, static_cast<unsigned>(q.scale));
            }
        }
    }

    // The codes of a piece where `multiply` reads them (generic_ring_quantize.cuh lane_words).
    template <int Words>
    __device__ __forceinline__ static void put_codes(std::uint8_t* to, int column, int piece,
                                                     const unsigned (&words)[Words]) {
        const BlockPlace at = place_of(C::kPair, piece * Words / 8);
        const auto place    = [&](int chunk, int word) {
            return to + M::chunk_at(column, at.chunk + chunk) + at.second * 8 + word * 4;
        };
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if constexpr (Words == 8) {
                *reinterpret_cast<uint2*>(place(i, 0)) = lane_words(words, C::kOrder, i);
            } else {
                const int half = piece % 2; // words 4 half + i of the block
                *reinterpret_cast<unsigned*>(C::kOrder == 1 ? place(2 * half + i / 2, i % 2)
                                                            : place(i, half)) = words[i];
            }
        }
    }
};

// The shares of a launch of several passes (generic_ring_launch.cuh PassArgs), and the CTA's pass.
// The compiler works them out anew at each use, where a tile is cut: kept through the units' loop
// they were the registers that two of the tiles did not have (Q8_0's on sm_120a, IQ4_NL's on
// sm_89).
template <class Args>
__device__ __forceinline__ unsigned passes_of(const Args& a) {
    auto n = static_cast<unsigned>(a.passes);
    asm volatile("" : "+r"(n));
    return n;
}

template <class Args>
__device__ __forceinline__ unsigned shares_of(const Args& a) {
    return gridDim.x / passes_of(a);
}

template <class Args>
__device__ __forceinline__ int pass_of(const Args& a) {
    return static_cast<int>(blockIdx.x % passes_of(a));
}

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
// Compiled to the registers of the CTAs that its SM runs (ring_registers), of which the units' loop
// leaves some free (SpareRegisters). By __maxnreg__ and not by a launch bound of as many CTAs,
// which cannot say the room of a kernel beside them, and with which ptxas orders Ampere's loops in
// 2 % more clocks.
//
// `Direct`: the tile quantizes its activation itself, as ring_direct says it may; an int8 tile may
// be launched after a quantizer all the same.
template <class C, int Columns, int Rows, int Superblocks, int Planes, bool Direct, class Args>
__global__ __maxnreg__(ring_registers(shared_of<C>(), WorkOf<C>::value,
                                      RingTile{Columns, Rows, Superblocks,
                                               Planes})) void ring_kernel(Args a, Activation x,
                                                                          RingGrid grid) {
    using M              = TileMemory<C, Columns, Rows, Superblocks, Planes>;
    using Sums           = std::conditional_t<Planes == 1, FloatSums<C, M>, ExactSums<C, M>>;
    constexpr bool kPair = Superblocks == 2;
    static_assert(Direct == M::kDirect || (Planes == 1 && !Direct));
    constexpr int kTiles        = Columns / 8;
    constexpr int kHalfThreads  = Rows * Superblocks;
    constexpr int kActivationBy = kPair ? kHalfThreads : 2 * kHalfThreads; // the threads a stage

    const int thread = static_cast<int>(threadIdx.x), half = thread >= kHalfThreads ? 1 : 0;
    const Lane l = lane_of(thread - half * kHalfThreads);
    // The half's part of a unit: its superblock, or its first row.
    const int block_at = kPair ? half : 0, row_at = kPair ? 0 : half * M::kHalfRows;
    // The CTA's share. Where the launch has several passes (PassArgs) a share has a CTA for each,
    // side by side: they read the same weight at the same time, once from DRAM, and each has its
    // pass's activation, sums and outputs.
    int mine = static_cast<int>(gridDim.x - 1 - blockIdx.x);
    if constexpr (Args::kPasses) {
        mine           = static_cast<int>(shares_of(a) - 1 - blockIdx.x / passes_of(a));
        const int pass = pass_of(a);
        if constexpr (Direct) {
            a.x = static_cast<const __nv_bfloat16*>(a.x) +
                  static_cast<std::size_t>(pass * a.tokens) * a.ldx;
        } else {
            const auto stages = static_cast<std::size_t>(a.k / kRingStageK * pass);
            x.codes += stages * (Columns * kRingStageK);
            x.scales += stages * (M::kScaleCopies * 16 / sizeof(float));
            x.sums += stages * (M::kSumCopies * 16 / sizeof(std::uint16_t));
        }
    }
    const int superblocks = a.k / kRingStageK;
    // The first unit of share i, and the share that holds a unit.
    const auto units = static_cast<unsigned>(grid.tiles * grid.steps);
    const auto share = [&](int i) {
        if constexpr (Args::kPasses) {
            return static_cast<int>(static_cast<unsigned>(i) * units / shares_of(a));
        } else {
            return static_cast<int>(static_cast<unsigned>(i) * units / gridDim.x);
        }
    };
    const auto share_of = [&](int unit) {
        if constexpr (Args::kPasses) {
            return static_cast<int>((static_cast<unsigned>(unit + 1) * shares_of(a) - 1) / units);
        } else {
            return static_cast<int>((static_cast<unsigned>(unit + 1) * gridDim.x - 1) / units);
        }
    };
    const int first = share(mine), end = share(mine + 1);
    const auto stage_of = [&](int slot) {
        return Stage{
            static_cast<unsigned>(C::kTable + (2 * slot + half) * M::kWeight),
            static_cast<unsigned>(M::kActivationAt +
                                  (Superblocks * (slot % M::kSlots) + block_at) * M::kActivation)};
    };
    // Waits for the threads that share a stage of the activation: a half's of a pair, the CTA's of
    // split rows. The barriers' numbers are immediate: one whose number is in a register takes a
    // third of a microsecond (RTX 4060 Ti: a call of eight tokens from L2 26 us, 36 with it).
    const auto sync_stage = [&] {
        if constexpr (!kPair) {
            __syncthreads();
        } else if (half == 0) {
            asm volatile("barrier.cta.sync.aligned 1, %0;\n" ::"n"(kHalfThreads) : "memory");
        } else {
            asm volatile("barrier.cta.sync.aligned 2, %0;\n" ::"n"(kHalfThreads) : "memory");
        }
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
    // The weight of the unit after this one into the L2, from the first unit of a tile's here on
    // every other (ring_reads_ahead).
    const auto read_ahead = [&](int unit, int tile, int step) {
        if constexpr (M::kShortReads) {
            const int s = Superblocks * (step + 1) + block_at;
            if (!grid.ahead || ((unit - max(first, unit - step)) & 1) != 0) return;
            if (unit + 1 == end || s >= superblocks) return;
            const SectorReads sectors;
            C::stage(sectors, a, tile * Rows + row_at, s, 0U, l.tid, M::kHalfRows);
        }
    };
    OwnBlock<C, M, Direct ? kActivationBy : Columns / Planes * 8> own;
    // A 16-bit tile's largest scales start from none: each word by the thread that keeps it, the
    // one that quantizes the token's scale or, of scales a launch quantized, the token's own of
    // the stage's threads.
    if constexpr (Planes == 2) {
        if constexpr (Direct) {
            own.begin(thread % kActivationBy, block_at);
        } else if (thread % kActivationBy < Columns / 2) {
            *M::most_scale(block_at, thread % kActivationBy) = 0;
        }
    }

    // Or what a thread copies of a stage, 16 bytes each: of the columns' 16 chunks, the stage's
    // scales and its group sums every kActivationBy-th. The columns past the last token's repeat
    // it; past L1, where each would ask the L2 for that one line again, they stay as they are:
    // their sums are nobody's. Worked out here once: the addresses took a quarter of a unit's
    // instructions.
    struct Copy {
        unsigned to              = 0;       // in the stage
        const std::uint8_t* from = nullptr; // of the first stage
        int step                 = 0;       // from a stage to the next
    };

    constexpr int kChunks = Columns * 16, kWhole = kChunks / kActivationBy;
    constexpr int kCopies =
        (kChunks + M::kScaleCopies + M::kSumCopies + kActivationBy - 1) / kActivationBy;
    // The columns between two of a thread's chunks, whose place in a column is the same. Past L1 a
    // thread keeps the first chunk's addresses and the columns behind it, and works out the rest:
    // four registers a copy were more than the widest tiles have.
    constexpr int kApart = kActivationBy / 16;
    static_assert(kActivationBy % 32 == 0, "a thread's columns are all even or all odd");
    constexpr int kKept = M::kPastL1 && Planes == 2 ? kWhole : 0;
    const int column = thread % kActivationBy >> 4, chunk_of = thread & 15;
    const int behind = a.tokens * Planes - 1 - column;
    const std::uint8_t* const chunks =
        x.codes + static_cast<std::uint64_t>(static_cast<unsigned>(a.k)) * column + chunk_of * 16;
    Copy copy[Direct ? 1 : kCopies];
#pragma unroll
    for (int m = kKept; m < (Direct ? 0 : kCopies); ++m) {
        const int at = thread % kActivationBy + m * kActivationBy, scale = at - kChunks;
        const int sum = scale - M::kScaleCopies, last = a.tokens * Planes - 1;
        if (at < kChunks) {
            const int t = at >> 4, chunk = at & 15;
            if (M::kPastL1 && t > last) continue;
            copy[m] = {static_cast<unsigned>(M::chunk_at(t, chunk)),
                       x.codes + static_cast<std::size_t>(min(t, last)) * a.k + chunk * 16,
                       kRingStageK};
        } else if (sum < M::kSumCopies) {
            const bool scales = sum < 0;
            copy[m]           = {static_cast<unsigned>(M::kScalesAt + scale * 16),
                       scales ? reinterpret_cast<const std::uint8_t*>(x.scales) + scale * 16
                                        : reinterpret_cast<const std::uint8_t*>(x.sums) + sum * 16,
                                 (scales ? M::kScaleCopies : M::kSumCopies) * 16};
        }
    }
    const auto load_activation = [&](int step, int slot) {
        const int s = Superblocks * step + block_at;
        if (s >= superblocks) return;
        const unsigned to = stage_of(slot).activation;
        if constexpr (Direct) {
            own.load(a, s, to, thread % kActivationBy);
        } else {
            if constexpr (kKept != 0) {
                const unsigned at              = to + M::chunk_at(column, chunk_of);
                const std::uint8_t* const from = chunks + s * kRingStageK;
#pragma unroll
                for (int m = 0; m < kKept; ++m) {
                    if (m * kApart > behind) continue;
                    copies.copy16(at + m * kApart * kRingStageK,
                                  from + static_cast<std::uint64_t>(static_cast<unsigned>(a.k)) *
                                             (m * kApart));
                }
            }
            // Through L1 every token's chunks are copied, and the loop ends with the last sums: the
            // 16-bit tile of 64 columns, one CTA of four warps an SM, is that sensitive to its
            // order (a `continue` there is 3 % of a round of 30 tokens on an RTX 5070 Ti).
#pragma unroll
            for (int m = kKept; m < kCopies; ++m) {
                if constexpr (M::kPastL1) {
                    if (copy[m].from == nullptr) continue;
                } else if (m >= kWhole && copy[m].from == nullptr) {
                    break;
                }
                const int apart  = m < kWhole ? kRingStageK : copy[m].step;
                const auto* from = copy[m].from + s * apart;
                if constexpr (M::kPastL1) {
                    copies.copy16(to + copy[m].to, from);
                } else {
                    copies.copy16_cached(to + copy[m].to, from);
                }
            }
        }
    };

    Sums sums;
    const auto shared_sums = [&](int n) {
        return reinterpret_cast<uint4*>(ring_smem + M::kSumsAt) + (l.warp * kTiles + n) * 32 +
               l.lane;
    };
    // Worked out where a tile is cut: left to itself the compiler works out what does not change
    // over the units before their loop, and keeps it in registers through it.
    const auto parts_of = [&](int i) {
        if constexpr (Args::kPasses) i = i * a.passes + pass_of(a);
        asm volatile("" : "+r"(i));
        const int warp = row_at / 16 + l.warp;
        return x.parts + static_cast<std::size_t>((i * (Rows / 16) + warp) * kTiles) * 32 + l.lane;
    };
    // A tile past kRingMaxColumns sets its sums' memory back once its outputs are stored.
    constexpr bool kSetsBack = Direct || M::kSetsBack;
    constexpr bool kLate     = kSetsBack && Columns > kRingMaxColumns;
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
                sums.leave(parts_of, l.lane, mine, [&] { return share_of(begin); });
            } else {
                const int last = share_of(begin + grid.steps - 1);
                sums.template gather<kSetsBack && !kLate>(parts_of, l.lane, mine, last);
                int skip = 0;
                if constexpr (Args::kPasses) skip = pass_of(a) * a.tokens;
                a.store(tile * Rows + row_at + l.warp * 16 + l.q, l, sums, skip);
                if constexpr (kLate) {
                    if (last > mine) sums.set_back(parts_of, l.lane, mine);
                }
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
    read_ahead(first, tile, step);
    if constexpr (Direct) own.quantize(thread % kActivationBy, block_at);

    // Tells who reads the weights ahead of the graph how far the share is (RingGrid::marks): the
    // units begun before `unit`, or that all are read. A tile writes it where it takes no time of
    // its own (sm_89, RTX 4070 Ti SUPER, Q4_K):
    //   8-bit    ahead of a unit's loads. Behind them calls of 2 to 8 tokens took up to 3 % longer,
    //            as long as without marks.
    //   16-bit   behind them. Ahead of them the tiles of 64 columns had no registers left for the
    //            loads' addresses, eight of which came from local memory a unit: 1363 us for 1143,
    //            262144x3840 at 32 tokens.
    //   and one that quantizes at a unit's end, where fewer of them spill than without marks:
    //            69.0 us for 76.2, 3840x15360 at 28 tokens.
    [[maybe_unused]] const auto mark = [&](int unit) {
        if (grid.marks == nullptr || thread != 0) return;
        const int begun = unit < end ? unit - first : 0xffff;
        asm volatile("st.relaxed.gpu.global.u32 [%0], %1;\n" ::"l"(grid.marks + mine),
                     "r"(grid.call << 16 | begun));
    };
    if constexpr (Planes == 2 && Direct && M::kMarks) mark(first);

    SpareRegisters<M::kSpare> spare;
    spare.begin(thread);
    int closing = -1; // the tile to close
    for (int unit = first;; ++unit) {
        const int slot       = (unit - first) & 1;
        const bool tile_ends = step == grid.steps - 1;
        const bool closes    = tile_ends || unit == end - 1;
        const int next_tile = tile_ends ? tile + 1 : tile, next_step = tile_ends ? 0 : step + 1;
        copies.wait();
        __syncthreads(); // both halves of a pair: a row's 512 values leave DRAM together
        if constexpr (Planes == 1) mark(unit); // in every build (kRingMarks)
        if (unit + 1 < end) {
            load_weight(next_tile, next_step, slot ^ 1);
            load_activation(next_step, slot ^ 1);
        }
        copies.commit();
        if (unit + 1 < end) read_ahead(unit + 1, next_tile, next_step);
        if constexpr (Planes == 2 && !Direct && M::kMarks) mark(unit);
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
            if constexpr (Planes == 2 && !Direct) {
                // The stage's scales into the tokens' largest: the next unit's barrier is before
                // whoever reads them (ExactSums::finish takes this stage's from the stage).
                const int token = thread % kActivationBy;
                if (token < Columns / 2) {
                    unsigned* most = M::most_scale(block_at, token);
                    *most =
                        max(*most, shared_load<unsigned>(at.activation + M::kScalesAt + 4 * token));
                }
            }
        }
        if constexpr (Direct) {
            if (M::kSlots == 1 && own.stage >= 0) sync_stage();
            own.quantize(thread % kActivationBy, block_at);
        }
        if (closes) {
            sums.finish(stage_of(slot), l, s < superblocks, block_at, superblocks);
            if (kPair && half == 1) {
#pragma unroll
                for (int n = 0; n < kTiles; ++n) *shared_sums(n) = sums.words(n);
            }
            closing = tile;
        }
        if constexpr (Planes == 2 && Direct && M::kMarks) mark(unit + 1);
        tile = next_tile;
        step = next_step;
    }
    spare.end(grid.tiles < 0, x.parts);
}

} // namespace ninferno::ops::detail::generic::ring
