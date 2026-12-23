#pragma once

// The int8 ring tile (Family::RingMma): block-quantized weights times int8 or 16-bit activations at
// the speculative-verify widths, 5 to 64 tokens (16-bit: to 32).
//
// At these widths a call takes as long as its weight takes to read: without its arithmetic the
// kernel runs no shorter (lab, RTX 3060 at eight tokens: 166.6 against 166.0 us). So the tile reads
// the weight once, in whole DRAM sectors, and keeps every SM reading to the end.
//   - The work is a row of units, a tile of weight rows by a pair of superblocks of K or by one,
//     and CTA i of g takes units [i U / g, (i + 1) U / g) (ring_grid): every CTA resident, all with
//     one share.
//   - A CTA's warps are two halves (RingTile). The two of a pair of superblocks add up in shared
//     memory at a tile's end.
//   - Shared memory is a ring of two slots. cp.async fills one with the raw weight blocks and the
//     quantized activation of the next unit while the MMAs run on the other, on across the tiles.
//   - The codes are decoded after ldmatrix, in registers (generic_ring_codecs.cuh): the weight
//     crosses shared memory once.
//
// Arithmetic. The activation has one scale per 32 values. An int8 MMA gives a group's dot product
// exactly, and FP32 adds it times the two scales. The mins of a K-quant are a second matrix
// product, the groups' negated mins times the activation's group sums (its scale times the sum of
// its codes), on BF16 MMAs of 16 groups.
//   A 16-bit activation (RingTile::planes 2) is two int8 columns, the high and the low byte of its
// code, the high one's scale 256 times the other's: the same MMAs, and a token's output is the sum
// of its two columns. Its group sum and the mins each go in two parts of BF16, a value and what the
// rounding of it dropped. So the call computes in A16: a value is off by 1 / 65278 of its block's
// largest at most, half a BF16 unit of the values down to 1 / 128 of it.
//
// A tile cut by the end of a CTA's share is finished by the CTA it began in; the others leave their
// sums in global memory. A word of them is its own signal: the parts hold kMissing before the call,
// a NaN no sum is left as, and the reader takes a word once it holds anything else. The
// reader adds them in K order, so the bytes do not depend on which came first (ring_kernel: what
// the wait counts on).
//
// Who quantizes. A launch before the tile (ring_quantize_kernel), which also sets the parts. Or, of
// a tile of kRingDirectTokens at most, the tile itself (Direct): each CTA the stages it
// multiplies, and the call is one launch. The codes are the same bytes. Its parts are the arena's
// signals (ArenaPage), which hold kMissing between calls: the reader sets back what it took.
//
// Launch order. The quantizer waits for the kernel that wrote x, then lets the tile start: the tile
// copies its first weights before it waits for the kernel ahead of it. It lets the next kernel
// start when its last unit is multiplied, which like every dependent waits for it before it reads
// or writes.
//
// Standalone but for CUDA's headers: the launch (generic_ring.cu) and the lab harness instantiate
// the same templates. `Args` is the call: the codec's a.codes, a.high, a.scales, a.k and a.row(r),
// and a.tokens and a.store<Planes>(r, c, sums), which writes one lane's outputs
// (generic_ring_launch.cuh CallArgs).

#include "ops/generic/generic_ring_codecs.cuh"
#include "ops/generic/generic_ring_shape.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::ring {

// The call's scratch: the quantized activation (of a Direct tile none), `columns` int8 columns
// (RingTile; a token's planes side by side), and the sums the CTAs leave one another.
//   codes   [tokens x planes, K] int8. A column's 256 values of a superblock are 16 chunks of 16
//           bytes, chunk 4j + c the eight values of the first block of pair j (the codec's kPair)
//           that lane column c takes (its kOrder), then of its second: the two words of an int8
//           MMA's B operand.
//   scales  [K / 32, columns] FP32.
//   sums    [K / 256, columns, 8] BF16, a block's scale times the sum of its codes, of a second
//           plane what BF16 dropped of that; null for a codec without mins.
//   parts   [ctas, rows / 16, columns / 8, 32] FP32 x 4: what a CTA leaves of the tile its share
//           begins in.
struct Activation {
    std::uint8_t* codes = nullptr;
    float* scales       = nullptr;
    std::uint16_t* sums = nullptr;
    float4* parts       = nullptr;
};

inline constexpr int kQuantizeThreads = 256;
// The word of a part that has not come: a NaN, which a sum that is that very one is not left as.
inline constexpr unsigned kMissing = 0xffffffffU;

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

// 32 BF16 values of a token (their four 16-byte words) in `Planes` int8 columns, amax their largest
// magnitude: of one plane the codes rint(x 127 / amax); of two the high and the low byte, both
// signed, of rint(x 32639 / amax).
template <int Planes>
struct QuantizedBlock {
    unsigned words[Planes][8]; // four codes each
    float scales[Planes];
    std::uint16_t sums[Planes]; // Activation::sums
};

template <int Planes>
__device__ __forceinline__ QuantizedBlock<Planes> quantize_block(const uint4 (&x)[4]) {
    constexpr float kSteps = Planes == 2 ? 32639.0F : 127.0F;
    float v[32], amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned u[4] = {x[i].x, x[i].y, x[i].z, x[i].w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j]     = __uint_as_float(u[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000U);
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float inverse = amax > 0.0F ? kSteps / amax : 0.0F, scale = amax / kSteps;
    // The code by adding 1.5 x 2^23, whose last place is one: it is the low bits of the sum's, and
    // the high byte the next eight once half a low byte is added.
    constexpr float kRound        = 12582912.0F;
    constexpr unsigned kRoundBits = 0x4B400000U;
    QuantizedBlock<Planes> out;
    unsigned total = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned q[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            q[j] = __float_as_uint(__fadd_rn(v[4 * i + j] * inverse, kRound));
            total += q[j];
        }
        out.words[Planes - 1][i] =
            __byte_perm(__byte_perm(q[0], q[1], 0x0040), __byte_perm(q[2], q[3], 0x0040), 0x5410);
        if constexpr (Planes == 2) {
            out.words[0][i] = __byte_perm(__byte_perm(q[0] + 128U, q[1] + 128U, 0x0051),
                                          __byte_perm(q[2] + 128U, q[3] + 128U, 0x0051), 0x5410);
        }
    }
    out.scales[0]          = Planes == 2 ? 256.0F * scale : scale;
    out.scales[Planes - 1] = scale;
    float left             = scale * static_cast<float>(static_cast<int>(total - 32U * kRoundBits));
#pragma unroll
    for (int plane = 0; plane < Planes; ++plane) {
        const __nv_bfloat16 part = __float2bfloat16_rn(left);
        left -= __bfloat162float(part);
        out.sums[plane] = *reinterpret_cast<const std::uint16_t*>(&part);
    }
    return out;
}

// Where block b of a stage lies in a column's 16 chunks for a codec of that kPair: in chunks
// `chunk` + c, a lane column c each, the first or the second eight bytes. And the two words lane
// column c multiplies of it (the codec's kOrder).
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

// A thread quantizes one 32-value block of a token for a codec of that kPair and kOrder, and the
// grid's threads set the `parts` words of out.parts to kMissing. A template so that the codecs'
// translation units share one kernel.
template <int Planes>
__global__ __launch_bounds__(kQuantizeThreads) void ring_quantize_kernel(const __nv_bfloat16* x,
                                                                         int ldx, int k, int tokens,
                                                                         int columns, int pair,
                                                                         int order, Activation out,
                                                                         int parts) {
    wait_for_producer();
    release_dependents();
    const int task = static_cast<int>(blockIdx.x) * kQuantizeThreads + threadIdx.x;
    for (int i = task; i < parts; i += gridDim.x * kQuantizeThreads) {
        const float missing = __uint_as_float(kMissing);
        out.parts[i]        = make_float4(missing, missing, missing, missing);
    }
    const int blocks = k / 32;
    if (task >= blocks * tokens) return;
    const int token = task / blocks, b = task - token * blocks;
    const auto* from  = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(token) * ldx +
                                                       static_cast<std::size_t>(b) * 32);
    const uint4 in[4] = {from[0], from[1], from[2], from[3]};
    const QuantizedBlock<Planes> q = quantize_block<Planes>(in);
    const int stage = b >> 3, block = b & 7;
    const BlockPlace at = place_of(pair, block);
#pragma unroll
    for (int plane = 0; plane < Planes; ++plane) {
        const int column = token * Planes + plane;
        std::uint8_t* to = out.codes + static_cast<std::size_t>(column) * k + stage * 256 +
                           at.chunk * 16 + at.second * 8;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            *reinterpret_cast<uint2*>(to + 16 * c) = lane_words(q.words[plane], order, c);
        }
        out.scales[static_cast<std::size_t>(b) * columns + column] = q.scales[plane];
        if (out.sums != nullptr) {
            out.sums[(static_cast<std::size_t>(stage) * columns + column) * 8 + block] =
                q.sums[plane];
        }
    }
}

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

__device__ __forceinline__ bool is_missing(float v) { return __float_as_uint(v) == kMissing; }

// Leaves four sums for another CTA at `p`, and reads what is there of them. Relaxed, not weak:
// ptxas takes weak memory for unchanged within a kernel and drops the loop that waits for them, asm
// volatile or not.
__device__ __forceinline__ void leave_sums(float4* p, const float (&sum)[4]) {
    const auto sent = [](float v) { return is_missing(v) ? __uint_as_float(0x7fffffffU) : v; };
    asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"l"(p), "f"(sent(sum[0])),
                 "f"(sent(sum[1])), "f"(sent(sum[2])), "f"(sent(sum[3])));
}

__device__ __forceinline__ float4 load_sums(const float4* p) {
    float4 v;
    asm volatile("ld.relaxed.gpu.global.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void add_sums(float (&sum)[4], float4 v) {
    sum[0] += v.x;
    sum[1] += v.y;
    sum[2] += v.z;
    sum[3] += v.w;
}

template <class C>
[[nodiscard]] constexpr RingCodec shared_of() {
    return {C::kRow, C::kMin, C::kTable};
}

// The shared memory of a tile (ring_shared_bytes), in bytes from ring_smem: the codec's tables, a
// weight stage a slot and half, an activation stage a slot and superblock of the unit, the second
// half's sums.
template <class C, int Columns, int Rows, int Superblocks>
struct TileMemory {
    static constexpr RingCodec kCodec  = shared_of<C>();
    static constexpr int kHalfRows   = Rows * Superblocks / 2; // the weight rows a half multiplies
    static constexpr int kWeight     = kHalfRows * C::kRow;
    static constexpr int kActivation = ring_activation_bytes(kCodec, Columns);
    static constexpr int kActivationAt = C::kTable + 4 * kWeight;
    static constexpr int kSumsAt       = kActivationAt + 2 * Superblocks * kActivation;
    // Within an activation stage, past its codes.
    static constexpr int kScalesAt    = Columns * 256;
    static constexpr int kGroupSumsAt = kScalesAt + Columns * 32;

    // A column's chunk of codes there: odd columns' swapped by four, two bank groups of the LDS.
    __device__ __forceinline__ static int chunk_at(int column, int chunk) {
        return column * 256 + ((chunk ^ ((column & 1) << 2)) << 4);
    }

    static_assert(kWeight % 128 == 0 && C::kTable % 128 == 0,
                  "the chunks' swizzle is an XOR of the address");
    static_assert(kSumsAt + (Superblocks - 1) * 4 * Rows * Columns ==
                  ring_shared_bytes(kCodec, {Columns, Rows, Superblocks}));
};

// The block of a stage's activation a thread quantizes (Direct), block `thread` % 8 of token
// `thread` / 8: loaded beside the stage's copies and quantized into shared memory after the
// products of the unit before.
template <class C, class M, int Columns, int Planes>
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
        std::uint8_t* to               = ring_smem + stage;
        const int block                = thread & 7;
        const QuantizedBlock<Planes> q = quantize_block<Planes>(x);
        const BlockPlace at            = place_of(C::kPair, block);
#pragma unroll
        for (int plane = 0; plane < Planes; ++plane) {
            const int column = (thread >> 3) * Planes + plane;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                *reinterpret_cast<uint2*>(to + M::chunk_at(column, at.chunk + c) + at.second * 8) =
                    lane_words(q.words[plane], C::kOrder, c);
            }
            *reinterpret_cast<float*>(to + M::kScalesAt + 4 * (block * Columns + column)) =
                q.scales[plane];
            if constexpr (C::kMin) {
                *reinterpret_cast<std::uint16_t*>(to + M::kGroupSumsAt + 2 * (column * 8 + block)) =
                    q.sums[plane];
            }
        }
        stage = -1;
    }
};

// The tile RingTile{Columns, Rows, Superblocks, Planes} of codec C. A lane holds, for the eight
// columns of each n, the sums of its half's rows 16 warp + q (0, 1) and that + 8 (2, 3) for columns
// 8n + 2c (0, 2) and 8n + 2c + 1.
//
// A CTA waits at the end of its share, for the later CTAs its last tile goes on in. They leave
// their sums before they wait themselves, and those that lie inside the tile wait for none, so at
// most one CTA of a grid waits for one that has not started: two places on the device are enough
// for the grid to end, whatever else runs. This counts on CTAs starting in the order of their
// index, which CUDA does not promise, and on nothing past it; ring grids of other priorities
// started meanwhile take a place more each. check_ring_cuts (test_generic_linear.cpp) runs every
// cut with all SMs but two held by other kernels: a board that starts CTAs otherwise stops there.
template <class C, int Columns, int Rows, int Superblocks, int Planes, bool Direct, class Args>
__global__ __launch_bounds__(2 * Rows * Superblocks) void ring_kernel(Args a, Activation x,
                                                                      RingGrid grid) {
    using M                     = TileMemory<C, Columns, Rows, Superblocks>;
    constexpr bool kPair        = Superblocks == 2;
    constexpr int kTiles        = Columns / 8;
    constexpr int kHalfThreads  = Rows * Superblocks;
    constexpr int kActivationBy = kPair ? kHalfThreads : 2 * kHalfThreads; // the threads a stage

    const int thread = static_cast<int>(threadIdx.x), half = thread >= kHalfThreads ? 1 : 0;
    const Lane l = lane_of(thread - half * kHalfThreads);
    // The half's part of a unit: its superblock, or its first row.
    const int block_at = kPair ? half : 0, row_at = kPair ? 0 : half * M::kHalfRows;
    const int cta = static_cast<int>(blockIdx.x), superblocks = a.k / kRingStageK;
    // The first unit of CTA i's share.
    const auto share = [&](int i) {
        return static_cast<int>(static_cast<unsigned>(i) *
                                static_cast<unsigned>(grid.tiles * grid.steps) / gridDim.x);
    };
    const int first = share(cta), end = share(cta + 1);
    const auto weight_stage = [&](int slot) { return C::kTable + (2 * slot + half) * M::kWeight; };
    const auto activation_stage = [&](int slot) {
        return M::kActivationAt + (Superblocks * slot + block_at) * M::kActivation;
    };

    C::tables(thread, 2 * kHalfThreads);
    AsyncCopies copies;
    // The copies of a unit into a slot: an odd K ends with the first superblock of a pair.
    const auto load_weight = [&](int tile, int step, int slot) {
        const int s = Superblocks * step + block_at;
        if (s < superblocks) {
            C::stage(copies, a, tile * Rows + row_at, s, weight_stage(slot), l.tid, M::kHalfRows);
        }
    };
    // 16-byte copies: a column's 16 chunks, then four columns' scales a copy, then a column's eight
    // sums. The columns past the last token's repeat it.
    static_assert(!Direct || kActivationBy == Columns / Planes * 8, "a thread a block of a stage");
    OwnBlock<C, M, Columns, Planes> own;
    const auto load_activation = [&](int step, int slot) {
        const int s = Superblocks * step + block_at;
        if (s >= superblocks) return;
        const unsigned to = activation_stage(slot);
        if constexpr (Direct) {
            own.load(a, s, to, thread % kActivationBy);
            return;
        }
        const auto at     = static_cast<std::size_t>(s) * Columns;
        for (int i = thread % kActivationBy; i < Columns * (C::kMin ? 19 : 18);
             i += kActivationBy) {
            if (i < Columns * 16) {
                const int t = i >> 4, chunk = i & 15, last = a.tokens * Planes - 1;
                copies.copy16_cached(to + M::chunk_at(t, chunk),
                                     x.codes + static_cast<std::size_t>(min(t, last)) * a.k +
                                         s * 256 + chunk * 16);
            } else if (i < Columns * 18) {
                const int f = i - Columns * 16;
                copies.copy16_cached(to + M::kScalesAt + f * 16, x.scales + at * 8 + f * 4);
            } else {
                const int t = i - Columns * 18;
                copies.copy16_cached(to + M::kGroupSumsAt + t * 16, x.sums + (at + t) * 8);
            }
        }
    };

    float sum[kTiles][4]   = {};
    const auto shared_sums = [&](int n) {
        return reinterpret_cast<float4*>(ring_smem + M::kSumsAt +
                                         ((l.warp * kTiles + n) * 32 + l.lane) * sizeof(float4));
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
                for (int n = 0; n < kTiles; ++n) add_sums(sum[n], *shared_sums(n));
            }
            if (begin < first) {
#pragma unroll
                for (int n = 0; n < kTiles; ++n) leave_sums(parts_of(cta, n), sum[n]);
            } else {
                for (int i = cta + 1;
                     i < static_cast<int>(gridDim.x) && share(i) < begin + grid.steps; ++i) {
                    // Every sum is asked for at once: one trip to L2 a try, not one a sum.
                    float4 left[kTiles];
                    bool missing;
                    do {
                        missing = false;
#pragma unroll
                        for (int n = 0; n < kTiles; ++n) left[n] = load_sums(parts_of(i, n));
#pragma unroll
                        for (int n = 0; n < kTiles; ++n) {
                            missing |= is_missing(left[n].x) || is_missing(left[n].y) ||
                                       is_missing(left[n].z) || is_missing(left[n].w);
                        }
                    } while (missing);
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) {
                        add_sums(sum[n], left[n]);
                        if constexpr (Direct) {
                            const float missing = __uint_as_float(kMissing);
                            *parts_of(i, n)     = make_float4(missing, missing, missing, missing);
                        }
                    }
                }
                a.template store<Planes>(tile * Rows + row_at + l.warp * 16 + l.q, l.c, sum);
            }
        }
#pragma unroll
        for (int n = 0; n < kTiles; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0F;
    };

    int tile = first / grid.steps, step = first - tile * grid.steps;
    // The weight does not depend on the quantizer: the first unit's loads while that still runs.
    load_weight(tile, step, 0);
    wait_for_producer();
    load_activation(step, 0);
    copies.commit();
    if constexpr (Direct) own.quantize(thread % kActivationBy);

    int closing = -1; // the tile to close
    // The min product's operands of the half's last even superblock: an MMA takes two stages'
    // groups.
    unsigned mins[4] = {}, held[kTiles] = {};
    bool odd = false;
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
            const unsigned weight = weight_stage(slot), act = activation_stage(slot);
            typename C::St state;
            C::begin(a, tile * Rows + row_at, s, weight, M::kHalfRows, l, state);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned codes[2][4];
                float scales[2][2][2];
                C::pair(weight, M::kHalfRows, l, j, state, codes, scales);
                const int block = C::kPair == 1 ? 2 * j : 4 * (j >> 1) + (j & 1);
#pragma unroll
                for (int n = 0; n < kTiles; ++n) {
                    const int t = n * 8 + l.q;
                    const uint4 b          = shared_load<uint4>(act + M::chunk_at(t, j * 4 + l.c));
                    const unsigned v[2][2] = {{b.x, b.y}, {b.z, b.w}};
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const float2 xs = shared_load<float2>(
                            act + M::kScalesAt +
                            4 * ((block + g * C::kPair) * Columns + n * 8 + 2 * l.c));
                        int d[4];
                        if constexpr (C::kGroup == 32) {
                            mma_s8_k32(d, codes[g], v[g][0], v[g][1]);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                sum[n][i] =
                                    fmaf(scales[g][0][i >> 1] * ((i & 1) != 0 ? xs.y : xs.x),
                                         static_cast<float>(d[i]), sum[n][i]);
                            }
                        } else {
                            int e[4];
                            mma_s8_k16(d, codes[g][0], codes[g][1], v[g][0]);
                            mma_s8_k16(e, codes[g][2], codes[g][3], v[g][1]);
#pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                sum[n][i] =
                                    fmaf((i & 1) != 0 ? xs.y : xs.x,
                                         fmaf(scales[g][1][i >> 1], static_cast<float>(e[i]),
                                              scales[g][0][i >> 1] * static_cast<float>(d[i])),
                                         sum[n][i]);
                            }
                        }
                    }
                }
            }
            if constexpr (C::kMin && Planes == 2) {
                // A stage a product: the mins of its eight groups and what BF16 dropped of them,
                // on the same group sums.
                const unsigned both[4] = {C::min2(state, 0, l.c), C::min2(state, 1, l.c),
                                          C::min2_rest(state, 0, l.c), C::min2_rest(state, 1, l.c)};
#pragma unroll
                for (int n = 0; n < kTiles; ++n) {
                    const unsigned b =
                        shared_load<unsigned>(act + M::kGroupSumsAt + (n * 8 + l.q) * 16 + 4 * l.c);
                    mma_bf16_k16(sum[n], both, b, b);
                }
            } else if constexpr (C::kMin) {
                const unsigned m0 = C::min2(state, 0, l.c), m1 = C::min2(state, 1, l.c);
                if (!odd) {
                    mins[0] = m0;
                    mins[1] = m1;
                } else {
                    mins[2] = m0;
                    mins[3] = m1;
                }
#pragma unroll
                for (int n = 0; n < kTiles; ++n) {
                    const unsigned b =
                        shared_load<unsigned>(act + M::kGroupSumsAt + (n * 8 + l.q) * 16 + 4 * l.c);
                    if (odd) {
                        mma_bf16_k16(sum[n], mins, held[n], b);
                    } else {
                        held[n] = b;
                    }
                }
                odd = !odd;
            }
        }
        if constexpr (Direct) own.quantize(thread % kActivationBy);
        if (closes) {
            if constexpr (C::kMin) {
                if (odd) { // the half's superblocks of the tile were odd
                    mins[2] = mins[3] = 0;
#pragma unroll
                    for (int n = 0; n < kTiles; ++n) mma_bf16_k16(sum[n], mins, held[n], 0U);
                    odd = false;
                }
            }
            if (kPair && half == 1) {
#pragma unroll
                for (int n = 0; n < kTiles; ++n) {
                    *shared_sums(n) = make_float4(sum[n][0], sum[n][1], sum[n][2], sum[n][3]);
                }
            }
            closing = tile;
        }
        tile = next_tile;
        step = next_step;
    }
}

} // namespace ninferno::ops::detail::generic::ring
