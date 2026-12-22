#pragma once

// The int8 ring tile (Family::RingMma): block-quantized weights times int8 activations at the
// speculative-verify widths, 5 to 40 tokens.
//
// At these widths a call takes as long as its weight takes to read: without its arithmetic the
// kernel runs no shorter (lab, RTX 3060 at eight tokens: 166.6 against 166.0 us). So the tile reads
// the weight once, in whole DRAM sectors, and keeps every SM reading to the end.
//   - The work is a row of units, a tile of weight rows by a pair of superblocks of K, and CTA i of
//     g takes units [i U / g, (i + 1) U / g) (ring_grid): every CTA resident, all with one share.
//   - A CTA's warps are two halves, one a superblock of the pair, so a row's two blocks leave DRAM
//     together. The halves add up in shared memory at a tile's end.
//   - Shared memory is a ring of two slots. cp.async fills one with the raw weight blocks and the
//     quantized activation of the next unit while the MMAs run on the other, on across the tiles.
//   - The codes are decoded after ldmatrix, in registers (generic_ring_codecs.cuh): the weight
//     crosses shared memory once.
//
// Arithmetic. The activation has one scale per 32 values. An int8 MMA gives a group's dot product
// exactly, and FP32 adds it times the two scales. The mins of a K-quant are a second matrix
// product, the groups' negated mins times the activation's group sums (its scale times the sum of
// its codes), on BF16 MMAs of 16 groups.
//
// A tile cut by the end of a CTA's share is finished by the CTA it began in; the others leave their
// sums in the workspace. A word of them is its own signal: the quantizer sets the parts to
// kMissing, a NaN no sum is left as, and the reader takes a word once it holds anything else. The
// reader adds them in K order, so the bytes do not depend on which came first. It waits at the end
// of its share only, and only for CTAs that wait for none before they leave their sums: with CTAs
// dispatched in order the grid ends wherever two of them fit the device.
//
// Launch order. The quantizer waits for the kernel that wrote x, then lets the tile start: the tile
// copies its first weights before it waits for the quantizer. It lets the next kernel start when
// its last unit is multiplied, which like every dependent waits for it before it reads or writes.
//
// Standalone but for CUDA's headers: the launch (generic_ring.cu) and the lab harness instantiate
// the same templates. `Args` is the call: the codec's a.codes, a.high, a.scales, a.k and a.row(r),
// and a.tokens and a.store(r, t, sums), which writes one lane's outputs (generic_ring.cu CallArgs).

#include "ops/generic/generic_ring_codecs.cuh"
#include "ops/generic/generic_ring_shape.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::ring {

// The call's scratch: the quantized activation, `columns` token columns (RingTile), and the sums
// the CTAs leave one another.
//   codes   [tokens, K] int8. A token's 256 values of a superblock are 16 chunks of 16 bytes, chunk
//           4j + c the values 4c .. 4c + 3 and 16 + 4c .. 19 + 4c of the first block of pair j
//           (the codec's kPair), then of its second: the two words of an int8 MMA's B operand.
//   scales  [K / 32, columns] FP32, the block's amax / 127.
//   sums    [K / 256, columns, 8] BF16, a block's scale times the sum of its codes; null for a
//           codec without mins.
//   parts   [ctas, columns / 8, rows / 16, 32] FP32 x 4: what a CTA leaves of the tile its share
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

// A thread quantizes one 32-value block of a token, rint(x 127 / amax), and the grid's threads set
// the `parts` words of out.parts to kMissing.
__global__ __launch_bounds__(kQuantizeThreads) void ring_quantize_kernel(const __nv_bfloat16* x,
                                                                         int ldx, int k, int tokens,
                                                                         int columns, int pair,
                                                                         Activation out,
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
    const auto* from = reinterpret_cast<const uint4*>(x + static_cast<std::size_t>(token) * ldx +
                                                      static_cast<std::size_t>(b) * 32);
    float v[32], amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint4 w       = from[i];
        const unsigned u[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[8 * i + 2 * j]     = __uint_as_float(u[j] << 16);
            v[8 * i + 2 * j + 1] = __uint_as_float(u[j] & 0xffff0000U);
        }
    }
#pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    const float inverse = amax > 0.0F ? 127.0F / amax : 0.0F;
    int sum             = 0;
    unsigned word[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        unsigned w = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = __float2int_rn(v[4 * i + j] * inverse);
            w |= (static_cast<unsigned>(q) & 255U) << (8 * j);
            sum += q;
        }
        word[i] = w;
    }
    // The pair of blocks this one belongs to (the codec's kPair), and its place in it.
    const int stage = b >> 3, block = b & 7;
    const int of    = pair == 1 ? block >> 1 : (block >> 2) * 2 + (block & 1);
    const int which = pair == 1 ? block & 1 : (block >> 1) & 1;
    std::uint8_t* to =
        out.codes + static_cast<std::size_t>(token) * k + stage * 256 + of * 64 + which * 8;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        *reinterpret_cast<uint2*>(to + 16 * c) = make_uint2(word[c], word[4 + c]);
    }
    const float scale = amax / 127.0F;

    out.scales[static_cast<std::size_t>(b) * columns + token] = scale;
    if (out.sums != nullptr) {
        const __nv_bfloat16 s = __float2bfloat16_rn(scale * static_cast<float>(sum));
        out.sums[(static_cast<std::size_t>(stage) * columns + token) * 8 + block] =
            *reinterpret_cast<const std::uint16_t*>(&s);
    }
}

// 16 bytes through L1: an activation chunk is read by every CTA of the SM.
__device__ __forceinline__ void copy16_cached(unsigned to, const void* from) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(shared_address(to)),
                 "l"(from));
}

__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;\n" ::); }

__device__ __forceinline__ void wait_copies() { asm volatile("cp.async.wait_group 0;\n" ::); }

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

// A sum as it is left for another CTA.
__device__ __forceinline__ float left_sum(float v) {
    return is_missing(v) ? __uint_as_float(0x7fffffffU) : v;
}

// The four sums another CTA leaves at `p`, once they are there (read from L2).
__device__ __forceinline__ float4 take_sums(const float4* p) {
    float4 v;
    do {
        asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                     : "l"(p));
    } while (is_missing(v.x) || is_missing(v.y) || is_missing(v.z) || is_missing(v.w));
    return v;
}

__device__ __forceinline__ void add_sums(float (&sum)[4], float4 v) {
    sum[0] += v.x;
    sum[1] += v.y;
    sum[2] += v.z;
    sum[3] += v.w;
}

// The shared memory of a tile (ring_shared_bytes), in bytes from ring_smem: the weight stages, the
// activation stages, the second half's sums of the tile. A half's stage of a slot is stage
// 2 slot + half; an activation stage holds the codes, then the scales, then the group sums.
template <class C, int NT, int RT>
struct TileMemory {
    static constexpr RingCodec kCodec{C::kRow, C::kMin};
    static constexpr int kWeight       = ring_weight_bytes(kCodec, 16 * RT);
    static constexpr int kActivation   = ring_activation_bytes(kCodec, 8 * NT);
    static constexpr int kActivationAt = 4 * kWeight, kSumsAt = kActivationAt + 4 * kActivation;
    static constexpr int kScalesAt = 8 * NT * 256, kGroupSumsAt = kScalesAt + 8 * NT * 32;
    static_assert(kWeight % 128 == 0, "the chunks' swizzle is an XOR of the address");
    static_assert(kSumsAt + 512 * NT * RT == ring_shared_bytes(kCodec, {8 * NT, 16 * RT}));
};

// The tile of codec C: 8 NT token columns by 16 RT weight rows, two halves of RT warps. A lane
// holds, for each column tile n, the sums of tile rows 16 warp + q (0, 1) and that + 8 (2, 3) for
// tokens 8n + 2c (0, 2) and 8n + 2c + 1.
template <class C, int NT, int RT, class Args>
__global__ __launch_bounds__(64 * RT) void ring_kernel(Args a, Activation x, RingGrid grid) {
    using M                = TileMemory<C, NT, RT>;
    constexpr int kColumns = 8 * NT, kTileRows = 16 * RT, kHalfThreads = 32 * RT;

    const int thread = static_cast<int>(threadIdx.x), half = thread >= kHalfThreads ? 1 : 0;
    const Lane l  = lane_of(thread - half * kHalfThreads);
    const int cta = static_cast<int>(blockIdx.x), superblocks = a.k / kRingStageK;
    // The first unit of CTA i's share.
    const auto share = [&](int i) {
        return static_cast<int>(static_cast<unsigned>(i) *
                                static_cast<unsigned>(grid.tiles * grid.pairs) / gridDim.x);
    };
    const int first = share(cta), end = share(cta + 1);

    // The copies of a unit's superblock into a slot: K may end with the first half's.
    const auto load_weight = [&](int tile, int pair, int slot) {
        const int s = 2 * pair + half;
        if (s < superblocks) {
            C::stage(a, tile * kTileRows, s, (2 * slot + half) * M::kWeight, l.tid, kTileRows);
        }
    };
    // 16-byte copies: a token's 16 chunks (odd tokens' swapped by four, two bank groups of the
    // LDS), then four tokens' scales a copy, then a token's eight sums.
    const auto load_activation = [&](int pair, int slot) {
        const int s = 2 * pair + half;
        if (s >= superblocks) return;
        const unsigned to = M::kActivationAt + (2 * slot + half) * M::kActivation;
        const auto at     = static_cast<std::size_t>(s) * kColumns;
        for (int i = l.tid; i < kColumns * (C::kMin ? 19 : 18); i += kHalfThreads) {
            if (i < kColumns * 16) {
                const int t = i >> 4, chunk = i & 15;
                copy16_cached(to + t * 256 + ((chunk ^ ((t & 1) << 2)) << 4),
                              x.codes + static_cast<std::size_t>(min(t, a.tokens - 1)) * a.k +
                                  s * 256 + chunk * 16);
            } else if (i < kColumns * 18) {
                const int f = i - kColumns * 16;
                copy16_cached(to + M::kScalesAt + f * 16, x.scales + at * 8 + f * 4);
            } else {
                const int t = i - kColumns * 18;
                copy16_cached(to + M::kGroupSumsAt + t * 16, x.sums + (at + t) * 8);
            }
        }
    };

    float sum[NT][4]       = {};
    const auto shared_sums = [&](int n) {
        return reinterpret_cast<float4*>(ring_smem + M::kSumsAt +
                                         ((l.warp * NT + n) * 32 + l.lane) * sizeof(float4));
    };
    const auto parts_of = [&](int i, int n) {
        return x.parts + static_cast<std::size_t>((i * RT + l.warp) * NT + n) * 32 + l.lane;
    };
    // Ends a tile whose units of this share are done and lie in both halves: into the outputs with
    // the sums of the shares it goes on in, or for the CTA it began in.
    const auto close = [&](int tile) {
        const int begin = tile * grid.pairs;
        if (half == 0) {
#pragma unroll
            for (int n = 0; n < NT; ++n) add_sums(sum[n], *shared_sums(n));
            if (begin < first) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    *parts_of(cta, n) = make_float4(left_sum(sum[n][0]), left_sum(sum[n][1]),
                                                    left_sum(sum[n][2]), left_sum(sum[n][3]));
                }
            } else {
                for (int i = cta + 1;
                     i < static_cast<int>(gridDim.x) && share(i) < begin + grid.pairs; ++i) {
#pragma unroll
                    for (int n = 0; n < NT; ++n) add_sums(sum[n], take_sums(parts_of(i, n)));
                }
                a.store(tile * kTileRows + l.warp * 16 + l.q, 2 * l.c, sum);
            }
        }
#pragma unroll
        for (int n = 0; n < NT; ++n) sum[n][0] = sum[n][1] = sum[n][2] = sum[n][3] = 0.0F;
    };

    int tile = first / grid.pairs, pair = first - tile * grid.pairs;
    // The weight does not depend on the quantizer: the first unit's loads while that still runs.
    load_weight(tile, pair, 0);
    wait_for_producer();
    load_activation(pair, 0);
    commit_copies();

    int closing = -1; // the tile to close
    // The min product's operands of the last even superblock: its MMA takes two stages' groups.
    unsigned mins[4] = {}, held[NT] = {};
    bool odd = false;
    for (int unit = first;; ++unit) {
        const int slot       = (unit - first) & 1;
        const bool tile_ends = pair == grid.pairs - 1;
        const bool closes    = tile_ends || unit == end - 1;
        const int next_tile = tile_ends ? tile + 1 : tile, next_pair = tile_ends ? 0 : pair + 1;
        wait_copies();
        __syncthreads();
        if (unit + 1 < end) {
            load_weight(next_tile, next_pair, slot ^ 1);
            load_activation(next_pair, slot ^ 1);
        }
        commit_copies();
        if (unit == end) release_dependents();
        if (closing >= 0) {
            close(closing);
            closing = -1;
            // This unit closes a tile too: its sums come where the last ones were read.
            if (closes) __syncthreads();
        }
        if (unit == end) break;

        const int s = 2 * pair + half;
        if (s < superblocks) {
            const unsigned weight = (2 * slot + half) * M::kWeight;
            const unsigned act    = M::kActivationAt + (2 * slot + half) * M::kActivation;
            typename C::St state;
            C::begin(a, tile * kTileRows, s, weight, kTileRows, l, state);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned codes[2][4];
                float scales[2][2][2];
                C::pair(weight, kTileRows, l, j, state, codes, scales);
                const int block = C::kPair == 1 ? 2 * j : 4 * (j >> 1) + (j & 1);
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    const int t = n * 8 + l.q;
                    const uint4 b =
                        shared_load<uint4>(act + t * 256 + (((j * 4 + l.c) ^ ((t & 1) << 2)) << 4));
                    const unsigned v[2][2] = {{b.x, b.y}, {b.z, b.w}};
#pragma unroll
                    for (int g = 0; g < 2; ++g) {
                        const float2 xs = shared_load<float2>(
                            act + M::kScalesAt +
                            4 * ((block + g * C::kPair) * kColumns + n * 8 + 2 * l.c));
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
            if constexpr (C::kMin) {
                const unsigned m0 = C::min2(state, 0, l.c), m1 = C::min2(state, 1, l.c);
                if (!odd) {
                    mins[0] = m0;
                    mins[1] = m1;
                } else {
                    mins[2] = m0;
                    mins[3] = m1;
                }
#pragma unroll
                for (int n = 0; n < NT; ++n) {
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
        if (closes) {
            if constexpr (C::kMin) {
                if (odd) { // an odd number of superblocks
                    mins[2] = mins[3] = 0;
#pragma unroll
                    for (int n = 0; n < NT; ++n) mma_bf16_k16(sum[n], mins, held[n], 0U);
                    odd = false;
                }
            }
            if (half == 1) {
#pragma unroll
                for (int n = 0; n < NT; ++n) {
                    *shared_sums(n) = make_float4(sum[n][0], sum[n][1], sum[n][2], sum[n][3]);
                }
            }
            closing = tile;
        }
        tile = next_tile;
        pair = next_pair;
    }
}

} // namespace ninferno::ops::detail::generic::ring
