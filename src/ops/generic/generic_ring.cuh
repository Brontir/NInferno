#pragma once

// The int8 ring tile (Family::RingMma): block-quantized weights times int8 activations at the
// speculative-verify widths, 5 to 64 tokens.
//
// Tile. A CTA takes 16 weight rows a warp, every token of the call (up to 64 columns) and a range
// of K. A ring of stages in shared memory, each one 256-value superblock of K, holds the raw weight
// blocks and the quantized activation; cp.async fills it a stage ahead, so the loads of one stage
// run under the MMAs of the stage before. One barrier a stage. The codes are decoded after
// ldmatrix, in registers (generic_ring_codecs.cuh): the weight crosses shared memory once and each
// activation value is read from L2 once a CTA, which is what the narrower tiles spend their time on
// at these widths (RTX 3090, 4090, 5090: 1.35 to 2.4 times the time DRAM needs for the weight).
//
// Arithmetic. The activation has one scale per 32 values. An int8 MMA gives a group's dot product
// exactly, and FP32 adds it times the two scales. The mins of a K-quant are a second matrix
// product, the groups' negated mins times the activation's group sums (its scale times the sum of
// its codes), on BF16 MMAs of 16 groups.
//
// Few rows. Where the tiles are fewer than the SMs, K is split over the tile's `parts` CTAs: each
// but the last leaves its sums in the workspace and counts itself in the tile's flag, and the last
// adds them in part order and writes the output. The parts before it were dispatched before it, so
// they finish whatever SM it waits on. The quantizer clears the flags of its call.
//
// Launch order. The quantizer waits for the kernel that wrote x, then lets the tile start: the tile
// copies its first weights before it waits for the quantizer. It lets the next kernel start when
// its K loop is done, which like every dependent waits for it before it reads or writes.
//
// Standalone but for CUDA's headers: the launch (generic_ring.cu) and the lab harness instantiate
// the same templates. `Args` is the call: the codec's a.codes, a.high, a.scales, a.k and a.row(r),
// and a.tokens and a.store(r, t, sums), which writes one lane's outputs (generic_ring.cu RingArgs).

#include "ops/generic/generic_ring_codecs.cuh"
#include "ops/generic/generic_ring_shape.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail::generic::ring {

// The call's scratch: the quantized activation of `columns` token columns (ring_columns), and what
// the K parts of a tile share.
//   codes   [tokens, K] int8. A token's 256 values of a stage are 16 chunks of 16 bytes, chunk
//           4j + c the values 4c .. 4c + 3 and 16 + 4c .. 19 + 4c of the first block of pair j
//           (the codec's kPair), then of its second: the two words of an int8 MMA's B operand.
//   scales  [K / 32, columns] FP32, the block's amax / 127.
//   sums    [K / 256, columns, 8] BF16, a block's scale times the sum of its codes; null for a
//           codec without mins.
//   parts   [tiles, parts - 1, columns / 8, threads] FP32 x 4, null where K is not split.
//   flags   [tiles], the parts of a tile that have left their sums.
struct Activation {
    std::uint8_t* codes = nullptr;
    float* scales       = nullptr;
    std::uint16_t* sums = nullptr;
    float4* parts       = nullptr;
    int* flags          = nullptr;
};

inline constexpr int kQuantizeThreads = 256;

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

// A thread quantizes one 32-value block of a token: rint(x 127 / amax). `tiles`: the flags to
// clear, no more than a CTA's threads (K is split only where the tiles are fewer than the SMs).
__global__ __launch_bounds__(kQuantizeThreads) void ring_quantize_kernel(const __nv_bfloat16* x,
                                                                         int ldx, int k, int tokens,
                                                                         int pair, Activation out,
                                                                         int tiles) {
    wait_for_producer();
    release_dependents();
    const int blocks = k / 32;
    const int task   = static_cast<int>(blockIdx.x) * kQuantizeThreads + threadIdx.x;
    if (task < tiles) out.flags[task] = 0;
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
    const int columns = ring_columns(tokens);
    const float scale = amax / 127.0F;

    out.scales[static_cast<std::size_t>(b) * columns + token] = scale;
    if (out.sums != nullptr) {
        const __nv_bfloat16 s = __float2bfloat16_rn(scale * static_cast<float>(sum));
        out.sums[(static_cast<std::size_t>(stage) * columns + token) * 8 + block] =
            *reinterpret_cast<const std::uint16_t*>(&s);
    }
}

// Bytes a stage holds of `columns` tokens (codes, scales, the sums of a codec with mins), and of a
// whole tile, on 128 bytes: the chunks' swizzle is an XOR of the address.
template <class C>
[[nodiscard]] __host__ __device__ constexpr int activation_bytes(int columns) {
    return columns * (256 + 32 + (C::kMin ? 16 : 0));
}

template <class C>
[[nodiscard]] __host__ __device__ constexpr int stage_bytes(int warps, int columns) {
    return (16 * warps * C::kRow + activation_bytes<C>(columns) + 127) / 128 * 128;
}

__device__ __forceinline__ void commit_copies() { asm volatile("cp.async.commit_group;\n" ::); }

template <int Groups>
__device__ __forceinline__ void wait_copies() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(Groups));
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

// A load that reads the other CTAs' sums from L2.
__device__ __forceinline__ float4 load_uncached(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

// The tile of codec C over 8 NT token columns. A lane holds, for each column tile n, the sums of
// tile rows 16 warp + q (0, 1) and that + 8 (2, 3) for tokens 8n + 2c (0, 2) and 8n + 2c + 1.
template <class C, int NT, class Args>
__global__ __launch_bounds__(32 * kRingMaxWarps) void ring_kernel(Args a, Activation x,
                                                                  RingShape h) {
    constexpr int kColumns = 8 * NT;
    const Lane l           = this_lane();
    const int rows = h.tile_rows(), threads = h.threads();
    const int stage_size = stage_bytes<C>(h.warps, kColumns), ring_size = h.stages * stage_size;
    const int codes_at = rows * C::kRow, scales_at = codes_at + kColumns * 256,
              sums_at = scales_at + kColumns * 32;
    const int tile    = static_cast<int>(blockIdx.x) / h.parts;
    const int part    = static_cast<int>(blockIdx.x) - tile * h.parts;
    const int row0 = tile * rows, all = a.k / kRingStageK;
    const int first = all * part / h.parts, end = all * (part + 1) / h.parts;

    const auto copy_weight = [&](int s, unsigned to) {
        if (s < end) C::stage(a, row0, s, to, l.tid, rows);
    };
    // 16-byte copies: a token's 16 chunks (odd tokens' swapped by four, two bank groups of the
    // LDS), then four tokens' scales a copy, then a token's eight sums.
    const auto copy_activation = [&](int s, unsigned to) {
        if (s >= end) return;
        const auto at = static_cast<std::size_t>(s) * kColumns;
        for (int i = l.tid; i < kColumns * (C::kMin ? 19 : 18); i += threads) {
            if (i < kColumns * 16) {
                const int t = i >> 4, chunk = i & 15;
                copy16(to + codes_at + t * 256 + ((chunk ^ ((t & 1) << 2)) << 4),
                       x.codes + static_cast<std::size_t>(min(t, a.tokens - 1)) * a.k + s * 256 +
                           chunk * 16);
            } else if (i < kColumns * 18) {
                const int f = i - kColumns * 16;
                copy16(to + scales_at + f * 16, x.scales + at * 8 + f * 4);
            } else {
                const int t = i - kColumns * 18;
                copy16(to + sums_at + t * 16, x.sums + (at + t) * 8);
            }
        }
    };

    float sum[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[n][i] = 0.0F;
    }
    // The weight does not depend on the quantizer: its first stages load while that still runs.
    for (int i = 0; i < h.stages - 1; ++i) copy_weight(first + i, i * stage_size);
    wait_for_producer();
    for (int i = 0; i < h.stages - 1; ++i) {
        copy_activation(first + i, i * stage_size);
        commit_copies();
    }

    int current = 0, next = (h.stages - 1) * stage_size;
    // The min product's operands of the last even stage: its MMA takes two stages' groups.
    unsigned mins[4] = {0, 0, 0, 0}, held[NT];
    bool half        = false;
    for (int s = first; s < end; ++s) {
        if (h.stages == 2) {
            wait_copies<0>();
        } else if (h.stages == 3) {
            wait_copies<1>();
        } else {
            wait_copies<2>();
        }
        __syncthreads();
        copy_weight(s + h.stages - 1, next);
        copy_activation(s + h.stages - 1, next);
        commit_copies();
        const unsigned at = current;
        current += stage_size;
        if (current == ring_size) current = 0;
        next += stage_size;
        if (next == ring_size) next = 0;

        typename C::St state;
        C::begin(a, row0, s, at, rows, l, state);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned codes[2][4];
            float scales[2][2][2];
            C::pair(at, rows, l, j, state, codes, scales);
            const int block = C::kPair == 1 ? 2 * j : 4 * (j >> 1) + (j & 1);
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int t            = n * 8 + l.q;
                const uint4 b          = shared_load<uint4>(at + codes_at + t * 256 +
                                                            (((j * 4 + l.c) ^ ((t & 1) << 2)) << 4));
                const unsigned v[2][2] = {{b.x, b.y}, {b.z, b.w}};
#pragma unroll
                for (int g = 0; g < 2; ++g) {
                    const float2 xs = shared_load<float2>(
                        at + scales_at + 4 * ((block + g * C::kPair) * kColumns + n * 8 + 2 * l.c));
                    int d[4];
                    if constexpr (C::kGroup == 32) {
                        mma_s8_k32(d, codes[g], v[g][0], v[g][1]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sum[n][i] = fmaf(scales[g][0][i >> 1] * ((i & 1) != 0 ? xs.y : xs.x),
                                             static_cast<float>(d[i]), sum[n][i]);
                        }
                    } else {
                        int e[4];
                        mma_s8_k16(d, codes[g][0], codes[g][1], v[g][0]);
                        mma_s8_k16(e, codes[g][2], codes[g][3], v[g][1]);
#pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            sum[n][i] = fmaf((i & 1) != 0 ? xs.y : xs.x,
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
            if (!half) {
                mins[0] = m0;
                mins[1] = m1;
            } else {
                mins[2] = m0;
                mins[3] = m1;
            }
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const unsigned b =
                    shared_load<unsigned>(at + sums_at + (n * 8 + l.q) * 16 + 4 * l.c);
                if (half) {
                    mma_bf16_k16(sum[n], mins, held[n], b);
                } else {
                    held[n] = b;
                }
            }
            half = !half;
        }
    }
    if constexpr (C::kMin) {
        if (half) { // an odd number of stages
            mins[2] = mins[3] = 0;
#pragma unroll
            for (int n = 0; n < NT; ++n) mma_bf16_k16(sum[n], mins, held[n], 0U);
        }
    }
    release_dependents();

    if (h.parts > 1) {
        const int others = h.parts - 1;
        float4* shared   = x.parts + static_cast<std::size_t>(tile) * others * NT * threads;
        if (part < others) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                shared[(part * NT + n) * threads + l.tid] =
                    make_float4(sum[n][0], sum[n][1], sum[n][2], sum[n][3]);
            }
            __threadfence();
            __syncthreads();
            if (l.tid == 0) atomicAdd(x.flags + tile, 1);
            return;
        }
        if (l.tid == 0) {
            const volatile int* done = x.flags + tile;
            while (*done < others) {}
            __threadfence();
        }
        __syncthreads();
        for (int o = 0; o < others; ++o) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const float4 v = load_uncached(shared + (o * NT + n) * threads + l.tid);
                sum[n][0] += v.x;
                sum[n][1] += v.y;
                sum[n][2] += v.z;
                sum[n][3] += v.w;
            }
        }
    }
    a.store(row0 + l.warp * 16 + l.q, 2 * l.c, sum);
}

} // namespace ninferno::ops::detail::generic::ring
