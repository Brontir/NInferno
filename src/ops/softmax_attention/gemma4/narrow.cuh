#pragma once

// A narrow call of the invariant route profile (--activations exact, prefill_routes.h): 1 to 16
// tokens of a causal layer in the bytes of the prefill kernel (kernel.cuh, Partial = false).
//
// That kernel folds the key tiles of a row block one after another, and its bytes depend on their
// order twice: a tile's weights are taken against the largest score so far, and the value sums are
// FP32 additions. One CTA a KV head does it, which for a decode step is one busy SM of the board.
// Here two kernels share the work and keep every operation and its order.
//   - gemma4_weigh_kernel. Scores depend on no order: each warp takes a key tile. The CTAs leave
//     one another their tiles' largest scores as signals, and with those of the tiles before its
//     own a warp has the base of its weights. It leaves the weights, the tile's rescale factor and
//     its sum in the workspace.
//   - gemma4_stream_kernel. The value sums stay a chain, but one of eight head dims, a warp each:
//     a tile is two MMAs of it. Helper warps keep the next tiles' values and weights in shared
//     memory, so the chain waits for its own MMAs alone.
//
// RTX 5090, Gemma 4 12B with BF16 rows, one token, us a layer, the prefill kernel and these two:
// a sliding layer at 1000 keys 48 and 12, the full layer at 1500 keys 117 and 12, at 14000 1074
// and 48.

#include "core/pdl.cuh"
#include "ops/common/math.cuh"
#include "ops/common/math.h"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/softmax_attention/gemma4/fp8_row.cuh"
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/kv_address.h"
#include "ops/softmax_attention/gemma4/narrow.h"

#include <cuda_bf16.h>
#include <math_constants.h>

#include <cstdint>

namespace ninferno::ops {

// What the two kernels leave one another. A row tile is the sixteen rows an MMA takes; `r` counts
// them over the launch: (batch row * KV heads + KV head) * row_tiles + row tile.
struct Gemma4NarrowMemory {
    // [r][key_tiles][3][32], a record a key tile: the A fragments of its first and of its last
    // sixteen keys' weights, a lane each, then a lane's {rescale of row gid, of row gid + 8, sum of
    // row gid's weights, of row gid + 8's}.
    uint4* weights;
    // [r][chunks][4], signals (ArenaPage::signals): the largest scores of a chunk's key tiles, a
    // row each. The second kernel sets them back.
    uint4* peaks;
    // The units handed out so far (ArenaPage::tickets); the second kernel sets it back.
    int* ticket;
    int key_tiles; // the most of a row tile
    int chunks;    // of them, Gemma4WeighTile::Tiles each
    int row_tiles; // the most of a call
    int batch;     // batch rows of the launch
    int rows_log2; // log2 of a token's rows, the query heads of a KV head: a tile has 16
    int heads_log2; // of the KV heads
};

// The kernels run for some 5 us, and a division of integers is thirty instructions to fetch: they
// shift where they can. a = quot * b + rem by b's reciprocal, for an a below 2^24: a launch has
// under two million units at 256 K keys of sixteen batch rows.
struct Gemma4Divided {
    int quot, rem;

    __device__ __forceinline__ Gemma4Divided(int a, int b, float inverse)
        : quot(static_cast<int>(static_cast<float>(a) * inverse)), rem(a - quot * b) {
        if (rem < 0) {
            --quot;
            rem += b;
        } else if (rem >= b) {
            ++quot;
            rem -= b;
        }
    }
};

// A row tile of a call: up to 16 / G of its tokens of one KV head, whose rows share key tiles.
struct Gemma4RowTile {
    int rows_log2;    // of a token: row m is one of the tile's token m >> rows_log2
    int first, count; // the call's tokens in it; count 0: none
    int lo, hi;       // the keys its key tiles start and end at
    int dead;         // the keys from lo on that no row of the call may read
    int p0, p_last, window;

    __device__ __forceinline__ bool live(int m) const { return m >> rows_log2 < count; }

    __device__ __forceinline__ int token(int m) const { return first + (m >> rows_log2); }

    // Row m's query head.
    __device__ __forceinline__ int head(int kv_head, int m) const {
        return (kv_head << rows_log2) + (m & ((1 << rows_log2) - 1));
    }

    // The last key row m sees; a padding column is the last real one again (gemma4_call_end).
    __device__ __forceinline__ int newest(int m) const { return min(p0 + token(m), p_last); }

    __device__ __forceinline__ int oldest(int m) const {
        return max(lo, window > 0 ? newest(m) - window + 1 : 0);
    }

    __device__ __forceinline__ int tiles() const { return count > 0 ? div_up(hi - lo, 32) : 0; }
};

// The positions of a call's first and last token.
__device__ __forceinline__ int2 gemma4_call_ends(const std::int32_t* positions, int tokens) {
    return make_int2(positions[0], gemma4_call_end(positions, tokens) - 1);
}

// The tokens of a call from `begin` on whose key tiles start at one key: those of a prefill row
// block, 32 rows on the grid of positions, start at the window of its first token. That is key 0
// for every block of a full layer, and of a sliding one until the window has filled.
struct Gemma4RowSpan {
    int begin, end; // tokens
    int lo;         // the key

    // `block`: tokens of a row block.
    __device__ __forceinline__ Gemma4RowSpan(const Gemma4AttentionArgs& a, int2 ends, int block,
                                             int begin_)
        : begin(begin_), end(a.tokens), lo(0) {
        if (a.window == 0) { return; }
        const auto origin = [&](int t) {
            return max(0, min((ends.x + t) & -block, ends.y) - a.window + 1);
        };
        lo  = origin(begin);
        end = ((ends.x + begin) | (block - 1)) + 1 - ends.x;
        while (end < a.tokens && origin(end) == lo) { end += block; }
        end = min(end, a.tokens);
    }
};

// Calls f(the tokens' span, its row tiles) for the spans of a call until one is true.
template <class F>
__device__ __forceinline__ void gemma4_row_spans(const Gemma4AttentionArgs& a, int rows_log2,
                                                 int2 ends, F&& f) {
    const int per = 16 >> rows_log2; // tokens a row tile
    for (int t = 0; t < a.tokens;) {
        const Gemma4RowSpan span(a, ends, 2 * per, t);
        if (f(span, (span.end - t + per - 1) >> (4 - rows_log2))) { return; }
        t = span.end;
    }
}

__device__ __forceinline__ int gemma4_row_tiles(const Gemma4AttentionArgs& a, int rows_log2,
                                                int2 ends) {
    int n = 0;
    gemma4_row_spans(a, rows_log2, ends, [&](const Gemma4RowSpan&, int tiles) {
        n += tiles;
        return false;
    });
    return n;
}

// Row tile `u` of a call, in the order of its tokens.
__device__ __forceinline__ Gemma4RowTile gemma4_row_tile(const Gemma4AttentionArgs& a,
                                                         int rows_log2, int2 ends, int u) {
    Gemma4RowTile r{};
    r.rows_log2 = rows_log2;
    r.window    = a.window;
    r.p0        = ends.x;
    r.p_last    = ends.y;
    gemma4_row_spans(a, rows_log2, ends, [&](const Gemma4RowSpan& span, int tiles) {
        if (u >= tiles) {
            u -= tiles;
            return false;
        }
        const int per = 16 >> rows_log2;
        r.first       = span.begin + u * per;
        r.count       = min(per, span.end - r.first);
        r.lo          = span.lo;
        r.hi          = min(r.p0 + r.first + r.count - 1, r.p_last) + 1;
        r.dead        = a.window > 0 ? max(0, r.p0 - a.window + 1 - r.lo) : 0;
        return true;
    });
    return r;
}

// Where a KV head's rows lie: a plane of the binding, its slot of a position.
struct Gemma4HeadPlane {
    std::int64_t elements; // before the plane in the layer's k and v
    const std::int32_t* table;
    int capacity;
    int first, slot; // a key none before which is read, and its slot

    // Slots of the 32 positions from `key` on: a slot storage's ring wraps at most once in them.
    struct Rows {
        const std::int32_t* table;
        int key, slot, capacity;

        __device__ __forceinline__ int operator()(int row) const {
            if (table != nullptr) { return detail::gemma4_kv_page_slot(table, key + row); }
            return slot + row >= capacity ? slot + row - capacity : slot + row;
        }
    };

    __device__ __forceinline__ Rows rows(int key) const {
        const int at = slot + key - first;
        return {table, key, at >= capacity ? at - capacity : at, capacity};
    }
};

template <int D>
__device__ __forceinline__ Gemma4HeadPlane gemma4_head_plane(const Gemma4AttentionArgs& a,
                                                             int batch_row, int kv_head,
                                                             const Gemma4RowTile& rows) {
    const int binding = detail::gemma4_kv_binding(a.kv, batch_row), first = rows.lo + rows.dead;
    return {detail::gemma4_kv_plane_offset(a.kv, binding) +
                static_cast<std::int64_t>(kv_head) * a.capacity * D,
            detail::gemma4_kv_table(a.kv, binding), a.capacity, first,
            a.kv.tables != nullptr ? 0 : first % a.capacity};
}

// A signal word nobody has left: no largest score has these bits, fmaxf returns no NaN.
inline constexpr unsigned kGemma4NoPeak = 0xffffffffU;

// Relaxed, not weak: ptxas takes weak memory for unchanged within a kernel and drops a loop that
// waits for it.
__device__ __forceinline__ void gemma4_leave_peak(uint4* p, float4 v) {
    asm volatile("st.relaxed.gpu.global.v4.f32 [%0], {%1,%2,%3,%4};\n" ::"l"(p), "f"(v.x), "f"(v.y),
                 "f"(v.z), "f"(v.w)
                 : "memory");
}

__device__ __forceinline__ float4 gemma4_await_peak(const uint4* p) {
    uint4 v;
    do {
        asm volatile("ld.relaxed.gpu.global.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                     : "l"(p)
                     : "memory");
    } while (v.x == kGemma4NoPeak || v.y == kGemma4NoPeak || v.z == kGemma4NoPeak ||
             v.w == kGemma4NoPeak);
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z),
                       __uint_as_float(v.w));
}

__device__ __forceinline__ float4 gemma4_larger(float4 a, float4 b) {
    return make_float4(fmaxf(a.x, b.x), fmaxf(a.y, b.y), fmaxf(a.z, b.z), fmaxf(a.w, b.w));
}

// Asks for a cache line and takes nothing of it: into the L2 for the next kernel.
__device__ __forceinline__ void gemma4_pull_line(const void* p) {
    [[maybe_unused]] unsigned taken;
    asm volatile("ld.global.cg.b32 %0, [%1];\n" : "=r"(taken) : "l"(p));
}

// ---- the weights -------------------------------------------------------------------------------

// The scores of a warp's sixteen rows with the 32 keys of its key tile, in the operations of the
// prefill kernel: a partial sum of each 128 head dims, the partials added in their order.
template <int D, bool Fp8>
struct Gemma4KeyScores {
    // FP8 codes reach the MMA straight from shared memory (kernel.cuh KDirect).
    static constexpr bool kDirect = Fp8 && kGemma4Fp8Hardware;
    static constexpr int kSteps   = D / 16; // of sixteen dims
    static constexpr int kParts = D / kGemma4Slice, kPartSteps = kSteps / kParts;

    unsigned q[kSteps][4]; // the rows' A fragments

    __device__ __forceinline__ void load_rows(const Gemma4AttentionArgs& a, const __nv_bfloat16* q_,
                                              const Gemma4RowTile& rows, int kv_head, int gid,
                                              int tig) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int m         = gid + 8 * r;
            const bool live     = rows.live(m);
            const auto* const x =
                q_ +
                (static_cast<std::int64_t>(rows.token(m)) * a.q_heads + rows.head(kv_head, m)) * D +
                (kDirect ? 4 : 2) * tig;
            const auto word = [&](int at) {
                return live ? __ldg(reinterpret_cast<const unsigned*>(x + at)) : 0U;
            };
#pragma unroll
            for (int s = 0; s < kSteps; ++s) {
                q[s][r]     = word(s * 16);
                q[s][2 + r] = word(s * 16 + (kDirect ? 2 : 8));
            }
        }
    }

    // One partial of the eight keys 8 nt .. 8 nt + 7 each, from the tile staged at `keys` with its
    // rows' `scale`s of the lane's four keys 8 nt + gid.
    __device__ __forceinline__ void part(int p, const unsigned char* keys, const float (&scale)[4],
                                         int lane, float (&s)[4][4]) const {
        const int gid = lane >> 2, tig = lane & 3;
        const unsigned base = smem_addr(keys);
        const auto add      = [&](float (&c)[4], int step, unsigned b0, unsigned b1) {
            mma_bf16_prepared(c[0], c[1], c[2], c[3], q[step][0], q[step][1], q[step][2],
                                   q[step][3], b0, b1);
        };
        if constexpr (kDirect) {
            const int row = (lane & 7) + (lane >> 3 & 1) * 8, odd = lane >> 4 & 1;
#pragma unroll
            for (int step = p * kPartSteps; step < (p + 1) * kPartSteps; step += 2) {
#pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    unsigned w[4];
                    ldmatrix_x4(w[0], w[1], w[2], w[3],
                                base + static_cast<unsigned>((nt * 8 + row) * D +
                                                             ((step + odd) ^ (row & 7)) * 16));
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const uint2 b = detail::gemma4_fp8x4_to_bf16(w[i], scale[nt + (i & 1)]);
                        add(s[nt + (i & 1)], step + (i >> 1), b.x, b.y);
                    }
                }
            }
        } else if constexpr (Fp8) {
#pragma unroll
            for (int step = p * kPartSteps; step < (p + 1) * kPartSteps; ++step) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int key = nt * 8 + gid;
                    const unsigned char* const at =
                        keys + (key * kSteps + (step ^ (key & 7))) * 16 + 2 * tig;
                    const unsigned w =
                        *reinterpret_cast<const unsigned short*>(at) |
                        static_cast<unsigned>(*reinterpret_cast<const unsigned short*>(at + 8))
                            << 16;
                    const uint2 b = detail::gemma4_fp8x4_to_bf16(w, scale[nt]);
                    add(s[nt], step, b.x, b.y);
                }
            }
        } else {
            const int swizzle = lane & 7, high = lane >> 3 & 1;
            const unsigned at =
                base + static_cast<unsigned>(((lane >> 4 & 1) * 8 + swizzle) * D * 2);
#pragma unroll
            for (int step = p * kPartSteps; step < (p + 1) * kPartSteps; ++step) {
#pragma unroll
                for (int nt = 0; nt < 4; nt += 2) {
                    unsigned b[4];
                    ldmatrix_x4(b[0], b[1], b[2], b[3],
                                at + static_cast<unsigned>(nt * 8 * D * 2 +
                                                           (((2 * step + high) ^ swizzle) << 4)));
                    add(s[nt], step, b[0], b[1]);
                    add(s[nt + 1], step, b[2], b[3]);
                }
            }
        }
    }

    // Row gid's scores with keys 8 nt + 2 tig and + 1, and row gid + 8's.
    __device__ __forceinline__ void run(const unsigned char* keys, const float (&scale)[4],
                                        int lane, float (&total)[4][4]) const {
#pragma unroll
        for (int p = 0; p < kParts; ++p) {
            float s[4][4] = {};
            part(p, keys, scale, lane, s);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                total[i >> 2][i & 3] =
                    p == 0 ? s[i >> 2][i & 3] : total[i >> 2][i & 3] + s[i >> 2][i & 3];
            }
        }
    }
};

// A persistent grid. Its CTAs take units, a chunk of key tiles for one row tile, by a ticket and
// chunk by chunk: the units a unit waits for have smaller tickets and have begun before it,
// whatever the device holds, and no CTA starts for keys the call does not have.
template <int D, bool Fp8>
__launch_bounds__(Gemma4WeighTile<D, Fp8>::Threads) __global__
    void gemma4_weigh_kernel(const Gemma4AttentionArgs args, const Gemma4NarrowMemory mem) {
    using Tile = Gemma4WeighTile<D, Fp8>;
    if (threadIdx.x == 0) { pdl::trigger_dependents(); }
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ int next_unit;
    __shared__ int4 calls[kGemma4NarrowBatch]; // of each batch row: {ends, row tiles}
    const float NegInf = -CUDART_INF_F, scale = args.scale_log2;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    unsigned char* const keys_s = smem + warp * Tile::KeyBytes;
    float* const scales_s       = reinterpret_cast<float*>(smem + Tile::ScalesAt) + warp * 32;

    if (threadIdx.x == 0) { next_unit = atomicAdd(mem.ticket, 1); }
    if (static_cast<int>(threadIdx.x) < mem.batch) {
        const int2 ends = gemma4_call_ends(args.positions + threadIdx.x * args.tokens, args.tokens);
        calls[threadIdx.x] =
            make_int4(ends.x, ends.y, gemma4_row_tiles(args, mem.rows_log2, ends), 0);
    }
    __syncthreads();
    // The most keys and row tiles a call of the launch has, of those there is memory for.
    int keys = 0, live = 0;
    for (int b = 0; b < mem.batch; ++b) {
        keys = max(keys, calls[b].y + 1);
        live = max(live, calls[b].z);
    }
    const int most  = min(div_up(keys, 32), mem.key_tiles);
    const int heads = mem.batch << mem.heads_log2, width = heads * live; // units a chunk
    const float per_width = __fdividef(1.0f, static_cast<float>(width)),
                per_live  = __fdividef(1.0f, static_cast<float>(live));
    for (int turn = 0;; ++turn) {
        const Gemma4Divided unit(next_unit, width, per_width);
        const int chunk = unit.quot;
        if (chunk * Tile::Tiles >= most) { return; }
        int taken = 0; // the unit after this one, asked for while this one's keys are on their way
        if (threadIdx.x == 0) { taken = atomicAdd(mem.ticket, 1); }

        const Gemma4Divided at(unit.rem, live, per_live);
        const int head_at = at.quot, u = at.rem, b = head_at >> mem.heads_log2,
                  kv_head        = head_at - (b << mem.heads_log2);
        const std::int64_t r     = static_cast<std::int64_t>(head_at) * mem.row_tiles + u;
        const Gemma4BatchRow row = gemma4_batch_row(args, b, D);
        const Gemma4RowTile rows =
            gemma4_row_tile(args, mem.rows_log2, make_int2(calls[b].x, calls[b].y), u);
        const int tiles = rows.tiles(), first = chunk * Tile::Tiles, k = first + warp;
        const int here = min(Tile::Tiles, tiles - first); // key tiles of the unit; none or fewer
        const int k0   = rows.lo + k * 32;
        const bool own = warp < here;

        Gemma4KeyScores<D, Fp8> scores;
        if (own) {
            const Gemma4HeadPlane plane = gemma4_head_plane<D>(args, row.batch_row, kv_head, rows);
            const auto slot_of          = plane.rows(k0);
            const int from              = rows.dead - k * 32,
                      to                = rows.hi - k0; // of the tile's keys, to be read
            constexpr int kUnit = Fp8 ? 1 : 2, kChunks = D * kUnit / 16;
            const auto* const k_at =
                static_cast<const unsigned char*>(args.cache_k) + plane.elements * kUnit;
            const auto* const v_at =
                static_cast<const unsigned char*>(args.cache_v) + plane.elements * kUnit;
            // The lanes of a command read 512 bytes in a row: an SM's L1 looks up a line a clock.
#pragma unroll
            for (int i = 0; i < kChunks; ++i) {
                const int key = (lane + i * 32) / kChunks, at = (lane + i * 32) % kChunks;
                unsigned char* const to_s = keys_s + (key * kChunks + (at ^ (key & 7))) * 16;
                if (key >= from && key < to) {
                    cp_async<16, Cache::cg>(
                        to_s, k_at + static_cast<std::int64_t>(slot_of(key)) * D * kUnit + at * 16);
                } else {
                    store_vec(to_s, make_int4(0, 0, 0, 0));
                }
            }
            const bool held = lane >= from && lane < to;
            const int slot  = held ? slot_of(lane) : 0;
            if constexpr (Fp8) {
                if (held) {
                    cp_async<4>(scales_s + lane, args.k_scale + plane.elements / D + slot);
                } else {
                    scales_s[lane] = 0.0f;
                }
            }
            cp_commit();
            if (held) { // the values of the keys, for the second kernel
#pragma unroll
                for (int line = 0; line < D * kUnit / 128; ++line) {
                    gemma4_pull_line(v_at + static_cast<std::int64_t>(slot) * D * kUnit +
                                     line * 128);
                }
            }
            scores.load_rows(args, row.q, rows, kv_head, gid, tig);
        }

        // The unit's own largest scores, a tile's [16], and behind them those of the chunks before,
        // by the warps that took them. Two sets: a warp may be a unit ahead of one that still
        // reads.
        float* const peaks_s =
            reinterpret_cast<float*>(smem + Tile::PeaksAt) + (turn & 1) * 2 * Tile::Tiles * 16;
        float total[4][4];
        float top[2] = {NegInf, NegInf};
        if (own) {
            cp_wait<0>();
            __syncwarp();
            float key_scale[4] = {};
            if constexpr (Fp8) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) { key_scale[nt] = scales_s[nt * 8 + gid]; }
            }
            scores.run(keys_s, key_scale, lane, total);
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int m   = gid + 8 * i;
                const bool in = rows.live(m);
                const int lo = in ? rows.oldest(m) : 1, hi = in ? rows.newest(m) : 0;
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int key = k0 + nt * 8 + 2 * tig + j;
                        float& s      = total[nt][2 * i + j];
                        s             = key >= lo && key <= hi ? s : NegInf;
                        top[i]        = fmaxf(top[i], s);
                    }
                }
                top[i] = warp_max<4>(top[i]);
            }
        }
        if (tig == 0) {
            peaks_s[warp * 16 + gid]     = top[0];
            peaks_s[warp * 16 + 8 + gid] = top[1];
        }
        __syncthreads();
        if (threadIdx.x == 0) { next_unit = taken; } // read past the barrier below

        const auto* const peaks4 = reinterpret_cast<const float4*>(peaks_s) + tig;
        uint4* const signals     = mem.peaks + r * mem.chunks * 4;
        if (warp == 0 && lane < 4 && first + Tile::Tiles < tiles) { // for the chunks after
            float4 m = peaks4[0];
#pragma unroll
            for (int w = 1; w < Tile::Tiles; ++w) { m = gemma4_larger(m, peaks4[w * 4]); }
            gemma4_leave_peak(signals + chunk * 4 + tig, m);
        }
        if (chunk > 0 && here > 0) {
            float4 m = make_float4(NegInf, NegInf, NegInf, NegInf);
            for (int c = warp * 8 + (lane >> 2); c < chunk; c += Tile::Tiles * 8) {
                m = gemma4_larger(m, gemma4_await_peak(signals + c * 4 + tig));
            }
#pragma unroll
            for (int d = 4; d < 32; d *= 2) {
                const auto of = [&](float v) { return __shfl_xor_sync(0xffffffffu, v, d); };
                m             = gemma4_larger(m, make_float4(of(m.x), of(m.y), of(m.z), of(m.w)));
            }
            if (lane < 4) {
                reinterpret_cast<float4*>(peaks_s)[(Tile::Tiles + warp) * 4 + tig] = m;
            }
        }
        __syncthreads();
        if (!own) { continue; }

        // The tile's weights against the largest score up to its end.
        uint4* const record = mem.weights + (r * mem.key_tiles + k) * 96 + lane;
        float alpha[2], sum[2] = {0.0f, 0.0f};
        unsigned fragments[2][4]; // of sixteen keys each
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            float before = NegInf;
            for (int w = 0; w < (chunk > 0 ? Tile::Tiles : 0); ++w) {
                before = fmaxf(before, peaks_s[(Tile::Tiles + w) * 16 + 8 * i + gid]);
            }
            for (int w = 0; w < warp; ++w) {
                before = fmaxf(before, peaks_s[w * 16 + 8 * i + gid]);
            }
            const float peak = fmaxf(before, top[i]);
            const float base = peak == NegInf ? 0.0f : __fmul_rn(peak, scale);
            alpha[i]         = detail::causal_rescale(before, base, scale);
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const float p0 = detail::causal_exp_scaled(total[nt][2 * i], base, scale);
                const float p1 = detail::causal_exp_scaled(total[nt][2 * i + 1], base, scale);
                sum[i] += p0 + p1;
                fragments[nt >> 1][2 * (nt & 1) + i] = mma_a_bf16(pack_bf16x2(p0, p1));
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned (&f)[4] = fragments[half];
            record[half * 32]      = make_uint4(f[0], f[1], f[2], f[3]);
        }
        reinterpret_cast<float4*>(record)[64] = make_float4(alpha[0], alpha[1], sum[0], sum[1]);
    }
}

// ---- the value sums ----------------------------------------------------------------------------

// Where chunk `at` of key `key`'s values lies in a tile of theirs: the eight keys an ldmatrix reads
// together take every bank group.
template <class Tile>
__device__ __forceinline__ int gemma4_stream_chunk(int key, int at) {
    return key * Tile::RowBytes +
           (at ^ ((key >> (Tile::Chunks == 4 ? 1 : 2)) & (Tile::Chunks - 1))) * 16;
}

// Grid (slices of Dims head dims, row tiles, batch rows * KV heads). Four helper warps stage a step
// of four key tiles, one each, Stages - 1 steps ahead; the others are the chains.
template <int D, bool Fp8, int Stages>
__launch_bounds__(Gemma4StreamTile<Fp8, Stages>::Threads) __global__
    void gemma4_stream_kernel(const Gemma4AttentionArgs args, const Gemma4NarrowMemory mem) {
    using Tile          = Gemma4StreamTile<Fp8, Stages>;
    constexpr int kStep = Tile::Tiles;
    extern __shared__ __align__(128) unsigned char smem[];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, gid = lane >> 2, tig = lane & 3;
    const int b              = static_cast<int>(blockIdx.z) >> mem.heads_log2,
              kv_head        = static_cast<int>(blockIdx.z) - (b << mem.heads_log2);
    const int d0             = static_cast<int>(blockIdx.x) * Tile::Dims;
    const Gemma4BatchRow row = gemma4_batch_row(args, b, D);
    const Gemma4RowTile rows = gemma4_row_tile(
        args, mem.rows_log2, gemma4_call_ends(row.positions, args.tokens), blockIdx.y);
    const bool resets = blockIdx.x + blockIdx.y + blockIdx.z == 0;
    if (resets && threadIdx.x == 0) { // every ticket is taken once the first kernel has ended
        pdl::wait_for_dependencies();
        *mem.ticket = 0;
    }
    if (rows.count == 0) { return; }
    const int tiles = rows.tiles(), steps = div_up(tiles, kStep);
    const std::int64_t r      = static_cast<std::int64_t>(blockIdx.z) * mem.row_tiles + blockIdx.y;
    const uint4* const record = mem.weights + r * mem.key_tiles * 96 + lane;
    const auto next_stage     = [&](const unsigned char* at) {
        return at == smem + (Stages - 1) * Tile::StageBytes ? smem : at + Tile::StageBytes;
    };

    if (warp < kStep) {
        constexpr int kUnit         = Fp8 ? 1 : 2;
        const Gemma4HeadPlane plane = gemma4_head_plane<D>(args, row.batch_row, kv_head, rows);
        const auto* const values =
            static_cast<const unsigned char*>(args.cache_v) + (plane.elements + d0) * kUnit;
        const int oldest = rows.lo + rows.dead;
        // Step s of the values, which the call has before the first kernel ends, and of the
        // weights.
        const auto ask_values = [&](int s, unsigned char* stage) {
            if (s >= steps) { return; }
            const int key0     = rows.lo + (s * kStep + warp) * 32;
            const auto slot_of = plane.rows(key0);
            const auto in = [&](int key) { return key0 + key >= oldest && key0 + key < rows.hi; };
            unsigned char* const to = stage + warp * Tile::KeyBytes;
#pragma unroll
            for (int i = 0; i < Tile::Chunks; ++i) {
                const int key = (lane + i * 32) / Tile::Chunks, at = (lane + i * 32) % Tile::Chunks;
                unsigned char* const to_s = to + gemma4_stream_chunk<Tile>(key, at);
                if (in(key)) {
                    cp_async<16, Cache::cg>(
                        to_s,
                        values + static_cast<std::int64_t>(slot_of(key)) * D * kUnit + at * 16);
                } else {
                    store_vec(to_s, make_int4(0, 0, 0, 0));
                }
            }
            if constexpr (Fp8) {
                float* const scale = reinterpret_cast<float*>(stage + Tile::ScalesAt) + warp * 32;
                if (in(lane)) {
                    cp_async<4>(scale + lane, args.v_scale + plane.elements / D + slot_of(lane));
                } else {
                    scale[lane] = 0.0f;
                }
            }
        };
        const auto ask_weights = [&](int s, unsigned char* stage) {
            if (s * kStep + warp >= tiles) { return; }
            unsigned char* const to =
                stage + Tile::WeightsAt + warp * Tile::RecordBytes + lane * 16;
            const uint4* const from = record + static_cast<std::int64_t>(s * kStep + warp) * 96;
#pragma unroll
            for (int i = 0; i < 3; ++i) { cp_async<16, Cache::cg>(to + i * 512, from + i * 32); }
        };
#pragma unroll
        for (int s = 0; s < Stages; ++s) { ask_values(s, smem + s * Tile::StageBytes); }
        cp_commit();
        pdl::wait_for_dependencies();
#pragma unroll
        for (int s = 0; s < Stages; ++s) {
            ask_weights(s, smem + s * Tile::StageBytes);
            cp_commit();
        }
        if (blockIdx.x == 0) { // the largest scores are taken: unwritten again
            uint4* const signals = mem.peaks + r * mem.chunks * 4;
            const int words      = (div_up(tiles, Gemma4WeighTile<D, Fp8>::Tiles) - 1) * 4;
            for (int i = threadIdx.x; i < words; i += kStep * 32) {
                store_vec(signals + i, make_int4(-1, -1, -1, -1));
            }
        }
        cp_wait<Stages - 1>();
        __syncthreads();
        unsigned char* stage = smem;
        for (int step = 1; step < steps; ++step) {
            cp_wait<Stages - 2>();
            __syncthreads(); // the step before is multiplied: its stage takes one Stages - 1 ahead
            ask_values(step + Stages - 1, stage);
            ask_weights(step + Stages - 1, stage);
            cp_commit();
            stage = const_cast<unsigned char*>(next_stage(stage));
        }
        return;
    }

    // A chain's eight dims: the even or the odd ones of the sixteen in a chunk of codes, or a chunk
    // of eight BF16.
    const int chain = warp - kStep, key = lane & 15;
    const auto column =
        static_cast<unsigned>(gemma4_stream_chunk<Tile>(key, Fp8 ? chain >> 1 : chain));
    float acc[4]   = {};
    float total[2] = {0.0f, 0.0f};

    // A key tile as it lies in shared memory, and as the MMAs take it.
    struct Staged {
        uint4 a[2];
        float4 factors; // the record's last
        unsigned v[2][2];
        float2 low[2], high[2]; // the keys' scales
    };

    struct Ready {
        uint4 a[2];
        float4 factors;
        uint2 v[2];
    };

    const auto take = [&](const unsigned char* stage, int j) {
        Staged t;
        const auto* const w =
            reinterpret_cast<const uint4*>(stage + Tile::WeightsAt + j * Tile::RecordBytes) + lane;
        const unsigned at = smem_addr(stage) + static_cast<unsigned>(j * Tile::KeyBytes) + column;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            ldmatrix_x2_t(t.v[half][0], t.v[half][1],
                          at + static_cast<unsigned>(half * 16 * Tile::RowBytes));
            if constexpr (Fp8) {
                const auto* const scale =
                    reinterpret_cast<const float*>(stage + Tile::ScalesAt) + j * 32 + half * 16;
                t.low[half]  = *reinterpret_cast<const float2*>(scale + 2 * tig);
                t.high[half] = *reinterpret_cast<const float2*>(scale + 8 + 2 * tig);
            }
            t.a[half] = w[half * 32];
        }
        t.factors = reinterpret_cast<const float4*>(w)[64];
        return t;
    };
    const auto widened = [&](const Staged& t, int half) {
        if constexpr (Fp8) {
            const unsigned codes =
                __byte_perm(t.v[half][0], t.v[half][1], (chain & 1) != 0 ? 0x7531 : 0x6420);
            return detail::gemma4_fp8x4_to_bf16_keys(codes, t.low[half], t.high[half]);
        } else {
            return make_uint2(t.v[half][0], t.v[half][1]);
        }
    };
    const auto rescale = [&](const Ready& t) {
        total[0] = __fmaf_rn(total[0], t.factors.x, t.factors.z);
        total[1] = __fmaf_rn(total[1], t.factors.y, t.factors.w);
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[i] *= i < 2 ? t.factors.x : t.factors.y; }
    };
    const auto add = [&](const Ready& t, int half) {
        const uint4& a = t.a[half];
        mma_bf16_prepared(acc[0], acc[1], acc[2], acc[3], a.x, a.y, a.z, a.w, t.v[half].x,
                          t.v[half].y);
    };
    // Three key tiles are under way: one leaves shared memory, the one before is widened between
    // the two MMAs of the one before that. An MMA waits 34 clocks for the sums of the last.
    Staged staged{};
    Ready ready{};
    int under_way   = 0; // of the two
    const auto turn = [&](const unsigned char* stage, int j) {
        const Staged t = take(stage, j);
        Ready next{.a = {staged.a[0], staged.a[1]}, .factors = staged.factors};
        rescale(ready);
        add(ready, 0);
        next.v[0] = widened(staged, 0);
        add(ready, 1);
        next.v[1] = widened(staged, 1);
        ready     = next;
        staged    = t;
    };
    const auto flush = [&] {
        rescale(ready);
        add(ready, 0);
        add(ready, 1);
    };
    const auto promote = [&] {
        ready = {
            {staged.a[0], staged.a[1]}, staged.factors, {widened(staged, 0), widened(staged, 1)}};
    };
    const unsigned char* stage = smem;
    for (int step = 0; step < steps; ++step, stage = next_stage(stage)) {
        __syncthreads(); // the step's values and weights have landed
        if (under_way == 2 && (step + 1) * kStep <= tiles) {
#pragma unroll
            for (int j = 0; j < kStep; ++j) { turn(stage, j); }
            continue;
        }
        for (int j = 0; j < kStep && step * kStep + j < tiles; ++j) {
            if (under_way == 2) {
                turn(stage, j);
                continue;
            }
            if (under_way == 1) { promote(); }
            staged = take(stage, j);
            ++under_way;
        }
    }
    if (under_way == 2) { flush(); }
    promote();
    flush();

#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float inverse = 1.0f / warp_sum<4>(total[i]);
        const int m         = gid + 8 * i;
        if (!rows.live(m)) { continue; }
        const int head = rows.head(kv_head, m);
        __nv_bfloat16* const to =
            row.out + (static_cast<std::int64_t>(rows.token(m)) * args.q_heads + head) * D + d0;
        const float x = acc[2 * i] * inverse, y = acc[2 * i + 1] * inverse;
        if constexpr (Fp8) {
            __nv_bfloat16* const at = to + (chain >> 1) * 16 + 4 * tig + (chain & 1);
            at[0]                   = __float2bfloat16_rn(x);
            at[2]                   = __float2bfloat16_rn(y);
        } else {
            store_vec(to + chain * 8 + 2 * tig, pack_bf16x2(x, y));
        }
    }
}

} // namespace ninferno::ops
