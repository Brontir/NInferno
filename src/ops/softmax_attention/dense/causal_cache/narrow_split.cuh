#pragma once

// The narrow calls of the invariant route profile (--activations exact, prefill_routes.h), a decode
// or a verify, in the bytes of the profile's other tile (the Aligned instances of
// bf16/grouped_mma.cuh and int8/grouped_mma.cuh). causal_narrow_split_tiles and the plans say
// which.
//
// That tile folds the key tiles of an aligned split, 512 keys at least, one after another, and its
// bytes depend on their order twice: a tile's weights are taken against the largest score so far,
// and the value sums are FP32 additions. At a few hundred keys the board waits for one chain of
// sixteen key tiles a KV head. Here a CTA has sixteen query rows of a split, and keeps every
// operation and its order, but only the additions wait for one another:
//   - Scores depend on no order: each of sixteen warps takes 32 keys of a block of 512, all 256
//     head dims of them in pieces, the next piece on its way while one is multiplied.
//   - The warps leave one another their largest scores. With those of the keys before its own a
//     warp has the base of its weights; it leaves these as the MMA takes them, with the tile's
//     rescale factor and sum.
//   - The value sums stay a chain, but one of sixteen head dims, a warp each: 32 keys are four MMAs
//     of it. The values come in through a ring of shared memory, so the chain waits for its own
//     MMAs alone.

#include "core/device.h"
#include "core/per_device.h"
#include "ops/common/arch_limits.h"
#include "ops/common/companion_room.h"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/softmax_attention/common/causal_operands.h"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/common/causal_tile_io.cuh"
#include "ops/kernel/paged_kv_address.cuh"

#include <cstdint>
#include <limits>

namespace ninferno::ops::detail {

inline constexpr float kNarrowSplitNoScore = -std::numeric_limits<float>::infinity();

// The CTA: sixteen query rows of one KV head over one aligned split, in blocks of the least split.
struct NarrowSplitTile {
    static constexpr int kRows      = 16;
    static constexpr int kWarps     = 16;
    static constexpr int kThreads   = 32 * kWarps;
    static constexpr int kWarpKeys  = 32;
    static constexpr int kBlockKeys = kWarps * kWarpKeys;
    static constexpr int kPieceRow  = 64; // bytes of a key a piece takes
    static constexpr int kPieces    = 2;  // on their way at once, a warp
    static_assert(kBlockKeys == 1 << CausalKvPartition::kAlignedMinKeyShift);
};

// Codec: a cache's keys and values as the MMAs take them, and the operations of the other tile.
//   kRowBytes   a key's bytes, and a value's; kPieceRow of them are two steps of the score's MMA
//   kTileKeys   the keys that share one base (the other tile's key tile), 32 or 64
//   kStages     the ring's 32-key stages of values
//   Shared      its shared memory
template <class Codec>
struct NarrowSplitStorage {
    using Tile = NarrowSplitTile;

    union {
        unsigned char keys[Tile::kWarps][Tile::kPieces][Tile::kWarpKeys * Tile::kPieceRow];
        unsigned char values[Codec::kStages][Tile::kWarpKeys * Codec::kRowBytes];
    };

    unsigned char rows[Tile::kRows * Codec::kRowBytes]; // the query rows
    uint4 weights[Tile::kWarps][2][32];                 // sixteen keys' A fragments, a lane each
    float2 sums[Tile::kWarps][32];   // of a warp's weights, a lane of rows gid and gid + 8
    float2 factors[Tile::kWarps][8]; // the rescale factors, of rows gid and gid + 8
    float2 peaks[Tile::kWarps][8];   // the largest scores
    float2 before[8];                // those of the blocks before
    typename Codec::Shared codec;
};

template <class Codec, bool Writable>
struct NarrowSplitArgs {
    const __nv_bfloat16* q;
    const std::int32_t* positions;
    typename Codec::template View<Writable> cache;
    CausalPartialView partial;
    float scale;
    int width;
    int capacity; // the partials' splits
};

// The A fragments of the query rows' step `step` of 32 bytes, from rows of RowBytes, the chunks of
// each permuted by its number.
template <int RowBytes>
__device__ __forceinline__ uint4 narrow_split_rows(unsigned rows, int step, int lane) {
    const int row = lane & 15, chunk = (lane >> 4) ^ (row & 7);
    uint4 a;
    ldmatrix_x4(a.x, a.y, a.z, a.w,
                rows + static_cast<unsigned>(row * RowBytes + ((chunk ^ (2 * step)) << 4)));
    return a;
}

// The B fragments of step `step` of a piece at `stage`: keys 8 nt .. (x, y) and 8 nt + 8 .. (z, w).
__device__ __forceinline__ uint4 narrow_split_keys(unsigned stage, int step, int nt, int lane) {
    const int key = (lane >> 4) * 8 + (lane & 7), chunk = (lane >> 3 & 1) ^ (key >> 1 & 3);
    uint4 b;
    ldmatrix_x4(b.x, b.y, b.z, b.w,
                stage + static_cast<unsigned>(key * 64 + ((chunk ^ (2 * step)) << 4)) +
                    static_cast<unsigned>(nt * 8 * 64));
    return b;
}

// CausalKvPartition::aligned_key_shift without its loop.
__device__ __forceinline__ int narrow_split_key_shift(int visible) {
    const int keys = min(visible, CausalKvPartition::kAlignedMaxVisibleKeys);
    static_assert(CausalKvPartition::kAlignedSplits == 64);
    return max(CausalKvPartition::kAlignedMinKeyShift, 32 - __clz((keys - 1) >> 6));
}

__device__ __forceinline__ float2 narrow_split_larger(float2 x, float2 y) {
    return make_float2(fmaxf(x.x, y.x), fmaxf(x.y, y.y));
}

// Grid (KV heads x row tiles, splits, batch rows), a CTA an SM.
template <class Codec, bool MultiBatch, bool Masked, class Input>
__launch_bounds__(launch_threads_beside_companion(NarrowSplitTile::kThreads), 1) __global__
    void causal_narrow_split_kernel(const NarrowSplitArgs<Codec, Input::writes_cache> a,
                                    Input input) {
    using G       = typename Codec::Geometry;
    using Tile    = NarrowSplitTile;
    using Storage = NarrowSplitStorage<Codec>;
    static_assert(sizeof(Storage) <= kMaxSharedBytesPerBlock);
    constexpr int D = G::kHeadDim, kWarps = Tile::kWarps;
    constexpr int kTileWarps = Codec::kTileKeys / Tile::kWarpKeys, kStages = Codec::kStages;
    constexpr float NoScore = kNarrowSplitNoScore;
    extern __shared__ __align__(128) unsigned char smem[];
    Storage& s    = *reinterpret_cast<Storage*>(smem);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const int kv_head = blockIdx.x % G::KVHeads, row0 = blockIdx.x / G::KVHeads * Tile::kRows;
    const int split = blockIdx.y, batch = MultiBatch ? blockIdx.z : 0, width = a.width;
    const std::int64_t batch_columns    = static_cast<std::int64_t>(batch) * width;
    const std::int32_t* const positions = a.positions + batch_columns;
    const auto head_of  = [&](int row) { return kv_head * G::GroupSize + row % G::GroupSize; };
    const auto token_of = [&](int row) { return row / G::GroupSize; };

    // The query rows come in while the positions do.
    Codec codec(a, s);
    codec.ask_rows(row0 + warp < width * G::GroupSize
                       ? a.q + batch_columns * D * G::QHeads +
                             causal_q_index<G>(head_of(row0 + warp), 0, token_of(row0 + warp))
                       : nullptr);
    const int live      = Masked ? min(a.cache.valid_columns[batch], width) : width;
    const int table_row = a.cache.table_rows ? a.cache.table_rows[batch] : 0;
    if (row0 >= live * G::GroupSize) return;
    // The rows of this lane's MMA results, and the last token with one in the CTA.
    const int token0 = token_of(row0 + gid), token1 = token_of(row0 + gid + 8);
    const int newest0 = token0 < live ? positions[token0] : -1;
    const int newest1 = token1 < live ? positions[token1] : -1;
    const int first = positions[0], window = positions[live - 1] + 1;
    const int newest = positions[min(live, div_up(row0 + Tile::kRows, G::GroupSize)) - 1];
    const int shift  = narrow_split_key_shift(window);
    const int start = split << shift, stop = min(start + (1 << shift), window);
    const int end = min(stop, newest + 1);
    if (first < 0 || start >= stop) return;
    const std::int32_t* const table =
        a.cache.tables + static_cast<std::int64_t>(table_row) * a.cache.table_stride;
    if constexpr (Input::writes_cache) {
        input.k += batch_columns * D * G::KVHeads;
        input.v += batch_columns * D * G::KVHeads;
        codec.append(input, table, kv_head, row0, positions, live, start, stop);
    }
    // No row of the tile reaches the split: a row merges the splits its own position runs alone.
    if (start >= end) return;
    // The rows' own splits (CausalAlignedRow): 2^shift keys, `count` of them; none of a row that
    // stores none.
    const int shift0 = newest0 < 0 ? shift : narrow_split_key_shift(newest0 + 1);
    const int shift1 = newest1 < 0 ? shift : narrow_split_key_shift(newest1 + 1);

    if (tid < 8) s.before[tid] = make_float2(NoScore, NoScore);
    float acc[2][4] = {};
    float sum0 = 0.0f, sum1 = 0.0f; // the last warp's: of the weights so far
    // Stores what row gid + 8 J has come to as its split `own`.
    const auto store = [&]<int J>(int own, float peak) {
        const int packed = row0 + gid + 8 * J, h = head_of(packed), token = token_of(packed);
        const float total = Codec::total(J == 0 ? sum0 : sum1);
        if (own < 0) return;
        Codec::store_sums(a.partial.acc + batch_columns * G::QHeads * D * a.capacity +
                              causal_partial_index<G>(h, 16 * warp, token, own, width),
                          lid, acc[0][2 * J], acc[0][2 * J + 1], acc[1][2 * J], acc[1][2 * J + 1]);
        if (warp == kWarps - 1 && lid == 0) {
            const auto at =
                batch_columns * G::QHeads * a.capacity + causal_stat_index<G>(h, token, own, width);
            a.partial.maximum[at] = Codec::stored_peak(peak, a.scale);
            a.partial.sum[at]     = total;
        }
    };

    for (int base = start; base < end; base += Tile::kBlockKeys) {
        const int steps  = min(div_up(end - base, Tile::kWarpKeys), kWarps); // 32 keys each
        const int k0     = base + warp * Tile::kWarpKeys;
        const bool keyed = warp < steps;
        if (base > start) {
            // The rows whose own splits are finer than the CTA's have come to the end of one.
            const bool close0   = shift0 < shift && (base & ((1 << shift0) - 1)) == 0;
            const bool close1   = shift1 < shift && (base & ((1 << shift1) - 1)) == 0;
            const float2 so_far = s.before[gid];
            const auto ended    = [&](bool close, int newest, int shift) {
                return close && base <= newest + (1 << shift) ? (base >> shift) - 1 : -1;
            };
            store.template operator()<0>(ended(close0, newest0, shift0), so_far.x);
            store.template operator()<1>(ended(close1, newest1, shift1), so_far.y);
            if (close0) sum0 = acc[0][0] = acc[0][1] = acc[1][0] = acc[1][1] = 0.0f;
            if (close1) sum1 = acc[0][2] = acc[0][3] = acc[1][2] = acc[1][3] = 0.0f;
            __syncthreads();
            if (warp == 0 && lid == 0) {
                if (close0) s.before[gid].x = NoScore;
                if (close1) s.before[gid].y = NoScore;
            }
        }

        // ---- the scores, a warp's own 32 keys ----
        const int page = keyed ? table[k0 >> kPagedKVPageShift] : 0;
        codec.ask_scales(table, page, kv_head, base, k0, end, tid);
        const auto ask_keys = [&](int piece) {
            if (keyed) codec.ask_keys(input, page, kv_head, k0, end, first, piece, warp, lane);
            cp_commit();
        };
        ask_keys(0);
        ask_keys(1);
        if (base == start) {
            cp_wait<2>();
            codec.take_rows(row0 + warp < live * G::GroupSize, warp, lane);
            __syncthreads();
        }
        float score[4][4] = {}; // keys 8 nt + 2 lid and + 1: of row gid, of row gid + 8
        float top0 = NoScore, top1 = NoScore;
        if (keyed) {
#pragma unroll
            for (int piece = 0; piece < Codec::kRowPieces; ++piece) {
                if (piece + 1 < Codec::kRowPieces) {
                    cp_wait<1>();
                } else {
                    cp_wait<0>();
                }
                if (piece == 0) codec.leave_key_scales(warp, lane);
                __syncwarp();
                codec.add_piece(piece, warp, lane, score);
                if (piece + 2 < Codec::kRowPieces) {
                    __syncwarp();
                    ask_keys(piece + 2);
                }
            }
            const int last0 = min(end - 1, newest0) - k0, last1 = min(end - 1, newest1) - k0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = (i >> 1) * 8 + 2 * lid + (i & 1);
                float& x      = score[i >> 1][i & 1];
                float& y      = score[i >> 1][2 + (i & 1)];
                x             = key <= last0 ? Codec::scored(x, a.scale) : NoScore;
                y             = key <= last1 ? Codec::scored(y, a.scale) : NoScore;
                top0          = fmaxf(top0, x);
                top1          = fmaxf(top1, y);
            }
            top0 = warp_max<4>(top0);
            top1 = warp_max<4>(top1);
        }
        if (lid == 0) s.peaks[warp][gid] = make_float2(top0, top1);
        __syncthreads();

        // ---- the weights against the largest score up to the end of their tile ----
        const auto ask_values = [&](int step) {
            if (step < steps) {
                const int key = base + step * Tile::kWarpKeys;
                codec.ask_values(input, table[key >> kPagedKVPageShift], kv_head, key, end, first,
                                 step % kStages, tid);
            }
            cp_commit();
        };
        codec.leave_value_scales(tid);
#pragma unroll
        for (int step = 0; step < kStages; ++step) ask_values(step);
        const int tile = warp & -kTileWarps; // the first warp of this one's tile
        float2 low     = s.before[gid];
        // A lane of the row's four takes every fourth warp before the tile.
#pragma unroll
        for (int w = 0; w < kWarps; w += 4) {
            if (w + lid < tile) low = narrow_split_larger(low, s.peaks[w + lid][gid]);
        }
        low.x       = warp_max<4>(low.x);
        low.y       = warp_max<4>(low.y);
        float2 peak = low; // of the rows up to the end of the tile
#pragma unroll
        for (int w = 0; w < kTileWarps; ++w) {
            peak = narrow_split_larger(peak, s.peaks[tile + w][gid]);
        }
        const float base0 = Codec::base(peak.x, a.scale), base1 = Codec::base(peak.y, a.scale);
        if (lid == 0)
            s.factors[warp][gid] = make_float2(Codec::factor(low.x, base0, a.scale),
                                               Codec::factor(low.y, base1, a.scale));
        float part0[4] = {}, part1[4] = {}; // the sums of a row's weights with eight keys each
        if (keyed) {
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                unsigned pair[4];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float (&x)[4] = score[2 * half + i];
                    const float p0      = Codec::weight(x[0], base0, a.scale);
                    const float p1      = Codec::weight(x[1], base0, a.scale);
                    const float p2      = Codec::weight(x[2], base1, a.scale);
                    const float p3      = Codec::weight(x[3], base1, a.scale);
                    part0[2 * half + i] = p0 + p1;
                    part1[2 * half + i] = p2 + p3;
                    pair[2 * i]         = pack_f16x2(p0, p1);
                    pair[2 * i + 1]     = pack_f16x2(p2, p3);
                }
                store_vec(&s.weights[warp][half][lane],
                          make_uint4(pair[0], pair[1], pair[2], pair[3]));
            }
        }
        if constexpr (kTileWarps == 1) {
            s.sums[warp][lane] = make_float2(Codec::sum(part0), Codec::sum(part1));
        } else {
            // One sum over the tile's 64 keys, in their order.
            const auto add = [](float x, const float (&p)[4]) {
                return x + p[0] + p[1] + p[2] + p[3];
            };
            if ((warp & 1) == 0)
                s.sums[warp][lane] = make_float2(add(0.0f, part0), add(0.0f, part1));
            __syncthreads();
            if ((warp & 1) != 0) {
                const float2 half = s.sums[warp - 1][lane];
                s.sums[warp][lane] =
                    make_float2(warp_sum<4>(add(half.x, part0)), warp_sum<4>(add(half.y, part1)));
            }
        }

        // ---- the value sums, a warp's own sixteen head dims ----
        cp_wait<kStages - 1>();
        __syncthreads();
        if (warp == kWarps - 1) {
            if (lid == 0) s.before[gid] = peak; // everybody has read the last
#pragma unroll 1
            for (int t = 0; t < steps; t += kTileWarps) {
                const float2 f = s.factors[t][gid], x = s.sums[t + kTileWarps - 1][lane];
                sum0 = Codec::add_sum(sum0, f.x, x.x);
                sum1 = Codec::add_sum(sum1, f.y, x.y);
            }
        }
        // A step leaves shared memory one ahead, and is widened between the MMAs of the one before.
        const auto load = [&](int step) {
            auto next = codec.load_values(step % kStages, step, warp, lane);
            next.a[0] = load_vec<uint4>(&s.weights[step][0][lane]);
            next.a[1] = load_vec<uint4>(&s.weights[step][1][lane]);
            if (step % kTileWarps == 0) next.factor = s.factors[step][gid];
            return next;
        };
        const auto multiply = [&](const uint4& p, const unsigned (&v)[2][2]) {
#pragma unroll
            for (int n = 0; n < 2; ++n)
                mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], p.x, p.y, p.z, p.w, v[n][0],
                        v[n][1]);
        };
        const auto rescale = [&](float2 f) {
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                acc[n][0] *= f.x;
                acc[n][1] *= f.x;
                acc[n][2] *= f.y;
                acc[n][3] *= f.y;
            }
        };
        auto staged = load(0);
        unsigned v[2][2][2];
        Codec::widen(staged, 0, v[0]);
        Codec::widen(staged, 1, v[1]);
#pragma unroll 1
        for (int step = 0; step < steps; ++step) {
            const uint4 p0 = staged.a[0], p1 = staged.a[1];
            const float2 f  = staged.factor;
            const bool more = step + 1 < steps;
            if (more) {
                cp_wait<kStages - 2>();
                __syncthreads(); // the next step has landed, this one has left its stage
                staged = load(step + 1);
                ask_values(step + kStages);
            }
            if (step % kTileWarps == 0) rescale(f);
            multiply(p0, v[0]);
            if (more) Codec::widen(staged, 0, v[0]);
            multiply(p1, v[1]);
            if (more) Codec::widen(staged, 1, v[1]);
        }
        cp_wait<0>();
        __syncthreads();
    }

    // Each row's split that holds the last key tile.
    const int last      = start + (end - start - 1) / Codec::kTileKeys * Codec::kTileKeys;
    const float2 so_far = s.before[gid];
    const auto held     = [&](int newest, int shift) {
        return newest >= 0 && (last >> shift) <= (newest >> shift) ? last >> shift : -1;
    };
    store.template operator()<0>(held(newest0, shift0), so_far.x);
    store.template operator()<1>(held(newest1, shift1), so_far.y);
}

template <class Codec, bool MultiBatch, bool Masked, bool Writable, class Input>
void launch_causal_narrow_split(const CausalAttentionOperands& p,
                                typename Codec::template View<Writable> cache, Input input,
                                int capacity, CausalPartialView partial, cudaStream_t stream) {
    using G                      = typename Codec::Geometry;
    using Tile                   = NarrowSplitTile;
    static constexpr auto kernel = causal_narrow_split_kernel<Codec, MultiBatch, Masked, Input>;
    constexpr int bytes          = sizeof(NarrowSplitStorage<Codec>);
    static ::ninferno::PerDevice<bool> raised;
    ::ninferno::allow_dynamic_smem(raised, kernel, bytes);
    const dim3 grid(G::KVHeads * div_up(p.width * G::GroupSize, Tile::kRows), capacity, p.batch);
    kernel<<<grid, dim3(Tile::kThreads), bytes, stream>>>(
        NarrowSplitArgs<Codec, Writable>{p.q, p.positions, cache, partial, p.scale, p.width,
                                         capacity},
        input);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
