#pragma once

// 16-bit rows in the prompt kernel (prompt/kernel.cuh): BF16 keys and FP16 values as they are. Half
// a tile of 64 keys and values and the queries of eight warps fill a CTA's shared memory: the
// values come where the keys were, a half of the dimensions at a time.

#include "ops/softmax_attention/dense/causal_cache/bf16/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/kernel.cuh"

namespace ninferno::ops::detail {

// The halves [From, To) of the dimensions of a tile's PV over FP16 values whose rows, of
// `RowBytes`, begin at dimension 16 * `Column`.
template <int From, int To, int RowBytes, int Column>
__device__ __forceinline__ void
causal_prompt_f16_values(CausalPromptSums& acc, const CausalPromptWeights& pa,
                         const unsigned char* tile, float alpha0, float alpha1, int lane) {
    constexpr int PVKs    = kCausalPromptValueSteps;
    constexpr int First   = From * kCausalPromptDimBlocks / 2;
    constexpr int Last    = To * kCausalPromptDimBlocks / 2;
    const unsigned in_row = (lane & 7) << 4;
    // A load brings two n-tiles: row 16k + (bit 3) * 8 + in-row, column 16b + (lane >> 4) * 8.
    const unsigned v_lane = smem_addr(tile) + ((lane & 7) + ((lane >> 3) & 1) * 8) * RowBytes;
    const unsigned matrix = (lane >> 4) << 4;
    unsigned vf[2][4];
    const auto load = [&](int i) {
        unsigned (&v)[4] = vf[i & 1];
        ldmatrix_x4_t(v[0], v[1], v[2], v[3],
                      causal_swizzle_address(v_lane + (i % PVKs) * (16 * RowBytes),
                                             static_cast<unsigned>(i / PVKs - Column) << 5, matrix,
                                             in_row));
    };
    load(First * PVKs);
#pragma unroll
    for (int b = First; b < Last; ++b) {
        unsigned h[2][2] = {{0u, 0u}, {0u, 0u}};
#pragma unroll
        for (int k = 0; k < PVKs; ++k) {
            const int i = b * PVKs + k;
            if (i + 1 < Last * PVKs) load(i + 1);
            const unsigned (&v)[4] = vf[i & 1];
            mma_f16_acc16(h[0][0], h[0][1], pa[k][0], pa[k][1], pa[k][2], pa[k][3], v[0], v[1]);
            mma_f16_acc16(h[1][0], h[1][1], pa[k][0], pa[k][1], pa[k][2], pa[k][3], v[2], v[3]);
        }
        causal_prompt_add_tile(acc[b], h, alpha0, alpha1);
    }
}

struct Bf16PromptCache {
    const __nv_bfloat16* __restrict__ keys;
    const __half* __restrict__ values;
};

// Whole: the tile stays in shared memory whole, its keys in BF16, with the queries of four warps
// beside it, as a launch with SMs to spare takes it (CausalPromptCtas::few_rows). There a CTA waits
// for its memory, not for its math, and a whole tile overlaps more of one with the other: 17 tokens
// after 2,048 take 57 us on an RTX 5090, not 78. The sums are the same.
template <bool Whole = false>
struct Bf16PromptTile {
    static constexpr int kRowBytes          = 2 * kCausalHeadDim;
    static constexpr int kTileBytes         = kCausalPromptTileKeys * kRowBytes;
    static constexpr int kQueryBytes        = kRowBytes;
    static constexpr int kStageBytes        = (Whole ? 2 : 1) * kTileBytes; // K and V; K, then V
    static constexpr CausalPromptTurn kTurn =
        Whole ? CausalPromptTurn::Parts : CausalPromptTurn::ValuesOverKeys;
    static constexpr bool kRotatedValues    = false;
    static constexpr int kSweepStages       = 1;
    static constexpr CausalPromptCtas kCtas = kBf16PromptCtas;
    using Few                               = Bf16PromptTile<true>;
    static constexpr int kValuesAt          = Whole ? kTileBytes : 0;
    // The parts that a sweep's state comes back in between two blocks.
    static constexpr int kStateParts     = 2;
    static constexpr bool kInterleaved   = false;
    static constexpr bool kShiftsScales  = false;

    using Cache = Bf16PromptCache;

    struct Queries {};

    struct ValueScales {};

    // A pair of BF16 values as FP16: exact from 2^-14 to FP16's largest.
    __device__ __forceinline__ static unsigned as_f16(unsigned v) {
        const __half2 h =
            __floats2half2_rn(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000U));
        return *reinterpret_cast<const unsigned*>(&h);
    }

    template <class Geometry>
    __device__ __forceinline__ static void query(unsigned char* smem, const __nv_bfloat16* q,
                                                 int q_head, int token, bool valid, int row,
                                                 int lane, Queries&) {
        const uint4 v = valid
                            ? load_vec<uint4>(q + causal_q_index<Geometry>(q_head, lane * 8, token))
                            : make_uint4(0U, 0U, 0U, 0U);
        store_vec(smem + row * kRowBytes + ((lane ^ (row & 7)) << 4),
                  make_uint4(as_f16(v.x), as_f16(v.y), as_f16(v.z), as_f16(v.w)));
    }

    template <class Geometry, unsigned Parts, int Threads>
    __device__ __forceinline__ static void issue(unsigned char* stage, const Cache& cache, int page,
                                                 int kv_head, int valid, int tid) {
        using ::ninferno::ops::cp_async_zfill;
        constexpr auto kPast = ::ninferno::ops::Cache::cg;
        const std::int64_t base =
            paged_kv_page_head_offset<kCausalHeadDim, Geometry::KVHeads>(page, kv_head);
        // A half of the rows' bytes, 16 chunks a key.
        const auto half = [&](int high, unsigned char* to, const auto* from) {
#pragma unroll
            for (int i = 0; i < kTileBytes / 32 / Threads; ++i) {
                const int chunk = tid + i * Threads;
                const int key   = chunk >> 4;
                const int c     = high * 16 + (chunk & 15);
                cp_async_zfill<16, kPast>(to + key * kRowBytes + ((c ^ (key & 7)) << 4),
                                          from + base + key * kCausalHeadDim + c * 8,
                                          key < valid ? 16 : 0);
            }
        };
        if constexpr (Parts & kPromptKeysLow) half(0, stage, cache.keys);
        if constexpr (Parts & kPromptKeysHigh) half(1, stage, cache.keys);
        if constexpr (Parts & kPromptValuesLow) half(0, stage + kValuesAt, cache.values);
        if constexpr (Parts & kPromptValuesHigh) half(1, stage + kValuesAt, cache.values);
    }

    // The chunks of a half of the keys that a thread has: asked for while the tile before is
    // summed, and put in the place of its values, in FP16, when every warp is done with those.
    template <int Threads>
    using Held = uint4[kTileBytes / 32 / Threads];

    template <class Geometry, bool Values, int High, int Threads>
    __device__ __forceinline__ static void ask(Held<Threads>& held, const Cache& cache, int page,
                                               int kv_head, int valid, int tid) {
        static_assert(!Values);
        const __nv_bfloat16* const from =
            cache.keys +
            paged_kv_page_head_offset<kCausalHeadDim, Geometry::KVHeads>(page, kv_head);
#pragma unroll
        for (int i = 0; i < kTileBytes / 32 / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key   = chunk >> 4;
            held[i] =
                key < valid
                    ? load_vec<uint4>(from + key * kCausalHeadDim + (High * 16 + (chunk & 15)) * 8)
                    : make_uint4(0U, 0U, 0U, 0U);
        }
    }

    template <int High, int Threads>
    __device__ __forceinline__ static void land(unsigned char* stage, const Held<Threads>& held,
                                                int tid) {
#pragma unroll
        for (int i = 0; i < kTileBytes / 32 / Threads; ++i) {
            const int chunk = tid + i * Threads;
            const int key   = chunk >> 4;
            const int c     = High * 16 + (chunk & 15);
            store_vec(stage + key * kRowBytes + ((c ^ (key & 7)) << 4),
                      make_uint4(as_f16(held[i].x), as_f16(held[i].y), as_f16(held[i].z),
                                 as_f16(held[i].w)));
        }
    }

    // Software-pipelined like cute's gemm: the fragments of contraction step k + 1 load while the
    // MMAs of step k run.
    template <int From, int To>
    __device__ __forceinline__ static void
    scores(CausalPromptScores& score, const unsigned char* smem, const unsigned char* stage,
           const Queries& queries, int row_base, int lane) {
        if constexpr (To - From == 2) { // a sum of each half, as they come one by one
            scores<0, 1>(score, smem, stage, queries, row_base, lane);
            scores<1, 2>(score, smem, stage, queries, row_base, lane);
            return;
        }
        constexpr int QKNt      = kCausalPromptScoreTiles;
        constexpr int QKKs      = kCausalHeadDim / 16;
        const unsigned in_row   = (lane & 7) << 4;
        const int a_rowoff      = (lane & 7) + (((lane >> 3) & 1) << 3);
        const unsigned q_lane   = smem_addr(smem) + (row_base + a_rowoff) * kRowBytes;
        const unsigned q_matrix = (lane >> 4) << 4;
        // Two n-tiles a load: lanes 16-31 fetch the +8-key half, bit 3 the +8 contraction half.
        const unsigned k_lane =
            smem_addr(stage) + (lane & 7) * kRowBytes + (lane >> 4) * (8 * kRowBytes);
        const unsigned k_matrix = ((lane >> 3) & 1) << 4;
        CausalPromptHalfScores sum = {};
        unsigned af[2][4];
        unsigned bf[2][QKNt][2];
        const auto load = [&](int k) {
            const unsigned column = static_cast<unsigned>(k) << 5;
            unsigned (&a)[4]      = af[k & 1];
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        causal_swizzle_address(q_lane, column, q_matrix, in_row));
#pragma unroll
            for (int nt = 0; nt < QKNt; nt += 2) {
                unsigned (&b)[QKNt][2] = bf[k & 1];
                ldmatrix_x4(b[nt][0], b[nt][1], b[nt + 1][0], b[nt + 1][1],
                            causal_swizzle_address(k_lane + nt * (8 * kRowBytes), column, k_matrix,
                                                   in_row));
                if constexpr (Whole) {
#pragma unroll
                    for (int i = 0; i < 4; ++i) b[nt + i / 2][i % 2] = as_f16(b[nt + i / 2][i % 2]);
                }
            }
        };
        load(From * QKKs / 2);
#pragma unroll
        for (int k = From * QKKs / 2; k < To * QKKs / 2; ++k) {
            if (k + 1 < To * QKKs / 2) load(k + 1);
            const unsigned (&a)[4] = af[k & 1];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_f16_acc16(sum[nt][0], sum[nt][1], a[0], a[1], a[2], a[3], bf[k & 1][nt][0],
                              bf[k & 1][nt][1]);
            }
        }
        causal_prompt_add_half<To>(score, sum);
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    values(CausalPromptSums& acc, const CausalPromptWeights& pa, const unsigned char* stage,
           ValueScales&, float alpha0, float alpha1, int lane) {
        causal_prompt_f16_values<From, To, kRowBytes, 0>(acc, pa, stage + kValuesAt, alpha0, alpha1,
                                                         lane);
    }
};

template <>
struct CausalPromptPair<Bf16PromptTile<true>> : CausalPromptPairShape<Bf16PromptTile<true>> {
    __device__ __forceinline__ static void scores(CausalPromptScores& score,
                                                  const unsigned char* smem, unsigned char* tile,
                                                  const Codec::Queries& queries, int tid,
                                                  bool live) {
        const int half   = (tid >> 5) & 1;
        const int offset = half * Codec::kRowBytes / 2;
        // The row swizzle affects only the low seven address bits.
        // scores<0,1> leaves the packed FP16 sums in the first two
        // words of each n8 fragment.
        if (live) {
            Codec::scores<0, 1>(score, smem + offset, tile + offset, queries, (tid >> 6) * 16,
                                tid & 31);
        }
        exchange_half(score, tile, tid, live);
    }

    __device__ __forceinline__ static void values(CausalPromptSums& acc,
                                                  const CausalPromptWeights& pa,
                                                  const unsigned char* tile, float alpha0,
                                                  float alpha1, int lane, int half) {
        Codec::ValueScales unused;
        Codec::values<0, 1>(acc, pa, tile + half * Codec::kRowBytes / 2, unused, alpha0, alpha1,
                            lane);
    }
};

using Bf16PromptCodec = Bf16PromptTile<>;

} // namespace ninferno::ops::detail
