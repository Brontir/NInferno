#pragma once

// 16-bit rows in the prompt kernel (prompt/kernel.cuh): BF16 keys and FP16 values as they are. A
// tile of 64 keys with its values and the queries of four warps fill a CTA's shared memory.

#include "ops/softmax_attention/dense/causal_cache/bf16/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/kernel.cuh"

namespace ninferno::ops::detail {

struct Bf16PromptCodec {
    static constexpr int kRowBytes          = 2 * kCausalHeadDim;
    static constexpr int kTileBytes         = kCausalPromptTileKeys * kRowBytes;
    static constexpr int kQueryBytes        = kRowBytes;
    static constexpr int kStageBytes        = 2 * kTileBytes; // K, V
    static constexpr int kSweepStages       = 1;
    static constexpr CausalPromptCtas kCtas = kBf16PromptCtas;
    // The parts that a sweep's state comes back in between two blocks.
    static constexpr int kStateParts     = 2;
    static constexpr bool kQueriesCopied = true;
    static constexpr bool kInterleaved   = false;
    static constexpr bool kShiftsScales  = false;

    struct Cache {
        const __nv_bfloat16* __restrict__ keys;
        const __half* __restrict__ values;
    };

    struct Queries {};

    struct ValueScales {};

    template <class Geometry>
    __device__ __forceinline__ static void query(unsigned char* smem, const __nv_bfloat16* q,
                                                 int q_head, int token, bool valid, int row,
                                                 int lane, Queries&) {
        ::ninferno::ops::cp_async_zfill<16, ::ninferno::ops::Cache::cg>(
            smem + row * kRowBytes + ((lane ^ (row & 7)) << 4),
            q + causal_q_index<Geometry>(q_head, lane * 8, token), valid ? 16 : 0);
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
        if constexpr (Parts & kPromptValuesLow) half(0, stage + kTileBytes, cache.values);
        if constexpr (Parts & kPromptValuesHigh) half(1, stage + kTileBytes, cache.values);
    }

    // Software-pipelined like cute's gemm: the fragments of contraction step k + 1 load while the
    // MMAs of step k run.
    template <int From, int To>
    __device__ __forceinline__ static void
    scores(CausalPromptScores& score, const unsigned char* smem, const unsigned char* stage,
           const Queries&, int row_base, int lane) {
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
        if constexpr (From == 0) {
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            }
        }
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
            }
        };
        load(From * QKKs / 2);
#pragma unroll
        for (int k = From * QKKs / 2; k < To * QKKs / 2; ++k) {
            if (k + 1 < To * QKKs / 2) load(k + 1);
            const unsigned (&a)[4] = af[k & 1];
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
                mma_bf16(score[nt][0], score[nt][1], score[nt][2], score[nt][3], a[0], a[1], a[2],
                         a[3], bf[k & 1][nt][0], bf[k & 1][nt][1]);
            }
        }
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    values(CausalPromptSums& acc, const CausalPromptWeights& pa, const unsigned char* stage,
           ValueScales&, float alpha0, float alpha1, int lane) {
        constexpr int PVKs    = kCausalPromptValueSteps;
        constexpr int First   = From * kCausalPromptDimBlocks / 2;
        constexpr int Last    = To * kCausalPromptDimBlocks / 2;
        const unsigned in_row = (lane & 7) << 4;
        // A load brings two n-tiles: row 16k + (bit 3) * 8 + in-row, column 16b + (lane >> 4) * 8.
        const unsigned v_lane =
            smem_addr(stage + kTileBytes) + ((lane & 7) + ((lane >> 3) & 1) * 8) * kRowBytes;
        const unsigned matrix = (lane >> 4) << 4;
        unsigned vf[2][4];
        const auto load = [&](int i) {
            unsigned (&v)[4] = vf[i & 1];
            ldmatrix_x4_t(v[0], v[1], v[2], v[3],
                          causal_swizzle_address(v_lane + (i % PVKs) * (16 * kRowBytes),
                                                 static_cast<unsigned>(i / PVKs) << 5, matrix,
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
};

} // namespace ninferno::ops::detail
