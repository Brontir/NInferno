#pragma once

// E4M3 rows in the prompt kernel (prompt/kernel.cuh): one scale a row.
//
//   * Q is rotated and encoded as the cache's keys are; QK runs m16n8k32.e4m3.
//   * V is decoded in registers: an ldmatrix.trans b16 lane holds two keys of two adjacent
//     dimensions, one FP16 B fragment for an even and an odd n8 tile.

#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/softmax_attention/dense/causal_cache/fp8/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/kernel.cuh"

namespace ninferno::ops::detail {

// One ldmatrix.trans b16 lane of an E4M3 [key][d] tile holds {V[k][d], V[k][d+1], V[k+1][d],
// V[k+1][d+1]}. Returns the FP16 B-fragment halves {V[k][d], V[k+1][d]} and {V[k][d+1],
// V[k+1][d+1]}. A code's sign to bit 15 and its seven exponent and mantissa bits under it are the
// FP16 of its value times 2^-8, exactly; `scales` are the keys' times 2^8.
__device__ __forceinline__ void fp8_prompt_decode_pair(unsigned codes, unsigned scales,
                                                       unsigned& even, unsigned& odd) {
    // PRMT with source selector 8+i repeats byte i's sign. Each lane is now
    // two signed 16-bit integers. After the shift discard the extra sign bit
    // at bit 14 and the low seven bits, including any carry from the low half.
    unsigned pair0, pair1;
    asm("prmt.b32 %0,%1,%1,0xA280;" : "=r"(pair0) : "r"(codes));
    asm("prmt.b32 %0,%1,%1,0xB391;" : "=r"(pair1) : "r"(codes));
    const unsigned e = (pair0 << 7) & 0xbf80bf80u;
    const unsigned o = (pair1 << 7) & 0xbf80bf80u;
    const __half2 s2 = load_vec<__half2>(&scales);
    const __half2 ve = __hmul2(load_vec<__half2>(&e), s2);
    const __half2 vo = __hmul2(load_vec<__half2>(&o), s2);
    even             = load_vec<unsigned>(&ve);
    odd              = load_vec<unsigned>(&vo);
}

struct Fp8PromptCodec {
    static constexpr int kTileBytes  = kCausalPromptTileKeys * kCausalHeadDim;
    static constexpr int kScaleBytes = kCausalPromptTileKeys * static_cast<int>(sizeof(__half));
    static constexpr int kQueryBytes = kCausalHeadDim;
    // K codes, V codes, then the key scales and the value scales.
    static constexpr int kStageBytes        = 2 * kTileBytes + 2 * kScaleBytes;
    static constexpr int kSweepStages       = 2;
    static constexpr CausalPromptCtas kCtas = kFp8PromptCtas;
    // The parts that a sweep's state comes back in between two blocks.
    static constexpr int kStateParts     = 1;
    static constexpr bool kQueriesCopied = false;
    static constexpr bool kInterleaved   = true;
    static constexpr bool kShiftsScales  = false;

    struct Cache {
        const std::uint8_t* __restrict__ keys;
        const std::uint8_t* __restrict__ values;
        const __half* __restrict__ key_scales;
        const __half* __restrict__ value_scales;
    };

    struct Queries {
        float scale[2]; // of the lane's two rows
    };

    // Of the keys each lane supplies, times 2^8: (2t, 2t+1) and (8+2t, 9+2t) per k-step. Read with
    // a tile's first half: the next tile's come over them before the second.
    struct ValueScales {
        unsigned pair[kCausalPromptValueSteps][2];
    };

    template <class Geometry>
    __device__ __forceinline__ static void query(unsigned char* smem, const __nv_bfloat16* q,
                                                 int q_head, int token, bool valid, int row,
                                                 int lane, Queries& queries) {
        std::uint8_t* q_fp8 = reinterpret_cast<std::uint8_t*>(smem);
        float q_values[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_values[k] =
                valid ? __bfloat162float(q[causal_q_index<Geometry>(q_head, lane + 32 * k, token)])
                      : 0.0f;
        }
        normalized_hadamard_d256_inplace(q_values, lane);
        float largest = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) largest = fmaxf(largest, fabsf(q_values[k]));
        // The running maximum starts at +0, so bitwise unsigned order agrees.
        const float absmax =
            __uint_as_float(__reduce_max_sync(0xffffffffu, __float_as_uint(largest)));
        const float qs  = absmax > 0.0f ? absmax / kKVCacheFp8MaxFinite : 0.0f;
        const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            causal_store_query_code(q_fp8, row, lane + 32 * k,
                                    kv_cache_fp8_quant_code(q_values[k], inv));
        if ((lane >> 2) == (row & 7)) { queries.scale[(row & 15) >> 3] = qs; }
    }

    template <class Geometry, unsigned Parts, int Threads>
    __device__ __forceinline__ static void issue(unsigned char* stage, const Cache& cache, int page,
                                                 int kv_head, int valid, int tid) {
        using ::ninferno::ops::cp_async_zfill;
        constexpr auto kPast         = ::ninferno::ops::Cache::cg;
        constexpr int D              = kCausalHeadDim;
        const std::int64_t code_base = kv_cache_fp8_code_index<Geometry>(page, kv_head, 0, 0);
        // A half of the rows' codes, eight chunks a key.
        const auto half = [&](int high, unsigned char* to, const std::uint8_t* from) {
#pragma unroll
            for (int i = 0; i < kTileBytes / 32 / Threads; ++i) {
                const int chunk = tid + i * Threads;
                const int key   = chunk >> 3;
                const int c     = high * 8 + (chunk & 7);
                cp_async_zfill<16, kPast>(to + key * D + ((c ^ (key & 7)) << 4),
                                          from + code_base + key * D + c * 16,
                                          key < valid ? 16 : 0);
            }
        };
        // Eight keys' scales a thread, the keys' and the values' by threads of their own.
        const auto scales = [&](int first, unsigned char* to, const __half* from) {
            constexpr int kVectors = kScaleBytes / 16;
            if (tid < first || tid >= first + kVectors) return;
            const int key0 = (tid - first) * 8;
            cp_async_zfill<16, kPast>(
                to + key0 * 2, from + kv_cache_fp8_scale_index<Geometry>(page, kv_head, key0),
                2 * max(0, min(valid - key0, 8)));
        };
        if constexpr (Parts & kPromptKeysLow) half(0, stage, cache.keys);
        if constexpr (Parts & kPromptKeysHigh) {
            half(1, stage, cache.keys);
            scales(0, stage + 2 * kTileBytes, cache.key_scales);
        }
        if constexpr (Parts & kPromptValuesLow) {
            half(0, stage + kTileBytes, cache.values);
            scales(8, stage + 2 * kTileBytes + kScaleBytes, cache.value_scales);
        }
        if constexpr (Parts & kPromptValuesHigh) half(1, stage + kTileBytes, cache.values);
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    scores(CausalPromptScores& score, const unsigned char* smem, const unsigned char* stage,
           const Queries& queries, int row_base, int lane) {
        constexpr int DB16         = kCausalHeadDim / 2;
        constexpr int QKKs         = kCausalHeadDim / 32;
        const __nv_bfloat16* q_b16 = reinterpret_cast<const __nv_bfloat16*>(smem);
        const __nv_bfloat16* k_b16 = reinterpret_cast<const __nv_bfloat16*>(stage);
        const __half* ks_s         = reinterpret_cast<const __half*>(stage + 2 * kTileBytes);
        const int lid              = lane & 3;
        const int a_mat            = lane >> 3;
        const int a_rin            = lane & 7;
        const int a_rowoff         = a_rin + ((a_mat & 1) << 3);
        const int a_coloff         = (a_mat >> 1) << 3;
        const int b_koff           = ((lane >> 3) & 1) << 3;
        if constexpr (From == 0) {
#pragma unroll
            for (int nt = 0; nt < kCausalPromptScoreTiles; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            }
        }
#pragma unroll
        for (int k = From * QKKs / 2; k < To * QKKs / 2; ++k) {
            unsigned af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                         causal_swizzle(row_base + a_rowoff, k * 16 + a_coloff)]));
#pragma unroll
            for (int nt = 0; nt < kCausalPromptScoreTiles; ++nt) {
                const int brow = nt * 8 + a_rin;
                unsigned bf[2];
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(&k_b16[brow * DB16 + causal_swizzle(brow, k * 16 + b_koff)]));
                mma_fp8_e4m3(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[0], af[1],
                             af[2], af[3], bf[0], bf[1]);
            }
        }
        if constexpr (To < 2) return;
#pragma unroll
        for (int nt = 0; nt < kCausalPromptScoreTiles; ++nt) {
            const int key   = nt * 8 + 2 * lid;
            const float ks0 = __half2float(ks_s[key]);
            const float ks1 = __half2float(ks_s[key + 1]);
            score[nt][0] *= queries.scale[0] * ks0;
            score[nt][1] *= queries.scale[0] * ks1;
            score[nt][2] *= queries.scale[1] * ks0;
            score[nt][3] *= queries.scale[1] * ks1;
        }
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    values(CausalPromptSums& acc, const CausalPromptWeights& pa, const unsigned char* stage,
           ValueScales& scales, float alpha0, float alpha1, int lane) {
        constexpr int D          = kCausalHeadDim;
        constexpr int PVKs       = kCausalPromptValueSteps;
        const unsigned char* v_s = stage + kTileBytes;
        const __half* vs_s = reinterpret_cast<const __half*>(stage + 2 * kTileBytes + kScaleBytes);
        const int lid      = lane & 3;
        const int a_mat    = lane >> 3;
        const int a_rin    = lane & 7;
        if constexpr (From == 0) {
#pragma unroll
            for (int j = 0; j < PVKs; ++j) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int key = j * 16 + 8 * half + 2 * lid;
                    const __half2 s =
                        __hmul2(__halves2half2(vs_s[key], vs_s[key + 1]), __float2half2_rn(256.0f));
                    scales.pair[j][half] = load_vec<unsigned>(&s);
                }
            }
        }
#pragma unroll
        for (int db = From * kCausalPromptDimBlocks / 2; db < To * kCausalPromptDimBlocks / 2;
             db += 2) {
            unsigned h[2][2][2];
#pragma unroll
            for (int b = 0; b < 2; ++b) {
#pragma unroll
                for (int p = 0; p < 2; ++p) { h[b][p][0] = h[b][p][1] = 0u; }
            }
#pragma unroll
            for (int j = 0; j < PVKs; ++j) {
                // Matrices: keys 16j+0..7 and 16j+8..15 of d-block db, then of db + 1.
                const int key   = j * 16 + ((a_mat & 1) << 3) + a_rin;
                const int chunk = db + (a_mat >> 1);
                unsigned r[4];
                ldmatrix_x4_t(r[0], r[1], r[2], r[3],
                              smem_addr(&v_s[key * D + ((chunk ^ (key & 7)) << 4)]));
#pragma unroll
                for (int b = 0; b < 2; ++b) {
                    unsigned even_lo, odd_lo, even_hi, odd_hi;
                    fp8_prompt_decode_pair(r[2 * b], scales.pair[j][0], even_lo, odd_lo);
                    fp8_prompt_decode_pair(r[2 * b + 1], scales.pair[j][1], even_hi, odd_hi);
                    mma_f16_acc16(h[b][0][0], h[b][0][1], pa[j][0], pa[j][1], pa[j][2], pa[j][3],
                                  even_lo, even_hi);
                    mma_f16_acc16(h[b][1][0], h[b][1][1], pa[j][0], pa[j][1], pa[j][2], pa[j][3],
                                  odd_lo, odd_hi);
                }
            }
#pragma unroll
            for (int b = 0; b < 2; ++b) causal_prompt_add_tile(acc[db + b], h[b], alpha0, alpha1);
        }
    }
};

} // namespace ninferno::ops::detail
