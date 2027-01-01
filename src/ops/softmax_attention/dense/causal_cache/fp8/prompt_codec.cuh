#pragma once

// E4M3 rows in the prompt kernel (prompt/kernel.cuh): one scale a row.
//
//   * Q is rotated and encoded as the cache's keys are; QK runs m16n8k32.e4m3.
//   * V is decoded in registers: an ldmatrix.trans b16 lane holds two keys of two adjacent
//     dimensions, one FP16 B fragment for an even and an odd n8 tile.

#include "ops/common/warp_magnitude.cuh"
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
    // Each code as a signed halfword: a selector of 8 + i is byte i's sign eight times. Seven
    // places up sign and magnitude stand where FP16 has them, one more sign bit beside, which the
    // mask drops.
    unsigned even_codes, odd_codes;
    asm("prmt.b32 %0, %1, %1, 0xA280;" : "=r"(even_codes) : "r"(codes));
    asm("prmt.b32 %0, %1, %1, 0xB391;" : "=r"(odd_codes) : "r"(codes));
    const unsigned e = (even_codes << 7) & 0xbf80bf80u;
    const unsigned o = (odd_codes << 7) & 0xbf80bf80u;
    const __half2 s2 = load_vec<__half2>(&scales);
    const __half2 ve = __hmul2(load_vec<__half2>(&e), s2);
    const __half2 vo = __hmul2(load_vec<__half2>(&o), s2);
    even             = load_vec<unsigned>(&ve);
    odd              = load_vec<unsigned>(&vo);
}

// Two adjacent codes at the QK scale of 2^-8. PRMT copies a byte i and its
// sign (selector 8+i) into each half. Keep its sign and seven magnitude
// bits, dropping both the extra sign bit and any carry from the low half.
template <unsigned Selector>
__device__ __forceinline__ unsigned fp8_prompt_pair(unsigned codes) {
    unsigned pair;
    asm("prmt.b32 %0,%1,%1,%2;" : "=r"(pair) : "r"(codes), "n"(Selector));
    return (pair << 7) & 0xbf80bf80u;
}

// E4M3 x E4M3 summed in FP16, as causal_prompt_add_half takes it, in units of
// kFp8PromptHalfUnit: tensor cores before RTX 50 sum it in FP32 at half the rate (there
// mma_fp8_e4m3 has a form that does not lose it). Before sm_89 the codes are read as FP16 of their
// values times 2^-8 (mma_fp8_e4m3 says how).
inline constexpr bool kFp8PromptHalfSums = !NINFERNO_SM120_BLOCK_SCALED_MMA;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
inline constexpr float kFp8PromptHalfUnit = 1.0f;
#else
inline constexpr float kFp8PromptHalfUnit = 65536.0f;
#endif
__device__ __forceinline__ void fp8_prompt_mma_acc16(unsigned (&c)[2], const unsigned (&a)[4],
                                                     unsigned b0, unsigned b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 890
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
                 "{%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    const auto low  = [](unsigned x) { return fp8_prompt_pair<0x9180>(x); };
    const auto high = [](unsigned x) { return fp8_prompt_pair<0xb3a2>(x); };
    mma_f16_acc16(c[0], c[1], low(a[0]), low(a[1]), high(a[0]), high(a[1]), low(b0), high(b0));
    mma_f16_acc16(c[0], c[1], low(a[2]), low(a[3]), high(a[2]), high(a[3]), low(b1), high(b1));
#endif
}

struct Fp8PromptCodec {
    static constexpr int kTileBytes  = kCausalPromptTileKeys * kCausalHeadDim;
    static constexpr int kScaleBytes = kCausalPromptTileKeys * static_cast<int>(sizeof(__half));
    static constexpr int kQueryBytes = kCausalHeadDim;
    // K codes, V codes, then the key scales and the value scales.
    static constexpr int kStageBytes        = 2 * kTileBytes + 2 * kScaleBytes;
    static constexpr int kSweepStages       = 2;
    static constexpr CausalPromptCtas kCtas = kFp8PromptCtas;
    static constexpr CausalPromptTurn kTurn = CausalPromptTurn::Parts;
    static constexpr bool kRotatedValues    = false;
    // The parts that a sweep's state comes back in between two blocks.
    static constexpr int kStateParts     = 1;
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
        float largest = 0.0f, squares = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            largest = fmaxf(largest, fabsf(q_values[k]));
            squares = fmaf(q_values[k], q_values[k], squares);
        }
        float qs = warp_max_magnitude(largest) / kKVCacheFp8MaxFinite;
        if constexpr (kFp8PromptHalfSums) {
            // The codes 2^n times smaller, so that their length is 8 at most: a key's is under
            // 448 x 16, and no sum of their products leaves the FP16 range. A power of two keeps
            // every code but those under a fiftieth of the largest, whose last places go.
            const float length = sqrtf(warp_sum(squares));
            if (qs > 0.0f) {
                qs = ldexpf(qs, static_cast<int>(ceilf(log2f(length * 0.125f / qs))));
            }
        }
        const float inv    = qs > 0.0f ? 1.0f / qs : 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            causal_store_query_code(q_fp8, row, lane + 32 * k,
                                    kv_cache_fp8_quant_code(q_values[k], inv));
        if ((lane >> 2) == (row & 7)) { queries.scale[(row & 15) >> 3] = qs; }
    }

    template <class Geometry, unsigned Parts, int Threads, int KeyScalesAt = 2 * kTileBytes>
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
            scales(0, stage + KeyScalesAt, cache.key_scales);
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
        scores_over<From, To>(score, smem, stage, stage + 2 * kTileBytes, queries, row_base, lane);
    }

    template <int From, int To, int Tiles = kCausalPromptScoreTiles>
    __device__ __forceinline__ static void
    scores_over(CausalPromptScores& score, const unsigned char* smem, const unsigned char* keys,
                const unsigned char* key_scales, const Queries& queries, int row_base, int lane) {
        if constexpr (kFp8PromptHalfSums && To - From == 2) { // a sum of each half, one by one
            scores_over<0, 1>(score, smem, keys, key_scales, queries, row_base, lane);
            scores_over<1, 2>(score, smem, keys, key_scales, queries, row_base, lane);
            return;
        }
        constexpr int DB16         = kCausalHeadDim / 2;
        constexpr int QKKs         = kCausalHeadDim / 32;
        const __nv_bfloat16* q_b16 = reinterpret_cast<const __nv_bfloat16*>(smem);
        const __nv_bfloat16* k_b16 = reinterpret_cast<const __nv_bfloat16*>(keys);
        const int a_mat            = lane >> 3;
        const int a_rin            = lane & 7;
        const int a_rowoff         = a_rin + ((a_mat & 1) << 3);
        const int a_coloff         = (a_mat >> 1) << 3;
        const int b_koff           = ((lane >> 3) & 1) << 3;
        if constexpr (From == 0 && !kFp8PromptHalfSums) {
#pragma unroll
            for (int nt = 0; nt < Tiles; ++nt) {
                score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            }
        }
        [[maybe_unused]] CausalPromptHalfScores sum = {};
#pragma unroll
        for (int k = From * QKKs / 2; k < To * QKKs / 2; ++k) {
            unsigned af[4];
            ldmatrix_x4(af[0], af[1], af[2], af[3],
                        smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                         causal_swizzle(row_base + a_rowoff, k * 16 + a_coloff)]));
#pragma unroll
            for (int nt = 0; nt < Tiles; ++nt) {
                const int brow = nt * 8 + a_rin;
                unsigned bf[2];
                ldmatrix_x2(bf[0], bf[1],
                            smem_addr(&k_b16[brow * DB16 + causal_swizzle(brow, k * 16 + b_koff)]));
                if constexpr (kFp8PromptHalfSums) {
                    fp8_prompt_mma_acc16(sum[nt], af, bf[0], bf[1]);
                } else {
                    mma_fp8_e4m3(score[nt][0], score[nt][1], score[nt][2], score[nt][3], af[0],
                                 af[1], af[2], af[3], bf[0], bf[1]);
                }
            }
        }
        if constexpr (kFp8PromptHalfSums) causal_prompt_add_half<To>(score, sum);
        if constexpr (To == 2 && Tiles == kCausalPromptScoreTiles) {
            scale_scores(score, key_scales, queries, lane);
        }
    }

    __device__ __forceinline__ static void scale_scores(CausalPromptScores& score,
                                                        const unsigned char* key_scales,
                                                        const Queries& queries, int lane) {
        const __half* ks_s   = reinterpret_cast<const __half*>(key_scales);
        const int lid        = lane & 3;
        const float unit     = kFp8PromptHalfSums ? kFp8PromptHalfUnit : 1.0f;
        const float scale[2] = {queries.scale[0] * unit, queries.scale[1] * unit};
#pragma unroll
        for (int nt = 0; nt < kCausalPromptScoreTiles; ++nt) {
            const int key   = nt * 8 + 2 * lid;
            const float ks0 = __half2float(ks_s[key]);
            const float ks1 = __half2float(ks_s[key + 1]);
            score[nt][0] *= scale[0] * ks0;
            score[nt][1] *= scale[0] * ks1;
            score[nt][2] *= scale[1] * ks0;
            score[nt][3] *= scale[1] * ks1;
        }
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    values(CausalPromptSums& acc, const CausalPromptWeights& pa, const unsigned char* stage,
           ValueScales& scales, float alpha0, float alpha1, int lane, int first = 0) {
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
                const int chunk = db + first + (a_mat >> 1);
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

template <>
struct CausalPromptPair<Fp8PromptCodec> : CausalPromptPairShape<Fp8PromptCodec> {
    // Each warp encoded eight query rows. Retrieve the other eight
    // scales before the first tile barrier releases the exchange area.
    __device__ __forceinline__ static void share_scales(unsigned char* smem, int row, int side,
                                                        int lane, Codec::Queries& q) {
        auto* temp = reinterpret_cast<float*>(smem + kQBytes + Codec::kStageBytes);
        if ((lane & 3) == 0) temp[row + side * 8 + (lane >> 2)] = q.scale[side];
        __syncthreads();
        q.scale[1 - side] = temp[row + (1 - side) * 8 + (lane >> 2)];
    }

    __device__ __forceinline__ static void scores(CausalPromptScores& score,
                                                  const unsigned char* smem, unsigned char* tile,
                                                  const Codec::Queries& queries, int tid,
                                                  bool live) {
        const int half = (tid >> 5) & 1;
        const int lane = tid & 31, row = (tid >> 6) * 16;
        const auto* scales = tile + 2 * Codec::kTileBytes;
        if constexpr (kFp8PromptHalfSums) {
            // Preserve each FP16 sum over 128 dimensions, then add in FP32.
            const int offset = half * kCausalHeadDim / 2;
            if (live)
                Codec::scores_over<0, 1>(score, smem + offset, tile + offset, scales, queries, row,
                                         lane);
            exchange_half(score, tile, tid, live);
        } else {
            // A single FP32 sum cannot be partitioned. Instead each warp
            // keeps the full reduction over half the keys.
            constexpr int n = kCausalPromptScoreTiles / 2;
            auto* exchange  = reinterpret_cast<float4*>(tile + Codec::kStageBytes);
            if (live) {
                Codec::scores_over<0, 2, n>(score, smem, tile + half * Codec::kTileBytes / 2,
                                            scales, queries, row, lane);
#pragma unroll
                for (int i = 0; i < n; ++i)
                    store_vec(exchange + i * kThreads + tid, load_vec<float4>(score[i]));
            }
            __syncthreads();
            if (!live) return;
#pragma unroll
            for (int i = 0; i < n; ++i) {
                const auto own  = load_vec<float4>(score[i]);
                const auto peer = load_vec<float4>(exchange + i * kThreads + (tid ^ 32));
                store_vec(score[i], half ? peer : own);
                store_vec(score[i + n], half ? own : peer);
            }
        }
        if (live) Codec::scale_scores(score, scales, queries, lane);
    }

    __device__ __forceinline__ static void values(CausalPromptSums& acc,
                                                  const CausalPromptWeights& pa,
                                                  const unsigned char* tile, float alpha0,
                                                  float alpha1, int lane, int half) {
        Codec::ValueScales unused;
        Codec::values<0, 1>(acc, pa, tile, unused, alpha0, alpha1, lane,
                            half * kCausalPromptDimBlocks / 2);
    }
};

} // namespace ninferno::ops::detail
