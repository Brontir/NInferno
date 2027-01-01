#pragma once

// INT8 rows in the prompt kernel (prompt/kernel.cuh): four scales a row, one a group of 64
// dimensions.
//
//   * Q is rotated and G64-encoded as the cache's keys are; QK runs m16n8k32.s8 with the group
//     scales applied in FP32.
//   * V is decoded in registers: an ldmatrix.trans b16 lane holds two keys of two adjacent
//     dimensions, one FP16 B fragment for an even and an odd n8 tile; each code widens exactly and
//     takes its FP16 group scale once.

#include "ops/common/warp_magnitude.cuh"
#include "ops/kv_cache/append/packet.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/kernel.cuh"

namespace ninferno::ops::detail {

// One ldmatrix.trans b16 lane of an INT8 [key][d] tile holds {V[k][d], V[k][d+1], V[k+1][d],
// V[k+1][d+1]}. Returns the FP16 B-fragment halves {V[k][d], V[k+1][d]} and {V[k][d+1],
// V[k+1][d+1]}, each code widened exactly and multiplied once by its key's group scale.
__device__ __forceinline__ void int8_prompt_decode_pair(unsigned codes, unsigned scales,
                                                        unsigned& even, unsigned& odd) {
    // code ^ 0x80 is code + 128; 0x6400 | byte is the FP16 value 1024 + byte.
    const unsigned biased = codes ^ 0x80808080u;
    unsigned e            = __byte_perm(biased, 0x64646464u, 0x4240);
    unsigned o            = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 offset  = __float2half2_rn(1152.0f);
    const __half2 s2      = load_vec<__half2>(&scales);
    const __half2 ve      = __hmul2(__hsub2(load_vec<__half2>(&e), offset), s2);
    const __half2 vo      = __hmul2(__hsub2(load_vec<__half2>(&o), offset), s2);
    even                  = load_vec<unsigned>(&ve);
    odd                   = load_vec<unsigned>(&vo);
}

struct Int8PromptCodec {
    static constexpr int kGroups    = kCausalHeadDim / kKVCacheInt8Group;
    static constexpr int kTileBytes = kCausalPromptTileKeys * kCausalHeadDim;
    static constexpr int kScaleBytes =
        kCausalPromptTileKeys * kGroups * static_cast<int>(sizeof(__half));
    static constexpr int kQueryBytes = kCausalHeadDim;
    // K codes, V codes, then the G64 key scales and value scales.
    static constexpr int kStageBytes        = 2 * kTileBytes + 2 * kScaleBytes;
    static constexpr int kSweepStages       = 2;
    static constexpr CausalPromptCtas kCtas = kInt8PromptCtas;
    static constexpr CausalPromptTurn kTurn = CausalPromptTurn::Parts;
    static constexpr bool kRotatedValues    = false;
    // The parts that a sweep's state comes back in between two blocks.
    static constexpr int kStateParts     = 1;
    static constexpr bool kInterleaved   = true;
    static constexpr bool kShiftsScales  = true;
    static_assert(kGroups == 4 && kKVCacheInt8Group == 64);
    // A group's int32 dot product stays below 2^22 (int_accumulator_to_float).
    static_assert(kKVCacheInt8Group <= 256);

    struct Cache {
        const std::int8_t* __restrict__ keys;
        const std::int8_t* __restrict__ values;
        const __half* __restrict__ key_scales;
        const __half* __restrict__ value_scales;
    };

    struct Queries {
        float scale[2][kGroups]; // of the lane's two rows
    };

    // A group's scales of the keys each lane supplies: (2t, 2t+1) and (8+2t, 9+2t) per k-step.
    using GroupScales = unsigned[kCausalPromptValueSteps][2];

    // Those of a tile's second half of groups, read with its first: the next tile's come over them
    // before the second.
    struct ValueScales {
        GroupScales group[kGroups / 2];
    };

    __device__ __forceinline__ static void group_scales(GroupScales& pair, const __half* vs_s,
                                                        int grp, int lid) {
#pragma unroll
        for (int j = 0; j < kCausalPromptValueSteps; ++j) {
            const int key = j * 16 + 2 * lid;
            const __half2 lo =
                __halves2half2(vs_s[key * kGroups + grp], vs_s[(key + 1) * kGroups + grp]);
            const __half2 hi =
                __halves2half2(vs_s[(key + 8) * kGroups + grp], vs_s[(key + 9) * kGroups + grp]);
            pair[j][0] = load_vec<unsigned>(&lo);
            pair[j][1] = load_vec<unsigned>(&hi);
        }
    }

    template <class Geometry>
    __device__ __forceinline__ static void query(unsigned char* smem, const __nv_bfloat16* q,
                                                 int q_head, int token, bool valid, int row,
                                                 int lane, Queries& queries) {
        std::int8_t* q_i8           = reinterpret_cast<std::int8_t*>(smem);
        float q_values[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_values[k] =
                valid ? __bfloat162float(q[causal_q_index<Geometry>(q_head, lane + 32 * k, token)])
                      : 0.0f;
        }
        normalized_hadamard_d256_inplace(q_values, lane);
#pragma unroll
        for (int grp = 0; grp < kGroups; ++grp) {
            const int d0    = grp * kKVCacheInt8Group + lane;
            const float x0  = q_values[2 * grp];
            const float x1  = q_values[2 * grp + 1];
            const float mx  = warp_max_magnitude(fmaxf(fabsf(x0), fabsf(x1)));
            const float qs  = mx > 0.0f ? mx / 127.0f : 0.0f;
            const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
            causal_store_query_code(q_i8, row, d0, kv_cache_int8_quant_code(x0, inv));
            causal_store_query_code(q_i8, row, d0 + 32, kv_cache_int8_quant_code(x1, inv));
            if ((lane >> 2) == (row & 7)) { queries.scale[(row & 15) >> 3][grp] = qs; }
        }
    }

    template <class Geometry, unsigned Parts, int Threads>
    __device__ __forceinline__ static void issue(unsigned char* stage, const Cache& cache, int page,
                                                 int kv_head, int valid, int tid) {
        constexpr int D  = kCausalHeadDim;
        constexpr int Bc = kCausalPromptTileKeys;
        std::int8_t* k_s = reinterpret_cast<std::int8_t*>(stage);
        std::int8_t* v_s = k_s + kTileBytes;
        __half* ks_s     = reinterpret_cast<__half*>(stage + 2 * kTileBytes);
        __half* vs_s     = ks_s + Bc * kGroups;
        const std::int64_t code_base =
            kv_cache_int8_quant_code_index<Geometry>(page, kv_head, 0, 0);
        // A half of the rows' codes, eight chunks a key.
        const auto half = [&](int high, std::int8_t* to, const std::int8_t* from) {
#pragma unroll
            for (int i = 0; i < kTileBytes / 32 / Threads; ++i) {
                const int chunk = tid + i * Threads;
                const int key   = chunk >> 3;
                const int c     = high * 8 + (chunk & 7);
                cp_async_zfill<16, ::ninferno::ops::Cache::cg>(
                    to + key * D + ((c ^ (key & 7)) << 4), from + code_base + key * D + c * 16,
                    key < valid ? 16 : 0);
            }
        };
        // `Groups` scales of a key from its group `grp` on, a key a thread: the keys' by the first
        // threads, the values' by those after.
        const auto scales = [&]<int Groups>(int first, int grp, __half* to, const __half* from) {
            const int key = tid - first;
            if (key < 0 || key >= Bc) return;
            cp_async_zfill<2 * Groups>(
                to + key * kGroups + grp,
                from + kv_cache_int8_quant_scale_index<Geometry>(page, kv_head, 0, key) + grp,
                key < valid ? 2 * Groups : 0);
        };
        if constexpr (Parts & kPromptKeysLow) half(0, k_s, cache.keys);
        if constexpr (Parts & kPromptKeysHigh) half(1, k_s, cache.keys);
        if constexpr ((Parts & kPromptKeysLow) && (Parts & kPromptKeysHigh)) {
            scales.template operator()<4>(0, 0, ks_s, cache.key_scales);
        } else if constexpr (Parts & (kPromptKeysLow | kPromptKeysHigh)) {
            scales.template operator()<2>(0, Parts & kPromptKeysLow ? 0 : 2, ks_s,
                                          cache.key_scales);
        }
        if constexpr (Parts & kPromptValuesLow) {
            half(0, v_s, cache.values);
            scales.template operator()<4>(Bc, 0, vs_s, cache.value_scales);
        }
        if constexpr (Parts & kPromptValuesHigh) half(1, v_s, cache.values);
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    scores(CausalPromptScores& score, const unsigned char* smem, const unsigned char* stage,
           const Queries& queries, int row_base, int lane) {
        constexpr int DB16         = kCausalHeadDim / 2;
        constexpr int GroupKc      = kKVCacheInt8Group / 32;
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
        for (int grp = From * kGroups / 2; grp < To * kGroups / 2; ++grp) {
            unsigned af[GroupKc][4];
#pragma unroll
            for (int kk = 0; kk < GroupKc; ++kk) {
                const int acol = (grp * GroupKc + kk) * 16 + a_coloff;
                ldmatrix_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                            smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                             causal_swizzle(row_base + a_rowoff, acol)]));
            }
#pragma unroll
            for (int nt = 0; nt < kCausalPromptScoreTiles; ++nt) {
                int c0 = 0, c1 = 0, c2 = 0, c3 = 0;
#pragma unroll
                for (int kk = 0; kk < GroupKc; ++kk) {
                    const int brow = nt * 8 + a_rin;
                    const int bcol = (grp * GroupKc + kk) * 16 + b_koff;
                    unsigned bf[2];
                    ldmatrix_x2(bf[0], bf[1],
                                smem_addr(&k_b16[brow * DB16 + causal_swizzle(brow, bcol)]));
                    mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2], af[kk][3], bf[0],
                           bf[1]);
                }
                const int keya  = nt * 8 + 2 * lid;
                const float ks0 = __half2float(ks_s[keya * kGroups + grp]);
                const float ks1 = __half2float(ks_s[(keya + 1) * kGroups + grp]);
                const float qs0 = queries.scale[0][grp];
                const float qs1 = queries.scale[1][grp];
                score[nt][0]    = __fmaf_rn(qs0 * ks0, static_cast<float>(c0), score[nt][0]);
                score[nt][1]    = __fmaf_rn(qs0 * ks1, static_cast<float>(c1), score[nt][1]);
                score[nt][2]    = __fmaf_rn(qs1 * ks0, static_cast<float>(c2), score[nt][2]);
                score[nt][3]    = __fmaf_rn(qs1 * ks1, static_cast<float>(c3), score[nt][3]);
            }
        }
    }

    // A 64-key FP16 partial is bounded by 64 * 127 * max_scale (every probability is at most one);
    // a scale at or below 8 keeps it, with rounding slack, under 65504.
    static constexpr float kPartialScaleLimit = 8.0f;
    // The rescale that brings the largest finite FP16 scale (65504) under the limit. An infinite V
    // scale (a V value past 127 * 65504, or an infinite one) takes it too and leaves the tile's
    // partials non-finite, as exact attention's are, instead of rescaling forever (the kernel never
    // retired and the device stayed busy; iamwavecut/ninfer-all#137).
    static constexpr int kPartialMaxShift = 13;
    static_assert(65504.0f / (1 << kPartialMaxShift) <= kPartialScaleLimit &&
                  65504.0f / (1 << (kPartialMaxShift - 1)) > kPartialScaleLimit);

    // The power of two that the tile's value scales were divided by.
    template <int Threads>
    __device__ __forceinline__ static int settle_scales(unsigned char* stage, int tid) {
        constexpr int Bc            = kCausalPromptTileKeys;
        const int lane              = tid & 31;
        __half* vs_s = reinterpret_cast<__half*>(stage + 2 * kTileBytes) + Bc * kGroups;
        static_assert(Bc * kGroups % (32 * 8) == 0);
        __half2 vmax2 = __float2half2_rn(0.0f);
#pragma unroll
        for (int part = 0; part < Bc * kGroups / (32 * 8); ++part) {
            const uint4 v8 = load_vec<uint4>(&vs_s[8 * (lane + 32 * part)]);
            vmax2          = __hmax2(vmax2, __hmax2(__hmax2(__habs2(load_vec<__half2>(&v8.x)),
                                                            __habs2(load_vec<__half2>(&v8.y))),
                                                    __hmax2(__habs2(load_vec<__half2>(&v8.z)),
                                                            __habs2(load_vec<__half2>(&v8.w)))));
        }
        const float vmax = warp_max_magnitude(fmaxf(__low2float(vmax2), __high2float(vmax2)));
        int shift        = 0;
        if (vmax > kPartialScaleLimit) {
            while (shift < kPartialMaxShift && ldexpf(vmax, -shift) > kPartialScaleLimit) {
                ++shift;
            }
            __syncthreads();
            const __half factor = __float2half_rn(ldexpf(1.0f, -shift));
            for (int i = tid; i < Bc * kGroups; i += Threads) vs_s[i] = __hmul(vs_s[i], factor);
            __syncthreads();
        }
        return shift;
    }

    template <int From, int To>
    __device__ __forceinline__ static void
    values(CausalPromptSums& acc, const CausalPromptWeights& pa, const unsigned char* stage,
           ValueScales& scales, float alpha0, float alpha1, int lane) {
        constexpr int D            = kCausalHeadDim;
        constexpr int Bc           = kCausalPromptTileKeys;
        constexpr int PVKs         = kCausalPromptValueSteps;
        constexpr int GroupDBlocks = kKVCacheInt8Group / 16;
        constexpr int PassDBlocks  = 2;
        static_assert(GroupDBlocks == 4);
        const std::int8_t* v_s = reinterpret_cast<const std::int8_t*>(stage) + kTileBytes;
        const __half* vs_s = reinterpret_cast<const __half*>(stage + 2 * kTileBytes) + Bc * kGroups;
        const int lid      = lane & 3;
        const int a_mat    = lane >> 3;
        const int a_rin    = lane & 7;
#pragma unroll
        for (int grp = From * kGroups / 2; grp < To * kGroups / 2; ++grp) {
            GroupScales own;
            if constexpr (From == 0) group_scales(own, vs_s, grp, lid);
            GroupScales& vsc = From == 0 ? own : scales.group[grp - kGroups / 2];
#pragma unroll
            for (int pass = 0; pass < GroupDBlocks / PassDBlocks; ++pass) {
                const int db0 = grp * GroupDBlocks + pass * PassDBlocks;
                unsigned h[PassDBlocks][2][2];
#pragma unroll
                for (int b = 0; b < PassDBlocks; ++b) {
#pragma unroll
                    for (int p = 0; p < 2; ++p) { h[b][p][0] = h[b][p][1] = 0u; }
                }
#pragma unroll
                for (int j = 0; j < PVKs; ++j) {
#pragma unroll
                    for (int q2 = 0; q2 < PassDBlocks / 2; ++q2) {
                        // Matrices: keys 16j+0..7 and 16j+8..15 of d-block db, then of db + 1.
                        const int db    = db0 + 2 * q2;
                        const int key   = j * 16 + ((a_mat & 1) << 3) + a_rin;
                        const int chunk = db + (a_mat >> 1);
                        unsigned r[4];
                        ldmatrix_x4_t(r[0], r[1], r[2], r[3],
                                      smem_addr(&v_s[key * D + ((chunk ^ (key & 7)) << 4)]));
#pragma unroll
                        for (int b = 0; b < 2; ++b) {
                            unsigned even_lo, odd_lo, even_hi, odd_hi;
                            int8_prompt_decode_pair(r[2 * b], vsc[j][0], even_lo, odd_lo);
                            int8_prompt_decode_pair(r[2 * b + 1], vsc[j][1], even_hi, odd_hi);
                            unsigned (&he)[2] = h[2 * q2 + b][0];
                            unsigned (&ho)[2] = h[2 * q2 + b][1];
                            mma_f16_acc16(he[0], he[1], pa[j][0], pa[j][1], pa[j][2], pa[j][3],
                                          even_lo, even_hi);
                            mma_f16_acc16(ho[0], ho[1], pa[j][0], pa[j][1], pa[j][2], pa[j][3],
                                          odd_lo, odd_hi);
                        }
                    }
                }
#pragma unroll
                for (int b = 0; b < PassDBlocks; ++b)
                    causal_prompt_add_tile(acc[db0 + b], h[b], alpha0, alpha1);
            }
        }
        if constexpr (To < 2) {
#pragma unroll
            for (int grp = 0; grp < kGroups / 2; ++grp)
                group_scales(scales.group[grp], vs_s, kGroups / 2 + grp, lid);
        }
    }
};

// A sweep encodes its queries once for all key blocks. Parallel CTAs
// repeat that cost at every block. They each encode sixteen rows per
// warp, including zero rows at the tail.
struct Int8ParallelQueries : Int8PromptCodec {
    template <class Geometry>
    __device__ __forceinline__ static void query(unsigned char* smem, const __nv_bfloat16* q,
                                                 int q_head, int token, bool valid, int row,
                                                 int lane, Queries& queries) {
        float x[8] = {};
        if (valid) load_rotated_packet(q + causal_q_index<Geometry>(q_head, 0, token), lane, x);
        float mx = 0.0f;
#pragma unroll
        for (float v : x) { mx = fmaxf(mx, fabsf(v)); }
#pragma unroll
        for (int j = 1; j < 8; j <<= 1) { mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, j)); }
        const float qs    = mx > 0.0f ? mx / 127.0f : 0.0f;
        const float inv   = qs > 0.0f ? 1.0f / qs : 0.0f;
        unsigned words[2] = {};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const auto code = static_cast<std::uint8_t>(kv_cache_int8_quant_code(x[j], inv));
            words[j / 4] |= unsigned(code) << (8 * (j & 3));
        }
        const int offset = row * kCausalHeadDim + 2 * causal_swizzle(row, lane * 4);
        store_vec(smem + offset, make_uint2(words[0], words[1]));
        // Initially one scale per lane, with the low three lane bits
        // selecting a row and the high two selecting its group. After
        // eight rows transpose once into the MMA C register ownership.
        float* scales = queries.scale[(row & 15) >> 3];
        if ((row & 7) == 0 || (lane & 7) == (row & 7)) scales[0] = qs;
        if ((row & 7) == 7) {
            const float mine = scales[0];
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                scales[g] = __shfl_sync(0xffffffffu, mine, 8 * g + (lane >> 2));
            }
        }
    }
};

template <int Warps>
struct CausalPromptShape<Int8PromptCodec, Warps, 1, true>
    : CausalPromptShape<Int8ParallelQueries, Warps, 1, true> {};

} // namespace ninferno::ops::detail
