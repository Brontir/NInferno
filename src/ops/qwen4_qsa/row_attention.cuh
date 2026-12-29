#pragma once

// Qwen4 QSA attention over INT8-G64 keys, every row by itself: a CTA reads the blocks one row
// selected, for the query heads of one KV head. Its sums follow the row alone, whatever call
// carries it.
//
//   * The row's blocks run in tiles of 32 keys, four tiles a split; each split starts from an empty
//     state and the splits fold in order (RowFold). A call of a few rows gives every split a CTA of
//     its own and a merge folds what they leave; a call of many rows folds a row's splits in one
//     CTA. The bytes are the same.
//   * A CTA holds one tile, its codes raw: four CTAs share an SM and wait for the memory by turns.
//   * The keys are the MMA's 16 rows and the query heads its 8 columns, so eight heads fill it. QK
//     is integer MMA on the query's own INT8-G64 codes, as the dense INT8 kernels take it. PV is
//     FP16 MMA with FP32 sums: V enters as its codes' exact values, its group scale with the
//     probabilities.

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"
#include "ops/common/warp.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/kv_cache/int8_g64_codec.cuh"
#include "ops/qwen4_qsa/row_attention.h"
#include "ops/qwen4_qsa/sparse_codec.cuh"
#include "ops/softmax_attention/common/causal_tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/kernel.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cmath>
#include <cstdint>

namespace ninferno::ops::detail::qsa {

struct RowCache {
    const std::int32_t* tables;
    int table_stride;
    const std::int8_t* keys;
    const std::int8_t* values;
    const __half* key_scales;
    const __half* value_scales;
};

// What a split leaves: [256, heads, splits, rows], [heads, splits, rows].
struct RowPartials {
    float* acc;
    float* maximum; // -infinity: no key
    float* sum;
};

template <int Group, bool Whole>
struct RowShared {
    static constexpr int kHeads  = Group > 8 ? 16 : 8;
    static constexpr int kBlocks = (Whole ? kRowMaxTiles : kRowSplitTiles) * kRowTileBlocks;

    union {
        std::int8_t query[kHeads * kRowDim];
        float4 logits[kHeads / 8][2][32];
    };

    std::int8_t keys[kRowTileKeys * kRowDim];
    std::int8_t values[kRowTileKeys * kRowDim];
    uint2 key_scale[kRowTileKeys]; // four FP16 group scales a key
    uint2 value_scale[kRowTileKeys];
    float query_scale[kHeads][4];
    std::int32_t block[kBlocks]; // its first key's row in the cache's planes
    int warp_total[4];
};

// A row's splits fold in order: the sums before and the next split's, both rescaled to the larger
// maximum.
struct RowFold {
    float maximum = -INFINITY;
    float sum     = 0.0F;

    struct Weights {
        float state, split;

        __device__ __forceinline__ float operator()(float before, float next) const {
            return __fmaf_rn(before, state, __fmul_rn(next, split));
        }
    };

    __device__ __forceinline__ Weights take(float next_maximum, float next_sum, float scale_l2) {
        const float top    = fmaxf(maximum, next_maximum);
        const float scaled = __fmul_rn(top, scale_l2);
        const Weights w{maximum == -CUDART_INF_F ? 0.0F
                                                 : causal_prompt_rescale(maximum, scaled, scale_l2),
                        causal_prompt_rescale(next_maximum, scaled, scale_l2)};
        sum     = w(sum, next_sum);
        maximum = top;
        return w;
    }
};

__device__ __forceinline__ __nv_bfloat162 row_output(float a, float b, float inverse,
                                                     const __nv_bfloat16* gate) {
    a *= inverse;
    b *= inverse;
    if (gate) {
        a *= 1.0F / (1.0F + expf(-__bfloat162float(gate[0])));
        b *= 1.0F / (1.0F + expf(-__bfloat162float(gate[1])));
    }
    return __floats2bfloat162_rn(a, b);
}

// Two keys' codes of two adjacent dimensions (one ldmatrix.trans b16 lane) as the exact FP16 pairs
// of each dimension.
__device__ __forceinline__ void row_values(unsigned codes, unsigned& even, unsigned& odd) {
    // code ^ 0x80 is code + 128; 0x6400 | byte is the FP16 value 1024 + byte.
    const unsigned biased = codes ^ 0x80808080U;
    unsigned e            = __byte_perm(biased, 0x64646464U, 0x4240);
    unsigned o            = __byte_perm(biased, 0x64646464U, 0x4341);
    const __half2 offset  = __float2half2_rn(1152.0F);
    const __half2 ve      = __hsub2(load_vec<__half2>(&e), offset);
    const __half2 vo      = __hsub2(load_vec<__half2>(&o), offset);
    even                  = load_vec<unsigned>(&ve);
    odd                   = load_vec<unsigned>(&vo);
}

// The sum (or the maximum) over the lanes that hold a head pair, lanes 4 g + t of one t.
template <bool Max>
__device__ __forceinline__ float row_over_keys(float x) {
#pragma unroll
    for (int o = 4; o < 32; o <<= 1) {
        const float y = __shfl_xor_sync(0xffffffffU, x, o);
        x             = Max ? fmaxf(x, y) : x + y;
    }
    return x;
}

// Where a tile's keys lie in shared memory: key rows and the bank stagger of each.
struct RowTileInOrder {
    __device__ __forceinline__ int row(int key) const { return key; }

    __device__ __forceinline__ int bank(int key) const { return key & 7; }
};

// One warp's part of a row's sums over its own tiles of 32 keys: Warps warps share a row, each has
// kRowDim / Warps dimensions of the values and the probabilities of all of them.
template <int Group, int Warps>
struct RowSums {
    static constexpr int kHt     = Group > 8 ? 2 : 1; // the head columns in eights
    static constexpr int kChunks = kRowDim / 16 / Warps, kGroups = 4 / Warps;
    static constexpr int kKt = kRowTileKeys / 16, kQkSteps = kRowDim / 32;
    // QK is shared by the warps doing PV. Each of its producer warps loads eight heads.
    // Two producers per eight heads normally split the keys in halves. With one producer
    // for a group of heads, it takes both halves.
    static_assert(kKt == 2 && (Warps == 2 || Warps == 4));
    static constexpr int kPerHeadTile = Warps / kHt < kKt ? Warps / kHt : kKt;
    using Logits                      = float4[2][32];

    int lane, part;
    unsigned qb[kQkSteps][2];
    float unit[2][4];
    // Of a chunk of 16 dimensions a lane holds dimensions 2 gid, 2 gid + 1 of its two heads: the
    // MMA's C.
    float acc[kChunks][kHt][4];
    float top[kHt][2], sum[kHt][2];
    __half2 p[kKt][2][kHt];

    __device__ __forceinline__ RowSums(int lane_, int part_) : lane(lane_), part(part_) {
#pragma unroll
        for (int h = 0; h < kHt; ++h)
#pragma unroll
            for (int i = 0; i < 2; ++i) clear(h, i);
    }

    __device__ __forceinline__ int head_tile() const { return part / kPerHeadTile; }

    __device__ __forceinline__ void clear(int h, int i) {
#pragma unroll
        for (int d = 0; d < kChunks; ++d) acc[d][h][i] = acc[d][h][2 + i] = 0.0F;
        top[h][i] = -CUDART_INF_F;
        sum[h][i] = 0.0F;
    }

    __device__ __forceinline__ void read_query(const std::int8_t* query,
                                               const float (*query_scale)[4]) {
        if (head_tile() >= kHt) return;
        const int in = lane & 7, matrix = lane >> 3, lid = lane & 3;
#pragma unroll
        for (int k = 0; k < kQkSteps; ++k)
            ldmatrix_x2(qb[k][0], qb[k][1],
                        smem_addr(query + (head_tile() * 8 + in) * kRowDim +
                                  (((k * 2 + (matrix & 1)) ^ in) << 4)));
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int g = 0; g < 4; ++g) unit[i][g] = query_scale[head_tile() * 8 + 2 * lid + i][g];
    }

    // The scores of keys 16 m + gid + 8 j for heads 8 h + 2 lid + i.
    template <class At>
    __device__ __forceinline__ void score(const At& at, const std::int8_t* codes,
                                          const uint2* scales, Logits* logits) const {
        if (head_tile() >= kHt) return;
        const int in = lane & 7, matrix = lane >> 3, gid = lane >> 2;
#pragma unroll
        for (int tile_half = 0; tile_half < kKt / kPerHeadTile; ++tile_half) {
            const int m = tile_half + part % kPerHeadTile;
            __half2 ks[2][2];
            float value[2][2]{};
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint2 x = scales[at.row(m * 16 + gid + 8 * j)];
                ks[j][0]      = load_vec<__half2>(&x.x);
                ks[j][1]      = load_vec<__half2>(&x.y);
            }
            const int key           = m * 16 + ((matrix & 1) << 3) + in;
            const std::int8_t* line = codes + at.row(key) * kRowDim;
            const int bank          = at.bank(key);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                int c[4]{};
#pragma unroll
                for (int k = 2 * g; k < 2 * g + 2; ++k) {
                    unsigned a[4];
                    ldmatrix_x4(a[0], a[1], a[2], a[3],
                                smem_addr(line + (((k * 2 + (matrix >> 1)) ^ bank) << 4)));
                    mma_s8(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], qb[k][0], qb[k][1]);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const float2 pair = __half22float2(ks[j][g >> 1]);
                    const float x     = g & 1 ? pair.y : pair.x;
#pragma unroll
                    for (int i = 0; i < 2; ++i)
                        value[j][i] = __fmaf_rn(unit[i][g] * x, static_cast<float>(c[2 * j + i]),
                                                value[j][i]);
                }
            }
            logits[head_tile()][m][lane] =
                make_float4(value[0][0], value[0][1], value[1][0], value[1][1]);
        }
    }

    // The probabilities of the tile's first `keys` keys against the split's maximum so far, in
    // units of 1 / 128 so that a group scale keeps them in FP16's normal range; the sums before
    // them rescaled.
    __device__ __forceinline__ void weigh(const Logits* logits, int keys, float scale_l2) {
        const int gid = lane >> 2;
        float score[kKt][2][kHt][2];
#pragma unroll
        for (int m = 0; m < kKt; ++m)
#pragma unroll
            for (int h = 0; h < kHt; ++h) {
                const float4 v    = logits[h][m][lane];
                score[m][0][h][0] = v.x;
                score[m][0][h][1] = v.y;
                score[m][1][h][0] = v.z;
                score[m][1][h][1] = v.w;
            }
#pragma unroll
        for (int h = 0; h < kHt; ++h) {
            float alpha[2], share[2][kKt][2];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                float x = -CUDART_INF_F;
#pragma unroll
                for (int m = 0; m < kKt; ++m)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        if (m * 16 + gid + 8 * j >= keys) score[m][j][h][i] = -CUDART_INF_F;
                        x = fmaxf(x, score[m][j][h][i]);
                    }
                x                  = fmaxf(top[h][i], row_over_keys<true>(x));
                const float scaled = __fmul_rn(x, scale_l2);
                alpha[i]           = top[h][i] == -CUDART_INF_F
                                         ? 0.0F
                                         : causal_prompt_rescale(top[h][i], scaled, scale_l2);
                top[h][i]          = x;
                float add          = 0.0F;
#pragma unroll
                for (int m = 0; m < kKt; ++m)
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        share[i][m][j] =
                            exp2_approx_ftz(__fmaf_rn(score[m][j][h][i], scale_l2, 7.0F - scaled));
                        add += share[i][m][j];
                    }
                sum[h][i] = __fmaf_rn(sum[h][i], alpha[i], add);
            }
#pragma unroll
            for (int m = 0; m < kKt; ++m)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    p[m][j][h] = __floats2half2_rn(share[0][m][j], share[1][m][j]);
#pragma unroll
            for (int d = 0; d < kChunks; ++d)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[d][h][i] *= alpha[i & 1];
        }
    }

    template <class At>
    __device__ __forceinline__ void add_values(const At& at, const std::int8_t* codes,
                                               const uint2* scales) {
        const int in = lane & 7, matrix = lane >> 3, gid = lane >> 2;
        uint2 vs[kKt][2];
        const std::int8_t* line[kKt];
        int bank[kKt];
#pragma unroll
        for (int m = 0; m < kKt; ++m) {
#pragma unroll
            for (int j = 0; j < 2; ++j) vs[m][j] = scales[at.row(m * 16 + gid + 8 * j)];
            const int key = m * 16 + ((matrix & 1) << 3) + in;
            line[m]       = codes + at.row(key) * kRowDim;
            bank[m]       = at.bank(key);
        }
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int group = part * kGroups + g; // of 64 dimensions
            // Key rows to key steps: the MMA's B of head column gid, keys 2 lid, 2 lid + 1.
            unsigned pb[kKt][kHt][2];
#pragma unroll
            for (int m = 0; m < kKt; ++m)
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const unsigned word = group & 2 ? vs[m][j].y : vs[m][j].x;
                    const unsigned both = __byte_perm(word, word, group & 1 ? 0x3232 : 0x1010);
#pragma unroll
                    for (int h = 0; h < kHt; ++h) {
                        const __half2 x = __hmul2(p[m][j][h], load_vec<__half2>(&both));
                        pb[m][h][j]     = movmatrix_trans(load_vec<unsigned>(&x));
                    }
                }
#pragma unroll
            for (int d = 0; d < 4; d += 2)
#pragma unroll
                for (int m = 0; m < kKt; ++m) {
                    unsigned r[4];
                    ldmatrix_x4_t(
                        r[0], r[1], r[2], r[3],
                        smem_addr(line[m] + (((group * 4 + d + (matrix >> 1)) ^ bank[m]) << 4)));
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        unsigned a[4];
                        row_values(r[2 * i], a[0], a[1]);
                        row_values(r[2 * i + 1], a[2], a[3]);
#pragma unroll
                        for (int h = 0; h < kHt; ++h) {
                            float (&x)[4] = acc[g * 4 + d + i][h];
                            mma_f16(x[0], x[1], x[2], x[3], a[0], a[1], a[2], a[3], pb[m][h][0],
                                    pb[m][h][1]);
                        }
                    }
                }
        }
    }
};

// A row's splits in one CTA: each warp folds the sums of its dimensions.
template <class Sums>
struct RowState {
    float acc[Sums::kChunks][Sums::kHt][4]{};
    RowFold folds[Sums::kHt][2];

    __device__ __forceinline__ void take(Sums& sums, float scale_l2) {
#pragma unroll
        for (int h = 0; h < Sums::kHt; ++h)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const auto weights = folds[h][i].take(
                    sums.top[h][i], row_over_keys<false>(sums.sum[h][i]), scale_l2);
#pragma unroll
                for (int d = 0; d < Sums::kChunks; ++d)
#pragma unroll
                    for (int e = i; e < 4; e += 2)
                        acc[d][h][e] = weights(acc[d][h][e], sums.acc[d][h][e]);
                sums.clear(h, i);
            }
    }

    // gate and out: the row's values for this KV head.
    template <int Group>
    __device__ __forceinline__ void store(const Sums& sums, const __nv_bfloat16* gate,
                                          __nv_bfloat16* out) const {
        const int gid = sums.lane >> 2, lid = sums.lane & 3;
#pragma unroll
        for (int h = 0; h < Sums::kHt; ++h)
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int head = h * 8 + 2 * lid + i;
                if (head >= Group) continue;
                const float total   = folds[h][i].sum;
                const float inverse = total > 0.0F ? 1.0F / total : 0.0F;
#pragma unroll
                for (int d = 0; d < Sums::kChunks; ++d) {
                    const int o = head * kRowDim + (sums.part * Sums::kChunks + d) * 16 + 2 * gid;
                    const __nv_bfloat162 y = row_output(acc[d][h][i], acc[d][h][2 + i], inverse,
                                                        gate ? gate + o : nullptr);
                    store_vec(out + o, load_vec<unsigned>(&y));
                }
            }
    }
};

// A warp's heads [from, from + Own) of a row, rotated into the cache's basis and encoded as its
// rows are.
template <int Own>
__device__ __forceinline__ void row_encode_query(float (&x)[Own][8], int from, int lane,
                                                 std::int8_t* query, float (*query_scale)[4]) {
#pragma unroll
    for (int i = 0; i < Own; ++i) {
        const int h = from + i;
        normalized_hadamard_d256_inplace(x[i], lane);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float x0 = x[i][2 * g], x1 = x[i][2 * g + 1];
            const float top     = warp_max(fmaxf(fabsf(x0), fabsf(x1)));
            const float unit    = top > 0.0F ? top / 127.0F : 0.0F;
            const float inverse = unit > 0.0F ? 1.0F / unit : 0.0F;
            causal_store_query_code(query, h, g * 64 + lane, kv_cache_int8_quant_code(x0, inverse));
            causal_store_query_code(query, h, g * 64 + lane + 32,
                                    kv_cache_int8_quant_code(x1, inverse));
            if (lane == 0) query_scale[h][g] = unit;
        }
    }
}

// The head columns past Group hold zeros.
template <int Group, int Heads>
__device__ __forceinline__ void row_pad_query(int thread, int threads, std::int8_t* query,
                                              float (*query_scale)[4]) {
    if constexpr (Group != Heads) {
        for (int e = Group * kRowDim + thread; e < Heads * kRowDim; e += threads) query[e] = 0;
        for (int e = Group * 4 + thread; e < Heads * 4; e += threads)
            query_scale[e / 4][e % 4] = 0.0F;
    }
}

// Grid (KV heads, splits, rows); Whole: (KV heads, 1, rows), a CTA a row's every split. Four warps
// lose less time to one tile's loads, two hold a Whole CTA's state in registers.
template <bool Whole>
inline constexpr int kRowWarps = Whole ? 2 : 4;

template <int Group, bool Whole, int WordsPerLane = 0>
__global__ void __launch_bounds__(kRowWarps<Whole> * 32, 4)
    qsa_row_kernel(const __nv_bfloat16* __restrict__ q, RowCache cache, RowsView rows,
                   const std::uint32_t* __restrict__ row_blocks, int words, RowPartials partials,
                   float scale_l2, const __nv_bfloat16* __restrict__ gate,
                   __nv_bfloat16* __restrict__ out) {
    constexpr int Warps    = kRowWarps<Whole>;
    constexpr int kThreads = Warps * 32, kQueryHeads = Group * kRowKvHeads;
    using Shared = RowShared<Group, Whole>;
    using Sums   = RowSums<Group, Warps>;
    extern __shared__ __align__(16) unsigned char row_smem[];
    Shared& s = *reinterpret_cast<Shared*>(row_smem);

    const int kvh = blockIdx.x, split = blockIdx.y;
    const int row = rows.first_group + static_cast<int>(blockIdx.z);
    const int b = row / rows.width, column = row % rows.width;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const std::int64_t output =
        (static_cast<std::int64_t>(row) * kQueryHeads + kvh * Group) * kRowDim;
    const std::int64_t partial =
        (static_cast<std::int64_t>(blockIdx.z) * kRowSplits + split) * kQueryHeads + kvh * Group;

    // The row's blocks: thread t counts the bitmap words [w0, w1), a scan gives its first place.
    // The row's metadata comes with the words, in one trip to the memory.
    const int rank            = rows.positions[row];
    const int live_end        = live_rows(rows, b);
    const int table_row       = rows.table_rows[b];
    const std::uint32_t* bits = row_blocks + static_cast<std::int64_t>(row) * words;
    static_assert(Group % Warps == 0);
    constexpr int kOwnQuery = Group / Warps;
    __nv_bfloat16 early[kOwnQuery][8];
    int first, last, n_keys;
    static_assert(WordsPerLane >= 0 && WordsPerLane <= 2);
    constexpr bool WarpMap = WordsPerLane != 0;
    if constexpr (WarpMap) {
        // A lane owns one word or two adjacent words. Scan their combined
        // counts to locate the owning lane of each selected pool.
        static_assert(!Whole && Shared::kBlocks == 32);
        const int word0  = lane * WordsPerLane;
        const unsigned x = word0 < words ? __ldg(bits + word0) : 0U;
        const unsigned y = WordsPerLane == 2 && word0 + 1 < words ? __ldg(bits + word0 + 1) : 0U;
        int ends         = __popc(x) + __popc(y);
#pragma unroll
        for (int step = 1; step <= 16; step *= 2) {
            const int before = __shfl_up_sync(0xffffffffU, ends, step);
            if (lane >= step) ends += before;
        }
        const int count = __shfl_sync(0xffffffffU, ends, 31);
        const int lo    = 32 * split;
        if (column >= live_end || lo >= count) {
            if (tid < Group) partials.maximum[partial + tid] = -CUDART_INF_F;
            return;
        }
        // Issue the independent loads before the selected-page search.
#pragma unroll
        for (int i = 0; i < kOwnQuery; ++i)
#pragma unroll
            for (int k = 0; k < 8; ++k)
                early[i][k] = q[output + lane + (warp * kOwnQuery + i) * kRowDim + 32 * k];
        const int held    = min(32, count - lo);
        first             = kRowSplitTiles * split;
        last              = first + (held + 7) / 8;
        const int ordinal = lo + (lane < held ? lane : 0);
        int pool;
        {
            // Find the owner, then select the set bit within its word or pair.
            int w = 0, before = 0;
#pragma unroll
            for (int step = 16; step; step /= 2) {
                const int end = __shfl_sync(0xffffffffU, ends, w + step - 1);
                if (end <= ordinal) {
                    w += step;
                    before = end;
                }
            }
            const unsigned low = __shfl_sync(0xffffffffU, x, w);
            const int order    = ordinal - before;
            if constexpr (WordsPerLane == 2) {
                // Both shuffles need every lane even when destinations
                // choose different halves of their source pairs.
                const unsigned high = __shfl_sync(0xffffffffU, y, w);
                const int border    = __popc(low);
                const bool second   = order >= border;
                pool                = w * 64 + (second ? 32 : 0) +
                       __fns(second ? high : low, 0, (second ? order - border : order) + 1);
            } else {
                pool = w * 32 + __fns(low, 0, order + 1);
            }
        }
        const int last_pool = __shfl_sync(0xffffffffU, pool, held - 1);
        n_keys = held * kPool - (last_pool == rank / kPool ? kPool - 1 - rank % kPool : 0);
        if (warp == 0) {
            const int* table =
                cache.tables + static_cast<std::int64_t>(table_row) * cache.table_stride;
            const int page = __ldg(table + pool / kPagePools);
            s.block[lane] =
                static_cast<int>(page_offset(1, page, kvh, pool % kPagePools * kPool, 0));
        }
        __syncthreads();

    } else {
        const int per_thread = (words + kThreads - 1) / kThreads;
        const int w0 = min(words, tid * per_thread), w1 = min(words, w0 + per_thread);
        int own = 0;
        for (int w = w0; w < w1; w += 8) {
            std::uint32_t x[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) x[i] = w + i < w1 ? __ldg(bits + w + i) : 0U;
#pragma unroll
            for (int i = 0; i < 8; ++i) own += __popc(x[i]);
        }
        if (column >= live_end) own = 0;
        int count = 0, place = own;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffU, place, o);
            if (lane >= o) place += y;
        }
        if (lane == 31) s.warp_total[warp] = place;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < Warps; ++i) {
            if (i < warp) place += s.warp_total[i];
            count += s.warp_total[i];
        }
        place -= own;

        const int tiles = (count + kRowTileBlocks - 1) / kRowTileBlocks;
        first           = Whole ? 0 : min(tiles, split * kRowSplitTiles);
        last            = Whole ? tiles : min(tiles, first + kRowSplitTiles);
        if (first >= last) {
            if constexpr (Whole) {
                for (int e = tid; e < Group * kRowDim / 2; e += kThreads)
                    reinterpret_cast<unsigned*>(out + output)[e] = 0U;
            } else if (tid < Group) {
                partials.maximum[partial + tid] = -CUDART_INF_F;
            }
            return;
        }
        // The numbers of the range's blocks, then their places in the cache. The last tile is
        // filled up with the first block, whose keys the softmax leaves out again.
        const int lo = first * kRowTileBlocks, held = min(count, last * kRowTileBlocks) - lo;
        for (int w = w0; w < w1; ++w) {
            std::uint32_t x = __ldg(bits + w);
            while (x && place < lo + held) {
                const int bit = __ffs(x) - 1;
                x &= x - 1;
                if (place >= lo) s.block[place - lo] = w * 32 + bit;
                ++place;
            }
        }
        __syncthreads();
        // The row's own block, its last one, misses the keys after it.
        n_keys = held * kPool - (s.block[held - 1] == rank / kPool ? kPool - 1 - rank % kPool : 0);
        {
            constexpr int kOwn = (Shared::kBlocks + kThreads - 1) / kThreads;
            const std::int32_t* table =
                cache.tables + static_cast<std::int64_t>(table_row) * cache.table_stride;
            int page[kOwn], block[kOwn];
#pragma unroll
            for (int i = 0; i < kOwn; ++i) {
                const int e = tid + i * kThreads;
                block[i]    = s.block[e < held ? e : 0];
                page[i]     = __ldg(table + block[i] / kPagePools);
            }
            __syncthreads();
#pragma unroll
            for (int i = 0; i < kOwn; ++i)
                if (const int e = tid + i * kThreads; e < Shared::kBlocks)
                    s.block[e] = static_cast<int>(
                        page_offset(1, page[i], kvh, block[i] % kPagePools * kPool, 0));
        }
        __syncthreads();
    }
    const auto issue = [&]<bool Keys>(int tile) {
        std::int8_t* codes        = Keys ? s.keys : s.values;
        const std::int8_t* source = Keys ? cache.keys : cache.values;
        const std::int32_t* block = s.block + (tile - first) * kRowTileBlocks;
#pragma unroll
        for (int i = 0; i < kRowTileKeys * 16 / kThreads; ++i) {
            const int e = tid + i * kThreads, key = e >> 4, c = e & 15;
            cp_async<16>(codes + key * kRowDim + ((c ^ (key & 7)) << 4),
                         source +
                             static_cast<std::int64_t>(block[key / kPool] + key % kPool) * kRowDim +
                             c * 16);
        }
        if (tid < kRowTileKeys)
            cp_async<8>((Keys ? s.key_scale : s.value_scale) + tid,
                        (Keys ? cache.key_scales : cache.value_scales) +
                            static_cast<std::int64_t>(block[tid / kPool] + tid % kPool) * 4);
        cp_commit();
    };
    issue.template operator()<true>(first);
    issue.template operator()<false>(first);

    // The query while the first tile is in flight, each warp its part of the heads.
    {
        const __nv_bfloat16* source = q + output + lane;
        float x[kOwnQuery][8];
#pragma unroll
        for (int i = 0; i < kOwnQuery; ++i)
#pragma unroll
            for (int k = 0; k < 8; ++k)
                x[i][k] = __bfloat162float(
                    WarpMap ? early[i][k] : source[(warp * kOwnQuery + i) * kRowDim + 32 * k]);
        row_encode_query(x, warp * kOwnQuery, lane, s.query, s.query_scale);
        row_pad_query<Group, Shared::kHeads>(tid, kThreads, s.query, s.query_scale);
    }
    __syncthreads();
    Sums sums(lane, warp);
    sums.read_query(s.query, s.query_scale);
    RowState<Sums> state; // Whole's

#pragma unroll 1
    for (int tile = first; tile < last; ++tile) {
        const bool more = tile + 1 < last;
        cp_wait<1>();
        __syncthreads();
        // The query has been read by every producer before this barrier. Its bytes
        // now carry the scores.
        sums.score(RowTileInOrder{}, s.keys, s.key_scale, s.logits);
        __syncthreads(); // the next tile's keys take the place of these
        if (more)
            issue.template operator()<true>(tile + 1);
        else
            cp_commit();
        // Every PV warp reads the same scores before the barrier for V.
        sums.weigh(s.logits, n_keys - (tile - first) * kRowTileKeys, scale_l2);
        cp_wait<1>();
        __syncthreads();
        sums.add_values(RowTileInOrder{}, s.values, s.value_scale);
        __syncthreads();
        if (more)
            issue.template operator()<false>(tile + 1);
        else
            cp_commit();
        if constexpr (Whole)
            if ((tile + 1) % kRowSplitTiles == 0 || !more) state.take(sums, scale_l2);
    }
    if constexpr (Whole) {
        state.template store<Group>(sums, gate ? gate + output : nullptr, out + output);
        return;
    }
#pragma unroll
    for (int h = 0; h < Sums::kHt; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int head    = h * 8 + 2 * lid + i;
            const float total = row_over_keys<false>(sums.sum[h][i]);
            if (head >= Group) continue;
            if (tid < 4) {
                partials.maximum[partial + head] = sums.top[h][i];
                partials.sum[partial + head]     = total;
            }
#pragma unroll
            for (int d = 0; d < Sums::kChunks; ++d)
                store_vec(partials.acc + (partial + head) * kRowDim +
                              (warp * Sums::kChunks + d) * 16 + 2 * gid,
                          make_float2(sums.acc[d][h][i], sums.acc[d][h][2 + i]));
        }
}

// What a group of kRowGroup consecutive rows of a sequence shares: one copy of each block that any
// of them chose, in a slot of shared memory for as long as a row waits for it. A plan holds it
// all, in words:
//   keys   [4]         the keys of each row, then the number of steps
//   steps  [kSteps]    place of the step's loads, their number (bit 16 on), the rows that run a
//                      tile (bit 24 on)
//   loads  [kLoads]    the blocks in order: the place among the cache's pools, the slot (bit 26 on)
//   tiles  [4][65][2]  the slots of a row's tiles in the row's order, a byte each
struct RowPlan {
    static constexpr int kWindow = 16; // the most blocks a step asks for
    // A step without a tile leaves each row fewer than eight blocks, so two of them in turn ask for
    // 11 blocks and more.
    static constexpr int kSteps = 560, kLoads = kRowGroup * kRowMaxBlocks;
    static constexpr int kStepsAt = 8, kLoadsAt = kStepsAt + kSteps, kTilesAt = kLoadsAt + kLoads;
    static_assert(kTilesAt + kRowGroup * kRowMaxTiles * 2 <= kRowPlanWords);

    std::uint32_t* words;

    __device__ __forceinline__ RowPlan(std::uint32_t* plans, int group)
        : words(plans + static_cast<std::int64_t>(group) * kRowPlanWords) {}

    __device__ __forceinline__ std::uint32_t* step(int k) const { return words + kStepsAt + k; }

    __device__ __forceinline__ std::uint32_t* load(int i) const { return words + kLoadsAt + i; }

    __device__ __forceinline__ uint2* tile(int row, int t) const {
        return reinterpret_cast<uint2*>(words + kTilesAt) + row * kRowMaxTiles + t;
    }
};

// Fewer than a tile's blocks are left over to a row, so a group can hold 7 kRowGroup slots at most.
template <int Group>
inline constexpr int kRowSlots = Group > 8 ? 39 : 43;

// Grid: groups. The threads list the union of the rows' blocks, then one warp plans.
template <int Group>
__global__ void __launch_bounds__(256)
    qsa_row_plan_kernel(const std::int32_t* __restrict__ tables, int table_stride, RowsView rows,
                        const std::uint32_t* __restrict__ row_blocks, int words,
                        std::uint32_t* __restrict__ plans) {
    constexpr int kSlots = kRowSlots<Group>, kQueue = 64;
    static_assert(kSlots > kRowGroup * (kRowTileBlocks - 1) && kSlots <= kQueue);
    __shared__ int totals[8], own[kRowGroup], last[kRowGroup];
    __shared__ std::uint32_t list[RowPlan::kLoads];   // in the top four bits the rows that chose it
    __shared__ std::uint8_t queue[kRowGroup][kQueue]; // a ring of each row's slots in its order
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int a_sequence = (rows.width + kRowGroup - 1) / kRowGroup;
    const int b = blockIdx.x / a_sequence, column = blockIdx.x % a_sequence * kRowGroup;
    const int live         = min(kRowGroup, live_rows(rows, b) - column);
    const std::int64_t row = static_cast<std::int64_t>(b) * rows.width + column;
    const std::int32_t* table =
        tables + static_cast<std::int64_t>(rows.table_rows[b]) * table_stride;
    const RowPlan plan(plans, blockIdx.x);
    if (tid < kRowGroup) own[tid] = 0, last[tid] = -1;
    int count = 0;
    for (int from = 0; from < words; from += 256) {
        const int w = from + tid;
        std::uint32_t x[kRowGroup], any = 0;
#pragma unroll
        for (int r = 0; r < kRowGroup; ++r) {
            x[r] = w < words && r < live ? __ldg(row_blocks + (row + r) * words + w) : 0U;
            any |= x[r];
        }
        int place = __popc(any);
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffU, place, o);
            if (lane >= o) place += y;
        }
        __syncthreads();
        if (lane == 31) totals[warp] = place;
#pragma unroll
        for (int r = 0; r < kRowGroup; ++r)
            if (x[r]) {
                atomicAdd(own + r, __popc(x[r]));
                atomicMax(last + r, w * 32 + 31 - __clz(x[r]));
            }
        __syncthreads();
        place += count - __popc(any);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (i < warp) place += totals[i];
            count += totals[i];
        }
        while (any) {
            const int bit = __ffs(any) - 1, pool = w * 32 + bit;
            any &= any - 1;
            std::uint32_t entry = __ldg(table + pool / kPagePools) * kPagePools + pool % kPagePools;
#pragma unroll
            for (int r = 0; r < kRowGroup; ++r) entry |= (x[r] >> bit & 1U) << (28 + r);
            list[place++] = entry;
        }
    }
    __syncthreads();
    if (warp != 0) return;
    int blocks[kRowGroup];
#pragma unroll
    for (int r = 0; r < kRowGroup; ++r) blocks[r] = own[r];
    if (lane < kRowGroup) {
        // The row's own block, its last one, misses the keys after it.
        const int rank = lane < live ? rows.positions[row + lane] : 0;
        plan.words[lane] =
            own[lane] * kPool - (last[lane] == rank / kPool ? kPool - 1 - rank % kPool : 0);
    }

    // Lane l follows slots l and l + 32: the rows that wait for the block there and its place in
    // each row's queue, modulo 256. used, there and asked count a row's blocks: behind it, in
    // shared memory at this step, and in or on their way to it.
    unsigned waits[2]{}, places[2]{};
    int used[kRowGroup]{}, there[kRowGroup]{}, next[kRowGroup]{}, asked[kRowGroup]{};
    int listed = 0, step = 0;
    // Steps -2 and -1 only ask; step k runs with the loads of step k - 2 and frees slots for its
    // own.
    for (int k = -2;; ++k) {
        unsigned tiles = 0;
        bool more      = k < 0 ? count > 0 : listed < count;
        if (k >= 0) {
            // A tile a row, so that the rows of a step end together.
#pragma unroll
            for (int r = 0; r < kRowGroup; ++r)
                if (there[r] - used[r] >= kRowTileBlocks ||
                    (there[r] == blocks[r] && used[r] < blocks[r]))
                    tiles |= 1U << r;
            const int r = lane >> 3, i = lane & 7;
            if (tiles >> r & 1U)
                reinterpret_cast<std::uint8_t*>(plan.tile(r, used[r] / kRowTileBlocks))[i] =
                    queue[r][(used[r] + (used[r] + i < blocks[r] ? i : 0)) & (kQueue - 1)];
#pragma unroll
            for (int q = 0; q < kRowGroup; ++q) {
                if (tiles >> q & 1U) used[q] = min(used[q] + kRowTileBlocks, blocks[q]);
                more |= used[q] < blocks[q];
            }
        }
#pragma unroll
        for (int o = 0; o < 2; ++o)
#pragma unroll
            for (int r = 0; r < kRowGroup; ++r)
                if (static_cast<std::int8_t>((places[o] >> (8 * r)) - used[r]) < 0)
                    waits[o] &= ~(1U << r);
        const unsigned free[2]{__ballot_sync(0xffffffffU, waits[0] == 0),
                               __ballot_sync(0xffffffffU, waits[1] == 0 && lane + 32 < kSlots)};
        const int low = __popc(free[0]);
        const int n   = min(min(low + __popc(free[1]), +RowPlan::kWindow), count - listed);
        const std::uint32_t entry = lane < n ? list[listed + lane] : 0U;
        unsigned chose[kRowGroup]; // bit j: the row chose the j-th of them
#pragma unroll
        for (int r = 0; r < kRowGroup; ++r)
            chose[r] = __ballot_sync(0xffffffffU, entry >> (28 + r) & 1U);
#pragma unroll
        for (int o = 0; o < 2; ++o) {
            const int j         = o * low + __popc(free[o] & ((1U << lane) - 1U));
            const bool takes    = (free[o] >> lane & 1U) && j < n;
            const int slot      = lane + 32 * o;
            const unsigned what = __shfl_sync(0xffffffffU, entry, j & 31);
            if (!takes) continue;
            *plan.load(listed + j) = (what & 0x03ffffffU) | static_cast<unsigned>(slot) << 26;
            waits[o]               = what >> 28;
            places[o]              = 0;
#pragma unroll
            for (int r = 0; r < kRowGroup; ++r) {
                if (!(waits[o] >> r & 1U)) continue;
                const unsigned place = asked[r] + __popc(chose[r] & ((1U << j) - 1U));
                places[o] |= (place & 255U) << (8 * r);
                queue[r][place & (kQueue - 1)] = static_cast<std::uint8_t>(slot);
            }
        }
        if (lane == 0) *plan.step(step) = listed | n << 16 | tiles << 24;
        ++step;
        listed += n;
#pragma unroll
        for (int r = 0; r < kRowGroup; ++r) {
            there[r] = next[r];
            next[r]  = asked[r] += __popc(chose[r]);
        }
        if (!more) break;
    }
    if (lane == 0) plan.words[kRowGroup] = step;
}

template <int Group>
struct RowGroupShared {
    static constexpr int kHeads = Group > 8 ? 16 : 8;
    static constexpr int kKeys  = kRowSlots<Group> * kPool;

    union {
        std::int8_t query[kRowGroup][kHeads * kRowDim];
        float4 logits[kRowGroup][2][kHeads / 8][2][32];
    };

    std::int8_t keys[kKeys * kRowDim];
    std::int8_t values[kKeys * kRowDim];
    uint2 key_scale[kKeys]; // four FP16 group scales a key
    uint2 value_scale[kKeys];
    float query_scale[kRowGroup][kHeads][4];
};

// A tile's keys by its blocks' slots, a byte each.
struct RowTileInSlots {
    uint2 slots;

    __device__ __forceinline__ int slot(int key) const {
        return ((key & 16 ? slots.y : slots.x) >> ((key & 12) * 2)) & 255;
    }

    __device__ __forceinline__ int row(int key) const { return slot(key) * kPool + (key & 3); }

    __device__ __forceinline__ int bank(int key) const { return (slot(key) & 1) * 4 + (key & 3); }
};

// Grid (KV heads, groups), a CTA an SM, two warps a row: the steps of the group's plan. The values
// follow the keys a step behind, in the same slots: a step makes the scores of its tiles and the
// sums of the last step's, and one barrier ends it, for the scores, for the slots that no row waits
// for any more and for the next step's blocks. A row's tiles, and its sums, are those it has alone.
template <int Group>
__global__ void __launch_bounds__(kRowGroup * 64, 1)
    qsa_row_group_kernel(const __nv_bfloat16* __restrict__ q, RowCache cache, RowsView rows,
                         std::uint32_t* __restrict__ plans, float scale_l2,
                         const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out) {
    constexpr int kWarps = kRowGroup * 2, kQueryHeads = Group * kRowKvHeads;
    constexpr int kEach = RowPlan::kWindow / kWarps; // a warp's blocks of a step
    using Shared        = RowGroupShared<Group>;
    using Sums          = RowSums<Group, 2>;
    extern __shared__ __align__(16) unsigned char group_smem[];
    Shared& s = *reinterpret_cast<Shared*>(group_smem);

    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const int mine = warp >> 1, part = warp & 1, kvh = blockIdx.x;
    const int a_sequence = (rows.width + kRowGroup - 1) / kRowGroup;
    const int column     = blockIdx.y % a_sequence * kRowGroup + mine;
    const std::int64_t output =
        ((static_cast<std::int64_t>(blockIdx.y / a_sequence) * rows.width + column) * kQueryHeads +
         kvh * Group) *
        kRowDim;
    const RowPlan plan(plans, blockIdx.y);
    const int steps = __ldg(plan.words + kRowGroup), keys = __ldg(plan.words + mine);

    constexpr int kOwn = Group / 2;
    float x[kOwn][8];
#pragma unroll
    for (int i = 0; i < kOwn; ++i)
#pragma unroll
        for (int k = 0; k < 8; ++k)
            x[i][k] =
                column < rows.width
                    ? __bfloat162float(q[output + (part * kOwn + i) * kRowDim + 32 * k + lane])
                    : 0.0F;

    struct Step {
        std::uint32_t info, loads[kEach];
    };

    // A step's words, asked for two steps ahead of their use.
    const auto info_of = [&](int k) { return k < steps ? __ldg(plan.step(k)) : 0U; };
    const auto read    = [&](std::uint32_t info) {
        Step step;
        step.info = info;
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const int j   = warp + i * kWarps;
            step.loads[i] = j < static_cast<int>(info >> 16 & 255U)
                                ? __ldg(plan.load((info & 0xffffU) + j))
                                : ~0U;
        }
        return step;
    };
    const auto issue = [&]<bool Keys>(const Step& step) {
        std::int8_t* codes        = Keys ? s.keys : s.values;
        const std::int8_t* source = Keys ? cache.keys : cache.values;
#pragma unroll
        for (int i = 0; i < kEach; ++i) {
            const std::uint32_t load = step.loads[i];
            if (load == ~0U) continue;
            const int slot = load >> 26, block = load & 0x03ffffffU;
            const std::int64_t at =
                page_offset(1, block / kPagePools, kvh, block % kPagePools * kPool, 0);
#pragma unroll
            for (int e = lane; e < kPool * 16; e += 32) {
                const int key = e >> 4, c = e & 15;
                cp_async<16>(codes + (slot * kPool + key) * kRowDim +
                                 ((c ^ ((slot & 1) * 4 + key)) << 4),
                             source + (at + key) * kRowDim + c * 16);
            }
            if (lane < kPool)
                cp_async<8>((Keys ? s.key_scale : s.value_scale) + slot * kPool + lane,
                            (Keys ? cache.key_scales : cache.value_scales) + (at + lane) * 4);
        }
    };
    std::uint32_t after = info_of(3);
    Step next           = read(info_of(2));
    Step last           = read(info_of(1));
    {
        const Step first = read(info_of(0));
        issue.template operator()<true>(first);
        cp_commit();
        issue.template operator()<true>(last);
        issue.template operator()<false>(first);
        cp_commit();
    }

    // The query while the first blocks are in flight.
    row_encode_query(x, part * kOwn, lane, s.query[mine], s.query_scale[mine]);
    row_pad_query<Group, Shared::kHeads>(tid & 63, 64, s.query[mine], s.query_scale[mine]);
    __syncthreads();
    Sums sums(lane, part);
    sums.read_query(s.query[mine], s.query_scale[mine]);
    RowState<Sums> state;

    uint2 slots = __ldg(plan.tile(mine, 0)), scored{};
    int tile    = 0;
    bool behind = false; // the last step scored a tile
    cp_wait<1>();
    __syncthreads();
#pragma unroll 1
    for (int k = 2; k <= steps; ++k) {
        const Step now       = next;
        next                 = read(after);
        after                = info_of(k + 2);
        const bool ahead     = now.info >> (24 + mine) & 1U;
        const uint2 to_score = slots, to_add = scored;
        if (ahead) {
            scored = slots;
            if (keys > (tile + 1) * kRowTileKeys) slots = __ldg(plan.tile(mine, tile + 1));
        }
        // Half the rows make their sums first, so that the tensor cores have work while the other
        // half weighs its keys.
#pragma unroll 1
        for (int turn = 0; turn < 2; ++turn) {
            if (turn == mine >> 1) {
                if (ahead)
                    sums.score(RowTileInSlots{to_score}, s.keys, s.key_scale,
                               s.logits[mine][tile & 1]);
            } else if (behind) {
                const int left = keys - (tile - 1) * kRowTileKeys;
                sums.weigh(s.logits[mine][(tile - 1) & 1], left, scale_l2);
                sums.add_values(RowTileInSlots{to_add}, s.values, s.value_scale);
                if (tile % kRowSplitTiles == 0 || left <= kRowTileKeys) state.take(sums, scale_l2);
            }
        }
        behind = ahead;
        tile += ahead;
        cp_wait<0>();
        __syncthreads();
        issue.template operator()<true>(now);
        issue.template operator()<false>(last);
        cp_commit();
        last = now;
    }
    if (column < rows.width)
        state.template store<Group>(sums, gate ? gate + output : nullptr, out + output);
}

// The splits of a launch's rows, in order, as a Whole CTA folds them: a warp a (row, head), grid
// (heads x rows / 4).
template <int Group>
__global__ void __launch_bounds__(128)
    qsa_row_merge_kernel(RowPartials partials, RowsView rows, int count, float scale_l2,
                         const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out) {
    constexpr int kQueryHeads = Group * kRowKvHeads, kAhead = 9;
    const int lane = threadIdx.x & 31, index = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = index / kQueryHeads, head = index % kQueryHeads;
    if (row >= count) return;
    const auto at = [&](int split) {
        return (static_cast<std::int64_t>(row) * kRowSplits + split) * kQueryHeads + head;
    };
    const float maxima = lane < kRowSplits ? partials.maximum[at(lane)] : -CUDART_INF_F;
    const float sums   = lane < kRowSplits ? partials.sum[at(lane)] : 0.0F;
    float values[8];
#pragma unroll
    for (float& v : values) v = 0.0F;
    RowFold fold;
#pragma unroll
    for (int from = 0; from < kRowSplits; from += kAhead) {
        const int n = kRowSplits - from < kAhead ? kRowSplits - from : kAhead;
        float part[kAhead][8];
#pragma unroll
        for (int i = 0; i < n; ++i)
#pragma unroll
            for (int k = 0; k < 8; ++k)
                part[i][k] = partials.acc[at(from + i) * kRowDim + lane + 32 * k];
#pragma unroll
        for (int i = 0; i < n; ++i) {
            const float m = __shfl_sync(0xffffffffU, maxima, from + i);
            const float l = __shfl_sync(0xffffffffU, sums, from + i);
            if (m == -CUDART_INF_F) continue;
            const auto weights = fold.take(m, l, scale_l2);
#pragma unroll
            for (int k = 0; k < 8; ++k) values[k] = weights(values[k], part[i][k]);
        }
    }
    const float inverse = fold.sum > 0.0F ? 1.0F / fold.sum : 0.0F;
    const std::int64_t o =
        (static_cast<std::int64_t>(rows.first_group + row) * kQueryHeads + head) * kRowDim + lane;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        float y = values[k] * inverse;
        if (gate) y *= 1.0F / (1.0F + expf(-__bfloat162float(gate[o + 32 * k])));
        out[o + 32 * k] = __float2bfloat16_rn(y);
    }
}

// Only the maximum plane is defined for empty splits. Read gate groups
// while the live map resolves, then consume the selected partials in order.
template <int Group, bool Trim = false>
__global__ void __launch_bounds__(128)
    qsa_live_row_merge_kernel(RowPartials partials, RowsView rows, int count, float scale_l2,
                              const __nv_bfloat16* __restrict__ gate,
                              __nv_bfloat16* __restrict__ out, int limit = kRowSplits) {
    const int active          = Trim ? limit : kRowSplits;
    constexpr int kQueryHeads = Group * kRowKvHeads, kAhead = 4;
    const int lane = threadIdx.x & 31, index = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int row = index / kQueryHeads, head = index % kQueryHeads;
    if (row >= count) return;
    const auto at = [&](int split) {
        return (static_cast<std::int64_t>(row) * kRowSplits + split) * kQueryHeads + head;
    };
    const float maxima = lane < active ? partials.maximum[at(lane)] : -CUDART_INF_F;
    static_assert(kRowSplits <= 32);
    // Only maximum is defined for empty splits. Avoid loading their sums and
    // value planes. The producer emits an occupied prefix for every live row.
    const unsigned live = __ballot_sync(0xffffffffU, maxima != -CUDART_INF_F);

    const float sums = maxima != -CUDART_INF_F ? partials.sum[at(lane)] : 0.0F;
    float values[8]{};
    const auto base =
        (static_cast<std::int64_t>(rows.first_group + row) * kQueryHeads + head) * kRowDim +
        4 * lane;
    __align__(8) __nv_bfloat16 gates[8];
    if (gate) {
#pragma unroll
        for (int i = 0; i < 8; i += 4) {
            const auto idx = base + (i / 4) * 128;
            if ((reinterpret_cast<std::uintptr_t>(gate) & 7u) == 0) {
                store_vec(gates + i, load_vec<uint2>(gate + idx));
            } else {
#pragma unroll
                for (int j = 0; j < 4; j++) gates[i + j] = gate[idx + j];
            }
        }
    }
    RowFold fold;
#pragma unroll
    for (int from = 0; from < kRowSplits; from += kAhead) {
        float4 parts[kAhead][2];
#pragma unroll
        for (int j = 0; j < kAhead; j++) {
            if (from + j >= kRowSplits || !(live & (1u << (from + j)))) continue;
            const auto* src = partials.acc + at(from + j) * kRowDim + 4 * lane;
            parts[j][0]     = load_vec<float4>(src);
            parts[j][1]     = load_vec<float4>(src + 128);
        }
#pragma unroll
        for (int j = 0; j < kAhead; j++) {
            if (from + j >= kRowSplits || !(live & (1u << (from + j)))) continue;
            const float m = __shfl_sync(0xffffffffU, maxima, from + j);
            const float l = __shfl_sync(0xffffffffU, sums, from + j);
            const auto w  = fold.take(m, l, scale_l2);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const auto v      = parts[j][i];
                values[i * 4]     = w(values[i * 4], v.x);
                values[i * 4 + 1] = w(values[i * 4 + 1], v.y);
                values[i * 4 + 2] = w(values[i * 4 + 2], v.z);
                values[i * 4 + 3] = w(values[i * 4 + 3], v.w);
            }
        }
    }
    const float inverse = fold.sum > 0.0F ? 1.0F / fold.sum : 0.0F;

#pragma unroll
    for (int i = 0; i < 8; i += 2) {
        const auto o = base + (i / 4) * 128 + (i % 4);
        const auto y = row_output(values[i], values[i + 1], inverse, gate ? gates + i : nullptr);
        store_vec(out + o, load_vec<unsigned>(&y));
    }
}

// A full query head's 256 dimensions occupy one two-warp CTA. Its two
// halves read disjoint vectors and reconstruct the same ordered fold.
template <int Group>
__global__ void __launch_bounds__(64)
    qsa_gated_row_merge_kernel(RowPartials partials, RowsView rows, float scale_l2,
                               const __nv_bfloat16* __restrict__ gate,
                               __nv_bfloat16* __restrict__ out) {
    constexpr int kHeads = Group * kRowKvHeads, kAhead = 4;
    static_assert(kRowDim == 256 && kRowSplits == 17);
    const int lane = threadIdx.x & 31, index = blockIdx.x;
    const int row = index / kHeads, head = index % kHeads;
    const auto at = [&](int split) {
        return (static_cast<std::int64_t>(row) * kRowSplits + split) * kHeads + head;
    };
    const float maximum = lane < kRowSplits ? partials.maximum[at(lane)] : -CUDART_INF_F;
    const unsigned live = __ballot_sync(0xffffffffU, maximum != -CUDART_INF_F);
    const float sum     = maximum != -CUDART_INF_F ? partials.sum[at(lane)] : 0.0F;
    const auto base =
        (static_cast<std::int64_t>(rows.first_group + row) * kHeads + head) * kRowDim +
        4 * threadIdx.x;
    __align__(8) __nv_bfloat16 gates[4];
    if ((reinterpret_cast<std::uintptr_t>(gate) & 7u) == 0) {
        store_vec(gates, load_vec<uint2>(gate + base));
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) gates[i] = gate[base + i];
    }
    float values[4]{};
    float total = 0.0F;
    // A dense prefix of sixteen splits leaves only its tail to test.
    // Short or sparse rows use the normal scalar fold. A mask per
    // four-vector group avoids reading sums and vectors of missing splits.
    const auto consume = [&]<bool Full>() {
        RowFold fold;
        RowFold::Weights weight{};
        float contribution = 0.0F;
        if constexpr (Full) {
            // Only maxima determine weights. Reconstruct the prior maximum of
            // each lane's split. Sums and vectors still fold in split order.
            float prefix = fmaxf(-CUDART_INF_F, maximum);
#pragma unroll
            for (int step = 1; step <= 16; step *= 2) {
                const float left = __shfl_up_sync(0xffffffffU, prefix, step);
                prefix           = fmaxf(prefix, left);
            }
            const float prior = __shfl_up_sync(0xffffffffU, prefix, 1);
            RowFold part;
            part.maximum = lane ? prior : -CUDART_INF_F;
            weight       = maximum != -CUDART_INF_F ? part.take(maximum, sum, scale_l2)
                                                    : RowFold::Weights{0.0F, 0.0F};
            contribution = __fmul_rn(sum, weight.split);
        }
#pragma unroll
        for (int from = 0; from < kRowSplits; from += kAhead) {
            const auto group = [&]<bool Complete>() {
                float4 parts[kAhead];
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    if (from + j >= kRowSplits) continue;
                    if (!Complete && !(live & (1u << (from + j)))) continue;
                    const auto* src = partials.acc + at(from + j) * kRowDim + 4 * threadIdx.x;
                    parts[j]        = load_vec<float4>(src);
                }
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    if (from + j >= kRowSplits) continue;
                    if (!Complete && !(live & (1u << (from + j)))) continue;
                    RowFold::Weights w;
                    if constexpr (Full) {
                        w                  = {__shfl_sync(0xffffffffU, weight.state, from + j),
                                              __shfl_sync(0xffffffffU, weight.split, from + j)};
                        const float scaled = __shfl_sync(0xffffffffU, contribution, from + j);
                        total              = __fmaf_rn(total, w.state, scaled);
                    } else {
                        const float m = __shfl_sync(0xffffffffU, maximum, from + j);
                        const float l = __shfl_sync(0xffffffffU, sum, from + j);
                        w             = fold.take(m, l, scale_l2);
                        total         = fold.sum;
                    }
                    values[0] = w(values[0], parts[j].x);
                    values[1] = w(values[1], parts[j].y);
                    values[2] = w(values[2], parts[j].z);
                    values[3] = w(values[3], parts[j].w);
                }
            };
            const unsigned mask = 15u << from;
            if ((Full && from < 16) || (live & mask) == mask)
                group.template operator()<true>();
            else if (live & mask)
                group.template operator()<false>();
        }
    };
    if ((live & 0xFFFFU) == 0xFFFFU)
        consume.template operator()<true>();
    else
        consume.template operator()<false>();
    const float inverse = total > 0.0F ? 1.0F / total : 0.0F;
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
        const auto y = row_output(values[i], values[i + 1], inverse, gates + i);
        store_vec(out + base + i, load_vec<unsigned>(&y));
    }
}

} // namespace ninferno::ops::detail::qsa
