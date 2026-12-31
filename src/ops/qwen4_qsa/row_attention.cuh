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

        // Before the query is stored, the first rank of each intersecting word.
        struct {
            int start[32];
            unsigned mask[32];
        } ranks;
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

// A split owns at most 32 consecutive set bits, across any number of words.
// Publish a word at the first slot it contributes. The leading word can begin
// before this split, so remember how many of its set bits to skip. Each slot
// then looks up its nearest leader to the left and selects just its own bit.
template <int Group>
__device__ __forceinline__ int
row_split_blocks(RowShared<Group, false>& s, const std::uint32_t* bits, int w0, int w1, int place,
                 int own, int lo, int held, const int* table, int kvh, int tid) {
    if (place + own > lo && place < lo + held) {
        for (int w = w0; w < w1 && place < lo + held; ++w) {
            const unsigned x = __ldg(bits + w);
            const int end    = place + __popc(x);
            if (x && end > lo) {
                const int slot      = max(place - lo, 0);
                s.ranks.start[slot] = (w << 5) | max(lo - place, 0);
                s.ranks.mask[slot]  = x;
            }
            place = end;
        }
    }
    __syncthreads();
    if (tid < 32) {
        const int start        = s.ranks.start[tid];
        const unsigned mask    = start < 0 ? 0U : s.ranks.mask[tid];
        const unsigned leaders = __ballot_sync(0xffffffffU, start >= 0);
        const int slot         = tid < held ? tid : 0; // pad with the first pool
        const int owner        = 31 - __clz(leaders & ((2U << slot) - 1U));
        const int id           = __shfl_sync(0xffffffffU, start, owner);
        const unsigned x       = __shfl_sync(0xffffffffU, mask, owner);
        const int pool         = (id & ~31) + __fns(x, 0, (id & 31) + slot - owner + 1);
        const int page         = __ldg(table + pool / kPagePools);
        s.block[tid] = static_cast<int>(page_offset(1, page, kvh, pool % kPagePools * kPool, 0));
        if (tid == held - 1) s.warp_total[0] = pool;
    }
    __syncthreads();
    return s.warp_total[0];
}

// Grid (KV heads, splits, rows); Whole: (KV heads, 1, rows), a CTA a row's every split. Each warp
// takes 256 / Warps dimensions, and the probabilities of all of them.
template <int Group, bool Whole, int Warps, int WordsPerLane = 0>
__global__ void __launch_bounds__(Warps * 32, 4)
    qsa_row_kernel(const __nv_bfloat16* __restrict__ q, RowCache cache, RowsView rows,
                   const std::uint32_t* __restrict__ row_blocks, int words, RowPartials partials,
                   float scale_l2, const __nv_bfloat16* __restrict__ gate,
                   __nv_bfloat16* __restrict__ out) {
    constexpr int kThreads = Warps * 32, kQueryHeads = Group * kRowKvHeads;
    constexpr int kHt     = Group > 8 ? 2 : 1; // the head columns in eights
    constexpr int kChunks = kRowDim / 16 / Warps, kGroups = 4 / Warps;
    constexpr int kKt = kRowTileKeys / 16, kQkSteps = kRowDim / 32;
    using Shared = RowShared<Group, Whole>;
    extern __shared__ __align__(16) unsigned char row_smem[];
    Shared& s = *reinterpret_cast<Shared*>(row_smem);

    const int kvh = blockIdx.x, split = blockIdx.y;
    const int row = rows.first_group + static_cast<int>(blockIdx.z);
    const int b = row / rows.width, column = row % rows.width;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, gid = lane >> 2, lid = lane & 3;
    const int mat = lane >> 3, in = lane & 7;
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
    constexpr bool WarpMap  = WordsPerLane != 0;
    constexpr bool SplitMap = !Whole && !WarpMap;
    const auto load_query   = [&]() {
#pragma unroll
        for (int i = 0; i < kOwnQuery; ++i)
#pragma unroll
            for (int k = 0; k < 8; ++k)
                early[i][k] = q[output + lane + (warp * kOwnQuery + i) * kRowDim + 32 * k];
    };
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
        load_query();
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
        if constexpr (SplitMap) {
            static_assert(Shared::kBlocks == 32);
            if (column < live_end) load_query();
            if (tid < 32) s.ranks.start[tid] = -1;
        }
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
        if constexpr (SplitMap) {
            const int* table =
                cache.tables + static_cast<std::int64_t>(table_row) * cache.table_stride;
            const int pool =
                row_split_blocks(s, bits, w0, w1, place, own, lo, held, table, kvh, tid);
            n_keys = held * kPool - (pool == rank / kPool ? kPool - 1 - rank % kPool : 0);
        } else {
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
            n_keys =
                held * kPool - (s.block[held - 1] == rank / kPool ? kPool - 1 - rank % kPool : 0);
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
    }
    const auto issue = [&]<bool Keys>(int tile) {
        std::int8_t* codes        = Keys ? s.keys : s.values;
        const std::int8_t* source = Keys ? cache.keys : cache.values;
        const std::int32_t* block = s.block + (tile - first) * kRowTileBlocks;
        if constexpr (Whole && Group == 8 && NINFERNO_BUILD_ARCH >= 89) {
            // Keep each pool address across all four keys, one 16-byte stripe per lane.
#pragma unroll
            for (int i = 0; i < kRowTileKeys * 16 / kThreads / kPool; ++i) {
                const int begin = ((tid + i * kThreads) >> 4) * kPool;
                const int c     = tid & 15;
                const int base  = block[begin / kPool];
#pragma unroll
                for (int j = 0; j < kPool; ++j) {
                    const int key = begin + j;
                    cp_async<16>(codes + key * kRowDim + ((c ^ (key & 7)) << 4),
                                 source + static_cast<std::int64_t>(base + key % kPool) * kRowDim +
                                     c * 16);
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < kRowTileKeys * 16 / kThreads; ++i) {
                const int e = tid + i * kThreads, key = e >> 4, c = e & 15;
                cp_async<16>(
                    codes + key * kRowDim + ((c ^ (key & 7)) << 4),
                    source + static_cast<std::int64_t>(block[key / kPool] + key % kPool) * kRowDim +
                        c * 16);
            }
        }
        if (tid < kRowTileKeys)
            cp_async<8>((Keys ? s.key_scale : s.value_scale) + tid,
                        (Keys ? cache.key_scales : cache.value_scales) +
                            static_cast<std::int64_t>(block[tid / kPool] + tid % kPool) * 4);
        cp_commit();
    };
    issue.template operator()<true>(first);
    issue.template operator()<false>(first);

    // The query while the first tile is in flight: rotated into the cache's basis and encoded as
    // its rows are, each warp its part of the heads.
    {
        constexpr int kOwn          = kOwnQuery;
        const __nv_bfloat16* source = q + output + lane;
        float x[kOwn][8];
#pragma unroll
        for (int i = 0; i < kOwn; ++i)
#pragma unroll
            for (int k = 0; k < 8; ++k)
                x[i][k] = __bfloat162float(!Whole ? early[i][k]
                                                  : source[(warp * kOwn + i) * kRowDim + 32 * k]);
#pragma unroll
        for (int i = 0; i < kOwn; ++i) {
            const int h = warp * kOwn + i;
            normalized_hadamard_d256_inplace(x[i], lane);
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                const float x0 = x[i][2 * g], x1 = x[i][2 * g + 1];
                const float local = fmaxf(fabsf(x0), fabsf(x1));
                // Magnitudes sort by unsigned bits. Unordered lanes contribute zero,
                // also the scale chosen by the positive test for an all-NaN group.
                const float top     = SplitMap ? __uint_as_float(__reduce_max_sync(
                                                 0xffffffffU, __float_as_uint(fmaxf(local, 0.0F))))
                                               : warp_max(local);
                const float unit    = top > 0.0F ? top / 127.0F : 0.0F;
                const float inverse = unit > 0.0F ? 1.0F / unit : 0.0F;
                causal_store_query_code(s.query, h, g * 64 + lane,
                                        kv_cache_int8_quant_code(x0, inverse));
                causal_store_query_code(s.query, h, g * 64 + lane + 32,
                                        kv_cache_int8_quant_code(x1, inverse));
                if (lane == 0) s.query_scale[h][g] = unit;
            }
        }
        if constexpr (Group % 8 != 0) {
            for (int e = Group * kRowDim + tid; e < Shared::kHeads * kRowDim; e += kThreads)
                s.query[e] = 0;
            for (int e = Group * 4 + tid; e < Shared::kHeads * 4; e += kThreads)
                s.query_scale[e / 4][e % 4] = 0.0F;
        }
    }
    __syncthreads();
    // QK is shared by the warps doing PV. Each of its producer warps loads eight heads.
    // Two producers per eight heads normally split the keys in halves. A whole CTA with
    // two groups of heads has just one producer per group, so each takes both halves.
    static_assert(kKt == 2 && (Warps == 2 || Warps == 4));
    constexpr int kPerHeadTile = Warps / kHt < kKt ? Warps / kHt : kKt;
    const int head_tile        = warp / kPerHeadTile;
    unsigned qb[kQkSteps][2];
    float unit[2][4];
    if (head_tile < kHt) {
#pragma unroll
        for (int k = 0; k < kQkSteps; ++k)
            ldmatrix_x2(qb[k][0], qb[k][1],
                        smem_addr(s.query + (head_tile * 8 + in) * kRowDim +
                                  (((k * 2 + (mat & 1)) ^ in) << 4)));
#pragma unroll
        for (int i = 0; i < 2; ++i)
#pragma unroll
            for (int g = 0; g < 4; ++g) unit[i][g] = s.query_scale[head_tile * 8 + 2 * lid + i][g];
    }

    // Of a chunk of 16 dimensions a lane holds dimensions 2 gid, 2 gid + 1 of its two heads: the
    // MMA's C.
    float acc[kChunks][kHt][4], state[kChunks][kHt][4];
#pragma unroll
    for (int d = 0; d < kChunks; ++d)
#pragma unroll
        for (int h = 0; h < kHt; ++h)
#pragma unroll
            for (int i = 0; i < 4; ++i) acc[d][h][i] = state[d][h][i] = 0.0F;
    RowFold folds[kHt][2];
    float top[kHt][2], sum[kHt][2];
#pragma unroll
    for (int h = 0; h < kHt; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) top[h][i] = -CUDART_INF_F, sum[h][i] = 0.0F;

#pragma unroll 1
    for (int tile = first; tile < last; ++tile) {
        const bool more = tile + 1 < last;
        cp_wait<1>();
        __syncthreads();
        // The query has been read by every producer before this barrier. Its bytes
        // now carry the scores of keys 16 m + gid + 8 j for heads 8 h + 2 lid + i.
        if (head_tile < kHt) {
#pragma unroll
            for (int tile_half = 0; tile_half < kKt / kPerHeadTile; ++tile_half) {
                const int m = tile_half + warp % kPerHeadTile;
                __half2 ks[2][2];
                float value[2][2]{};
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint2 x = s.key_scale[m * 16 + gid + 8 * j];
                    ks[j][0]      = load_vec<__half2>(&x.x);
                    ks[j][1]      = load_vec<__half2>(&x.y);
                }
#pragma unroll
                for (int g = 0; g < 4; ++g) {
                    int c[4]{};
#pragma unroll
                    for (int k = 2 * g; k < 2 * g + 2; ++k) {
                        unsigned a[4];
                        const int key = m * 16 + ((mat & 1) << 3) + in;
                        ldmatrix_x4(
                            a[0], a[1], a[2], a[3],
                            smem_addr(s.keys + key * kRowDim + (((k * 2 + (mat >> 1)) ^ in) << 4)));
                        mma_s8(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], qb[k][0], qb[k][1]);
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float2 pair = __half22float2(ks[j][g >> 1]);
                        const float x     = g & 1 ? pair.y : pair.x;
#pragma unroll
                        for (int i = 0; i < 2; ++i)
                            value[j][i] = __fmaf_rn(unit[i][g] * x,
                                                    static_cast<float>(c[2 * j + i]), value[j][i]);
                    }
                }
                s.logits[head_tile][m][lane] =
                    make_float4(value[0][0], value[0][1], value[1][0], value[1][1]);
            }
        }
        __syncthreads(); // the next tile's keys take the place of these
        if (more)
            issue.template operator()<true>(tile + 1);
        else
            cp_commit();

        // Every PV warp reads the same scores before the barrier for V.
        float score[kKt][2][kHt][2];
#pragma unroll
        for (int m = 0; m < kKt; ++m)
#pragma unroll
            for (int h = 0; h < kHt; ++h) {
                const float4 v    = s.logits[h][m][lane];
                score[m][0][h][0] = v.x;
                score[m][0][h][1] = v.y;
                score[m][1][h][0] = v.z;
                score[m][1][h][1] = v.w;
            }

        // The probabilities against the split's maximum so far, in units of 1 / 128 so that a
        // group scale keeps them in FP16's normal range; the sums before them rescaled.
        const int keys = n_keys - (tile - first) * kRowTileKeys;
        __half2 p[kKt][2][kHt];
#pragma unroll
        for (int h = 0; h < kHt; ++h) {
            float alpha[2], part[2][kKt][2];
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
                        part[i][m][j] =
                            exp2_approx_ftz(__fmaf_rn(score[m][j][h][i], scale_l2, 7.0F - scaled));
                        add += part[i][m][j];
                    }
                sum[h][i] = __fmaf_rn(sum[h][i], alpha[i], add);
            }
#pragma unroll
            for (int m = 0; m < kKt; ++m)
#pragma unroll
                for (int j = 0; j < 2; ++j)
                    p[m][j][h] = __floats2half2_rn(part[0][m][j], part[1][m][j]);
#pragma unroll
            for (int d = 0; d < kChunks; ++d)
#pragma unroll
                for (int i = 0; i < 4; ++i) acc[d][h][i] *= alpha[i & 1];
        }

        cp_wait<1>();
        __syncthreads();
        uint2 vs[kKt][2];
#pragma unroll
        for (int m = 0; m < kKt; ++m)
#pragma unroll
            for (int j = 0; j < 2; ++j) vs[m][j] = s.value_scale[m * 16 + gid + 8 * j];
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const int group = warp * kGroups + g; // of 64 dimensions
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
                    const int key = m * 16 + ((mat & 1) << 3) + in;
                    unsigned r[4];
                    ldmatrix_x4_t(r[0], r[1], r[2], r[3],
                                  smem_addr(s.values + key * kRowDim +
                                            (((group * 4 + d + (mat >> 1)) ^ in) << 4)));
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
        __syncthreads();
        if (more)
            issue.template operator()<false>(tile + 1);
        else
            cp_commit();
        if constexpr (Whole) {
            if ((tile + 1) % kRowSplitTiles == 0 || !more) {
#pragma unroll
                for (int h = 0; h < kHt; ++h)
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const auto weights =
                            folds[h][i].take(top[h][i], row_over_keys<false>(sum[h][i]), scale_l2);
#pragma unroll
                        for (int d = 0; d < kChunks; ++d)
#pragma unroll
                            for (int e = i; e < 4; e += 2) {
                                state[d][h][e] = weights(state[d][h][e], acc[d][h][e]);
                                acc[d][h][e]   = 0.0F;
                            }
                        top[h][i] = -CUDART_INF_F;
                        sum[h][i] = 0.0F;
                    }
            }
        }
    }
#pragma unroll
    for (int h = 0; h < kHt; ++h)
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int head    = h * 8 + 2 * lid + i;
            const float total = Whole ? folds[h][i].sum : row_over_keys<false>(sum[h][i]);
            if (head >= Group) continue;
            const float inverse = total > 0.0F ? 1.0F / total : 0.0F;
            if constexpr (!Whole) {
                if (tid < 4) {
                    partials.maximum[partial + head] = top[h][i];
                    partials.sum[partial + head]     = total;
                }
            }
#pragma unroll
            for (int d = 0; d < kChunks; ++d) {
                const int d0        = (warp * kChunks + d) * 16 + 2 * gid;
                const float (&x)[4] = Whole ? state[d][h] : acc[d][h];
                if constexpr (Whole) {
                    const std::int64_t o = output + head * kRowDim + d0;
                    const __nv_bfloat162 y =
                        row_output(x[i], x[2 + i], inverse, gate ? gate + o : nullptr);
                    store_vec(out + o, load_vec<unsigned>(&y));
                } else {
                    store_vec(partials.acc + (partial + head) * kRowDim + d0,
                              make_float2(x[i], x[2 + i]));
                }
            }
        }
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
