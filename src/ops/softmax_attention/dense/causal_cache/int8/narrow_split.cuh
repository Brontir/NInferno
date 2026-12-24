#pragma once

// INT8 keys and values for the narrow calls of the invariant route profile
// (causal_cache/narrow_split.cuh), in the operations of int8/grouped_mma.cuh, the parallel tiles'
// instance.

#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/grouped_mma.cuh"
#include "ops/softmax_attention/dense/causal_cache/int8/instances.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/narrow_split.cuh"

namespace ninferno::ops::detail {

template <class G>
struct Int8NarrowSplit {
    using Geometry = G;
    using Tile     = NarrowSplitTile;
    using Storage  = NarrowSplitStorage<Int8NarrowSplit>;
    template <bool Writable>
    using View = Int8KvCacheView<Writable>;
    // The tile whose bytes these are.
    using Reference = Int8KvGroupedInstance<G, Int8KvCausalPlan::kTokenTile>;

    static constexpr int D          = G::kHeadDim;
    static constexpr int kRowBytes  = D;
    static constexpr int kTileKeys  = Reference::Schedule::kKeyRows;
    static constexpr int kGroups    = kKVCacheInt8Groups; // a scale each, a piece each
    static constexpr int kRowPieces = kRowBytes / Tile::kPieceRow;
    static constexpr int kStages    = 8;
    static constexpr bool kTwoSums =
        Reference::Schedule::template kQkSplit<Reference::kRowTiles> == 2;
    static_assert(kRowPieces == kGroups && kKVCacheInt8Group == Tile::kPieceRow);
    static_assert(!kTwoSums || kTileKeys == Tile::kWarpKeys);
    static_assert(Reference::Schedule::kMinBlocks == int8_kv_token_tile_ctas_per_sm(G::GroupSize));

    // The scales lie as the lanes take them, not as the cache has them: by group first, then the
    // keys of a lane in a row.
    struct Shared {
        __half key_scales[Tile::kWarps][kGroups][4]
                         [8]; // [warp][group][lid]: keys 8 nt + 2 lid, + 1
        __half value_scales[kGroups][Tile::kBlockKeys / 16][4][4]; // [group][sixteen keys][lid]:
                                                                   // keys 2 lid, + 1, + 8, + 9
        float row_scales[Tile::kRows][kGroups];
    };

    const std::int8_t *keys, *cached_values;
    const __half *key_scales, *value_scales;
    Storage& s;
    float row[8];                     // the warp's
    uint2 key_scale{}, value_scale{}; // of one key a thread, its groups'

    template <bool Writable>
    __device__ __forceinline__ Int8NarrowSplit(const NarrowSplitArgs<Int8NarrowSplit, Writable>& a,
                                               Storage& storage)
        : keys(a.cache.keys), cached_values(a.cache.values), key_scales(a.cache.key_scales),
          value_scales(a.cache.value_scales), s(storage) {}

    __device__ __forceinline__ void ask_rows(const __nv_bfloat16* from) {
        const int lane = threadIdx.x & 31;
#pragma unroll
        for (int r = 0; r < 8; ++r)
            row[r] = from != nullptr ? __bfloat162float(from[lane + 32 * r]) : 0.0f;
    }

    // The rows in the cache's codes; nobody reads the scores of a row without a token.
    __device__ __forceinline__ void take_rows(bool live, int warp, int lane) {
        if (!live) return;
        normalized_hadamard_d256_inplace(row, lane);
        float peak[kGroups];
#pragma unroll
        for (int g = 0; g < kGroups; ++g) peak[g] = fmaxf(fabsf(row[2 * g]), fabsf(row[2 * g + 1]));
        warp_max_each(peak);
#pragma unroll
        for (int g = 0; g < kGroups; ++g) {
            const float qs  = peak[g] > 0.0f ? peak[g] / 127.0f : 0.0f;
            const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
            const int d     = g * kKVCacheInt8Group + lane;
            auto* const to  = reinterpret_cast<std::int8_t*>(s.rows);
            causal_store_query_code(to, warp, d, kv_cache_int8_quant_code(row[2 * g], inv));
            causal_store_query_code(to, warp, d + 32,
                                    kv_cache_int8_quant_code(row[2 * g + 1], inv));
            if (lane == 0) s.codec.row_scales[warp][g] = qs;
        }
    }

    // The new keys and values into the cache's codes, by each CTA that reads them from there: all
    // write the same bytes. A warp has a token's key or its value.
    template <class Input>
    __device__ __forceinline__ void append(const Input& input, const std::int32_t* table,
                                           int kv_head, int, const std::int32_t* positions,
                                           int live, int start, int stop) {
        if (positions[0] >= stop || positions[live - 1] < start) return;
        const int lane = threadIdx.x & 31;
        for (int i = threadIdx.x >> 5; i < 2 * live; i += Tile::kWarps) {
            const int token = i >> 1, key = positions[token];
            const bool value = (i & 1) != 0;
            if (key < start || key >= stop) continue;
            const __nv_bfloat16* const from =
                (value ? input.v : input.k) + causal_new_index<G>(kv_head, lane, token);
            float x[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) x[r] = __bfloat162float(from[32 * r]);
            if (!value) normalized_hadamard_d256_inplace(x, lane);
            float peak[kGroups];
#pragma unroll
            for (int g = 0; g < kGroups; ++g) peak[g] = fmaxf(fabsf(x[2 * g]), fabsf(x[2 * g + 1]));
            warp_max_each(peak);
            const int page = table[key >> kPagedKVPageShift], offset = key & kPagedKVPageMask;
            auto* const codes = const_cast<std::int8_t*>(value ? cached_values : keys) +
                                kv_cache_int8_quant_code_index<G>(page, kv_head, lane, offset);
            auto* const scales = const_cast<__half*>(value ? value_scales : key_scales) +
                                 kv_cache_int8_quant_scale_index<G>(page, kv_head, 0, offset);
#pragma unroll
            for (int g = 0; g < kGroups; ++g) {
                const auto group = kv_cache_int8_quant_params(peak[g]);
                codes[g * kKVCacheInt8Group] =
                    kv_cache_int8_quant_code(x[2 * g], group.inverse_scale);
                codes[g * kKVCacheInt8Group + 32] =
                    kv_cache_int8_quant_code(x[2 * g + 1], group.inverse_scale);
                if (lane == 0) scales[g] = group.scale;
            }
        }
        __syncthreads();
    }

    // The scales of a key of the warp's and of one of the block's, a key a thread. Past the window
    // a value's are zero: whatever codes lie there, it adds nothing.
    __device__ __forceinline__ void ask_scales(const std::int32_t* table, int page, int kv_head,
                                               int base, int k0, int end, int tid) {
        const auto scales_of = [&](const __half* scales, int at_page, int key) {
            return load_vec<uint2>(scales + kv_cache_int8_quant_scale_index<G>(
                                                at_page, kv_head, 0, key & kPagedKVPageMask));
        };
        if (k0 < end) key_scale = scales_of(key_scales, page, k0 + (tid & 31));
        const int key = base + tid;
        value_scale   = key < end ? scales_of(value_scales, table[key >> kPagedKVPageShift], key)
                                  : make_uint2(0, 0);
    }

    __device__ __forceinline__ void leave_key_scales(int warp, int lane) {
        auto& to      = s.codec.key_scales[warp];
        const int lid = lane >> 1 & 3, at = (lane >> 3) * 2 + (lane & 1);
        const __half2 x[2] = {load_vec<__half2>(&key_scale.x), load_vec<__half2>(&key_scale.y)};
#pragma unroll
        for (int g = 0; g < kGroups; ++g)
            to[g][lid][at] = (g & 1) == 0 ? __low2half(x[g >> 1]) : __high2half(x[g >> 1]);
    }

    __device__ __forceinline__ void leave_value_scales(int tid) {
        const int lid = tid >> 1 & 3, at = (tid >> 3 & 1) * 2 + (tid & 1);
        const __half2 x[2] = {load_vec<__half2>(&value_scale.x), load_vec<__half2>(&value_scale.y)};
#pragma unroll
        for (int g = 0; g < kGroups; ++g)
            s.codec.value_scales[g][tid >> 4][lid][at] =
                (g & 1) == 0 ? __low2half(x[g >> 1]) : __high2half(x[g >> 1]);
    }

    // Piece `piece`, a group of 64 head dims, of the warp's keys k0 on. The scores with keys past
    // the window are dropped, whatever lies there.
    template <class Input>
    __device__ __forceinline__ void ask_keys(const Input&, int page, int kv_head, int k0, int, int,
                                             int piece, int warp, int lane) {
        const int row = lane >> 2, chunk = lane & 3;
        unsigned char* const to =
            s.keys[warp][piece & 1] + row * 64 + (chunk ^ (row >> 1 & 3)) * 16;
        const std::int8_t* const from =
            keys + kv_cache_int8_quant_code_index<G>(page, kv_head,
                                                     piece * kKVCacheInt8Group + chunk * 16,
                                                     (k0 & kPagedKVPageMask) + row);
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async<16, Cache::cg>(to + i * 512, from + i * 8 * D);
    }

    // One step of two MMAs: a group's integer products, then its scales in FP32.
    __device__ __forceinline__ void add_piece(int piece, int warp, int lane,
                                              float (&score)[4][4]) const {
        const unsigned stage = smem_addr(s.keys[warp][piece & 1]), rows = smem_addr(s.rows);
        const int gid = lane >> 2, lid = lane & 3;
        const float qs0    = s.codec.row_scales[gid][piece];
        const float qs1    = s.codec.row_scales[gid + 8][piece];
        const uint4 scales = load_vec<uint4>(&s.codec.key_scales[warp][piece][lid][0]);
        int c[4][4];
#pragma unroll
        for (int i = 0; i < 16; ++i) c[i >> 2][i & 3] = int_accumulator_zero();
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint4 q = narrow_split_rows<kRowBytes>(rows, 2 * piece + step, lane);
#pragma unroll
            for (int nt = 0; nt < 4; nt += 2) {
                const uint4 k = narrow_split_keys(stage, step, nt, lane);
                mma_s8(c[nt][0], c[nt][1], c[nt][2], c[nt][3], q.x, q.y, q.z, q.w, k.x, k.y);
                mma_s8(c[nt + 1][0], c[nt + 1][1], c[nt + 1][2], c[nt + 1][3], q.x, q.y, q.z, q.w,
                       k.z, k.w);
            }
        }
        const unsigned pairs[4] = {scales.x, scales.y, scales.z, scales.w};
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const __half2 pair = load_vec<__half2>(&pairs[nt]);
            const float ka = __half2float(__low2half(pair)), kb = __half2float(__high2half(pair));
            score[nt][0] += qs0 * ka * int_accumulator_to_float(c[nt][0]);
            score[nt][1] += qs0 * kb * int_accumulator_to_float(c[nt][1]);
            score[nt][2] += qs1 * ka * int_accumulator_to_float(c[nt][2]);
            score[nt][3] += qs1 * kb * int_accumulator_to_float(c[nt][3]);
        }
    }

    __device__ __forceinline__ static float scored(float x, float scale) { return x * scale; }

    __device__ __forceinline__ static float base(float peak, float) { return peak; }

    __device__ __forceinline__ static float factor(float before, float peak, float) {
        return before == kNarrowSplitNoScore ? 0.0f : causal_exp_difference(before, peak, kLog2E);
    }

    __device__ __forceinline__ static float weight(float score, float peak, float) {
        return peak > kNarrowSplitNoScore && score > kNarrowSplitNoScore
                   ? causal_exp_difference(score, peak, kLog2E)
                   : 0.0f;
    }

    __device__ __forceinline__ static float stored_peak(float peak, float) { return peak; }

    __device__ __forceinline__ static float sum(const float (&part)[4]) {
        if constexpr (kTwoSums)
            return warp_sum<4>(part[0] + part[1]) + warp_sum<4>(part[2] + part[3]);
        return warp_sum<4>(part[0] + part[1] + part[2] + part[3]);
    }

    __device__ __forceinline__ static float add_sum(float sum, float factor, float tile) {
        return sum * factor + tile;
    }

    __device__ __forceinline__ static float total(float sum) { return sum; }

    // 32 keys' values: a chunk of sixteen codes a thread.
    template <class Input>
    __device__ __forceinline__ void ask_values(const Input&, int page, int kv_head, int key0, int,
                                               int, int stage, int tid) {
        const int key = tid >> 4, chunk = tid & 15;
        cp_async<16, Cache::cg>(
            s.values[stage] + key * kRowBytes + (chunk ^ (key & 7)) * 16,
            cached_values + kv_cache_int8_quant_code_index<G>(page, kv_head, chunk * 16,
                                                              (key0 & kPagedKVPageMask) + key));
    }

    // A step of the value sums as it lies in shared memory: the weights' A fragments, the rescale
    // factors, and by sixteen keys the codes of the warp's sixteen head dims and their scales.
    struct Staged {
        uint4 a[2];
        float2 factor;
        uint2 codes[2], scales[2];
    };

    __device__ __forceinline__ Staged load_values(int stage, int step, int warp, int lane) const {
        const int key     = lane & 15;
        const unsigned at = smem_addr(s.values[stage]) +
                            static_cast<unsigned>(key * kRowBytes + (warp ^ (key & 7)) * 16);
        Staged x;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            ldmatrix_x2_t(x.codes[half].x, x.codes[half].y,
                          at + static_cast<unsigned>(half * 16 * kRowBytes));
            x.scales[half] =
                load_vec<uint2>(&s.codec.value_scales[warp >> 2][2 * step + half][lane & 3][0]);
        }
        return x;
    }

    // Sixteen keys' B fragments of the even head dims, then of the odd: each code times its scale,
    // rounded to FP16 once. 1536 + 128 + code is an FP16 whose low byte is the code's bits, the
    // sign's turned over.
    __device__ __forceinline__ static void widen(const Staged& x, int half, unsigned (&v)[2][2]) {
        const unsigned codes[2]  = {x.codes[half].x ^ 0x80808080U, x.codes[half].y ^ 0x80808080U};
        const unsigned scales[2] = {x.scales[half].x, x.scales[half].y};
        constexpr unsigned kNegated = 0xe680e680U; // -1664 twice
#pragma unroll
        for (int n = 0; n < 2; ++n) {
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned biased = __byte_perm(codes[i], 0x66U, n == 0 ? 0x4240U : 0x4341U);
                const __half2 code =
                    __hadd2(load_vec<__half2>(&biased), load_vec<__half2>(&kNegated));
                const __half2 value = __hmul2(code, load_vec<__half2>(&scales[i]));
                v[n][i]             = load_vec<unsigned>(&value);
            }
        }
    }

    // {a0, a1} the even dims 4 lid and + 2 of the warp's sixteen, {b0, b1} the odd ones behind
    // them.
    __device__ __forceinline__ static void store_sums(float* to, int lid, float a0, float a1,
                                                      float b0, float b1) {
        store_vec(to + 4 * lid, make_float4(a0, b0, a1, b1));
    }
};

} // namespace ninferno::ops::detail
