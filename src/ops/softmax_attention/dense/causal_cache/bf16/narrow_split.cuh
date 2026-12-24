#pragma once

// BF16 keys and FP16 values for the narrow calls of the invariant route profile
// (causal_cache/narrow_split.cuh), in the operations of bf16/grouped_mma.cuh, Grouped32.

#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tile_io.cuh"
#include "ops/softmax_attention/dense/causal_cache/narrow_split.cuh"

namespace ninferno::ops::detail {

template <class G>
struct Bf16NarrowSplit {
    using Geometry = G;
    using Tile     = NarrowSplitTile;
    using Storage  = NarrowSplitStorage<Bf16NarrowSplit>;
    template <bool Writable>
    using View = Bf16KvCacheView<Writable>;

    struct Shared {};

    static constexpr int D          = G::kHeadDim;
    static constexpr int kRowBytes  = 2 * D;
    static constexpr int kTileKeys  = 32;
    static constexpr int kRowPieces = kRowBytes / Tile::kPieceRow;
    static constexpr int kStages    = 4;

    const __nv_bfloat16* keys;
    const __half* cached_values;
    Storage& s;

    template <bool Writable>
    __device__ __forceinline__ Bf16NarrowSplit(const NarrowSplitArgs<Bf16NarrowSplit, Writable>& a,
                                               Storage& storage)
        : keys(a.cache.keys), cached_values(a.cache.values), s(storage) {}

    // The warp's row; null: none.
    __device__ __forceinline__ void ask_rows(const __nv_bfloat16* from) {
        const int lane = threadIdx.x & 31, row = threadIdx.x >> 5;
        unsigned char* const to = s.rows + row * kRowBytes + (lane ^ (row & 7)) * 16;
        if (from != nullptr) cp_async<16, Cache::cg>(to, from + lane * 8);
        cp_commit();
    }

    __device__ __forceinline__ void take_rows(bool, int, int) {}

    __device__ __forceinline__ void ask_scales(const std::int32_t*, int, int, int, int, int, int) {}

    __device__ __forceinline__ void leave_key_scales(int, int) {}

    __device__ __forceinline__ void leave_value_scales(int) {}

    // The new keys and values into the cache: once a call, by the CTAs of its first row tile. All
    // of them read the call's own.
    template <class Input>
    __device__ __forceinline__ void append(const Input& input, const std::int32_t* table,
                                           int kv_head, int row0, const std::int32_t* positions,
                                           int live, int start, int stop) {
        if (row0 != 0) return;
        for (int i = threadIdx.x; i < live * (D / 8); i += Tile::kThreads) {
            const int token = i / (D / 8), d = i % (D / 8) * 8, key = positions[token];
            if (key < start || key >= stop) continue;
            const auto src = causal_new_index<G>(kv_head, d, token);
            const auto dst = bf16_kv_cache_index<G>(table[key >> kPagedKVPageShift], kv_head, d,
                                                    key & kPagedKVPageMask);
            store_vec(const_cast<__nv_bfloat16*>(keys) + dst, load_vec<int4>(input.k + src));
            store_vec(const_cast<__half*>(cached_values) + dst,
                      bf16x8_bits_to_f16x8_bits(load_vec<int4>(input.v + src)));
        }
    }

    // Piece `piece`, 32 head dims, of the warp's keys k0 on: the cache's, or the call's own. The
    // scores with keys past the window are dropped, whatever lies there.
    template <class Input>
    __device__ __forceinline__ void ask_keys(const Input& input, int page, int kv_head, int k0, int,
                                             int first, int piece, int warp, int lane) {
        const int row = lane >> 2, chunk = lane & 3;
        unsigned char* const to =
            s.keys[warp][piece & 1] + row * 64 + (chunk ^ (row >> 1 & 3)) * 16;
        const __nv_bfloat16* const from =
            keys + bf16_kv_cache_index<G>(page, kv_head, piece * 32 + chunk * 8,
                                          (k0 & kPagedKVPageMask) + row);
        if constexpr (Input::writes_cache) {
            if (k0 + Tile::kWarpKeys > first) {
                for (int i = 0; i < 4; ++i) {
                    const int key = k0 + row + 8 * i;
                    if (key >= first) {
                        cp_async<16>(to + i * 512,
                                     input.k + causal_new_index<G>(kv_head, piece * 32 + chunk * 8,
                                                                   key - first));
                    } else {
                        cp_async<16>(to + i * 512, from + i * 8 * D);
                    }
                }
                return;
            }
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) cp_async<16, Cache::cg>(to + i * 512, from + i * 8 * D);
    }

    // Two steps of the scores' MMAs, sixteen head dims each.
    __device__ __forceinline__ void add_piece(int piece, int warp, int lane,
                                              float (&score)[4][4]) const {
        const unsigned stage = smem_addr(s.keys[warp][piece & 1]), rows = smem_addr(s.rows);
#pragma unroll
        for (int step = 0; step < 2; ++step) {
            const uint4 q = narrow_split_rows<kRowBytes>(rows, 2 * piece + step, lane);
#pragma unroll
            for (int nt = 0; nt < 4; nt += 2) {
                const uint4 k = narrow_split_keys(stage, step, nt, lane);
                mma_bf16_prepared(score[nt][0], score[nt][1], score[nt][2], score[nt][3], q.x, q.y,
                                  q.z, q.w, k.x, k.y);
                mma_bf16_prepared(score[nt + 1][0], score[nt + 1][1], score[nt + 1][2],
                                  score[nt + 1][3], q.x, q.y, q.z, q.w, k.z, k.w);
            }
        }
    }

    // The largest scores stay in raw QK units, as in Bf16KvSoftmaxRow.
    __device__ __forceinline__ static float scored(float x, float) { return x; }

    __device__ __forceinline__ static float base(float peak, float scale) {
        return peak == kBf16KvNegativeInfinity ? 0.0f : __fmul_rn(peak, scale * kLog2E);
    }

    __device__ __forceinline__ static float factor(float before, float base, float scale) {
        return causal_rescale(before, base, scale * kLog2E);
    }

    __device__ __forceinline__ static float weight(float score, float base, float scale) {
        return exp2_approx(__fmaf_rn(score, scale * kLog2E, -base));
    }

    __device__ __forceinline__ static float stored_peak(float peak, float scale) {
        return peak * (scale * kLog2E);
    }

    // Each lane keeps the sum of its own keys' weights; the split's end adds the four.
    __device__ __forceinline__ static float sum(const float (&part)[4]) {
        return part[0] + part[1] + part[2] + part[3];
    }

    __device__ __forceinline__ static float add_sum(float sum, float factor, float tile) {
        return __fmaf_rn(sum, factor, tile);
    }

    __device__ __forceinline__ static float total(float sum) { return warp_sum<4>(sum); }

    // 32 keys' values: two of a thread's chunks of eight, a warp a key.
    template <class Input>
    __device__ __forceinline__ void ask_values(const Input& input, int page, int kv_head, int key0,
                                               int end, int first, int stage, int tid) {
        const int row = tid >> 5, chunk = tid & 31;
        unsigned char* const to = s.values[stage] + row * kRowBytes + (chunk ^ (row & 7)) * 16;
        const __half* const from =
            cached_values +
            bf16_kv_cache_index<G>(page, kv_head, chunk * 8, (key0 & kPagedKVPageMask) + row);
        const int held = Input::writes_cache ? min(end, first) : end;
        if (key0 + Tile::kWarpKeys <= held) {
            cp_async<16, Cache::cg>(to, from);
            cp_async<16, Cache::cg>(to + 16 * kRowBytes, from + 16 * D);
            return;
        }
        for (int i = 0; i < 2; ++i) {
            const int key = key0 + row + 16 * i;
            if (key < held) {
                cp_async<16, Cache::cg>(to + i * 16 * kRowBytes, from + i * 16 * D);
                continue;
            }
            int4 x = make_int4(0, 0, 0, 0);
            if constexpr (Input::writes_cache) {
                if (key < end)
                    x = bf16x8_bits_to_f16x8_bits(load_vec<int4>(
                        input.v + causal_new_index<G>(kv_head, chunk * 8, key - first)));
            }
            store_vec(to + i * 16 * kRowBytes, x);
        }
    }

    // A step of the value sums as it lies in shared memory: the weights' A fragments, the rescale
    // factors and the B fragments of the warp's two times eight head dims, by sixteen keys.
    struct Staged {
        uint4 a[2];
        float2 factor;
        uint4 values[2];
    };

    __device__ __forceinline__ Staged load_values(int stage, int, int warp, int lane) const {
        const int key = lane & 15, chunk = (2 * warp + (lane >> 4)) ^ (key & 7);
        const unsigned at =
            smem_addr(s.values[stage]) + static_cast<unsigned>(key * kRowBytes + chunk * 16);
        Staged x;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4& v = x.values[half];
            ldmatrix_x4_t(v.x, v.y, v.z, v.w, at + static_cast<unsigned>(half * 16 * kRowBytes));
        }
        return x;
    }

    __device__ __forceinline__ static void widen(const Staged& x, int half, unsigned (&v)[2][2]) {
        v[0][0] = x.values[half].x;
        v[0][1] = x.values[half].y;
        v[1][0] = x.values[half].z;
        v[1][1] = x.values[half].w;
    }

    // {a0, a1} dims 2 lid and + 1 of the warp's first eight, {b0, b1} of its second.
    __device__ __forceinline__ static void store_sums(float* to, int lid, float a0, float a1,
                                                      float b0, float b1) {
        store_vec(to + 2 * lid, make_float2(a0, a1));
        store_vec(to + 8 + 2 * lid, make_float2(b0, b1));
    }
};

} // namespace ninferno::ops::detail
