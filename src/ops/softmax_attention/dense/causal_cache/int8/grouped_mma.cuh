#pragma once
#include "ops/softmax_attention/dense/causal_cache/int8/tile_io.cuh"

#include "ops/softmax_attention/dense/causal_cache/int8/schedule.cuh"
#include "ops/softmax_attention/common/causal_partition.h"
#include "ops/softmax_attention/common/causal_row_keys.cuh"
#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_softmax.cuh"

namespace ninferno::ops::detail {

// The maxima of several values, each over the warp: step by step over all of them, so that a warp
// issues the shuffles of the others while it waits for those of one.
template <int Values>
__device__ __forceinline__ void warp_max_each(float (&x)[Values]) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
#pragma unroll
        for (float& value : x) {
            value = fmaxf(value, __shfl_xor_sync(0xffffffffu, value, offset));
        }
    }
}

// Four signed V codes. The biased bytes become the low bits of exact
// FP16 values 1024..1279. Subtract the bias before the one rounding multiply.
__device__ __forceinline__ uint2 grouped_values4(unsigned raw, __half2 scale) {
    const unsigned biased = raw ^ 0x80808080U;
    const unsigned lo     = __byte_perm(biased, 0x64646464U, 0x4140);
    const unsigned hi     = __byte_perm(biased, 0x64646464U, 0x4342);
    const __half2 offset  = __float2half2_rn(1152.0F);
    const __half2 a       = __hmul2(__hsub2(load_vec<__half2>(&lo), offset), scale);
    const __half2 b       = __hmul2(__hsub2(load_vec<__half2>(&hi), offset), scale);
    return make_uint2(load_vec<unsigned>(&a), load_vec<unsigned>(&b));
}

// Native INT8 QK accumulates each G64 group in INT32, then applies Q/K scales in FP32.
// PV dequantizes represented V to FP16 and accumulates in FP32.
//
// What a CTA does before its first key (Q into the cache's codes, the new keys and values into the
// cache) every CTA of the call does: at short windows it is most of the kernel. A warp of a decode
// graph's tile (Schedule::kDecode) reads all its rows and has the first key tile come in before it
// waits for any of them; row by row, as the other tiles do it, it would wait for the L2 each time.
template <class Geometry, class Schedule, bool MultiBatch, bool Masked, class CacheInput,
          bool ParallelQueries = false, bool Aligned = false, bool Sides = false>
__launch_bounds__(Schedule::kBoundThreads, Schedule::kMinBlocks) __global__
    void int8_kv_grouped_mma_kernel(
        const __nv_bfloat16* q, CacheInput input, const std::int32_t* pos,
        typename Int8KvCacheView<CacheInput::writes_cache>::Code* cache_k_i8,
        typename Int8KvCacheView<CacheInput::writes_cache>::Code* cache_v_i8,
        typename Int8KvCacheView<CacheInput::writes_cache>::KeyScale* cache_k_scale,
        typename Int8KvCacheView<CacheInput::writes_cache>::ValueScale* cache_v_scale,
        const std::int32_t* block_tables, const std::int32_t* valid_columns,
        const std::int32_t* table_rows, std::int32_t table_stride, std::int32_t full_width,
        std::int32_t logical_capacity, CausalKvPartition partition, float scale, float* partial_acc,
        float* partial_m, float* partial_l, const std::int32_t* places) {
    constexpr int TokenTile            = Schedule::kTokenTile;
    constexpr int WarpsPerCta          = Schedule::kWarps;
    constexpr int KeyBlock             = Schedule::kKeyRows;
    constexpr bool DynamicArena        = Schedule::kDynamicArena;
    constexpr bool Decode              = Schedule::kDecode;
    constexpr int Wc                   = WarpsPerCta;
    constexpr int RowCount             = TokenTile * Geometry::GroupSize;
    constexpr int RowTiles             = (RowCount + 15) / 16;
    constexpr int Br                   = RowTiles * 16;
    constexpr int Bc                   = KeyBlock;
    constexpr int D                    = 256;
    constexpr int DB16                 = D / 2;
    constexpr int Threads              = Wc * 32;
    constexpr int Groups               = kKVCacheInt8Groups;
    constexpr int GroupKc              = kKVCacheInt8Group / 32;
    // A group's int32 dot product stays below 2^22 (int_accumulator_to_float).
    static_assert(kKVCacheInt8Group <= 256);
    constexpr int QKKs                 = D / 32;
    constexpr int QKNt                 = Bc / 8;
    constexpr int ConsumerWarpsPerTile = Wc / RowTiles;
    constexpr int PVNtPerWarp          = D / (ConsumerWarpsPerTile * 8);
    constexpr int PVKs                 = Bc / 16;
    constexpr int QkSplit              = Schedule::template kQkSplit<RowTiles>;
    constexpr int QkWarps              = RowTiles * QkSplit;
    constexpr int QkNtPerWarp          = QKNt / QkSplit;
    constexpr int ProducerThreads      = QkWarps * 32;
    constexpr int VLoaderThreads       = Threads - ProducerThreads;
    // Over four eight-code packets per V loader. Lighter tiles keep their register budget.
    constexpr bool PackedV =
        Decode && !ParallelQueries && QkSplit == 2 && Bc == 32 && 4 * VLoaderThreads < Bc * (D / 8);
    constexpr float Log2E              = kLog2E;
    constexpr unsigned FullMask        = 0xffffffffu;

    static_assert(TokenTile >= 1 && TokenTile * Geometry::GroupSize <= 64);
    static_assert(Bc == 32 || Bc == 64);
    // Aligned: a row's split closes on a key tile boundary.
    static_assert((1 << CausalKvPartition::kAlignedMinKeyShift) % Bc == 0);
    static_assert(RowTiles >= 1 && RowTiles <= 4);
    static_assert(Wc % RowTiles == 0);
    static_assert(PVNtPerWarp == 2 || PVNtPerWarp == 4 || PVNtPerWarp == 8 || PVNtPerWarp == 16);
    static_assert(QKKs == Groups * GroupKc);
    static_assert(QKNt % QkSplit == 0 && Wc >= QkWarps);

    // Keep Q in a compact dedicated tile so the producer can reload one
    // 64-dimension group at a time instead of carrying all eight fragments in
    // registers across the whole kernel. The main arena holds K i8, V i8, and
    // V FP16 during the key loop.
    __shared__ __align__(16) std::int8_t q_s[Br * D];
    __shared__ __align__(16) std::int8_t static_r_s[DynamicArena ? 16 : 4 * Bc * D];
    extern __shared__ __align__(16) std::int8_t dynamic_r_s[];
    std::int8_t* r_s     = DynamicArena ? dynamic_r_s : static_r_s;
    std::int8_t* q_i8    = q_s;
    float* q_scale_tmp   = reinterpret_cast<float*>(r_s);
    std::int8_t* k_i8    = r_s;
    __nv_bfloat16* q_b16 = reinterpret_cast<__nv_bfloat16*>(q_i8);
    __nv_bfloat16* k_b16 = reinterpret_cast<__nv_bfloat16*>(k_i8);
    std::int8_t* v_i8    = r_s + Bc * D;
    __half* v_f16        = reinterpret_cast<__half*>(r_s + 2 * Bc * D);
    __shared__ __align__(16) __half p_s[Br * Bc];
    __shared__ float alpha_s[Br];
    // [half][row] row max, then [QkSplit + half][row] row sum of each QK half.
    __shared__ float qk_red_s[QkSplit > 1 ? 2 * QkSplit * Br : 1];
    __shared__ __align__(16) __half k_scale_s[Bc * Groups];
    __shared__ __align__(16) __half v_scale_s[Bc * Groups];
    __shared__ float q_scale_s[Decode ? Br * Groups : 1];

    static_assert(!ParallelQueries || !CacheInput::writes_cache);
    const int kv_head      = ParallelQueries ? blockIdx.x % Geometry::KVHeads : blockIdx.x;
    const int column_begin = ParallelQueries ? (blockIdx.x / Geometry::KVHeads) * TokenTile : 0;
    const int tile_tokens = ParallelQueries ? min(TokenTile, full_width - column_begin) : TokenTile;
    const int partial_width = full_width;
    const int partial_begin = column_begin;
    const int split         = static_cast<int>(blockIdx.y);
    const int batch         = MultiBatch ? static_cast<int>(blockIdx.z) : 0;
    const int split_count   = static_cast<int>(gridDim.y);
    const int tid           = static_cast<int>(threadIdx.x);
    const int warp          = tid >> 5;
    const int lane          = tid & 31;

    int valid_tokens = tile_tokens;
    if constexpr (Masked) {
        const int remaining = valid_columns[batch] - column_begin;
        valid_tokens        = remaining <= 0 ? 0 : min(remaining, tile_tokens);
    }
    std::int64_t column_base = column_begin;
    if constexpr (MultiBatch) { column_base += static_cast<std::int64_t>(batch) * full_width; }
    q += static_cast<std::int64_t>(256) * Geometry::QHeads * column_base;
    constexpr int kRowsOfWarp = Decode ? (RowCount + Wc - 1) / Wc : 1;
    float q_rows[8 * kRowsOfWarp];
    if constexpr (Decode) {
        // Before anything waits: they come while the positions, the pages and the key tile do.
#pragma unroll
        for (int i = 0; i < kRowsOfWarp; ++i) {
            const int row = warp + i * Wc;
            int q_head    = 0;
            int token     = 0;
            causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
            const bool live = row < RowCount && token < valid_tokens;
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                q_rows[8 * i + r] =
                    live ? __bfloat162float(q[causal_q_index<Geometry>(q_head, d, token)]) : 0.0f;
            }
        }
    }
    const int last_pos = pos[(MultiBatch ? batch * full_width : 0) + full_width - 1];
    const int live_last_pos =
        Masked ? pos[(MultiBatch ? batch * full_width : 0) + max(valid_columns[batch], 1) - 1]
               : pos[(MultiBatch ? batch * full_width : 0) + full_width - 1];
    pos += column_base;
    if constexpr (Sides) places += column_base;
    if constexpr (CacheInput::writes_cache) {
        input.k += static_cast<std::int64_t>(256) * Geometry::KVHeads * column_base;
        input.v += static_cast<std::int64_t>(256) * Geometry::KVHeads * column_base;
    }
    const int table_row = table_rows == nullptr ? 0 : table_rows[batch];
    const std::int32_t* block_table =
        block_tables + static_cast<std::int64_t>(table_row) * table_stride;
    if constexpr (MultiBatch) {
        partial_acc +=
            static_cast<std::int64_t>(batch) * 256 * Geometry::QHeads * partial_width * split_count;
        partial_m +=
            static_cast<std::int64_t>(batch) * Geometry::QHeads * partial_width * split_count;
        partial_l +=
            static_cast<std::int64_t>(batch) * Geometry::QHeads * partial_width * split_count;
    }

    if (valid_tokens == 0) return; // Merge writes exact zero for masked columns.
    if (pos[0] < 0 || last_pos < 0 || last_pos >= logical_capacity) return;
    const int window             = last_pos + 1;
    // Aligned: the splits of the window's own shift (CausalKvPartition::aligned_active).
    const int active_split_count =
        Aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    if (split >= active_split_count) return;
    const int logical_tiles    = div_up(window, Bc);
    const int first_owned_tile =
        Aligned ? CausalKvPartition::aligned_first_tile(split, logical_tiles, Bc, window)
                : partition.first_tile(split, logical_tiles, active_split_count, Bc);
    const int end_owned_tile =
        Aligned ? CausalKvPartition::aligned_first_tile(split + 1, logical_tiles, Bc, window)
                : partition.first_tile(split + 1, logical_tiles, active_split_count, Bc);
    const int split_start      = first_owned_tile * Bc;
    const int split_end        = min(end_owned_tile * Bc, window);
    const int first_tile       = split_start;
    // A masked call may give its padding columns positions past the last valid one (the MTP
    // alignment pass keeps the verify positions while only the accepted columns are valid). No
    // request wrote those keys and every valid row masks them causally. The split geometry stays
    // derived from the last column, as the merge derives it; loads, key blocks and scores stop at
    // key_end, so unwritten KV bytes (a NaN V times a zero weight) are never read.
    int key_end = split_end;
    if constexpr (Masked) { key_end = min(split_end, live_last_pos + 1); }
    const int key_blocks = key_end > first_tile ? div_up(key_end - first_tile, Bc) : 0;

    auto issue_kv_tile = [&](int tile_k0, int physical_page) {
        for (int key_l = tid; key_l < Bc; key_l += Threads) {
            const int key = tile_k0 + key_l;
            if (key >= split_start && key < key_end) {
                const std::int64_t off = kv_cache_int8_quant_scale_index<Geometry>(
                    physical_page, kv_head, 0, key & kPagedKVPageMask);
                ninferno::ops::cp_async<8>(&k_scale_s[key_l * Groups], &cache_k_scale[off]);
                ninferno::ops::cp_async<8>(&v_scale_s[key_l * Groups], &cache_v_scale[off]);
            } else {
                store_vec(&k_scale_s[key_l * Groups], make_int2(0, 0));
                store_vec(&v_scale_s[key_l * Groups], make_int2(0, 0));
            }
        }
#pragma unroll 1
        for (int chunk = tid; chunk < Bc * (D / 16); chunk += Threads) {
            const int key_l = chunk / (D / 16);
            const int dc    = chunk - key_l * (D / 16);
            const int d     = dc * 16;
            const int key   = tile_k0 + key_l;
            if (key >= split_start && key < key_end) {
                const std::int64_t off = kv_cache_int8_quant_code_index<Geometry>(
                    physical_page, kv_head, d, key & kPagedKVPageMask);
                std::int8_t* dst = &k_i8[key_l * D + causal_swizzle(key_l, dc * 8) * 2];
                ninferno::ops::cp_async<16>(dst, &cache_k_i8[off]);
                ninferno::ops::cp_async<16>(&v_i8[key_l * D + d], &cache_v_i8[off]);
            } else {
                std::int8_t* dst = &k_i8[key_l * D + causal_swizzle(key_l, dc * 8) * 2];
                store_vec(dst, make_int4(0, 0, 0, 0));
                store_vec(&v_i8[key_l * D + d], make_int4(0, 0, 0, 0));
            }
        }
        ninferno::ops::cp_commit();
    };

    int physical_page = 0;
    bool first_issued = false;
    if constexpr (Decode) {
        // Not where this call writes a key of the tile.
        first_issued = !CacheInput::writes_cache || first_tile + Bc <= pos[0];
        if (first_issued) {
            physical_page = block_table[first_tile >> kPagedKVPageShift];
            issue_kv_tile(first_tile, physical_page);
        }
    }

    if constexpr (CacheInput::writes_cache) {
        // H256 as H4 over four H64 of a group each, which the warps transform one a pair of a token
        // and a group; the last stage reads the other groups' from shared memory. The butterflies
        // and their rounding are the whole transform's. V keeps its coordinates. A warp has all its
        // pairs on their way at once.
        constexpr int kPairs = (TokenTile * Groups + Wc - 1) / Wc;
        // V FP16's half of the arena: the key tile on its way lies in the other.
        float* k_h64_s = reinterpret_cast<float*>(v_f16);
        static_assert(TokenTile * D * sizeof(float) <= 2 * Bc * D);
        const auto token_of    = [&](int i) { return (warp + i * Wc) / Groups; };
        const auto group_of    = [&](int i) { return (warp + i * Wc) % Groups; };
        float new_k[kPairs][2] = {}, new_v[kPairs][2] = {};
        int new_page[kPairs] = {}, new_at[kPairs]; // the token's position, not of this split: -1
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            const int at = token_of(i) < valid_tokens ? pos[token_of(i)] : -1;
            new_at[i]    = at >= split_start && at < split_end ? at : -1;
        }
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            if (new_at[i] < 0) continue;
            new_page[i] = block_table[new_at[i] >> kPagedKVPageShift];
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const std::int64_t src = causal_new_index<Geometry>(
                    kv_head, group_of(i) * kKVCacheInt8Group + 32 * half + lane, token_of(i));
                new_k[i][half] = __bfloat162float(input.k[src]);
                new_v[i][half] = __bfloat162float(input.v[src]);
            }
        }
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            if (new_at[i] < 0) continue;
            float* to = &k_h64_s[token_of(i) * D + group_of(i) * kKVCacheInt8Group + lane];
            hadamard_d64_fragment_inplace(new_k[i], lane);
            to[0]  = new_k[i][0];
            to[32] = new_k[i][1];
        }
        __syncthreads();

        float new_absmax[2 * kPairs]; // of the pairs' keys, then of their values
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
#pragma unroll
            for (int half = 0; half < 2 && new_at[i] >= 0; ++half) {
                const float* from = &k_h64_s[token_of(i) * D + 32 * half + lane];
                new_k[i][half]    = normalized_hadamard_d256_group_value_from_h64(
                    from[0], from[kKVCacheInt8Group], from[2 * kKVCacheInt8Group],
                    from[3 * kKVCacheInt8Group], group_of(i));
            }
            new_absmax[i]          = fmaxf(fabsf(new_k[i][0]), fabsf(new_k[i][1]));
            new_absmax[kPairs + i] = fmaxf(fabsf(new_v[i][0]), fabsf(new_v[i][1]));
        }
        warp_max_each(new_absmax);
#pragma unroll
        for (int i = 0; i < kPairs; ++i) {
            if (new_at[i] < 0) continue;
            const int page_offset = new_at[i] & kPagedKVPageMask;
            const auto k_quant    = kv_cache_int8_quant_params(new_absmax[i]);
            const auto v_quant    = kv_cache_int8_quant_params(new_absmax[kPairs + i]);
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const std::int64_t at = kv_cache_int8_quant_code_index<Geometry>(
                    new_page[i], kv_head, group_of(i) * kKVCacheInt8Group + 32 * half + lane,
                    page_offset);
                cache_k_i8[at] = kv_cache_int8_quant_code(new_k[i][half], k_quant.inverse_scale);
                cache_v_i8[at] = kv_cache_int8_quant_code(new_v[i][half], v_quant.inverse_scale);
            }
            if (lane == 0) {
                const std::int64_t at = kv_cache_int8_quant_scale_index<Geometry>(
                    new_page[i], kv_head, group_of(i), page_offset);
                cache_k_scale[at] = k_quant.scale;
                cache_v_scale[at] = v_quant.scale;
            }
        }
        __syncthreads();
    }

    if constexpr (Decode) {
        // The rows past the call's own, up to a whole row tile; the warps write all others.
        for (int i = RowCount * D + tid; i < Br * D; i += Threads) { q_i8[i] = 0; }
        for (int i = RowCount * Groups + tid; i < Br * Groups; i += Threads) {
            q_scale_s[i] = 0.0f;
        }
        normalized_hadamard_d256_rows_inplace(q_rows, lane);
        float q_absmax[Groups * kRowsOfWarp];
#pragma unroll
        for (int i = 0; i < Groups * kRowsOfWarp; ++i) {
            q_absmax[i] = fmaxf(fabsf(q_rows[2 * i]), fabsf(q_rows[2 * i + 1]));
        }
        warp_max_each(q_absmax);
#pragma unroll
        for (int i = 0; i < Groups * kRowsOfWarp; ++i) {
            const int row = warp + (i / Groups) * Wc, grp = i % Groups;
            if (row >= RowCount) break;
            const float qs  = q_absmax[i] > 0.0f ? q_absmax[i] / 127.0f : 0.0f;
            const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
            const int d0    = grp * kKVCacheInt8Group + lane;
            causal_store_query_code(q_i8, row, d0, kv_cache_int8_quant_code(q_rows[2 * i], inv));
            causal_store_query_code(q_i8, row, d0 + 32,
                                    kv_cache_int8_quant_code(q_rows[2 * i + 1], inv));
            if (lane == 0) { q_scale_s[row * Groups + grp] = qs; }
        }
    } else {
        for (int i = tid; i < Br * D; i += Threads) { q_i8[i] = 0; }
        for (int i = tid; i < RowCount * Groups; i += Threads) { q_scale_tmp[i] = 0.0f; }
        __syncthreads();

        for (int row = warp; row < RowCount; row += Wc) {
            int q_head = 0;
            int token  = 0;
            causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
            float q_values[8];
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int d = lane + 32 * r;
                q_values[r] = token < valid_tokens
                                  ? __bfloat162float(q[causal_q_index<Geometry>(q_head, d, token)])
                                  : 0.0f;
            }
            normalized_hadamard_d256_inplace(q_values, lane);

#pragma unroll
            for (int grp = 0; grp < Groups; ++grp) {
                const int d0    = grp * kKVCacheInt8Group + lane;
                const int d1    = d0 + 32;
                const float x0  = q_values[2 * grp];
                const float x1  = q_values[2 * grp + 1];
                float amax      = fmaxf(fabsf(x0), fabsf(x1));
                amax            = warp_max(amax, FullMask);
                const float qs  = amax > 0.0f ? amax / 127.0f : 0.0f;
                const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
                causal_store_query_code(q_i8, row, d0, kv_cache_int8_quant_code(x0, inv));
                causal_store_query_code(q_i8, row, d1, kv_cache_int8_quant_code(x1, inv));
                if (lane == 0) { q_scale_tmp[row * Groups + grp] = qs; }
            }
        }
    }
    __syncthreads();

    const int gid = lane >> 2;
    const int lid = lane & 3;

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_rin    = lane & 7;
    const int b_koff   = ((lane >> 3) & 1) << 3;

    // Q's scales. A decode tile, short of registers, reads them from shared memory (q_scale_s).
    float q_scale_r0[Groups] = {};
    float q_scale_r1[Groups] = {};
    if (!Decode && warp < QkWarps) {
        const int producer_row0 = (warp % RowTiles) * 16 + gid;
#pragma unroll
        for (int g = 0; g < Groups; ++g) {
            float qs0     = (lid == 0 && producer_row0 < tile_tokens * Geometry::GroupSize)
                                ? q_scale_tmp[producer_row0 * Groups + g]
                                : 0.0f;
            float qs1     = (lid == 0 && producer_row0 + 8 < RowCount)
                                ? q_scale_tmp[(producer_row0 + 8) * Groups + g]
                                : 0.0f;
            q_scale_r0[g] = __shfl_sync(FullMask, qs0, gid * 4);
            q_scale_r1[g] = __shfl_sync(FullMask, qs1, gid * 4);
        }
    }
    if constexpr (!Decode) __syncthreads();

    float acc[PVNtPerWarp][4];
#pragma unroll
    for (int n = 0; n < PVNtPerWarp; ++n) {
#pragma unroll
        for (int i = 0; i < 4; ++i) { acc[n][i] = 0.0f; }
    }

    float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
    float l0 = 0.0f, l1 = 0.0f;

    // Aligned (the invariant route profile): a row runs its own splits, those of a decode of the
    // row alone (CausalKvPartition::aligned_row). This CTA's split spans 2^tile_shift keys; a row
    // whose own splits are finer stores one at each of their boundaries inside it and starts the
    // next from a fresh state, exactly as the CTA of that split alone would. A warp's statistics
    // (its producer rows) and accumulators (its consumer rows) belong to the same two rows. The
    // other instances compile none of this.
    [[maybe_unused]] const int tile_shift =
        Aligned ? CausalKvPartition::aligned_key_shift(window) : 0;
    [[maybe_unused]] const int own_row0 = (warp % RowTiles) * 16 + gid;
    [[maybe_unused]] const auto own_aligned_row = [&](int row) {
        int q_head = 0, token = 0;
        causal_row_to_qt<Geometry>(row, kv_head, q_head, token);
        const int position = row < RowCount && token < valid_tokens ? pos[token] : -1;
        return CausalKvPartition::aligned_row(position);
    };
    [[maybe_unused]] const CausalAlignedRow own0 =
        Aligned ? own_aligned_row(own_row0) : CausalAlignedRow{};
    [[maybe_unused]] const CausalAlignedRow own1 =
        Aligned ? own_aligned_row(own_row0 + 8) : CausalAlignedRow{};
    // Aligned: stores the partials of the warp's two rows at their splits, statistics from the
    // first lane of each row group of the producer warps, accumulators from every warp. The state
    // comes in as arguments: a capture would reorder the other instances' registers.
    [[maybe_unused]] const auto store_partials =
        [&](bool store0, int split0, bool store1, int split1, float row_m0, float row_l0,
            float row_m1, float row_l1, const float (&row_acc)[PVNtPerWarp][4]) {
        int q_head0 = 0, token0 = 0, q_head1 = 0, token1 = 0;
        causal_row_to_qt<Geometry>(own_row0, kv_head, q_head0, token0);
        causal_row_to_qt<Geometry>(own_row0 + 8, kv_head, q_head1, token1);
        if (warp < RowTiles && lid == 0) {
            if (store0) {
                const auto stat = causal_stat_index<Geometry>(q_head0, partial_begin + token0,
                                                              split0, partial_width);
                partial_m[stat] = row_m0;
                partial_l[stat] = row_l0;
            }
            if (store1) {
                const auto stat = causal_stat_index<Geometry>(q_head1, partial_begin + token1,
                                                              split1, partial_width);
                partial_m[stat] = row_m1;
                partial_l[stat] = row_l1;
            }
        }
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            const int d0 = ((warp / RowTiles) * PVNtPerWarp + n) * 8 + 2 * lid;
            if (store0) {
                const std::int64_t dst = causal_partial_index<Geometry>(
                    q_head0, d0, partial_begin + token0, split0, partial_width);
                causal_store_partial_pair(&partial_acc[dst], row_acc[n][0], row_acc[n][1]);
            }
            if (store1) {
                const std::int64_t dst = causal_partial_index<Geometry>(
                    q_head1, d0, partial_begin + token1, split1, partial_width);
                causal_store_partial_pair(&partial_acc[dst], row_acc[n][2], row_acc[n][3]);
            }
        }
    };

    // The tile behind the one on its way comes to the L2 meanwhile: a CTA alone on its SM has one
    // on its way at a time, and under load the DRAM answers later than a tile is computed. One of
    // 64 keys is enough for GDDR6: with the next one a call at 28 thousand keys takes 3 % longer on
    // an RTX 4060 Ti and 4 % less on an RTX 5070 Ti.
    constexpr bool NextToL2     = Decode && (Bc == 32 || NINFERNO_BUILD_ARCH >= 90);
    const auto prefetch_kv_tile = [&](int kb) {
        if (kb >= key_blocks) return;
        constexpr int kLine      = 128;
        constexpr int kCodeLines = Bc * D / kLine, kScaleLines = Bc * Groups * 2 / kLine;
        const int key    = first_tile + kb * Bc;
        const int offset = key & kPagedKVPageMask;
        const int page   = block_table[key >> kPagedKVPageShift];
#pragma unroll 1
        for (int line = tid; line < 2 * (kCodeLines + kScaleLines); line += Threads) {
            const int half        = line >> 1;
            const std::int8_t* at = nullptr;
            if (half < kCodeLines) {
                const std::int64_t off =
                    kv_cache_int8_quant_code_index<Geometry>(page, kv_head, 0, offset);
                at = reinterpret_cast<const std::int8_t*>((line & 1) != 0 ? cache_v_i8 + off
                                                                          : cache_k_i8 + off) +
                     half * kLine;
            } else {
                const std::int64_t off =
                    kv_cache_int8_quant_scale_index<Geometry>(page, kv_head, 0, offset);
                at = (line & 1) != 0 ? reinterpret_cast<const std::int8_t*>(cache_v_scale + off)
                                     : reinterpret_cast<const std::int8_t*>(cache_k_scale + off);
                at += (half - kCodeLines) * kLine;
            }
            asm volatile("prefetch.global.L2 [%0];" ::"l"(at));
        }
    };
    if constexpr (NextToL2) prefetch_kv_tile(1);
    if (!first_issued) {
        physical_page = block_table[first_tile >> kPagedKVPageShift];
        issue_kv_tile(first_tile, physical_page);
    }
    ninferno::ops::cp_wait<0>();
    __syncthreads();

    for (int kb = 0; kb < key_blocks; ++kb) {
        const int k0 = first_tile + kb * Bc;
        if constexpr (Aligned) {
            const bool close0 = kb > 0 && own0.closes(k0, tile_shift);
            const bool close1 = kb > 0 && own1.closes(k0, tile_shift);
            if (close0 || close1) {
                const int closed0 = own0.split_of(k0) - 1;
                const int closed1 = own1.split_of(k0) - 1;
                store_partials(close0 && own0.stores(closed0), closed0,
                               close1 && own1.stores(closed1), closed1, m0, l0, m1, l1, acc);
                if (close0) {
                    m0 = -CUDART_INF_F;
                    l0 = 0.0F;
#pragma unroll
                    for (int n = 0; n < PVNtPerWarp; ++n) acc[n][0] = acc[n][1] = 0.0F;
                }
                if (close1) {
                    m1 = -CUDART_INF_F;
                    l1 = 0.0F;
#pragma unroll
                    for (int n = 0; n < PVNtPerWarp; ++n) acc[n][2] = acc[n][3] = 0.0F;
                }
            }
        }

        // One warp per row tile produces P and alpha while the remaining warps
        // stream/dequant V.
        if (warp < QkWarps) {
            const int qk_half           = warp / RowTiles;
            const int nt_begin          = qk_half * QkNtPerWarp;
            const int producer_row_base = (warp % RowTiles) * 16;
            __half* p_sw                = &p_s[producer_row_base * Bc];
            float score[QkNtPerWarp][4];
#pragma unroll
            for (int nt = 0; nt < QkNtPerWarp; ++nt) {
                score[nt][0] = 0.0f;
                score[nt][1] = 0.0f;
                score[nt][2] = 0.0f;
                score[nt][3] = 0.0f;
            }

#pragma unroll
            for (int g = 0; g < Groups; ++g) {
                float qs0 = q_scale_r0[g], qs1 = q_scale_r1[g];
                if constexpr (Decode) {
                    const int at = (producer_row_base + gid) * Groups + g;
                    qs0          = q_scale_s[at];
                    qs1          = q_scale_s[at + 8 * Groups];
                }
                unsigned af[GroupKc][4];
#pragma unroll
                for (int kk = 0; kk < GroupKc; ++kk) {
                    const int k    = g * GroupKc + kk;
                    const int acol = k * 16 + a_coloff;
                    ldmatrix_x4(
                        af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                        smem_addr(&q_b16[(producer_row_base + a_rowoff) * DB16 +
                                         causal_swizzle(producer_row_base + a_rowoff, acol)]));
                }

#pragma unroll
                for (int j = 0; j < QkNtPerWarp; ++j) {
                    const int nt = nt_begin + j;
                    int c0 = int_accumulator_zero(), c1 = int_accumulator_zero(),
                        c2 = int_accumulator_zero(), c3 = int_accumulator_zero();
#pragma unroll
                    for (int kk = 0; kk < GroupKc; ++kk) {
                        const int k    = g * GroupKc + kk;
                        const int brow = nt * 8 + b_rin;
                        const int bcol = k * 16 + b_koff;
                        unsigned bf[2];
                        ldmatrix_x2(bf[0], bf[1],
                                    smem_addr(&k_b16[brow * DB16 + causal_swizzle(brow, bcol)]));
                        mma_s8(c0, c1, c2, c3, af[kk][0], af[kk][1], af[kk][2], af[kk][3], bf[0],
                               bf[1]);
                    }
                    const int keya = nt * 8 + 2 * lid;
                    const int keyb = keya + 1;
                    // Same smem word for every gid: a broadcast read, no shuffles.
                    const float ka  = __half2float(k_scale_s[keya * Groups + g]);
                    const float kb2 = __half2float(k_scale_s[keyb * Groups + g]);
                    score[j][0] += qs0 * ka * int_accumulator_to_float(c0);
                    score[j][1] += qs0 * kb2 * int_accumulator_to_float(c1);
                    score[j][2] += qs1 * ka * int_accumulator_to_float(c2);
                    score[j][3] += qs1 * kb2 * int_accumulator_to_float(c3);
                }
            }

            const int row0 = producer_row_base + gid;
            const int row1 = row0 + 8;
            int q_head0 = 0, token0 = 0, q_head1 = 0, token1 = 0;
            causal_row_to_qt<Geometry>(row0, kv_head, q_head0, token0);
            causal_row_to_qt<Geometry>(row1, kv_head, q_head1, token1);
            const int qabs0 = (row0 < tile_tokens * Geometry::GroupSize) ? pos[token0] : -1;
            const int qabs1 = (row1 < tile_tokens * Geometry::GroupSize) ? pos[token1] : -1;
            const CausalRowKeys<Sides> sees0(qabs0, places, token0), sees1(qabs1, places, token1);
            float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#pragma unroll
            for (int jt = 0; jt < QkNtPerWarp; ++jt) {
                const int col0 = (nt_begin + jt) * 8 + 2 * lid;
                const int col1 = col0 + 1;
                const int key0 = k0 + col0;
                const int key1 = k0 + col1;
                score[jt][0]   = (row0 < tile_tokens * Geometry::GroupSize && key0 >= split_start &&
                                key0 < key_end && sees0(key0))
                                     ? score[jt][0] * scale
                                     : -CUDART_INF_F;
                score[jt][1]   = (row0 < tile_tokens * Geometry::GroupSize && key1 >= split_start &&
                                key1 < key_end && sees0(key1))
                                     ? score[jt][1] * scale
                                     : -CUDART_INF_F;
                score[jt][2]   = (row1 < tile_tokens * Geometry::GroupSize && key0 >= split_start &&
                                key0 < key_end && sees1(key0))
                                     ? score[jt][2] * scale
                                     : -CUDART_INF_F;
                score[jt][3]   = (row1 < tile_tokens * Geometry::GroupSize && key1 >= split_start &&
                                key1 < key_end && sees1(key1))
                                     ? score[jt][3] * scale
                                     : -CUDART_INF_F;
                bm0            = fmaxf(bm0, fmaxf(score[jt][0], score[jt][1]));
                bm1            = fmaxf(bm1, fmaxf(score[jt][2], score[jt][3]));
            }
            bm0 = warp_max<4>(bm0, FullMask);
            bm1 = warp_max<4>(bm1, FullMask);
            if constexpr (QkSplit > 1) {
                if (lid == 0) {
                    qk_red_s[qk_half * Br + row0] = bm0;
                    qk_red_s[qk_half * Br + row1] = bm1;
                }
                asm volatile("bar.sync 1, %0;" ::"r"(ProducerThreads) : "memory");
                bm0 = fmaxf(qk_red_s[row0], qk_red_s[Br + row0]);
                bm1 = fmaxf(qk_red_s[row1], qk_red_s[Br + row1]);
            }

            const float nm0 = fmaxf(m0, bm0);
            const float nm1 = fmaxf(m1, bm1);
            const float alpha0 =
                (m0 == -CUDART_INF_F) ? 0.0f : causal_exp_difference(m0, nm0, Log2E);
            const float alpha1 =
                (m1 == -CUDART_INF_F) ? 0.0f : causal_exp_difference(m1, nm1, Log2E);

            float bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
            for (int jt = 0; jt < QkNtPerWarp; ++jt) {
                const int col0  = (nt_begin + jt) * 8 + 2 * lid;
                const float p00 = (nm0 > -CUDART_INF_F && score[jt][0] > -CUDART_INF_F)
                                      ? causal_exp_difference(score[jt][0], nm0, Log2E)
                                      : 0.0f;
                const float p01 = (nm0 > -CUDART_INF_F && score[jt][1] > -CUDART_INF_F)
                                      ? causal_exp_difference(score[jt][1], nm0, Log2E)
                                      : 0.0f;
                const float p10 = (nm1 > -CUDART_INF_F && score[jt][2] > -CUDART_INF_F)
                                      ? causal_exp_difference(score[jt][2], nm1, Log2E)
                                      : 0.0f;
                const float p11 = (nm1 > -CUDART_INF_F && score[jt][3] > -CUDART_INF_F)
                                      ? causal_exp_difference(score[jt][3], nm1, Log2E)
                                      : 0.0f;
                bl0 += p00 + p01;
                bl1 += p10 + p11;
                if constexpr (PackedV) {
                    // The swizzle preserves the low bit of each adjacent column pair.
                    store_vec(&p_sw[gid * Bc + causal_probability_swizzle<Bc>(gid, col0)],
                              __floats2half2_rn(p00, p01));
                    store_vec(&p_sw[(gid + 8) * Bc + causal_probability_swizzle<Bc>(gid + 8, col0)],
                              __floats2half2_rn(p10, p11));
                } else {
                    const int col1 = col0 + 1;
                    p_sw[gid * Bc + causal_probability_swizzle<Bc>(gid, col0)] =
                        __float2half_rn(p00);
                    p_sw[gid * Bc + causal_probability_swizzle<Bc>(gid, col1)] =
                        __float2half_rn(p01);
                    p_sw[(gid + 8) * Bc + causal_probability_swizzle<Bc>(gid + 8, col0)] =
                        __float2half_rn(p10);
                    p_sw[(gid + 8) * Bc + causal_probability_swizzle<Bc>(gid + 8, col1)] =
                        __float2half_rn(p11);
                }
            }
            bl0 = warp_sum<4>(bl0, FullMask);
            bl1 = warp_sum<4>(bl1, FullMask);
            if constexpr (QkSplit > 1) {
                if (lid == 0) {
                    qk_red_s[(QkSplit + qk_half) * Br + row0] = bl0;
                    qk_red_s[(QkSplit + qk_half) * Br + row1] = bl1;
                }
                if constexpr (!PackedV) {
                    asm volatile("bar.sync 1, %0;" ::"r"(ProducerThreads) : "memory");
                    bl0 = qk_red_s[2 * Br + row0] + qk_red_s[3 * Br + row0];
                    bl1 = qk_red_s[2 * Br + row1] + qk_red_s[3 * Br + row1];
                }
            }
            if constexpr (!PackedV) {
                l0 = l0 * alpha0 + bl0;
                l1 = l1 * alpha1 + bl1;
            }
            m0 = nm0;
            m1 = nm1;
            if (lid == 0 && qk_half == 0) {
                alpha_s[row0] = alpha0;
                alpha_s[row1] = alpha1;
            }
        } else {
            const int loader_tid = tid - ProducerThreads;
#pragma unroll 1
            for (int chunk = loader_tid; chunk < Bc * (D / 8); chunk += VLoaderThreads) {
                const int key_l = chunk / (D / 8);
                const int dc    = chunk - key_l * (D / 8);
                const int d     = dc * 8;
                const int key   = k0 + key_l;
                __half* dst     = &v_f16[key_l * D + causal_swizzle(key_l, d)];
                if constexpr (PackedV) {
                    // issue_kv_tile fills both the codes and scales of absent keys with zeros.
                    const int grp       = d >> 6;
                    const __half2 scale = __half2half2(v_scale_s[key_l * Groups + grp]);
                    const uint2 raw     = load_vec<uint2>(&v_i8[key_l * D + d]);
                    const uint2 lo      = grouped_values4(raw.x, scale);
                    const uint2 hi      = grouped_values4(raw.y, scale);
                    store_vec(dst, make_uint4(lo.x, lo.y, hi.x, hi.y));
                } else if (key >= split_start && key < key_end) {
                    const int grp     = d >> 6;
                    const float vs    = __half2float(v_scale_s[key_l * Groups + grp]);
                    const int2 raw    = load_vec<int2>(&v_i8[key_l * D + d]);
                    const auto* codes = reinterpret_cast<const std::int8_t*>(&raw);
                    int4 values;
                    values.x = pack_f16x2(static_cast<float>(codes[0]) * vs,
                                          static_cast<float>(codes[1]) * vs);
                    values.y = pack_f16x2(static_cast<float>(codes[2]) * vs,
                                          static_cast<float>(codes[3]) * vs);
                    values.z = pack_f16x2(static_cast<float>(codes[4]) * vs,
                                          static_cast<float>(codes[5]) * vs);
                    values.w = pack_f16x2(static_cast<float>(codes[6]) * vs,
                                          static_cast<float>(codes[7]) * vs);
                    store_vec(dst, values);
                } else {
                    store_vec(dst, make_int4(0, 0, 0, 0));
                }
            }
        }
        __syncthreads();

        const bool has_next = kb + 1 < key_blocks;
        if (has_next) {
            const int next_k0 = k0 + Bc;
            if ((next_k0 & kPagedKVPageMask) == 0) {
                physical_page = block_table[next_k0 >> kPagedKVPageShift];
            }
            issue_kv_tile(next_k0, physical_page);
            if constexpr (NextToL2) prefetch_kv_tile(kb + 2);
        }

        const int consumer_tile     = warp % RowTiles;
        const int consumer_slice    = warp / RowTiles;
        const int consumer_row_base = consumer_tile * 16;
        __half* p_consumer          = &p_s[consumer_row_base * Bc];
        const float alpha0          = alpha_s[consumer_row_base + gid];
        const float alpha1          = alpha_s[consumer_row_base + gid + 8];
        if constexpr (PackedV) {
            // The CTA barrier has published both sum halves and alpha.
            // Only the first warp of each row tile writes denominator statistics.
            if (warp < RowTiles) {
                const int r0 = consumer_row_base + gid, r1 = r0 + 8;
                const float bl0 = qk_red_s[2 * Br + r0] + qk_red_s[3 * Br + r0];
                const float bl1 = qk_red_s[2 * Br + r1] + qk_red_s[3 * Br + r1];
                l0              = l0 * alpha0 + bl0;
                l1              = l1 * alpha1 + bl1;
            }
        }
#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            acc[n][0] *= alpha0;
            acc[n][1] *= alpha0;
            acc[n][2] *= alpha1;
            acc[n][3] *= alpha1;
        }

        // Each n consumes K in order. With enough V to convert per thread, reuse
        // a single probability fragment across the warp's output columns.
        constexpr int Cols = PackedV ? PVNtPerWarp : 1;
#pragma unroll
        for (int first = 0; first < PVNtPerWarp; first += Cols) {
#pragma unroll
            for (int k = 0; k < PVKs; ++k) {
                unsigned pf[4];
                const int pcol = k * 16 + a_coloff;
                ldmatrix_x4(pf[0], pf[1], pf[2], pf[3],
                            smem_addr(&p_consumer[a_rowoff * Bc +
                                                  causal_probability_swizzle<Bc>(a_rowoff, pcol)]));
#pragma unroll
                for (int j = 0; j < Cols; ++j) {
                    unsigned vf[2];
                    const int n        = first + j;
                    const int global_n = consumer_slice * PVNtPerWarp + n;
                    const int vrow     = k * 16 + b_koff + b_rin;
                    const int vcol     = global_n * 8;
                    ldmatrix_x2_t(vf[0], vf[1],
                                  smem_addr(&v_f16[vrow * D + causal_swizzle(vrow, vcol)]));
                    mma_f16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], pf[0], pf[1], pf[2], pf[3],
                            vf[0], vf[1]);
                }
            }
        }
        if (has_next) { ninferno::ops::cp_wait<0>(); }
        __syncthreads();
    }

    if constexpr (Aligned) {
        // A row's split holding the last key tile: the CTA's split for a row as coarse as it.
        const int last_k0 = first_tile + max(key_blocks - 1, 0) * Bc;
        const int split0  = own0.split_of(last_k0);
        const int split1  = own1.split_of(last_k0);
        store_partials(own0.stores(split0), split0, own1.stores(split1), split1, m0, l0, m1, l1,
                       acc);
    } else {

        if (warp < RowTiles && lid == 0) {
            const int row0 = warp * 16 + gid;
            const int row1 = row0 + 8;
            if (row0 < tile_tokens * Geometry::GroupSize) {
                int q_head = 0;
                int token  = 0;
                causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
                partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                      partial_width)] = m0;
                partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                      partial_width)] = l0;
            }
            if (row1 < tile_tokens * Geometry::GroupSize) {
                int q_head = 0;
                int token  = 0;
                causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
                partial_m[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                      partial_width)] = m1;
                partial_l[causal_stat_index<Geometry>(q_head, partial_begin + token, split,
                                                      partial_width)] = l1;
            }
        }

#pragma unroll
        for (int n = 0; n < PVNtPerWarp; ++n) {
            const int consumer_tile     = warp % RowTiles;
            const int consumer_slice    = warp / RowTiles;
            const int consumer_row_base = consumer_tile * 16;
            const int d0                = (consumer_slice * PVNtPerWarp + n) * 8 + 2 * lid;
            const int row0              = consumer_row_base + gid;
            const int row1              = row0 + 8;
            if (row0 < tile_tokens * Geometry::GroupSize) {
                int q_head = 0;
                int token  = 0;
                causal_row_to_qt<Geometry>(row0, kv_head, q_head, token);
                const std::int64_t dst = causal_partial_index<Geometry>(
                    q_head, d0, partial_begin + token, split, partial_width);
                causal_store_partial_pair(&partial_acc[dst], acc[n][0], acc[n][1]);
            }
            if (row1 < tile_tokens * Geometry::GroupSize) {
                int q_head = 0;
                int token  = 0;
                causal_row_to_qt<Geometry>(row1, kv_head, q_head, token);
                const std::int64_t dst = causal_partial_index<Geometry>(
                    q_head, d0, partial_begin + token, split, partial_width);
                causal_store_partial_pair(&partial_acc[dst], acc[n][2], acc[n][3]);
            }
        }
    }
}

} // namespace ninferno::ops::detail
