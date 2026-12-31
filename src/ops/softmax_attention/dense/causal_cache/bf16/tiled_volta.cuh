#pragma once

#include "ops/softmax_attention/common/fp16_rows.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/epilogue.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/tile_io.cuh"
#include <math_constants.h>

namespace ninferno::ops::detail {

// NINFERNO-SPECIAL(arch:sm70): Volta's prefill attention over a BF16 cache (#1255). sm_70 has none
// of the m16n8k16 shapes the tiled kernel (tiled_mma.cuh) issues: there each of its products ran as
// FP32 FMAs over warp shuffles (ops/common/mma.cuh), ~2.9 TFLOPS on the GV100 (61 % of a 21K-token
// Qwen3.5-9B prefill). This kernel keeps the tiled kernel's partition (one CTA a 64-row query tile
// and a query head, bottom-right causal alignment, the online softmax with the scale folded into
// exp2) and runs both products on Volta's mma.m8n8k4 (f16 operands, FP32 accumulation). Eight
// warps, two a scheduler, take eight query rows each:
//   S = Q K^T, .row.col: the warp's 8 rows x 32 keys as four 8 x 8 tiles, one a quad-pair. A lane
//     of quad-pair qp holds query row f and key 8 qp + f (f = lane % 4, + 4 for the high lanes),
//     four K positions a product, read straight from shared memory.
//   O += P V, .row.row: P rounded to f16 through shared memory (as the tiled kernel rounds it into
//     its A fragments); the warp's 8 x 256 output as 32 tiles, eight a quad-pair (dimensions 64 qp
//     .. + 63), 64 FP32 accumulators a lane.
// Q and K become f16 on their way into shared memory (the operands Turing's tiled kernel
// multiplies, tile_io.cuh); V is FP16 in the cache. A row's scores sit on the lanes ^2 (the other
// four columns of a tile), ^4 and ^8 (the other quad-pairs' keys): the row maximum and the deferred
// row sum reduce over those three.
//
// Volta has no copy to shared memory that runs beside the work (DECISIONS 361). So every warp reads
// its chunks of the next step's K and V into registers before it works on the step in hand, and
// stores them once all warps are done with it. The rows lie further apart than they are long, so
// that no two lanes of a read meet in a bank, beyond the two passes that 32 lanes of 8 bytes take,
// and every address is the lane's own plus a constant.
inline constexpr int kBf16KvVoltaTiledRows    = 64; // query rows a CTA: eight warps of 8
inline constexpr int kBf16KvVoltaTiledKeys    = 32; // keys a step
inline constexpr int kBf16KvVoltaTiledThreads = 256;
// Halves from a row to the next: Q and K 8 bytes past their length, P 8 past its 64 bytes; V 16
// past its length and the 64 that its columns move by at each quad-pair's block of 64.
inline constexpr int kBf16KvVoltaTiledPStride = kBf16KvVoltaTiledKeys + 4;
template <int D>
inline constexpr int kBf16KvVoltaTiledStride = D + 4;
template <int D>
inline constexpr int kBf16KvVoltaTiledVStride = D + 32 * (D / 64 - 1) + 8;

template <class G>
inline constexpr int bf16_kv_volta_tiled_shared_bytes =
    2 * ((kBf16KvVoltaTiledRows + kBf16KvVoltaTiledKeys) * kBf16KvVoltaTiledStride<G::kHeadDim> +
         kBf16KvVoltaTiledKeys * kBf16KvVoltaTiledVStride<G::kHeadDim> +
         kBf16KvVoltaTiledRows * kBf16KvVoltaTiledPStride);

// Eight values of a Q or K row, BF16 in, at `col` of a row that begins at 8 bytes.
__device__ __forceinline__ void bf16_volta_store8(__half* row, int col, uint4 v) {
    store_vec(row + col, make_uint2(bf16x2_to_f16x2_rz(v.x), bf16x2_to_f16x2_rz(v.y)));
    store_vec(row + col + 4, make_uint2(bf16x2_to_f16x2_rz(v.z), bf16x2_to_f16x2_rz(v.w)));
}

template <typename Geometry, typename Metadata>
__launch_bounds__(kBf16KvVoltaTiledThreads, 1) __global__
    void bf16_kv_tiled_volta_kernel(const __nv_bfloat16* __restrict__ q,
                                    const __nv_bfloat16* __restrict__ cache_k,
                                    const __half* __restrict__ cache_v, Metadata metadata,
                                    const std::int32_t* __restrict__ positions, float scale,
                                    __nv_bfloat16* __restrict__ out, std::int32_t width) {
#if NINFERNO_HMMA884
    constexpr int D       = Geometry::kHeadDim;
    constexpr int Br      = kBf16KvVoltaTiledRows;
    constexpr int Bc      = kBf16KvVoltaTiledKeys;
    constexpr int Threads = kBf16KvVoltaTiledThreads;
    constexpr int PS      = kBf16KvVoltaTiledPStride;
    constexpr int Row     = kBf16KvVoltaTiledStride<D>;
    constexpr int VRow    = kBf16KvVoltaTiledVStride<D>;
    constexpr int DTiles  = D / 32;               // output dimension blocks a quad-pair: 8
    constexpr int Chunks  = Bc * D / 8 / Threads; // 16-byte chunks of a K or V step a thread moves
    static_assert(D == 256 && Bc == 32 && kPagedKVPageSize % Bc == 0 && VRow % 8 == 0);

    extern __shared__ __align__(16) __half volta_smem[];
    __half* q_s = volta_smem;      // [Br, Row]
    __half* k_s = q_s + Br * Row;  // [Bc, Row]
    __half* v_s = k_s + Bc * Row;  // [Bc, VRow]
    __half* p_s = v_s + Bc * VRow; // [Br, PS]: a warp's 8 rows of P

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const int q0      = q_block * Br;
    const int kv_head = q_head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);

    if (q_head >= Geometry::QHeads || q0 >= width) { return; }
    if (q0 >= tokens) {
        causal_zero_rows<Geometry>(out, q_head, q0, min(q0 + Br, width), tid, Threads);
        return;
    }
    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();

    // The quad-pair's fragments: lane f of quad-pair qp (PTX ISA, mma.m8n8k4).
    const int qp        = (lane >> 2) & 3;
    const int f         = (lane & 3) + ((lane >> 4) << 2);
    const int hi        = lane >> 4;
    const int warp_row0 = (tid >> 5) * 8;
    // The accumulator rows of this lane in its quad-pair's tiles: ra (i & 2 == 0) and ra + 2.
    const int ra = (lane & 1) + (hi << 2);

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = base_pos + q0 + tile_rows - 1;
    const int n_block_max   = (max_query_abs / Bc) + 1;
    const float scale_l2    = scale * kLog2E;

    // This thread's chunks of one step's K and V, zero past the last key a row may see. ask() reads
    // them, land() puts them where the step reads them.
    uint4 next_k[Chunks], next_v[Chunks];
    int page       = 0;
    const auto ask = [&](int kb) {
        const int k0 = kb * Bc;
        if (kb == 0 || (k0 & kPagedKVPageMask) == 0) {
            page = block_table[k0 >> kPagedKVPageShift];
        }
        const std::int64_t origin =
            paged_kv_element_offset<D, Geometry::KVHeads>(page, kv_head, k0 & kPagedKVPageMask, 0);
#    pragma unroll
        for (int i = 0; i < Chunks; ++i) {
            const int chunk = tid + i * Threads;
            const bool live = k0 + chunk / (D / 8) <= max_query_abs;
            next_k[i] = live ? __ldcg(reinterpret_cast<const uint4*>(cache_k + origin) + chunk)
                             : make_uint4(0, 0, 0, 0);
            next_v[i] = live ? __ldcg(reinterpret_cast<const uint4*>(cache_v + origin) + chunk)
                             : make_uint4(0, 0, 0, 0);
        }
    };
    const auto land = [&] {
#    pragma unroll
        for (int i = 0; i < Chunks; ++i) {
            const int chunk = tid + i * Threads;
            const int row   = chunk / (D / 8);
            const int col   = (chunk % (D / 8)) * 8;
            bf16_volta_store8(k_s + row * Row, col, next_k[i]);
            store_vec(v_s + row * VRow + col + 32 * (col / 64), next_v[i]);
        }
    };
    ask(0);
    {
        constexpr int VecPerRow          = D / 8;
        constexpr int QRowStride         = D * Geometry::QHeads;
        const __nv_bfloat16* q_block_src = q + causal_q_index<Geometry>(q_head, 0, q0);
#    pragma unroll 4
        for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
            const int row = chunk / VecPerRow;
            const int col = (chunk % VecPerRow) * 8;
            bf16_volta_store8(q_s + row * Row, col,
                              q0 + row < tokens ? *reinterpret_cast<const uint4*>(
                                                      &q_block_src[row * QRowStride + col])
                                                : make_uint4(0, 0, 0, 0));
        }
    }

    float acc[DTiles][8];
#    pragma unroll
    for (int t = 0; t < DTiles; ++t) {
#    pragma unroll
        for (int i = 0; i < 8; ++i) { acc[t][i] = 0.0f; }
    }
    Bf16KvSoftmaxRow state0, state1; // rows ra and ra + 2 of the warp's 8

    // This lane's two rows (absolute query positions; -1 past the valid tokens).
    const int lrow0 = warp_row0 + ra;
    const int lrow1 = lrow0 + 2;
    const int qabs0 = (q0 + lrow0 < tokens) ? base_pos + q0 + lrow0 : -1;
    const int qabs1 = (q0 + lrow1 < tokens) ? base_pos + q0 + lrow1 : -1;

    const __half* q_row = q_s + (warp_row0 + f) * Row;                // this lane's A row of S
    const __half* k_row = k_s + (8 * qp + f) * Row;                   // its key
    const __half* p_row = p_s + (warp_row0 + f) * PS;                 // its A row of P
    const __half* v_col = v_s + (lane & 3) * VRow + qp * 96 + 4 * hi; // its first key's dimensions

    const auto step = [&]<bool FullTile>(int kb) {
        const int k0 = kb * Bc;
        __syncthreads(); // the previous step's K / V reads are done
        land();
        __syncthreads();
        if (kb + 1 < n_block_max) { ask(kb + 1); }

        // S = Q K^T: one 8 x 8 tile a quad-pair.
        float score[8];
#    pragma unroll
        for (int i = 0; i < 8; ++i) { score[i] = 0.0f; }
#    pragma unroll
        for (int d = 0; d < D; d += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(q_row + d);
            const uint2 b = *reinterpret_cast<const uint2*>(k_row + d);
            mma_m8n8k4_f16(score, a.x, a.y, b.x, b.y);
        }

        // The causal mask, then each row's maximum over its 32 keys (lanes ^2, ^4 and ^8).
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#    pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int key = k0 + qp * 8 + (i & 4) + (lane & 2) + (i & 1);
            if constexpr (!FullTile) {
                const int qabs = (i & 2) ? qabs1 : qabs0;
                if (key > qabs) score[i] = -CUDART_INF_F;
            }
            if (i & 2) {
                bm1 = fmaxf(bm1, score[i]);
            } else {
                bm0 = fmaxf(bm0, score[i]);
            }
        }
#    pragma unroll
        for (int other = 2; other <= 8; other *= 2) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffU, bm0, other));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffU, bm1, other));
        }
        const float alpha0 = state0.update<!FullTile>(bm0, scale_l2);
        const float alpha1 = state1.update<!FullTile>(bm1, scale_l2);
        const float sm0    = state0.scaled_maximum;
        const float sm1    = state1.scaled_maximum;

        // P = exp2(S - m) as f16 into the warp's rows of p_s; the lane's partial row sums.
        float bl0 = 0.0f, bl1 = 0.0f;
#    pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const float m  = (i & 2) ? sm1 : sm0;
            const float s0 = score[i];
            const float s1 = score[i + 1];
            const float p0 =
                (FullTile || s0 > -CUDART_INF_F) ? exp2_approx(__fmaf_rn(s0, scale_l2, -m)) : 0.0f;
            const float p1 =
                (FullTile || s1 > -CUDART_INF_F) ? exp2_approx(__fmaf_rn(s1, scale_l2, -m)) : 0.0f;
            if (i & 2) {
                bl1 += p0 + p1;
            } else {
                bl0 += p0 + p1;
            }
            const int row                                      = warp_row0 + ra + (i & 2);
            const int col                                      = qp * 8 + (i & 4) + (lane & 2);
            *reinterpret_cast<unsigned*>(p_s + row * PS + col) = pack_f16x2(p0, p1);
        }
        state0.accumulate(alpha0, bl0);
        state1.accumulate(alpha1, bl1);
#    pragma unroll
        for (int t = 0; t < DTiles; ++t) {
#    pragma unroll
            for (int i = 0; i < 8; ++i) { acc[t][i] *= (i & 2) ? alpha1 : alpha0; }
        }
        __syncwarp();

        // O += P V: four keys a product; B row (lane & 3) of the four, columns 4 hi .. + 3.
#    pragma unroll
        for (int kk = 0; kk < Bc; kk += 4) {
            const uint2 a = *reinterpret_cast<const uint2*>(p_row + kk);
#    pragma unroll
            for (int t = 0; t < DTiles; ++t) {
                const uint2 b = *reinterpret_cast<const uint2*>(v_col + kk * VRow + t * 8);
                mma_m8n8k4_f16_row_b(acc[t], a.x, a.y, b.x, b.y);
            }
        }
        __syncwarp(); // P is read before the next step writes it
    };
    const int full_blocks = q0 + Br <= tokens ? min(n_block_max, (base_pos + q0 + 1) / Bc) : 0;
    for (int kb = 0; kb < full_blocks; ++kb) step.template operator()<true>(kb);
    for (int kb = full_blocks; kb < n_block_max; ++kb) step.template operator()<false>(kb);

    // The deferred row sums over the lanes holding each row (^2, ^4, ^8).
#    pragma unroll
    for (int other = 2; other <= 8; other *= 2) {
        state0.sum += __shfl_xor_sync(0xffffffffU, state0.sum, other);
        state1.sum += __shfl_xor_sync(0xffffffffU, state1.sum, other);
    }

#    pragma unroll
    for (int t = 0; t < DTiles; ++t) {
#    pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int token = q0 + warp_row0 + ra + (i & 2);
            if (token >= tokens) continue;
            const int d                 = (qp * DTiles + t) * 8 + (i & 4) + (lane & 2);
            const Bf16KvSoftmaxRow& row = (i & 2) ? state1 : state0;
            bf16_kv_store_pair<Geometry, false>({}, out, q_head, token, d, width, 0, acc[t][i],
                                                acc[t][i + 1], row.scaled_maximum, row.sum);
        }
    }
    causal_zero_rows<Geometry>(out, q_head, tokens, min(q0 + Br, width), tid, Threads);
#else
    __trap();
#endif
}

} // namespace ninferno::ops::detail
