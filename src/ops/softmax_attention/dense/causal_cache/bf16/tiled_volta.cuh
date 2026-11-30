#pragma once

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
// exp2) and runs both products on Volta's mma.m8n8k4 (f16 operands, FP32 accumulation):
//   S = Q K^T, .row.col: a warp's 16 rows x 32 keys as eight 8 x 8 tiles, two a quad-pair q (rows
//     8 (q & 1) .. + 7, key blocks 2 (q >> 1) and 2 (q >> 1) + 1). A lane of the quad-pair holds
//     query row f and key f of its tiles (f = lane % 4, + 4 for the high lanes), four K positions
//     a product, read straight from shared memory.
//   O += P V, .row.row: P rounded to f16 through shared memory (as the tiled kernel rounds it into
//     its A fragments); the warp's 16 x 256 output as 64 tiles, sixteen a quad-pair (rows 8 (q & 1)
//     .. + 7, dimension blocks 16 (q >> 1) .. + 15), 128 FP32 accumulators a lane.
// Q and K are staged as BF16 and converted to f16 in shared memory once (the operands Turing's
// tiled kernel multiplies, tile_io.cuh); V is FP16 in the cache. A row's scores sit on the lanes
// ^2 (the other four columns of a tile) and ^8 (the other quad-pair's key blocks): the row maximum
// and the deferred row sum reduce over those two.
inline constexpr int kBf16KvVoltaTiledRows    = 64; // query rows a CTA: four warps of 16
inline constexpr int kBf16KvVoltaTiledKeys    = 32; // keys a step
inline constexpr int kBf16KvVoltaTiledThreads = 128;
inline constexpr int kBf16KvVoltaTiledPStride = 44; // halves a P row: 88 bytes, 8-byte aligned;
// rows r and r + 8 sit 704 bytes apart (64 mod 128): the two row blocks read other banks (#1278)
// The Q and K tiles' rows r and r + 8 still sit 0 mod 128 bytes apart (the shared swizzle XORs
// three bits): their two row blocks share banks (2-way), as V's two key pairs do; the loads are
// also not overlapped with the MMAs (one stage). Both are the next steps (#1278).

template <class G>
inline constexpr int bf16_kv_volta_tiled_shared_bytes =
    (kBf16KvVoltaTiledRows + 2 * kBf16KvVoltaTiledKeys) * G::kHeadDim * 2 +
    kBf16KvVoltaTiledRows * kBf16KvVoltaTiledPStride * 2;

// The staging helper's view of the step (bf16_kv_stage_tile reads kKeyRows and kThreads).
struct Bf16KvVoltaTiledStage {
    static constexpr int kKeyRows = kBf16KvVoltaTiledKeys;
    static constexpr int kThreads = kBf16KvVoltaTiledThreads;
};

template <int Elements>
__device__ __forceinline__ void bf16_volta_tile_to_f16(void* tile, int tid) {
    static_assert(Elements % 8 == 0);
    uint4* vectors = reinterpret_cast<uint4*>(tile);
#pragma unroll 4
    for (int i = tid; i < Elements / 8; i += kBf16KvVoltaTiledThreads) {
        uint4 v    = vectors[i];
        v.x        = bf16x2_to_f16x2(v.x);
        v.y        = bf16x2_to_f16x2(v.y);
        v.z        = bf16x2_to_f16x2(v.z);
        v.w        = bf16x2_to_f16x2(v.w);
        vectors[i] = v;
    }
}

// Four halves of a swizzled [rows, D] tile: row `row`, columns col .. col + 3 (col % 4 == 0).
template <int D>
__device__ __forceinline__ uint2 bf16_volta_load4(const __half* tile, int row, int col) {
    return *reinterpret_cast<const uint2*>(tile + row * D + causal_swizzle(row, col));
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
    constexpr int DTiles  = D / 8 / 2; // output dimension blocks a quad-pair: 16
    static_assert(D == 256 && Bc % 8 == 0 && kPagedKVPageSize % Bc == 0);
    using Stage = Bf16KvVoltaTiledStage;

    extern __shared__ __align__(16) __half volta_smem[];
    __half* q_s = volta_smem;   // [Br, D] swizzled, f16 after the conversion
    __half* k_s = q_s + Br * D; // [Bc, D] swizzled, f16 after the conversion
    __half* v_s = k_s + Bc * D; // [Bc, D] swizzled
    __half* p_s = v_s + Bc * D; // [Br, PS]: a warp's 16 rows of P

    const int q_block = static_cast<int>(blockIdx.x);
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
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
    const int warp_row0 = warp * 16;
    const int row_block = qp & 1;  // the quad-pair's 8 rows of the warp's 16
    const int key_pair  = qp >> 1; // its key blocks 2 key_pair, + 1 of the step's four
    // The accumulator rows of this lane in its quad-pair's tiles: ra (i & 2 == 0) and ra + 2.
    const int ra = (lane & 1) + (hi << 2);

    // Stage Q once (BF16), then convert it in place.
    {
        constexpr int VecPerRow          = D / 8;
        constexpr int QRowStride         = D * Geometry::QHeads;
        const __nv_bfloat16* q_block_src = q + causal_q_index<Geometry>(q_head, 0, q0);
        __nv_bfloat16* q_b               = reinterpret_cast<__nv_bfloat16*>(q_s);
#    pragma unroll 4
        for (int chunk = tid; chunk < Br * VecPerRow; chunk += Threads) {
            const int row    = chunk / VecPerRow;
            const int d      = (chunk % VecPerRow) * 8;
            __nv_bfloat16* p = &q_b[row * D + causal_swizzle(row, d)];
            if (q0 + row < tokens) {
                cp_async<16, Cache::cg>(p, &q_block_src[row * QRowStride + d]);
            } else {
                store_vec(p, make_int4(0, 0, 0, 0));
            }
        }
        ninferno::ops::cp_commit();
        ninferno::ops::cp_wait<0>();
        __syncthreads();
        bf16_volta_tile_to_f16<Br * D>(q_s, tid);
    }

    float acc[DTiles][8];
#    pragma unroll
    for (int t = 0; t < DTiles; ++t) {
#    pragma unroll
        for (int i = 0; i < 8; ++i) { acc[t][i] = 0.0f; }
    }
    Bf16KvSoftmaxRow state0, state1; // rows ra and ra + 2 of the quad-pair's block

    const int tile_rows     = min(Br, tokens - q0);
    const int max_query_abs = base_pos + q0 + tile_rows - 1;
    const int n_block_max   = (max_query_abs / Bc) + 1;
    const float scale_l2    = scale * kLog2E;

    // This lane's two rows (absolute query positions; -1 past the valid tokens).
    const int lrow0 = warp_row0 + row_block * 8 + ra;
    const int lrow1 = lrow0 + 2;
    const int qabs0 = (q0 + lrow0 < tokens) ? base_pos + q0 + lrow0 : -1;
    const int qabs1 = (q0 + lrow1 < tokens) ? base_pos + q0 + lrow1 : -1;

    const __half* p_row = p_s + (warp_row0 + row_block * 8 + f) * PS; // this lane's A row of P

    const auto step = [&]<bool FullTile>(int kb) {
        const int k0   = kb * Bc;
        const int page = block_table[k0 >> kPagedKVPageShift];
        __syncthreads(); // the previous step's K / V reads are done (and Q's conversion)
        bf16_kv_stage_tile<Geometry, Stage>(reinterpret_cast<__nv_bfloat16*>(k_s), cache_k, kv_head,
                                            k0, max_query_abs, page, tid);
        bf16_kv_stage_tile<Geometry, Stage>(v_s, cache_v, kv_head, k0, max_query_abs, page, tid);
        ninferno::ops::cp_commit();
        ninferno::ops::cp_wait<0>();
        __syncthreads();
        bf16_volta_tile_to_f16<Bc * D>(k_s, tid);
        __syncthreads();

        // S = Q K^T: two 8 x 8 tiles a quad-pair, eight K positions a load.
        float score[2][8];
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
#    pragma unroll
            for (int i = 0; i < 8; ++i) { score[j][i] = 0.0f; }
        }
        const int q_row  = warp_row0 + row_block * 8 + f;
        const int k_row0 = (2 * key_pair) * 8 + f;
        const int k_row1 = k_row0 + 8;
#    pragma unroll 8
        for (int d = 0; d < D; d += 4) {
            const uint2 a  = bf16_volta_load4<D>(q_s, q_row, d);
            const uint2 b0 = bf16_volta_load4<D>(k_s, k_row0, d);
            const uint2 b1 = bf16_volta_load4<D>(k_s, k_row1, d);
            mma_m8n8k4_f16(score[0], a.x, a.y, b0.x, b0.y);
            mma_m8n8k4_f16(score[1], a.x, a.y, b1.x, b1.y);
        }

        // The causal mask, then each row's maximum over its 32 keys (lanes ^2 and ^8).
        float bm0 = -CUDART_INF_F, bm1 = -CUDART_INF_F;
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
#    pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int key = k0 + (2 * key_pair + j) * 8 + (i & 4) + (lane & 2) + (i & 1);
                if constexpr (!FullTile) {
                    const int qabs = (i & 2) ? qabs1 : qabs0;
                    if (key > qabs) score[j][i] = -CUDART_INF_F;
                }
                if (i & 2) {
                    bm1 = fmaxf(bm1, score[j][i]);
                } else {
                    bm0 = fmaxf(bm0, score[j][i]);
                }
            }
        }
        bm0                = fmaxf(bm0, __shfl_xor_sync(0xffffffffU, bm0, 2));
        bm0                = fmaxf(bm0, __shfl_xor_sync(0xffffffffU, bm0, 8));
        bm1                = fmaxf(bm1, __shfl_xor_sync(0xffffffffU, bm1, 2));
        bm1                = fmaxf(bm1, __shfl_xor_sync(0xffffffffU, bm1, 8));
        const float alpha0 = state0.update<!FullTile>(bm0, scale_l2);
        const float alpha1 = state1.update<!FullTile>(bm1, scale_l2);
        const float sm0    = state0.scaled_maximum;
        const float sm1    = state1.scaled_maximum;

        // P = exp2(S - m) as f16 into the warp's rows of p_s; the lane's partial row sums.
        float bl0 = 0.0f, bl1 = 0.0f;
#    pragma unroll
        for (int j = 0; j < 2; ++j) {
#    pragma unroll
            for (int i = 0; i < 8; i += 2) {
                const float m  = (i & 2) ? sm1 : sm0;
                const float s0 = score[j][i];
                const float s1 = score[j][i + 1];
                const float p0 = (FullTile || s0 > -CUDART_INF_F)
                                     ? exp2_approx(__fmaf_rn(s0, scale_l2, -m))
                                     : 0.0f;
                const float p1 = (FullTile || s1 > -CUDART_INF_F)
                                     ? exp2_approx(__fmaf_rn(s1, scale_l2, -m))
                                     : 0.0f;
                if (i & 2) {
                    bl1 += p0 + p1;
                } else {
                    bl0 += p0 + p1;
                }
                const int row = warp_row0 + row_block * 8 + ra + (i & 2);
                const int col = (2 * key_pair + j) * 8 + (i & 4) + (lane & 2);
                *reinterpret_cast<unsigned*>(p_s + row * PS + col) = pack_f16x2(p0, p1);
            }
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
            const uint2 a  = *reinterpret_cast<const uint2*>(p_row + kk);
            const int vrow = kk + (lane & 3);
#    pragma unroll
            for (int t = 0; t < DTiles; ++t) {
                const int col = (key_pair * DTiles + t) * 8 + 4 * hi;
                const uint2 b = bf16_volta_load4<D>(v_s, vrow, col);
                mma_m8n8k4_f16_row_b(acc[t], a.x, a.y, b.x, b.y);
            }
        }
        __syncwarp(); // P is read before the next step writes it
    };
    const int full_blocks = q0 + Br <= tokens ? min(n_block_max, (base_pos + q0 + 1) / Bc) : 0;
    for (int kb = 0; kb < full_blocks; ++kb) step.template operator()<true>(kb);
    for (int kb = full_blocks; kb < n_block_max; ++kb) step.template operator()<false>(kb);

    // The deferred row sums over the lanes holding each row (^2, ^8).
    state0.sum += __shfl_xor_sync(0xffffffffU, state0.sum, 2);
    state0.sum += __shfl_xor_sync(0xffffffffU, state0.sum, 8);
    state1.sum += __shfl_xor_sync(0xffffffffU, state1.sum, 2);
    state1.sum += __shfl_xor_sync(0xffffffffU, state1.sum, 8);

#    pragma unroll
    for (int t = 0; t < DTiles; ++t) {
#    pragma unroll
        for (int i = 0; i < 8; i += 2) {
            const int token = q0 + warp_row0 + row_block * 8 + ra + (i & 2);
            if (token >= tokens) continue;
            const int d                 = (key_pair * DTiles + t) * 8 + (i & 4) + (lane & 2);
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
