#pragma once

// INT8-cache causal prompt attention for wide prefill calls (Int8KvFamily::Tiled), after the fast
// prompt kernel of ninfer-all (Ian Ranson, Apache-2.0, extended there by the fork's authors; see
// NOTICE).
//
//   * Each warp owns 16 query rows of one head for the whole key sweep (eight warps per CTA, or
//     four for launches too narrow to fill every SM with 128-row CTAs), so scores, probabilities
//     and the D256 output accumulator stay in registers and no warp waits for another between QK
//     and PV. The only CTA barrier publishes a key tile.
//   * Q is rotated and G64-encoded as int8_kv_tiled_mma_kernel does; QK runs m16n8k32.s8 with the
//     group scales applied in FP32.
//   * K and V codes are double-buffered raw INT8 pages (one 64-key page per tile), the next page's
//     copy overlapping this tile's math. V is decoded in registers: an ldmatrix.trans b16 lane
//     holds two keys of two adjacent dimensions, one FP16 B fragment for an even and an odd n8
//     tile; each code widens exactly and takes its FP16 group scale once.
//   * PV runs FP16 MMA with FP16 accumulation over a tile's 64 keys, promoted into the FP32
//     accumulator once per tile, as the tiled kernel does. Where a tile's largest V scale could
//     take a partial past the FP16 range, its scales are divided by an exact power of two in shared
//     memory and the accumulator is kept in units of it.
//   * CTAs issue longest-first, so a causal prompt's heaviest row blocks do not form the tail.
//   * A row's keys run in blocks of 2048 (Int8PromptCuts), each from an empty state, and the blocks
//     fold in order (Int8PromptFold). A row's bytes then do not depend on the call's width or on
//     how many CTAs share its keys: a sweep's CTA takes its rows over every block in turn and folds
//     each into their state in the workspace, a parallel launch's CTAs take a block each and
//     int8_prompt_block_merge_kernel folds what they leave.

#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_operands.h"
#include "ops/softmax_attention/common/key_block_mask.h"
#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_layout.h"
#include "ops/softmax_attention/dense/causal_cache/int8/tile_io.cuh"

#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include <math_constants.h>

#include <cstdint>

namespace ninferno::ops::detail {

inline constexpr int kInt8PromptFastBc        = 64;
inline constexpr int kInt8PromptFastD         = 256;
inline constexpr int kInt8PromptFastGroups    = kInt8PromptFastD / kKVCacheInt8Group;
inline constexpr int kInt8PromptFastTileBytes = kInt8PromptFastBc * kInt8PromptFastD;
inline constexpr int kInt8PromptFastScaleBytes =
    kInt8PromptFastBc * kInt8PromptFastGroups * static_cast<int>(sizeof(__half));
// One stage: K codes, V codes, then the G64 key scales and value scales.
inline constexpr int kInt8PromptFastStageBytes =
    2 * kInt8PromptFastTileBytes + 2 * kInt8PromptFastScaleBytes;

// A sweep's CTA holds two stages and fills an SM; a parallel one, four warps and one stage, half.
template <int Warps, bool Parallel = false>
struct Int8PromptFastShape {
    static_assert(Warps == 4 || (Warps == 8 && !Parallel));
    static constexpr int kThreads     = Warps * 32;
    static constexpr int kQueryRows   = Warps * 16;
    static constexpr int kQBytes      = kQueryRows * kInt8PromptFastD;
    static constexpr int kStages      = Parallel ? 1 : 2;
    static constexpr int kSharedBytes = kQBytes + kStages * kInt8PromptFastStageBytes;
};

// A 64-key FP16 partial is bounded by 64 * 127 * max_scale (every probability is at most one);
// a scale at or below 8 keeps it, with rounding slack, under 65504.
inline constexpr float kInt8PromptFastF16PartialScaleLimit = 8.0f;
// The rescale that brings the largest finite FP16 scale (65504) under the limit. An infinite V
// scale (a V value past 127 * 65504, or an infinite one) takes it too and leaves the tile's
// partials non-finite, as exact attention's are, instead of rescaling forever (the kernel never
// retired and the device stayed busy; iamwavecut/ninfer-all#137).
inline constexpr int kInt8PromptFastF16PartialMaxShift = 13;
static_assert(65504.0f / (1 << kInt8PromptFastF16PartialMaxShift) <=
                  kInt8PromptFastF16PartialScaleLimit &&
              65504.0f / (1 << (kInt8PromptFastF16PartialMaxShift - 1)) >
                  kInt8PromptFastF16PartialScaleLimit);

static_assert(kInt8PromptFastBc == kPagedKVPageSize);
static_assert(kInt8PromptFastGroups == 4);
static_assert(Int8PromptFastShape<8>::kSharedBytes == 100352);
// Two parallel CTAs an SM of 100 KiB, 1 KiB of each reserved.
static_assert(2 * (Int8PromptFastShape<4, true>::kSharedBytes + 1024) == 100 * 1024);

// How a launch takes its rows' blocks.
struct Int8PromptBlocks {
    Int8PromptCuts cuts = kInt8PromptCuts;
    uint4* state = nullptr; // a sweep's rows between two blocks (kInt8PromptStateVectors a lane)
    // A parallel launch's blocks, from `first` on: [256, heads, width, blocks]; none where the call
    // has one block, whose rows its CTAs write.
    CausalPartialView partial{};
    std::int32_t first = 0;
};

// exp2(previous * scale - scaled_maximum) as causal_rescale, flushed to zero: a weight under 2^-126
// is nothing to a row, and keeping it takes three more instructions an exponential.
__device__ __forceinline__ float int8_prompt_rescale(float previous, float scaled_maximum,
                                                     float scale) {
    return exp2_approx_ftz(__fmul_rn(previous, scale) - scaled_maximum);
}

// A row's blocks fold in order, the state of those before and the next both rescaled to the larger
// maximum. The state's values are means under the row's probabilities, in units of 2^7: between two
// folds they are FP16 (three bits more than the output's BF16), half the bytes of a sum, and a mean
// of INT8 codes of the largest FP16 scale is finite there.
inline constexpr float kInt8PromptStateUnit = 128.0f;

struct Int8PromptFold {
    float maximum;
    float sum;
    float state_scale;
    float block_scale;

    // The state's value and the block's sum of one dimension: the next state's value.
    __device__ __forceinline__ float operator()(float state, float block) const {
        return __fmaf_rn(state, state_scale, __fmul_rn(block, block_scale));
    }
};

// The first block's state: a maximum of -infinity, a sum and values of zero.
__device__ __forceinline__ Int8PromptFold int8_prompt_fold(float state_maximum, float state_sum,
                                                           float block_maximum, float block_sum,
                                                           float scale) {
    const bool first    = state_maximum == -CUDART_INF_F;
    const float maximum = fmaxf(state_maximum, block_maximum);
    const float scaled  = __fmul_rn(maximum, scale);
    const float kept =
        first ? 0.0f : __fmul_rn(state_sum, int8_prompt_rescale(state_maximum, scaled, scale));
    const float taken   = first ? 1.0f : int8_prompt_rescale(block_maximum, scaled, scale);
    const float sum     = __fmaf_rn(block_sum, taken, kept);
    const float inverse = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
    return {maximum, sum, __fmul_rn(kept, inverse),
            __fmul_rn(taken, inverse) * (1.0f / kInt8PromptStateUnit)};
}

// One ldmatrix.trans b16 lane of an INT8 [key][d] tile holds {V[k][d], V[k][d+1], V[k+1][d],
// V[k+1][d+1]}. Returns the FP16 B-fragment halves {V[k][d], V[k+1][d]} and {V[k][d+1],
// V[k+1][d+1]}, each code widened exactly and multiplied once by its key's group scale.
__device__ __forceinline__ void int8_prompt_fast_decode_v_pair(unsigned codes, unsigned scales,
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

// The cache addressing of a parallel launch, one instance for every kind of call.
struct Int8PromptMetadata {
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    std::int32_t table_stride;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const {
        return valid_columns ? max(0, min(valid_columns[0], width)) : width;
    }

    __device__ __forceinline__ const std::int32_t* block_table() const {
        return tables + (table_rows ? static_cast<std::int64_t>(table_rows[0]) * table_stride : 0);
    }
};

// The rows of a thread's warp and where their output goes.
template <typename Geometry, bool Parallel>
struct Int8PromptRows {
    int tid;
    int head;      // a sweep's query head; parallel: the KV head's first
    int first;     // the warp's first row: of its head (a sweep), of the KV head's pairs (parallel)
    int store_end; // one past the last token the warp's CTA writes

    __device__ __forceinline__ int token(int row) const {
        return Parallel ? (first + row) / Geometry::GroupSize : first + row;
    }

    __device__ __forceinline__ int query_head(int row) const {
        return Parallel ? head + (first + row) % Geometry::GroupSize : head;
    }
};

// A sweep (Parallel false) takes its rows over every block in turn. Parallel: a CTA takes one block
// of a KV head's rows, (token, query head) pairs side by side, 16 a warp, so that a call of a few
// tokens still fills the warps that wait on the same key tile.
// KeyMask: key_mask (Qwen4 QSA's selection, rows = the call's columns) restricts every row's keys
// further; a warp skips a tile none of its rows admits. Its keys run as one block.
template <typename Geometry, typename Metadata, int Warps, bool KeyMask = false,
          bool Parallel = false>
__global__ __launch_bounds__(
    Int8PromptFastShape<Warps, Parallel>::kThreads,
    Parallel ? 2 : 1) void int8_kv_prompt_fast_kernel(const __nv_bfloat16* __restrict__ q,
                                                      const std::int8_t* __restrict__ cache_k,
                                                      const std::int8_t* __restrict__ cache_v,
                                                      const __half* __restrict__ cache_k_scale,
                                                      const __half* __restrict__ cache_v_scale,
                                                      Metadata metadata,
                                                      const std::int32_t* __restrict__ positions,
                                                      float scale, __nv_bfloat16* __restrict__ out,
                                                      std::int32_t width, std::int32_t narrow_slots,
                                                      Int8PromptBlocks blocks,
                                                      CausalKeyBlockMask key_mask = {}) {
    constexpr int D             = kInt8PromptFastD;
    constexpr int DB16          = D / 2;
    using Shape                 = Int8PromptFastShape<Warps, Parallel>;
    constexpr int Threads       = Shape::kThreads;
    constexpr int Br            = Shape::kQueryRows;
    constexpr int Bc            = kInt8PromptFastBc;
    constexpr int Groups        = kInt8PromptFastGroups;
    constexpr int GroupKc       = kKVCacheInt8Group / 32;
    constexpr int QKNt          = Bc / 8;
    constexpr int PVKs          = Bc / 16;
    constexpr int DBlocks       = D / 16;
    constexpr int GroupDBlocks  = kKVCacheInt8Group / 16;
    constexpr int PassDBlocks   = 2;
    constexpr int KScaleOffset  = 2 * kInt8PromptFastTileBytes;
    constexpr float Log2E       = kLog2E;
    constexpr unsigned FullMask = 0xffffffffu;

    static_assert(Geometry::kHeadDim == D);
    static_assert(GroupKc == 2);
    static_assert(GroupDBlocks == 4);
    // A group's int32 dot product stays below 2^22 (int_accumulator_to_float).
    static_assert(kKVCacheInt8Group <= 256);

    extern __shared__ __align__(16) unsigned char smem_raw[];
    std::int8_t* q_i8    = reinterpret_cast<std::int8_t*>(smem_raw);
    __nv_bfloat16* q_b16 = reinterpret_cast<__nv_bfloat16*>(q_i8);

    // Longest-first issue order: the first QHeads CTAs take the last row block of every head. The
    // first narrow_slots * Br / 2 rows run as half-height CTAs, issued last: they fill the final
    // wave of a launch whose full-height CTAs would leave most SMs idle there.
    const auto rows_of = [&](int tid) -> Int8PromptRows<Geometry, Parallel> {
        const int warp = tid >> 5;
        if constexpr (Parallel) {
            return {tid, static_cast<int>(blockIdx.y) * Geometry::GroupSize,
                    (static_cast<int>(blockIdx.x) * Warps + warp) * 16, width};
        }
        const int slots      = static_cast<int>(gridDim.x);
        const int wide_slots = slots - narrow_slots;
        const int linear     = static_cast<int>(blockIdx.x + blockIdx.y * gridDim.x);
        const int slot       = linear / Geometry::QHeads;
        const int cta_rows   = slot < wide_slots ? Br : Br / 2;
        const int q0 = slot < wide_slots ? narrow_slots * (Br / 2) + (wide_slots - 1 - slot) * Br
                                         : (slots - 1 - slot) * (Br / 2);
        return {tid, linear % Geometry::QHeads, q0 + warp * 16, min(q0 + cta_rows, width)};
    };
    // The same, its thread read again: a value the tile loop does not use must not stay live over
    // it, where the accumulators leave no register free.
    const auto rows_again = [&]() {
        int tid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
        return rows_of(tid);
    };

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const auto rows   = rows_of(tid);
    const int kv_head = rows.head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);
    const int row_end = min(rows.store_end, tokens); // the tokens a row computes

    // One past the last token the CTA's warps take.
    const int cta_token_end =
        min(Parallel ? ((static_cast<int>(blockIdx.x) + 1) * Br - 1) / Geometry::GroupSize + 1
                     : rows.store_end,
            tokens);
    if (const int q0 = rows.first - warp * 16; !Parallel && q0 >= tokens) {
        causal_zero_rows<Geometry>(out, rows.head, q0, rows.store_end, tid, Threads);
        return;
    }

    const int base_pos              = positions[0];
    const std::int32_t* block_table = metadata.block_table();
    const int max_query_abs         = base_pos + cta_token_end - 1;
    const int key_blocks            = max_query_abs / Bc + 1;
    const int split                 = Parallel ? static_cast<int>(blockIdx.z) : 0;
    const int own_block             = Parallel ? blocks.first + split : 0;
    const int first_tile            = Parallel ? blocks.cuts.begin(own_block, kv_head) : 0;
    const int end_tile =
        Parallel ? min(blocks.cuts.begin(own_block + 1, kv_head), key_blocks) : key_blocks;

    // Each warp rotates and encodes its own 16 rows, keeping the two rows each lane owns in the
    // MMA C layout as register scales.
    float q_scale_r[2][Groups];
    constexpr int kEncodeUnroll = Parallel ? 4 : 16;
#pragma unroll(kEncodeUnroll)
    for (int r = 0; r < 16; ++r) {
        const int row    = warp * 16 + r;
        const int token  = rows.token(r);
        const int q_head = rows.query_head(r);
        const bool valid = token < row_end;
        float q_values[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            q_values[k] = valid ? __bfloat162float(q[causal_q_index<Geometry>(q_head, lane + 32 * k,
                                                                              token)])
                                : 0.0f;
        }
        normalized_hadamard_d256_inplace(q_values, lane);
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            const int d0    = grp * kKVCacheInt8Group + lane;
            const float x0  = q_values[2 * grp];
            const float x1  = q_values[2 * grp + 1];
            const float mx  = warp_max(fmaxf(fabsf(x0), fabsf(x1)), FullMask);
            const float qs  = mx > 0.0f ? mx / 127.0f : 0.0f;
            const float inv = qs > 0.0f ? 1.0f / qs : 0.0f;
            causal_store_query_code(q_i8, row, d0, kv_cache_int8_quant_code(x0, inv));
            causal_store_query_code(q_i8, row, d0 + 32, kv_cache_int8_quant_code(x1, inv));
            if (gid == (r & 7)) { q_scale_r[r >> 3][grp] = qs; }
        }
    }

    const auto stage_base = [&](int kb) {
        return smem_raw + Shape::kQBytes + (Parallel ? 0 : (kb & 1) * kInt8PromptFastStageBytes);
    };

    // One tile is one physical page of this KV head: 16 KiB of K codes, 16 KiB of V codes and
    // their scales, each contiguous in the cache. Keys past the CTA's last visible key are
    // zero-filled so masked columns stay finite.
    const auto issue = [&]<bool Keys, bool Values>(int kb) {
        unsigned char* base          = stage_base(kb);
        std::int8_t* k_s    = reinterpret_cast<std::int8_t*>(base);
        std::int8_t* v_s    = k_s + kInt8PromptFastTileBytes;
        __half* ks_s        = reinterpret_cast<__half*>(base + KScaleOffset);
        __half* vs_s        = ks_s + Bc * Groups;
        const int page      = block_table[kb];
        const int valid     = min(Bc, max_query_abs + 1 - kb * Bc);
        const std::int64_t code_base = kv_cache_int8_quant_code_index<Geometry>(page, kv_head, 0, 0);
#pragma unroll
        for (int i = 0; i < kInt8PromptFastTileBytes / 16 / Threads; ++i) {
            const int chunk        = tid + i * Threads;
            const int key          = chunk >> 4;
            const int c            = chunk & 15;
            const int dst          = key * D + ((c ^ (key & 7)) << 4);
            const int bytes        = key < valid ? 16 : 0;
            const std::int64_t src = code_base + key * D + c * 16;
            if constexpr (Keys) cp_async_zfill<16, Cache::cg>(k_s + dst, cache_k + src, bytes);
            if constexpr (Values) cp_async_zfill<16, Cache::cg>(v_s + dst, cache_v + src, bytes);
        }
        if (tid < Bc) {
            if constexpr (Keys)
                cp_async_zfill<8>(ks_s + tid * Groups,
                                  cache_k_scale + kv_cache_int8_quant_scale_index<Geometry>(
                                                      page, kv_head, 0, tid),
                                  tid < valid ? 8 : 0);
        } else if (tid < 2 * Bc) {
            const int key = tid - Bc;
            if constexpr (Values)
                cp_async_zfill<8>(vs_s + key * Groups,
                                  cache_v_scale + kv_cache_int8_quant_scale_index<Geometry>(
                                                      page, kv_head, 0, key),
                                  key < valid ? 8 : 0);
        }
    };

    const int a_mat    = lane >> 3;
    const int a_rin    = lane & 7;
    const int a_rowoff = a_rin + ((a_mat & 1) << 3);
    const int a_coloff = (a_mat >> 1) << 3;
    const int b_koff   = ((lane >> 3) & 1) << 3;
    const int row_base = warp * 16;

    // Rows this warp owns, for warp-uniform tile skipping and mask elision.
    const bool warp_active  = rows.token(0) < row_end;
    const int warp_min_qabs = base_pos + rows.token(0);
    const int warp_max_qabs = base_pos + min(rows.token(15), row_end - 1);
    const int qabs0         = rows.token(gid) < row_end ? base_pos + rows.token(gid) : -1;
    const int qabs1         = rows.token(gid + 8) < row_end ? base_pos + rows.token(gid + 8) : -1;

    // [16-dimension block][even/odd n8 tile]: 128 floats per lane.
    float acc[DBlocks][2][4];
#pragma unroll
    for (int b = 0; b < DBlocks; ++b) {
#pragma unroll
        for (int p = 0; p < 2; ++p) {
#pragma unroll
            for (int i = 0; i < 4; ++i) { acc[b][p][i] = 0.0f; }
        }
    }
    float running_m0     = -CUDART_INF_F;
    float running_m1     = -CUDART_INF_F;
    float running_l0     = 0.0f;
    float running_l1     = 0.0f;
    const float scale_l2 = scale * Log2E;

    // What QK hands to PV for one tile: the probability A fragments and the row rescale factors.
    unsigned pa[PVKs][4];
    float tile_alpha0 = 0.0f;
    float tile_alpha1 = 0.0f;
    bool tile_live    = false;

    // Between a tile's QK and PV: its power of two, from its largest value scale. The accumulators
    // are kept in units of 2^acc_shift, so that a tile of another shift costs its rescale factors
    // and no tile a multiplication a value; the scales take theirs in shared memory. Every warp
    // calls it, those of no row in the tile too (the barriers).
    int acc_shift           = 0;
    const auto settle_shift = [&](int kb) {
        __half* vs_s = reinterpret_cast<__half*>(stage_base(kb) + KScaleOffset) + Bc * Groups;
        static_assert(Bc * Groups % (32 * 8) == 0);
        __half2 vmax2 = __float2half2_rn(0.0f);
#pragma unroll
        for (int part = 0; part < Bc * Groups / (32 * 8); ++part) {
            const uint4 v8 = load_vec<uint4>(&vs_s[8 * (lane + 32 * part)]);
            vmax2          = __hmax2(vmax2, __hmax2(__hmax2(__habs2(load_vec<__half2>(&v8.x)),
                                                            __habs2(load_vec<__half2>(&v8.y))),
                                                    __hmax2(__habs2(load_vec<__half2>(&v8.z)),
                                                            __habs2(load_vec<__half2>(&v8.w)))));
        }
        const float vmax = warp_max(fmaxf(__low2float(vmax2), __high2float(vmax2)), FullMask);
        int shift        = 0;
        if (vmax > kInt8PromptFastF16PartialScaleLimit) {
            while (shift < kInt8PromptFastF16PartialMaxShift &&
                   ldexpf(vmax, -shift) > kInt8PromptFastF16PartialScaleLimit) {
                ++shift;
            }
            __syncthreads();
            const __half factor = __float2half_rn(ldexpf(1.0f, -shift));
            for (int i = tid; i < Bc * Groups; i += Threads) vs_s[i] = __hmul(vs_s[i], factor);
            __syncthreads();
        }
        if (tile_live && shift != acc_shift) {
            const float units = ldexpf(1.0f, acc_shift - shift);
            tile_alpha0 *= units;
            tile_alpha1 *= units;
            acc_shift = shift;
        }
    };

    const auto qk_softmax = [&](int kb) {
        tile_live    = false;
        const int k0 = kb * Bc;
        if (!warp_active || k0 > warp_max_qabs) { return; }
        [[maybe_unused]] unsigned admit0 = 0U, admit1 = 0U;
        if constexpr (KeyMask) {
            admit0 = qabs0 >= 0 ? key_mask.blocks<Bc / 4>(rows.token(gid), k0) : 0U;
            admit1 = qabs1 >= 0 ? key_mask.blocks<Bc / 4>(rows.token(gid + 8), k0) : 0U;
            if (!__any_sync(FullMask, (admit0 | admit1) != 0U)) { return; }
        }
        const unsigned char* base  = stage_base(kb);
        const __nv_bfloat16* k_b16 = reinterpret_cast<const __nv_bfloat16*>(base);
        const __half* ks_s         = reinterpret_cast<const __half*>(base + KScaleOffset);

        float score[QKNt][4];
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
        }
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            unsigned af[GroupKc][4];
#pragma unroll
            for (int kk = 0; kk < GroupKc; ++kk) {
                const int acol = (grp * GroupKc + kk) * 16 + a_coloff;
                ldmatrix_x4(af[kk][0], af[kk][1], af[kk][2], af[kk][3],
                            smem_addr(&q_b16[(row_base + a_rowoff) * DB16 +
                                             causal_swizzle(row_base + a_rowoff, acol)]));
            }
#pragma unroll
            for (int nt = 0; nt < QKNt; ++nt) {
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
                const float ks0 = __half2float(ks_s[keya * Groups + grp]);
                const float ks1 = __half2float(ks_s[(keya + 1) * Groups + grp]);
                const float qs0 = q_scale_r[0][grp];
                const float qs1 = q_scale_r[1][grp];
                score[nt][0]    = __fmaf_rn(qs0 * ks0, static_cast<float>(c0), score[nt][0]);
                score[nt][1]    = __fmaf_rn(qs0 * ks1, static_cast<float>(c1), score[nt][1]);
                score[nt][2]    = __fmaf_rn(qs1 * ks0, static_cast<float>(c2), score[nt][2]);
                score[nt][3]    = __fmaf_rn(qs1 * ks1, static_cast<float>(c3), score[nt][3]);
            }
        }

        const bool full_tile = !KeyMask && k0 + Bc - 1 <= warp_min_qabs;
        float bm0            = -CUDART_INF_F;
        float bm1            = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            if (!full_tile) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                // key0 and key1 share a block: bit (key0 - k0) / 4.
                const int blk = (nt * 8 + 2 * lid) >> 2;
                const bool a0 = !KeyMask || ((admit0 >> blk) & 1U);
                const bool a1 = !KeyMask || ((admit1 >> blk) & 1U);
                score[nt][0]  = a0 && key0 <= qabs0 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]  = a0 && key1 <= qabs0 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]  = a1 && key0 <= qabs1 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]  = a1 && key1 <= qabs1 ? score[nt][3] : -CUDART_INF_F;
            }
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
        bm0 = warp_max<4>(bm0, FullMask);
        bm1 = warp_max<4>(bm1, FullMask);

        const float nm0        = fmaxf(running_m0, bm0);
        const float nm1        = fmaxf(running_m1, bm1);
        const float nm0_scaled = nm0 == -CUDART_INF_F ? 0.0f : __fmul_rn(nm0, scale_l2);
        const float nm1_scaled = nm1 == -CUDART_INF_F ? 0.0f : __fmul_rn(nm1, scale_l2);
        tile_alpha0            = running_m0 == -CUDART_INF_F
                                     ? 0.0f
                                     : int8_prompt_rescale(running_m0, nm0_scaled, scale_l2);
        tile_alpha1            = running_m1 == -CUDART_INF_F
                                     ? 0.0f
                                     : int8_prompt_rescale(running_m1, nm1_scaled, scale_l2);
        running_m0             = nm0;
        running_m1             = nm1;

        // Probabilities become the PV A fragments directly: k-step j covers keys 16j..16j+15,
        // which are score tiles 2j (keys 2t, 2t+1) and 2j+1 (keys 8+2t, 9+2t).
        float bl0 = 0.0f;
        float bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            const float p00 = exp2_approx_ftz(__fmaf_rn(score[nt][0], scale_l2, -nm0_scaled));
            const float p01 = exp2_approx_ftz(__fmaf_rn(score[nt][1], scale_l2, -nm0_scaled));
            const float p10 = exp2_approx_ftz(__fmaf_rn(score[nt][2], scale_l2, -nm1_scaled));
            const float p11 = exp2_approx_ftz(__fmaf_rn(score[nt][3], scale_l2, -nm1_scaled));
            bl0 += p00 + p01;
            bl1 += p10 + p11;
            pa[nt >> 1][(nt & 1) * 2 + 0] = pack_f16x2(p00, p01);
            pa[nt >> 1][(nt & 1) * 2 + 1] = pack_f16x2(p10, p11);
        }
        // Row sums stay lane-partial; the quad is reduced once after the sweep.
        running_l0 = __fmaf_rn(running_l0, tile_alpha0, bl0);
        running_l1 = __fmaf_rn(running_l1, tile_alpha1, bl1);

        tile_live = true;
    };

    const auto pv = [&](int kb) {
        if (!tile_live) { return; }
        const std::int8_t* v_s =
            reinterpret_cast<const std::int8_t*>(stage_base(kb)) + kInt8PromptFastTileBytes;
        const __half* vs_s =
            reinterpret_cast<const __half*>(stage_base(kb) + KScaleOffset) + Bc * Groups;
#pragma unroll
        for (int grp = 0; grp < Groups; ++grp) {
            // Group scales of the keys each lane supplies: (2t, 2t+1) and (8+2t, 9+2t) per k-step.
            unsigned vsc[PVKs][2];
#pragma unroll
            for (int j = 0; j < PVKs; ++j) {
                const int key = j * 16 + 2 * lid;
                const __half2 lo =
                    __halves2half2(vs_s[key * Groups + grp], vs_s[(key + 1) * Groups + grp]);
                const __half2 hi =
                    __halves2half2(vs_s[(key + 8) * Groups + grp], vs_s[(key + 9) * Groups + grp]);
                vsc[j][0] = load_vec<unsigned>(&lo);
                vsc[j][1] = load_vec<unsigned>(&hi);
            }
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
                            int8_prompt_fast_decode_v_pair(r[2 * b], vsc[j][0], even_lo, odd_lo);
                            int8_prompt_fast_decode_v_pair(r[2 * b + 1], vsc[j][1], even_hi,
                                                           odd_hi);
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
                for (int b = 0; b < PassDBlocks; ++b) {
#pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        float (&a)[4] = acc[db0 + b][p];
                        const float2 r0 = __half22float2(load_vec<__half2>(&h[b][p][0]));
                        const float2 r1 = __half22float2(load_vec<__half2>(&h[b][p][1]));
                        a[0] = __fmaf_rn(a[0], tile_alpha0, r0.x);
                        a[1] = __fmaf_rn(a[1], tile_alpha0, r0.y);
                        a[2] = __fmaf_rn(a[2], tile_alpha1, r1.x);
                        a[3] = __fmaf_rn(a[3], tile_alpha1, r1.y);
                    }
                }
            }
        }
    };

    // Even n8 tiles hold dimensions 16b + 2n and odd tiles 16b + 2n + 1, so lane (g, t) owns the
    // four contiguous dimensions 16b + 4t .. 16b + 4t + 3 of its two rows.
    const auto lane_values = [&](int b, int r) {
        return make_float4(acc[b][0][2 * r], acc[b][1][2 * r], acc[b][0][2 * r + 1],
                           acc[b][1][2 * r + 1]);
    };

    // Four values of a row, in the state's units; rows past the valid token count are inactive
    // columns and publish zeros.
    const auto store_row = [&](const auto& at, int row, int d0, float4 v) {
        const int token = at.token(row);
        if (token >= at.store_end) { return; }
        const float scale  = token < metadata.valid_tokens(width) ? kInt8PromptStateUnit : 0.0f;
        const uint2 packed = make_uint2(pack_bf16x2(v.x * scale, v.y * scale),
                                        pack_bf16x2(v.z * scale, v.w * scale));
        store_vec(&out[causal_q_index<Geometry>(at.query_head(row), d0, token)], packed);
    };

    if constexpr (Parallel) {
        // Keys and values take turns in the CTA's one stage: the next tile's keys come in during
        // this tile's PV, its values during the next tile's QK.
        if (first_tile < end_tile) {
            issue.template operator()<true, false>(first_tile);
            cp_commit();
            issue.template operator()<false, true>(first_tile);
            cp_commit();
        }
#pragma unroll 1
        for (int kb = first_tile; kb < end_tile; ++kb) {
            const bool more = kb + 1 < end_tile;
            cp_wait<1>();
            __syncthreads();
            qk_softmax(kb);
            __syncthreads();
            if (more) { issue.template operator()<true, false>(kb + 1); }
            cp_commit();
            cp_wait<1>();
            __syncthreads();
            settle_shift(kb);
            pv(kb);
            __syncthreads();
            if (more) { issue.template operator()<false, true>(kb + 1); }
            cp_commit();
        }
        const float sums[2]   = {warp_sum<4>(running_l0, FullMask),
                                 warp_sum<4>(running_l1, FullMask)};
        const float maxima[2] = {running_m0, running_m1};
        const float units     = ldexpf(1.0f, acc_shift);
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = gid + 8 * r, token = rows.token(row), q_head = rows.query_head(row);
            if (!blocks.partial.acc) { // a call of one block
                const auto fold =
                    int8_prompt_fold(-CUDART_INF_F, 0.0f, maxima[r], sums[r], scale_l2);
#pragma unroll
                for (int b = 0; b < DBlocks; ++b) {
                    const float4 v = lane_values(b, r);
                    store_row(rows, row, b * 16 + 4 * lid,
                              make_float4(fold(0.0f, v.x * units), fold(0.0f, v.y * units),
                                          fold(0.0f, v.z * units), fold(0.0f, v.w * units)));
                }
                continue;
            }
            if (token >= row_end) { continue; }
            if (lid == 0) {
                const auto stat = causal_stat_index<Geometry>(q_head, token, split, width);
                blocks.partial.maximum[stat] = maxima[r];
                blocks.partial.sum[stat]     = sums[r];
            }
#pragma unroll
            for (int b = 0; b < DBlocks; ++b) {
                const float4 v = lane_values(b, r);
                store_vec(&blocks.partial.acc[causal_partial_index<Geometry>(
                              q_head, b * 16 + 4 * lid, token, split, width)],
                          make_float4(v.x * units, v.y * units, v.z * units, v.w * units));
            }
        }
    } else {
        // Folds the block just swept into its rows' state. A row is written out after the block of
        // its last key; until then its state waits in the workspace for the next block: a lane's
        // part is a vector for each 16-dimension block, four values of each of its two rows, and
        // one of their maxima and sums.
        const auto fold = [&](int block, int begin, int end) {
            const auto at = rows_again();
            const int lid = at.tid & 3, gid = (at.tid & 31) >> 2;
            uint4* state =
                blocks.state +
                (static_cast<std::int64_t>(at.head) * div_up(width, 16) + at.first / 16) *
                    (kInt8PromptStateVectors * 32) +
                (at.tid & 31);
            float4 stats = make_float4(-CUDART_INF_F, -CUDART_INF_F, 0.0f, 0.0f);
            if (block > 0) {
                stats = load_vec<float4>(reinterpret_cast<const float4*>(state) + DBlocks * 32);
            }
            Int8PromptFold folds[2] = {
                int8_prompt_fold(stats.x, stats.z, running_m0, warp_sum<4>(running_l0, FullMask),
                                 scale_l2),
                int8_prompt_fold(stats.y, stats.w, running_m1, warp_sum<4>(running_l1, FullMask),
                                 scale_l2)};
            folds[0].block_scale *= ldexpf(1.0f, acc_shift);
            folds[1].block_scale *= ldexpf(1.0f, acc_shift);
            // Half of the state at a time: a round trip to the L2 each.
#pragma unroll
            for (int part = 0; part < DBlocks; part += DBlocks / 2) {
                uint4 before[DBlocks / 2];
#pragma unroll
                for (int i = 0; i < DBlocks / 2; ++i) {
                    before[i] = block > 0 ? load_vec<uint4>(state + (part + i) * 32)
                                          : make_uint4(0U, 0U, 0U, 0U);
                }
#pragma unroll
                for (int i = 0; i < DBlocks / 2; ++i) {
                    const unsigned pairs[2][2] = {{before[i].x, before[i].y},
                                                  {before[i].z, before[i].w}};
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float2 v0  = __half22float2(load_vec<__half2>(&pairs[r][0]));
                        const float2 v1  = __half22float2(load_vec<__half2>(&pairs[r][1]));
                        float (&a)[2][4] = acc[part + i];
                        a[0][2 * r]      = folds[r](v0.x, a[0][2 * r]);
                        a[1][2 * r]      = folds[r](v0.y, a[1][2 * r]);
                        a[0][2 * r + 1]  = folds[r](v1.x, a[0][2 * r + 1]);
                        a[1][2 * r + 1]  = folds[r](v1.y, a[1][2 * r + 1]);
                    }
                }
            }
            if (block == 0 || warp_min_qabs < end * Bc) {
                const int qabs[2] = {qabs0, qabs1};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (qabs[r] >= end * Bc || (block > 0 && qabs[r] < begin * Bc)) { continue; }
#pragma unroll
                    for (int b = 0; b < DBlocks; ++b)
                        store_row(at, gid + 8 * r, b * 16 + 4 * lid, lane_values(b, r));
                }
            }
            if (warp_active && warp_max_qabs >= end * Bc) {
#pragma unroll
                for (int b = 0; b < DBlocks; ++b) {
                    const float4 v0 = lane_values(b, 0), v1 = lane_values(b, 1);
                    store_vec(state + b * 32,
                              make_uint4(pack_f16x2(v0.x, v0.y), pack_f16x2(v0.z, v0.w),
                                         pack_f16x2(v1.x, v1.y), pack_f16x2(v1.z, v1.w)));
#pragma unroll
                    for (int i = 0; i < 4; ++i) { acc[b][0][i] = acc[b][1][i] = 0.0f; }
                }
                store_vec(
                    reinterpret_cast<float4*>(state) + DBlocks * 32,
                    make_float4(folds[0].maximum, folds[1].maximum, folds[0].sum, folds[1].sum));
            }
            running_m0 = running_m1 = -CUDART_INF_F;
            running_l0 = running_l1 = 0.0f;
            acc_shift               = 0;
        };

        // Every warp publishes one tile per barrier; the next tile's copy overlaps this tile's
        // math. The folds stay out of the tile loop: inside it they cost its registers.
        const auto issue_tile = [&](int kb) {
            issue.template operator()<true, true>(kb);
            cp_commit();
        };
        issue_tile(0);
        for (int block = 0;; ++block) {
            // From the block's number and the KV head alone: the same in every thread to the
            // compiler too, which then keeps the tile loop's addresses in uniform registers.
            const int begin = KeyMask ? 0 : blocks.cuts.begin(block, kv_head);
            const int end =
                KeyMask ? end_tile : min(blocks.cuts.begin(block + 1, kv_head), end_tile);
#pragma unroll 1
            for (int kb = begin; kb < end; ++kb) {
                cp_wait<0>();
                __syncthreads();
                if (kb + 1 < end_tile) { issue_tile(kb + 1); }
                qk_softmax(kb);
                settle_shift(kb);
                pv(kb);
            }
            // Warps with no key in the block only keep the barriers.
            if (block == 0 || (warp_active && warp_max_qabs >= begin * Bc)) fold(block, begin, end);
            if (end == end_tile) { break; }
        }
    }
}

// The rows of a parallel launch: a warp folds one row's `blocks` partials in order, as a sweep's
// CTA does, into the state the launch before left in partial `state` (`first`: none did), and
// leaves it there again or writes the row out (`last`).
template <class G>
__global__ __launch_bounds__(256) void int8_prompt_block_merge_kernel(
    CausalPartialView partial, Int8PromptMetadata metadata, std::int32_t width, std::int32_t blocks,
    std::int32_t state, bool first, bool last, float scale, __nv_bfloat16* __restrict__ out) {
    constexpr int kAhead = 4; // blocks whose values are in flight together
    const int lane       = threadIdx.x & 31;
    const int row        = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int head       = row % G::QHeads;
    const int token      = row / G::QHeads;
    if (token >= width) { return; }
    const bool valid       = token < metadata.valid_tokens(width);
    const float scale_l2   = scale * kLog2E;
    const auto state_value = [&](int k) -> float& {
        return partial.acc[causal_partial_index<G>(head, lane + 32 * k, token, state, width)];
    };
    const auto state_stat = causal_stat_index<G>(head, token, state, width);
    float values[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { values[k] = first ? 0.0f : state_value(k); }
    float maximum = first ? -CUDART_INF_F : partial.maximum[state_stat];
    float sum     = first ? 0.0f : partial.sum[state_stat];
    for (int from = 0; valid && from < blocks; from += 32) {
        const auto stat     = causal_stat_index<G>(head, token, from + lane, width);
        const float lanes_m = from + lane < blocks ? partial.maximum[stat] : -CUDART_INF_F;
        const float lanes_l = from + lane < blocks ? partial.sum[stat] : 0.0f;
        for (int i = 0; i < 32 && from + i < blocks; i += kAhead) {
            float part[kAhead][8];
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    part[j][k] = from + i + j < blocks
                                     ? partial.acc[causal_partial_index<G>(
                                           head, lane + 32 * k, token, from + i + j, width)]
                                     : 0.0f;
                }
            }
#pragma unroll
            for (int j = 0; j < kAhead; ++j) {
                const float block_maximum = __shfl_sync(0xffffffffu, lanes_m, i + j);
                const float block_sum     = __shfl_sync(0xffffffffu, lanes_l, i + j);
                if (block_maximum == -CUDART_INF_F) { continue; } // past the row's last key
                const auto fold =
                    int8_prompt_fold(maximum, sum, block_maximum, block_sum, scale_l2);
                maximum = fold.maximum;
                sum     = fold.sum;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    values[k] = fold(__half2float(__float2half_rn(values[k])), part[j][k]);
                }
            }
        }
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        if (last)
            causal_store_output(out + causal_q_index<G>(head, lane + 32 * k, token),
                                values[k] * kInt8PromptStateUnit);
        else
            state_value(k) = values[k];
    }
    if (!last && lane == 0) {
        partial.maximum[state_stat] = maximum;
        partial.sum[state_stat]     = sum;
    }
}

} // namespace ninferno::ops::detail
