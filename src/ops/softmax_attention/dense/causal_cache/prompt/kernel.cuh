#pragma once

// The prompt kernel of the causal attention over the KV cache, after the fast prompt kernel of
// ninfer-all (Ian Ranson, Apache-2.0, extended there by the fork's authors; see NOTICE). A codec
// (int8/, fp8/ and bf16/prompt_codec.cuh) says what a row of the cache is: how the queries and a
// tile of 64 keys with their values come to shared memory and what a warp multiplies.
//
//   * Each warp owns 16 query rows of one head for the whole key sweep, so scores, probabilities
//     and the D256 output accumulator stay in registers and no warp waits for another between QK
//     and PV. The only CTA barriers publish a key tile.
//   * A codec whose tile leaves room for two in shared memory has the next one's copy overlap a
//     tile's math; where one fits, the next one comes in by parts, each into the place of its own
//     that the math has just left. 16-bit rows leave room for half a tile: the values come where
//     the keys were (CausalPromptTurn).
//   * PV runs FP16 MMA with FP16 accumulation over a tile's 64 keys, promoted into the FP32
//     accumulator once per tile. Where a tile's largest value could take a partial past the FP16
//     range, the codec divides its scales by an exact power of two in shared memory and the
//     accumulator is kept in units of it.
//   * CTAs issue longest-first, so a causal prompt's heaviest row blocks do not form the tail.
//   * A row's keys run in blocks cut by their position (CausalPromptCuts), each from an empty
//     state, and the blocks fold in order (CausalPromptFold). A row's bytes then do not depend on
//     the call's width or on how many CTAs share its keys: a sweep's CTA takes its rows over every
//     block in turn and folds each into their state in the workspace, a parallel launch's CTAs
//     take a block each and causal_prompt_merge_kernel folds what they leave.

#include "ops/kernel/paged_kv_address.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"
#include "ops/softmax_attention/common/causal_epilogue.cuh"
#include "ops/softmax_attention/common/causal_operands.h"
#include "ops/softmax_attention/common/causal_softmax.cuh"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <math_constants.h>

#include <cstdint>
#include <type_traits>

namespace ninferno::ops::detail {

static_assert(kCausalPromptTileKeys == kPagedKVPageSize && kCausalPromptTileKeys == 64);

inline constexpr int kCausalPromptScoreTiles = kCausalPromptTileKeys / 8;  // n tiles of QK
inline constexpr int kCausalPromptValueSteps = kCausalPromptTileKeys / 16; // k steps of PV
inline constexpr int kCausalPromptDimBlocks  = kCausalHeadDim / 16;

// A lane's part of its warp's 16 rows: rows lane / 4 and lane / 4 + 8.
using CausalPromptScores  = float[kCausalPromptScoreTiles][4];    // keys 8n + 2t, 8n + 2t + 1
using CausalPromptWeights = unsigned[kCausalPromptValueSteps][4]; // the A fragments of PV
// [16-dimension block][n8 tile]: 128 floats a lane. Which dimensions the two tiles hold is the
// codec's (kInterleaved).
using CausalPromptSums = float[kCausalPromptDimBlocks][2][4];

// The scores of half the dimensions, summed in FP16: tensor cores take such a product at twice the
// rate of one that accumulates in FP32 (DECISIONS 375). The first half's wait as they are, in the
// place of two of the four scores; the second's are added to them in FP32.
using CausalPromptHalfScores = unsigned[kCausalPromptScoreTiles][2];

template <int To>
__device__ __forceinline__ void causal_prompt_add_half(CausalPromptScores& score,
                                                       const CausalPromptHalfScores& sum) {
#pragma unroll
    for (int nt = 0; nt < kCausalPromptScoreTiles; ++nt) {
        if constexpr (To < 2) {
            score[nt][0] = __uint_as_float(sum[nt][0]);
            score[nt][1] = __uint_as_float(sum[nt][1]);
            continue;
        }
        const unsigned low[2] = {__float_as_uint(score[nt][0]), __float_as_uint(score[nt][1])};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const float2 h       = __half22float2(load_vec<__half2>(&sum[nt][r]));
            const float2 l       = __half22float2(load_vec<__half2>(&low[r]));
            score[nt][2 * r]     = h.x + l.x;
            score[nt][2 * r + 1] = h.y + l.y;
        }
    }
}

// The parts of a tile that come to shared memory by themselves: the keys and the values, each in
// two halves of the dimensions.
enum CausalPromptPart : unsigned {
    kPromptKeysLow    = 1,
    kPromptKeysHigh   = 2,
    kPromptKeys       = 3,
    kPromptValuesLow  = 4,
    kPromptValuesHigh = 8,
    kPromptValues     = 12,
    kPromptWholeTile  = 15
};

// How a tile comes to shared memory where a CTA holds one.
enum class CausalPromptTurn {
    Parts,          // keys and values have a place each, filled by asynchronous copies
    ValuesOverKeys, // half the dimensions at a time: values by copies, where keys were; those
                    // through a thread's registers
    HeldOverKeys,   // the same, both through registers
    HeldValues      // two places in turn: the keys by copies, then each half of the values through
                    // registers
};

// A CTA of `Warps` warps with `Stages` key tiles in shared memory. Parallel: it takes one block of
// a KV head's rows, not its rows over every block.
template <class CodecType, int Warps, int Stages, bool Parallel>
struct CausalPromptShape {
    static_assert(Warps == 2 || Warps == 4 || Warps == 8);
    static_assert(Stages == 1 || Stages == 2);
    using Codec                     = CodecType;
    static constexpr bool kParallel = Parallel;
    static constexpr int kWarps     = Warps;
    static constexpr int kStages    = Stages;
    // With few K8V4 rows, six more warps help bring in keys and values.
    static constexpr bool kStaging =
        Parallel && Warps == 2 && Codec::kTurn == CausalPromptTurn::HeldValues;
    static constexpr int kThreads     = (kStaging ? 8 : Warps) * 32;
    static constexpr int kQueryRows   = Warps * 16;
    static constexpr int kQBytes      = kQueryRows * Codec::kQueryBytes;
    static constexpr int kSharedBytes = kQBytes + Stages * Codec::kStageBytes;
    // The CTAs that an SM's shared memory holds.
    static constexpr int kMinBlocks = Stages == 1 && Warps == 4 ? Codec::kCtas.paired : 1;
};

// Both row codecs can assign two warps per group of 16 query rows.
// Each keeps half of PV. The scratch following K and V exchanges
// either 32 FP16 sums or 16 FP32 scores per thread.
template <class Tile>
struct CausalPromptPairShape : CausalPromptShape<Tile, 2, 1, true> {
    static constexpr int kThreads     = 128;
    static constexpr int kSharedBytes = CausalPromptShape<Tile, 2, 1, true>::kSharedBytes +
                                        kThreads * sizeof(CausalPromptHalfScores);

    __device__ __forceinline__ static void exchange_half(CausalPromptScores& score,
                                                         unsigned char* tile, int tid, bool live) {
        auto* exchange = reinterpret_cast<uint2*>(tile + Tile::kStageBytes);
        if (live) {
#pragma unroll
            for (int i = 0; i < kCausalPromptScoreTiles; ++i)
                store_vec(exchange + i * kThreads + tid, load_vec<uint2>(&score[i][0]));
        }
        // Both warps have identical rows and hence the same live flag.
        // The existing turn barrier follows these reads before reuse.
        __syncthreads();
        if (!live) return;
        CausalPromptHalfScores high;
#pragma unroll
        for (int i = 0; i < kCausalPromptScoreTiles; ++i) {
            const auto own  = load_vec<uint2>(&score[i][0]);
            const auto peer = load_vec<uint2>(exchange + i * kThreads + (tid ^ 32));
            store_vec(&high[i][0], (tid & 32) ? own : peer);
            store_vec(&score[i][0], (tid & 32) ? peer : own);
        }
        causal_prompt_add_half<2>(score, high);
    }
};

// A codec can provide two warps per group of 16 query rows for
// short parallel launches. The shape specifies both halves of QK and PV.
template <class Codec>
struct CausalPromptPair;

// What a thread holds of a tile's values from one tile to the next, for the codecs whose rows come
// so.
template <class Codec, int Threads, bool Held>
struct CausalPromptHeld {
    struct type {};
};

template <class Codec, int Threads>
struct CausalPromptHeld<Codec, Threads, true> {
    using type = typename Codec::template Held<Threads>;
};

// What the CTAs of a parallel launch leave for causal_prompt_merge_kernel: a row's means of a block
// and their maximum and sum, [256, heads, width, blocks] and [heads, width, blocks].
struct CausalPromptPartials {
    __half* values = nullptr;
    float2* stats  = nullptr;
};

static_assert(kCausalPromptPartialValues == kCausalHeadDim * sizeof(__half) &&
              kCausalPromptPartialStats == sizeof(float2));

// How a launch takes its rows' blocks.
struct CausalPromptBlocks {
    CausalPromptCuts cuts;
    uint4* state = nullptr; // a sweep's rows between two blocks (kCausalPromptStateVectors a lane)
    // A parallel launch's blocks, from `first` on; none where the call has one block, whose rows
    // its CTAs write.
    CausalPromptPartials partial{};
    std::int32_t first = 0;
    // A sweep's first rows in CTAs of half the height, issued last: these many slots of them a head
    // fill the final wave of a launch whose full CTAs would leave most SMs idle there.
    std::int32_t half_slots = 0;
};

// A tile's FP16 sums of one 16-dimension block go into the lane's FP32 ones, which the tile's
// maximum may have rescaled.
__device__ __forceinline__ void causal_prompt_add_tile(float (&acc)[2][4],
                                                       const unsigned (&tile)[2][2], float alpha0,
                                                       float alpha1) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float (&a)[4]   = acc[p];
        const float2 r0 = __half22float2(load_vec<__half2>(&tile[p][0]));
        const float2 r1 = __half22float2(load_vec<__half2>(&tile[p][1]));
        a[0]            = __fmaf_rn(a[0], alpha0, r0.x);
        a[1]            = __fmaf_rn(a[1], alpha0, r0.y);
        a[2]            = __fmaf_rn(a[2], alpha1, r1.x);
        a[3]            = __fmaf_rn(a[3], alpha1, r1.y);
    }
}

// exp2(previous * scale - scaled_maximum) as causal_rescale, flushed to zero: a weight under 2^-126
// is nothing to a row, and keeping it takes three more instructions an exponential.
__device__ __forceinline__ float causal_prompt_rescale(float previous, float scaled_maximum,
                                                       float scale) {
    return exp2_approx_ftz(__fmul_rn(previous, scale) - scaled_maximum);
}

// A row's blocks fold in order, the state of those before and the next both rescaled to the larger
// maximum. The values of either are means under the row's probabilities, in units of 2^7: they go
// through memory as FP16 (three bits more than the output's BF16), half the bytes of a sum, and a
// mean of INT8 codes of the largest FP16 scale is finite there.
inline constexpr float kCausalPromptStateUnit = 128.0f;

// What takes a block's sums, in units of 2^shift, to the means that it folds with.
__device__ __forceinline__ float causal_prompt_mean_scale(float block_sum, int shift) {
    return block_sum > 0.0f
               ? __fmul_rn(__frcp_rn(block_sum), ldexpf(1.0f / kCausalPromptStateUnit, shift))
               : 0.0f;
}

struct CausalPromptFold {
    float maximum;
    float sum;
    float state_scale;
    float block_scale;

    // The state's value and the block's, of one dimension: the next state's value.
    __device__ __forceinline__ float operator()(float state, float block) const {
        return __fmaf_rn(state, state_scale, __fmul_rn(block, block_scale));
    }
};

// Values as they stand in memory. The state takes this after every fold, the row's last too: how
// many blocks a launch holds past a row's last key is not in its bytes then.
__device__ __forceinline__ float2 causal_prompt_halves(float2 v) {
    return __half22float2(__float22half2_rn(v));
}

// The first block's state: a maximum of -infinity, a sum and values of zero.
__device__ __forceinline__ CausalPromptFold causal_prompt_fold(float state_maximum, float state_sum,
                                                               float block_maximum, float block_sum,
                                                               float scale) {
    const bool first    = state_maximum == -CUDART_INF_F;
    const float maximum = fmaxf(state_maximum, block_maximum);
    const float scaled  = __fmul_rn(maximum, scale);
    const float kept =
        first ? 0.0f : __fmul_rn(state_sum, causal_prompt_rescale(state_maximum, scaled, scale));
    const float taken =
        first ? block_sum
              : __fmul_rn(block_sum, causal_prompt_rescale(block_maximum, scaled, scale));
    const float sum     = kept + taken;
    const float inverse = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
    return {maximum, sum, __fmul_rn(kept, inverse), first ? 1.0f : __fmul_rn(taken, inverse)};
}

// Where a call finds its keys and which of its tokens a launch takes: `width` of them from
// `first_token` on, whose queries and output the launch's pointers begin at.
struct CausalPromptMetadata {
    const std::int32_t* tables;
    const std::int32_t* valid_columns;
    const std::int32_t* table_rows;
    std::int32_t table_stride;
    std::int32_t first_token = 0;

    __device__ __forceinline__ std::int32_t valid_tokens(std::int32_t width) const {
        return valid_columns ? max(0, min(valid_columns[0] - first_token, width)) : width;
    }

    __device__ __forceinline__ const std::int32_t* block_table() const {
        return tables + (table_rows ? static_cast<std::int64_t>(table_rows[0]) * table_stride : 0);
    }
};

// The rows of a thread's warp and where their output goes.
template <typename Geometry, bool Parallel>
struct CausalPromptRows {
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
template <class Shape, typename Geometry>
__global__ __launch_bounds__(Shape::kThreads, Shape::kMinBlocks) void causal_prompt_kernel(
    const __nv_bfloat16* __restrict__ q, typename Shape::Codec::Cache cache,
    CausalPromptMetadata metadata, const std::int32_t* __restrict__ positions, float scale,
    __nv_bfloat16* __restrict__ out, std::int32_t width, CausalPromptBlocks blocks) {
    using Codec                 = typename Shape::Codec;
    constexpr bool Parallel     = Shape::kParallel;
    constexpr int Warps         = Shape::kWarps; // groups of 16 query rows
    constexpr bool Paired       = std::is_same_v<Shape, CausalPromptPair<Codec>>;
    constexpr int GroupShift    = Paired ? 6 : 5;
    static_assert(!Paired || (Parallel && Shape::kStages == 1 && !Codec::kRotatedValues &&
                              Codec::kTurn == CausalPromptTurn::Parts));
    constexpr int Threads       = Shape::kThreads;
    constexpr int Br            = Shape::kQueryRows;
    constexpr int Bc            = kCausalPromptTileKeys;
    constexpr int DBlocks       = kCausalPromptDimBlocks / (Paired ? 2 : 1);
    constexpr int QKNt          = kCausalPromptScoreTiles;
    constexpr unsigned FullMask = 0xffffffffu;
    static_assert(Geometry::kHeadDim == kCausalHeadDim && kCausalHeadDim == 256);

    extern __shared__ __align__(16) unsigned char smem_raw[];

    // Longest-first issue order: the first CTAs take the last rows, of every head.
    const auto rows_of = [&](int tid) -> CausalPromptRows<Geometry, Parallel> {
        const int warp   = tid >> GroupShift;
        const int slots  = static_cast<int>(gridDim.x);
        const int linear = static_cast<int>(blockIdx.x + blockIdx.y * gridDim.x);
        if constexpr (Parallel) {
            // A KV head's CTAs start together and share what they read; over one block, whose rows
            // differ most in their keys, all KV heads' longest do.
            const bool lone = gridDim.z == 1;
            const int kv    = lone ? linear % Geometry::KVHeads : static_cast<int>(blockIdx.y);
            const int slot  = lone ? linear / Geometry::KVHeads : static_cast<int>(blockIdx.x);
            return {tid, kv * Geometry::GroupSize, ((slots - 1 - slot) * Warps + warp) * 16, width};
        }
        const int slot  = linear / Geometry::QHeads;
        const int half  = blocks.half_slots;
        const bool full = slot < slots - half;
        const int q0 =
            full ? half * (Br / 2) + (slots - half - 1 - slot) * Br : (slots - 1 - slot) * (Br / 2);
        return {tid, linear % Geometry::QHeads, q0 + warp * 16,
                min(q0 + (full ? Br : Br / 2), width)};
    };
    // The same, its thread read again: a value the tile loop does not use must not stay live over
    // it, where the accumulators leave no register free.
    const auto rows_again = [&]() {
        int tid;
        asm volatile("mov.u32 %0, %%tid.x;" : "=r"(tid));
        return rows_of(tid);
    };

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> GroupShift;
    const int side = Paired ? (tid >> 5) & 1 : 0;
    const int lane = tid & 31;
    const int gid  = lane >> 2;
    const int lid  = lane & 3;

    const auto rows   = rows_of(tid);
    const int kv_head = rows.head / Geometry::GroupSize;
    const int tokens  = metadata.valid_tokens(width);
    const int row_end = min(rows.store_end, tokens); // the tokens a row computes

    // The CTA's first row, and one past the last token its warps take.
    const int cta_row = rows.first - warp * 16;
    const int cta_token_end =
        min(Parallel ? (cta_row + Br - 1) / Geometry::GroupSize + 1 : rows.store_end, tokens);
    if (!Parallel && cta_row >= tokens) {
        causal_zero_rows<Geometry>(out, rows.head, cta_row, rows.store_end, tid, Threads);
        return;
    }

    const int base_pos              = positions[0] + metadata.first_token;
    const std::int32_t* block_table = metadata.block_table();
    const int max_query_abs         = base_pos + cta_token_end - 1;
    const int key_blocks            = max_query_abs / Bc + 1;
    // The blocks from the last: those before are half as long (CausalPromptCuts) and end the
    // launch.
    const int split      = Parallel ? static_cast<int>(gridDim.z - 1 - blockIdx.z) : 0;
    const int own_block  = Parallel ? blocks.first + split : 0;
    const int first_tile = Parallel ? blocks.cuts.begin(own_block, kv_head) : 0;
    // Rows past the valid tokens have no keys.
    const int end_tile = !Parallel ? key_blocks
                         : cta_row / Geometry::GroupSize < tokens
                             ? min(blocks.cuts.begin(own_block + 1, kv_head), key_blocks)
                             : first_tile;

    // Each group brings its 16 rows to shared memory, keeping what the MMA C layout's two rows
    // of a lane need in registers.
    typename Codec::Queries queries;
    constexpr int kQueryUnroll = Parallel ? 4 : 16;
    if (!Shape::kStaging || warp < Warps) {
#pragma unroll(kQueryUnroll)
        for (int i = 0; i < (Paired ? 8 : 16); ++i) {
            const int r     = i + side * 8;
            const int token = rows.token(r);
            Codec::template query<Geometry>(smem_raw, q, rows.query_head(r), token, token < row_end,
                                            warp * 16 + r, lane, queries);
        }
    }

    if constexpr (Paired && requires { Shape::share_scales(smem_raw, 0, 0, lane, queries); }) {
        Shape::share_scales(smem_raw, warp * 16, side, lane, queries);
    }
    const auto stage_base = [&](int kb) {
        return smem_raw + Shape::kQBytes +
               (Shape::kStages == 1 ? 0 : (kb & 1) * Codec::kStageBytes);
    };

    // Of a tile's part, 0: the keys, 1 and 2: the halves of the values.
    const auto part_at = [&](int kb, int part) {
        if constexpr (Codec::kTurn == CausalPromptTurn::HeldValues)
            return stage_base(kb) + ((kb + part) & 1) * Codec::kPlaceBytes;
        else
            return stage_base(kb);
    };

    // One tile is one physical page of this KV head, contiguous in the cache. Keys past the CTA's
    // last visible key are zero-filled so masked columns stay finite.
    const auto issue = [&]<unsigned Parts>(int kb) {
        const int page  = block_table[kb];
        const int valid = min(Bc, max_query_abs + 1 - kb * Bc);
        Codec::template issue<Geometry, Parts, Threads>(part_at(kb, 0), cache, page, kv_head, valid,
                                                        tid);
    };

    // Rows this warp owns, for warp-uniform tile skipping and mask elision.
    const bool warp_active  = (!Shape::kStaging || warp < Warps) && rows.token(0) < row_end;
    const int warp_min_qabs = base_pos + rows.token(0);
    const int warp_max_qabs = base_pos + min(rows.token(15), row_end - 1);
    const int qabs0         = rows.token(gid) < row_end ? base_pos + rows.token(gid) : -1;
    const int qabs1         = rows.token(gid + 8) < row_end ? base_pos + rows.token(gid + 8) : -1;

    CausalPromptSums acc;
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
    const float scale_l2 = scale * kLog2E;

    // What QK hands to PV for one tile: the probability A fragments and the row rescale factors.
    CausalPromptWeights pa;
    float tile_alpha0 = 0.0f;
    float tile_alpha1 = 0.0f;
    bool tile_live    = false;

    // Between a tile's QK and PV: its power of two, from its largest value scale. The accumulators
    // are kept in units of 2^acc_shift, so that a tile of another shift costs its rescale factors
    // and no tile a multiplication a value; the scales take theirs in shared memory. Every warp
    // calls it, those of no row in the tile too (the barriers).
    int acc_shift           = 0;
    const auto settle_shift = [&](int kb) {
        if constexpr (Codec::kShiftsScales) {
            const int shift = Codec::template settle_scales<Threads>(stage_base(kb), tid);
            if (tile_live && shift != acc_shift) {
                const float units = ldexpf(1.0f, acc_shift - shift);
                tile_alpha0 *= units;
                tile_alpha1 *= units;
                acc_shift = shift;
            }
        }
    };

    // The halves [From, To) of a tile's QK, and with the last its softmax.
    CausalPromptScores score;
    const auto qk_softmax = [&]<int From, int To>(int kb) {
        const int k0 = kb * Bc;
        if constexpr (From == 0) { tile_live = warp_active && k0 <= warp_max_qabs; }
        if constexpr (Paired) {
            Shape::scores(score, smem_raw, part_at(kb, 0), queries, tid, tile_live);
            if (!tile_live) { return; }
        } else {
            if (!tile_live) { return; }
            Codec::template scores<From, To>(score, smem_raw, part_at(kb, 0), queries, warp * 16,
                                             lane);
        }
        if constexpr (To < 2) { return; }

        const bool full_tile = k0 + Bc - 1 <= warp_min_qabs;
        float bm0            = -CUDART_INF_F;
        float bm1            = -CUDART_INF_F;
#pragma unroll
        for (int nt = 0; nt < QKNt; ++nt) {
            if (!full_tile) {
                const int key0 = k0 + nt * 8 + 2 * lid;
                const int key1 = key0 + 1;
                score[nt][0]   = key0 <= qabs0 ? score[nt][0] : -CUDART_INF_F;
                score[nt][1]   = key1 <= qabs0 ? score[nt][1] : -CUDART_INF_F;
                score[nt][2]   = key0 <= qabs1 ? score[nt][2] : -CUDART_INF_F;
                score[nt][3]   = key1 <= qabs1 ? score[nt][3] : -CUDART_INF_F;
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
                                     : causal_prompt_rescale(running_m0, nm0_scaled, scale_l2);
        tile_alpha1            = running_m1 == -CUDART_INF_F
                                     ? 0.0f
                                     : causal_prompt_rescale(running_m1, nm1_scaled, scale_l2);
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
    };

    // The halves [From, To) of its PV.
    typename Codec::ValueScales value_scales;
    const auto pv = [&]<int From, int To>(int kb) {
        if constexpr (From == 0) { settle_shift(kb); }
        if (!tile_live) { return; }
        if constexpr (Paired) {
            Shape::values(acc, pa, part_at(kb, 1), tile_alpha0, tile_alpha1, lane, side);
        } else {
            Codec::template values<From, To>(acc, pa, part_at(kb, 1 + From), value_scales,
                                             tile_alpha0, tile_alpha1, lane);
        }
    };

    // A lane's four values of a row in a 16-dimension block, in the order of their dimensions: the
    // even n8 tile holds dimensions 16b + 2n and the odd one 16b + 2n + 1 (kInterleaved), so that
    // lane (g, t) owns 16b + 4t .. 16b + 4t + 3; or the tiles hold 16b + n and 16b + 8 + n, and it
    // owns 16b + 2t, + 1 and 16b + 8 + 2t, + 1.
    const auto lane_values = [&](int b, int r) {
        if constexpr (Codec::kInterleaved)
            return make_float4(acc[b][0][2 * r], acc[b][1][2 * r], acc[b][0][2 * r + 1],
                               acc[b][1][2 * r + 1]);
        else
            return make_float4(acc[b][0][2 * r], acc[b][0][2 * r + 1], acc[b][1][2 * r],
                               acc[b][1][2 * r + 1]);
    };

    // Four values of a row, in the state's units; rows past the valid token count are inactive
    // columns and publish zeros.
    const auto store_row = [&](const auto& at, int row, int b, float4 v) {
        const int token = at.token(row);
        if (token >= at.store_end) { return; }
        const float units  = token < metadata.valid_tokens(width) ? kCausalPromptStateUnit : 0.0f;
        const uint2 packed = make_uint2(pack_bf16x2(v.x * units, v.y * units),
                                        pack_bf16x2(v.z * units, v.w * units));
        const int t        = at.tid & 3;
        if constexpr (Codec::kInterleaved) {
            store_vec(&out[causal_q_index<Geometry>(at.query_head(row), b * 16 + 4 * t, token)],
                      packed);
        } else {
            auto* pair = &out[causal_q_index<Geometry>(at.query_head(row), b * 16 + 2 * t, token)];
            store_vec(pair, packed.x);
            store_vec(pair + 8, packed.y);
        }
    };

    // kRotatedValues: a row's output back from the cache's basis, `v` its four values of each block
    // as lane_values has them. The stages go by the bits of a dimension's number, 3 to 7, then 0
    // to 2, as causal_prompt_merge_kernel's do: the same bytes.
    const auto turn_back = [&](float4(&v)[DBlocks]) {
        const auto cross = [](float& low, float& high) {
            const float a = low, b = high;
            low  = __fadd_rn(a, b);
            high = __fsub_rn(a, b);
        };
#pragma unroll
        for (float4& x : v) {
            cross(x.x, x.z);
            cross(x.y, x.w);
        }
#pragma unroll
        for (int span = 1; span < DBlocks; span <<= 1) {
#pragma unroll
            for (int b = 0; b < DBlocks; ++b) {
                if (b & span) { continue; }
                cross(v[b].x, v[b + span].x);
                cross(v[b].y, v[b + span].y);
                cross(v[b].z, v[b + span].z);
                cross(v[b].w, v[b + span].w);
            }
        }
#pragma unroll
        for (float4& x : v) {
            cross(x.x, x.y);
            cross(x.z, x.w);
        }
        const int t         = threadIdx.x & 31;
        const unsigned quad = 0xfU << (t & ~3);
#pragma unroll
        for (int span = 1; span < 4; span <<= 1) {
            const float sign   = t & span ? -1.0f : 1.0f;
            const auto between = [&](float& x) {
                const float peer = __shfl_xor_sync(quad, x, span);
                x                = __fadd_rn(__fmul_rn(sign, x), peer);
            };
#pragma unroll
            for (float4& x : v) {
                between(x.x);
                between(x.y);
                between(x.z);
                between(x.w);
            }
        }
#pragma unroll
        for (float4& x : v) {
            x = make_float4(x.x * 0x1p-4f, x.y * 0x1p-4f, x.z * 0x1p-4f, x.w * 0x1p-4f);
        }
    };

    // Two stages: every warp publishes one tile per barrier, and the next tile's copy overlaps this
    // tile's math. One: each part of a tile makes place for the next tile's as soon as every warp
    // has used it (turn), so that it has the time of the other parts to come in.
    const auto issue_part = [&]<unsigned Parts>(int kb) {
        if (kb < end_tile) { issue.template operator()<Parts>(kb); }
        cp_commit();
    };
    // What comes through a thread's registers.
    // A worker CTA stores four aligned vectors per V pair. Exchange bits
    // 1 and 3 of its task index so eight workers span two pairs in each
    // of four keys. Each store then visits all eight 16-byte bank groups.
    const int held_tid =
        Shape::kStaging ? ((tid & ~10) | ((tid & 2) << 2) | ((tid & 8) >> 2)) : tid;
    const auto ask = [&]<int High, bool Values = false>(auto& held, int kb) {
        if constexpr (Codec::kTurn != CausalPromptTurn::Parts) {
            if (kb >= end_tile) { return; }
            Codec::template ask<Geometry, Values, High, Threads>(
                held, cache, block_table[kb], kv_head, min(Bc, max_query_abs + 1 - kb * Bc),
                held_tid);
        }
    };
    const auto land = [&]<int High, bool Values = false>(const auto& held, int kb) {
        if constexpr (Codec::kTurn != CausalPromptTurn::Parts) {
            if (kb >= end_tile) { return; }
            constexpr int kAt = Values ? Codec::kValuesAt : 0;
            Codec::template land<High, Threads>(part_at(kb, Values ? 1 + High : 0) + kAt, held,
                                                held_tid);
        }
    };
    constexpr CausalPromptTurn kTurn = Codec::kTurn;
    typename CausalPromptHeld<Codec, Threads, kTurn == CausalPromptTurn::HeldValues>::type
        held_values;
    if constexpr (Shape::kStages == 2) {
        issue_part.template operator()<kPromptWholeTile>(first_tile);
    } else if constexpr (kTurn == CausalPromptTurn::HeldValues) {
        issue_part.template operator()<kPromptKeys>(first_tile);
        ask.template operator()<0, true>(held_values, first_tile);
        cp_wait<0>();
        __syncthreads();
    } else if constexpr (kTurn == CausalPromptTurn::Parts) {
        issue_part.template operator()<kPromptKeys>(first_tile);
        issue_part.template operator()<kPromptValues>(first_tile);
        cp_wait<1>();
        __syncthreads();
    } else {
        typename Codec::template Held<Threads> low, high;
        ask.template operator()<0>(low, first_tile);
        ask.template operator()<1>(high, first_tile);
        land.template operator()<0>(low, first_tile);
        land.template operator()<1>(high, first_tile);
        __syncthreads();
    }
    const auto take_tiles = [&](int begin, int end) {
#pragma unroll 1
        for (int kb = begin; kb < end; ++kb) {
            if constexpr (Shape::kStages == 2) {
                cp_wait<0>();
                __syncthreads();
                issue_part.template operator()<kPromptWholeTile>(kb + 1);
                qk_softmax.template operator()<0, 2>(kb);
                pv.template operator()<0, 2>(kb);
            } else if constexpr (kTurn == CausalPromptTurn::HeldValues) {
                // What takes a place comes in while the other place's part is used.
                const auto low = held_values;
                ask.template operator()<1, true>(held_values, kb);
                land.template operator()<0, true>(low, kb);
                qk_softmax.template operator()<0, 2>(kb);
                __syncthreads();
                const auto high = held_values;
                ask.template operator()<0, true>(held_values, kb + 1);
                land.template operator()<1, true>(high, kb);
                pv.template operator()<0, 1>(kb);
                __syncthreads();
                issue_part.template operator()<kPromptKeys>(kb + 1);
                pv.template operator()<1, 2>(kb);
                cp_wait<0>();
                __syncthreads();
            } else if constexpr (kTurn == CausalPromptTurn::Parts) {
                // The next tile's part is on its way before this one's other has to be there.
                const auto turn = [&]<unsigned Used>() {
                    __syncthreads();
                    issue_part.template operator()<Used>(kb + 1);
                    cp_wait<1>();
                    __syncthreads();
                };
                qk_softmax.template operator()<0, 2>(kb);
                turn.template operator()<kPromptKeys>();
                pv.template operator()<0, 2>(kb);
                turn.template operator()<kPromptValues>();
            } else if constexpr (kTurn == CausalPromptTurn::HeldOverKeys) {
                // As below, with the values through registers too.
                typename Codec::template Held<Threads> held;
                ask.template operator()<0, true>(held, kb);
                qk_softmax.template operator()<0, 1>(kb);
                __syncthreads();
                land.template operator()<0>(held, kb);
                ask.template operator()<1, true>(held, kb);
                qk_softmax.template operator()<1, 2>(kb);
                __syncthreads();
                land.template operator()<1>(held, kb);
                ask.template operator()<0>(held, kb + 1);
                pv.template operator()<0, 1>(kb);
                __syncthreads();
                land.template operator()<0>(held, kb + 1);
                ask.template operator()<1>(held, kb + 1);
                pv.template operator()<1, 2>(kb);
                __syncthreads();
                land.template operator()<1>(held, kb + 1);
            } else {
                // A barrier says both that a part is used and that the next one is there; the one
                // after that takes its place. The next keys wait in registers while the values are
                // summed: the scores leave theirs free.
                qk_softmax.template operator()<0, 1>(kb);
                __syncthreads();
                issue_part.template operator()<kPromptValuesLow>(kb);
                qk_softmax.template operator()<1, 2>(kb);
                cp_wait<0>();
                __syncthreads();
                issue_part.template operator()<kPromptValuesHigh>(kb);
                typename Codec::template Held<Threads> keys;
                ask.template operator()<0>(keys, kb + 1);
                pv.template operator()<0, 1>(kb);
                cp_wait<0>();
                __syncthreads();
                land.template operator()<0>(keys, kb + 1);
                ask.template operator()<1>(keys, kb + 1);
                pv.template operator()<1, 2>(kb);
                __syncthreads();
                land.template operator()<1>(keys, kb + 1);
            }
        }
    };

    if constexpr (Parallel) {
        take_tiles(first_tile, end_tile);
        if (Shape::kStaging && warp >= Warps) { return; }
        const float sums[2]   = {warp_sum<4>(running_l0, FullMask),
                                 warp_sum<4>(running_l1, FullMask)};
        const float maxima[2] = {running_m0, running_m1};
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int row = gid + 8 * r, token = rows.token(row), q_head = rows.query_head(row);
            const float to_mean = causal_prompt_mean_scale(sums[r], acc_shift);
            if (blocks.partial.values && token >= row_end) { continue; }
            if constexpr (Codec::kRotatedValues) {
                if (!blocks.partial.values) { // a call of one block
                    float4 whole[DBlocks];
#pragma unroll
                    for (int b = 0; b < DBlocks; ++b) {
                        const float4 v = lane_values(b, r);
                        const float2 m0 =
                            causal_prompt_halves(make_float2(v.x * to_mean, v.y * to_mean));
                        const float2 m1 =
                            causal_prompt_halves(make_float2(v.z * to_mean, v.w * to_mean));
                        whole[b] = make_float4(m0.x, m0.y, m1.x, m1.y);
                    }
                    turn_back(whole);
#pragma unroll
                    for (int b = 0; b < DBlocks; ++b) store_row(rows, row, b, whole[b]);
                    continue;
                }
            }
            if (blocks.partial.values && lid == 0 && side == 0) {
                const auto stat = causal_stat_index<Geometry>(q_head, token, split, width);
                store_vec(&blocks.partial.stats[stat], make_float2(maxima[r], sums[r]));
            }
#pragma unroll
            for (int i = 0; i < DBlocks; ++i) {
                const int b       = i + side * DBlocks;
                const float4 v    = lane_values(i, r);
                const unsigned v0 = pack_f16x2(v.x * to_mean, v.y * to_mean);
                const unsigned v1 = pack_f16x2(v.z * to_mean, v.w * to_mean);
                if (!blocks.partial.values) { // a call of one block
                    const float2 m0 = __half22float2(load_vec<__half2>(&v0));
                    const float2 m1 = __half22float2(load_vec<__half2>(&v1));
                    store_row(rows, row, b, make_float4(m0.x, m0.y, m1.x, m1.y));
                    continue;
                }
                __half* values = &blocks.partial.values[causal_partial_index<Geometry>(
                    q_head, b * 16, token, split, width)];
                if constexpr (Codec::kInterleaved) {
                    store_vec(values + 4 * lid, make_uint2(v0, v1));
                } else {
                    store_vec(values + 2 * lid, v0);
                    store_vec(values + 8 + 2 * lid, v1);
                }
            }
        }
    } else {
        // Folds the block just swept into its rows' state. A row is written out after the block of
        // its last key; until then its state waits in the workspace for the next block: a lane's
        // part is a vector for each 16-dimension block, four values of each of its two rows, and
        // one of their maxima and sums.
        const auto fold = [&](int block, int begin, int end) {
            const auto at = rows_again();
            const int gid = (at.tid & 31) >> 2;
            uint4* state =
                blocks.state +
                (static_cast<std::int64_t>(at.head) * div_up(width, 16) + at.first / 16) *
                    (kCausalPromptStateVectors * 32) +
                (at.tid & 31);
            // The state comes back in the codec's parts, a round trip each, in which the SM has
            // nothing else to do.
            constexpr int kPart = DBlocks / Codec::kStateParts;
            uint4 before[kPart];
            const auto load_part = [&](int part) {
#pragma unroll
                for (int i = 0; i < kPart; ++i) {
                    before[i] = block > 0 ? load_vec<uint4>(state + (part + i) * 32)
                                          : make_uint4(0U, 0U, 0U, 0U);
                }
            };
            float4 stats = make_float4(-CUDART_INF_F, -CUDART_INF_F, 0.0f, 0.0f);
            if (block > 0) {
                stats = load_vec<float4>(reinterpret_cast<const float4*>(state) + DBlocks * 32);
            }
            if constexpr (Codec::kStateParts == 1) load_part(0);
            const float sums[2]             = {warp_sum<4>(running_l0, FullMask),
                                               warp_sum<4>(running_l1, FullMask)};
            const CausalPromptFold folds[2] = {
                causal_prompt_fold(stats.x, stats.z, running_m0, sums[0], scale_l2),
                causal_prompt_fold(stats.y, stats.w, running_m1, sums[1], scale_l2)};
            const float to_mean[2] = {causal_prompt_mean_scale(sums[0], acc_shift),
                                      causal_prompt_mean_scale(sums[1], acc_shift)};
            const auto fold_values = [&](int b, uint4 values) {
                const unsigned pairs[2][2] = {{values.x, values.y}, {values.z, values.w}};
                float (&a)[2][4]           = acc[b];
#pragma unroll
                for (int r = 0; r < 2; ++r) {
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int i       = 2 * r + j;
                        const float2 v    = __half22float2(load_vec<__half2>(&pairs[r][j]));
                        const float2 m    = make_float2(a[0][i] * to_mean[r], a[1][i] * to_mean[r]);
                        const float2 mean = causal_prompt_halves(m);
                        const float2 to = make_float2(folds[r](v.x, mean.x), folds[r](v.y, mean.y));
                        const float2 kept = causal_prompt_halves(to);
                        a[0][i]           = kept.x;
                        a[1][i]           = kept.y;
                    }
                }
            };
#pragma unroll
            for (int part = 0; part < DBlocks; part += kPart) {
                if constexpr (Codec::kStateParts > 1) load_part(part);
#pragma unroll
                for (int i = 0; i < kPart; ++i) fold_values(part + i, before[i]);
            }
            if (block == 0 || warp_min_qabs < end * Bc) {
                const int qabs[2] = {qabs0, qabs1};
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    if (qabs[r] >= end * Bc || (block > 0 && qabs[r] < begin * Bc)) { continue; }
                    if constexpr (Codec::kRotatedValues) {
                        float4 whole[DBlocks];
#pragma unroll
                        for (int b = 0; b < DBlocks; ++b) whole[b] = lane_values(b, r);
                        turn_back(whole);
#pragma unroll
                        for (int b = 0; b < DBlocks; ++b) store_row(at, gid + 8 * r, b, whole[b]);
                        continue;
                    }
#pragma unroll
                    for (int b = 0; b < DBlocks; ++b)
                        store_row(at, gid + 8 * r, b, lane_values(b, r));
                }
            }
            if (warp_active && warp_max_qabs >= end * Bc) {
#pragma unroll
                for (int b = 0; b < DBlocks; ++b) {
                    const float (&a)[2][4] = acc[b];
                    store_vec(state + b * 32,
                              make_uint4(pack_f16x2(a[0][0], a[1][0]), pack_f16x2(a[0][1], a[1][1]),
                                         pack_f16x2(a[0][2], a[1][2]),
                                         pack_f16x2(a[0][3], a[1][3])));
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

        // The folds stay out of the tile loop: inside it they cost its registers.
        for (int block = 0;; ++block) {
            // From the block's number and the KV head alone: the same in every thread to the
            // compiler too, which then keeps the tile loop's addresses in uniform registers.
            const int begin = blocks.cuts.begin(block, kv_head);
            const int end   = min(blocks.cuts.begin(block + 1, kv_head), end_tile);
            take_tiles(begin, end);
            // Warps with no key in the block only keep the barriers.
            if (block == 0 || (warp_active && warp_max_qabs >= begin * Bc)) fold(block, begin, end);
            if (end == end_tile) { break; }
        }
    }
}

// The rows of a parallel launch: a warp folds one row's `blocks` partials in order, as a sweep's
// CTA does, into the state the launch before left in partial `state` (`first`: none did), and
// leaves it there again or writes the row out (`last`).
// Rotated: the partials are in the cache's Hadamard basis, and the row is turned back.
// Panel: an entire parallel row fits the four-block lookahead.
// There is no state to resume or spill, and no second group.
template <class G, bool Scan = false, bool Rotated = false, int Panel = 0>
__global__ __launch_bounds__(256) void causal_prompt_merge_kernel(
    CausalPromptPartials partial, CausalPromptMetadata metadata, std::int32_t width,
    std::int32_t blocks, std::int32_t state, bool first, bool last, float scale,
    __nv_bfloat16* __restrict__ out) {
    static_assert(Panel == 0 || (!Scan && Panel >= 2 && Panel <= 4));
    if constexpr (Panel) blocks = Panel;
    constexpr int kAhead = Panel ? Panel : 4; // blocks whose values are in flight together
    const int lane       = threadIdx.x & 31;
    const int row        = static_cast<int>(blockIdx.x) * 8 + static_cast<int>(threadIdx.x >> 5);
    const int head       = row % G::QHeads;
    const int token      = row / G::QHeads;
    if (token >= width) { return; }
    const bool valid     = token < metadata.valid_tokens(width);
    const float scale_l2 = scale * kLog2E;
    // A lane has 16 dimensions of its row side by side, as eight pairs.
    const auto pairs_of = [&](int block) {
        return reinterpret_cast<uint4*>(
            &partial.values[causal_partial_index<G>(head, lane * 8, token, block, width)]);
    };
    const auto state_stat = causal_stat_index<G>(head, token, state, width);
    float values[8];
    const auto unpack = [](uint4 v, float (&to)[8]) {
        const float2 a = __half22float2(load_vec<__half2>(&v.x));
        const float2 b = __half22float2(load_vec<__half2>(&v.y));
        const float2 c = __half22float2(load_vec<__half2>(&v.z));
        const float2 d = __half22float2(load_vec<__half2>(&v.w));
        to[0] = a.x, to[1] = a.y, to[2] = b.x, to[3] = b.y;
        to[4] = c.x, to[5] = c.y, to[6] = d.x, to[7] = d.y;
    };
    const auto pack = [&]() {
        return make_uint4(pack_f16x2(values[0], values[1]), pack_f16x2(values[2], values[3]),
                          pack_f16x2(values[4], values[5]), pack_f16x2(values[6], values[7]));
    };
    unpack((Panel || first) ? make_uint4(0U, 0U, 0U, 0U) : load_vec<uint4>(pairs_of(state)),
           values);
    const float2 before = (Panel || first) ? make_float2(-CUDART_INF_F, 0.0f)
                                           : load_vec<float2>(&partial.stats[state_stat]);
    float maximum = before.x;
    float sum     = before.y;
    for (int from = 0; valid && from < (Panel ? 1 : blocks); from += 32) {
        const auto stat     = causal_stat_index<G>(head, token, from + lane, width);
        const float2 own    = from + lane < blocks ? load_vec<float2>(&partial.stats[stat])
                                                   : make_float2(-CUDART_INF_F, 0.0f);
        if constexpr (Scan) {
            // A maximum depends on the preceding maxima but not on the running sum.
            // Scan them in the warp and calculate both rescalings before folding the values.
            const unsigned live = __ballot_sync(0xffffffffu, own.x != -CUDART_INF_F);
            const int end       = 32 - __clz(live);
            if (!end) continue;
            float prefix = fmaxf(maximum, own.x);
#pragma unroll
            for (int step = 1; step < 32; step *= 2) {
                const float m = __shfl_up_sync(0xffffffffu, prefix, step);
                if (lane >= step) prefix = fmaxf(m, prefix);
            }
            const float peer   = __shfl_up_sync(0xffffffffu, prefix, 1);
            const float prev   = lane == 0 ? maximum : peer;
            const float scaled = __fmul_rn(prefix, scale_l2);
            const float keep =
                prev == -CUDART_INF_F ? 0.0f : causal_prompt_rescale(prev, scaled, scale_l2);
            const float take =
                prev == -CUDART_INF_F
                    ? own.y
                    : __fmul_rn(own.y, causal_prompt_rescale(own.x, scaled, scale_l2));
            const int initial = maximum == -CUDART_INF_F ? __ffs(live) - 1 : -1;
            maximum           = __shfl_sync(0xffffffffu, prefix, 31);
            for (int i = 0; i < end; i += kAhead) {
                // Keep the full panel free of per-block predicates. The tail may contain holes.
                const auto fold_panel = [&]<bool Full>() {
                    uint4 tiles[kAhead];
#pragma unroll
                    for (int j = 0; j < kAhead; j++)
                        if (Full || i + j < end) tiles[j] = load_vec<uint4>(pairs_of(from + i + j));
#pragma unroll
                    for (int j = 0; j < kAhead; j++) {
                        if (!Full && !(live & (1u << (i + j)))) continue;
                        const float kept    = __fmul_rn(sum, __shfl_sync(0xffffffffu, keep, i + j));
                        const float taken   = __shfl_sync(0xffffffffu, take, i + j);
                        sum                 = kept + taken;
                        const float inverse = sum > 0.0f ? __frcp_rn(sum) : 0.0f;
                        const CausalPromptFold fold{maximum, sum, __fmul_rn(kept, inverse),
                                                    i + j == initial ? 1.0f
                                                                     : __fmul_rn(taken, inverse)};
                        float block[8];
                        unpack(tiles[j], block);
#pragma unroll
                        for (int l = 0; l < 8; l += 2) {
                            const auto v  = causal_prompt_halves(make_float2(
                                fold(values[l], block[l]), fold(values[l + 1], block[l + 1])));
                            values[l]     = v.x;
                            values[l + 1] = v.y;
                        }
                    }
                };
                constexpr unsigned mask = (1u << kAhead) - 1;
                if (((live >> i) & mask) == mask)
                    fold_panel.template operator()<true>();
                else
                    fold_panel.template operator()<false>();
            }
        } else {
            const float lanes_m = own.x;
            const float lanes_l = own.y;
            for (int i = 0; i < (Panel ? kAhead : 32) && from + i < blocks; i += kAhead) {
                uint4 part[kAhead];
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    part[j] = from + i + j < blocks ? load_vec<uint4>(pairs_of(from + i + j))
                                                    : make_uint4(0U, 0U, 0U, 0U);
                }
#pragma unroll
                for (int j = 0; j < kAhead; ++j) {
                    const float block_maximum = __shfl_sync(0xffffffffu, lanes_m, i + j);
                    const float block_sum     = __shfl_sync(0xffffffffu, lanes_l, i + j);
                    if (block_maximum == -CUDART_INF_F) { continue; } // past the row's last key
                    if constexpr (Panel) {
                        if (j == 0) {
                            // The block mean was already rounded to FP16.
                            // The initial fold multiplies it by one and
                            // adds positive zero, including for -0 inputs.
                            maximum = fmaxf(-CUDART_INF_F, block_maximum);
                            sum     = __fadd_rn(0.f, block_sum);
                            unpack(part[j], values);
#pragma unroll
                            for (float& x : values) x = __fadd_rn(0.f, x);
                            continue;
                        }
                    }
                    const auto fold =
                        causal_prompt_fold(maximum, sum, block_maximum, block_sum, scale_l2);
                    maximum = fold.maximum;
                    sum     = fold.sum;
                    float block[8];
                    unpack(part[j], block);
#pragma unroll
                    for (int k = 0; k < 8; ++k) { values[k] = fold(values[k], block[k]); }
                    unpack(pack(), values); // causal_prompt_halves
                }
            }
        }
    }
    if (Panel || last) {
        if constexpr (Rotated) normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
        for (int k = 0; k < 8; ++k) values[k] *= kCausalPromptStateUnit;
        store_vec(reinterpret_cast<uint4*>(out + causal_q_index<G>(head, lane * 8, token)),
                  make_uint4(pack_bf16x2(values[0], values[1]), pack_bf16x2(values[2], values[3]),
                             pack_bf16x2(values[4], values[5]), pack_bf16x2(values[6], values[7])));
        return;
    }
    store_vec(pairs_of(state), pack());
    if (lane == 0) { store_vec(&partial.stats[state_stat], make_float2(maximum, sum)); }
}

} // namespace ninferno::ops::detail
