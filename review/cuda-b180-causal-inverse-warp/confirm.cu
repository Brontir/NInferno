#include "bench.h"
#include <math_constants.h>
namespace fold {
inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;

    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) { return x; }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();

    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) { x = warp_reduce_sum<Warps>(x); }
    return x;
}

template <class T>
__host__ __device__ constexpr T div_up(T x, T d) {
    static_assert(std::is_integral_v<T>, "div_up requires an integral type");
    return x / d + static_cast<T>(x % d != 0);
}

template <class T>
__host__ __device__ constexpr T round_up(T x, T multiple) {
    static_assert(std::is_integral_v<T>, "round_up requires an integral type");
    return div_up(x, multiple) * multiple;
}

__device__ __forceinline__ float exp2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }


// One query row's own aligned splits (CausalKvPartition::aligned_row): split j owns the keys
// [j << shift, (j + 1) << shift) and the row runs `splits` of them (0: the row stores none).
struct CausalAlignedRow {
    int shift  = 6;
    int splits = 0;

    // A key tile starting at k0 (past the CTA's first) closes one of the row's splits when the
    // row splits finer than the CTA (2^tile_shift keys) and k0 is on the row's split boundary.
    __host__ __device__ bool closes(int k0, int tile_shift) const {
        return shift < tile_shift && (k0 & ((1 << shift) - 1)) == 0;
    }
    // The row's split holding `key`.
    __host__ __device__ int split_of(int key) const { return key >> shift; }
    __host__ __device__ bool stores(int split) const { return split < splits; }
};

// Capture reserves partials for the largest live row. Producer and merge use
// the same live count; a wider capture never changes a row's work partition.
struct CausalKvPartition {
    static constexpr int kMaxSplits = 256;
    // Aligned splits: a token seeing v keys splits them every 2^aligned_key_shift(v) keys from
    // position 0, at most kAlignedSplits of them, each a power of two of at least 512 keys. The
    // partition follows the token's own position only (never the KV row a session sized from free
    // memory, the call that carries it, nor the card): up to 32768 keys a split holds 512 keys,
    // up to 65536 1024, ..., 256K 4096, 1M 16384.
    static constexpr int kAlignedSplits = 64;
    // 512 keys: a split's fixed traffic, its query tile in (BF16), its FP32 partial out and the
    // merge reading it back (32 rows x 256 dims x 10 bytes = 80 KiB for the grouped CTA), is at
    // most a sixth of the BF16 keys and values it streams (512 x 256 x 4 bytes = 512 KiB). The
    // 64-key minimum this replaced cost the fixed work 1.25x the streamed bytes and launched up to
    // 8x the CTAs and partials of a prefill chunk below 32K keys (A100 exact prefill -6 % against
    // the row-aligned splits of a 32K session, which split every 512 keys there). A decode
    // splits as a prefill does: from 32K keys on it runs the 32..64 splits it had before.
    static constexpr int kAlignedMinKeyShift = 9;
    // The most keys an aligned split is sized for: no call sees more
    // (kCausalAttentionMaximumVisibleKeys: 1M keys under YaRN), so more keys split as these do,
    // every 16384 keys.
    static constexpr int kAlignedMaxVisibleKeys = 1 << 20;
    int capacity                                = 1;
    int target                                  = 1;
    // log2 of the minimum KV keys per split: 64 keys on every geometry and width (the wave target
    // already bounds the split count, and a larger minimum starves short windows). An aligned
    // partition takes its shift from the visible keys instead (aligned_key_shift).
    int key_shift = 6;
    // Aligned (the invariant route profile, prefill_routes.h): split s of a token seeing v keys
    // owns the keys [s << aligned_key_shift(v), (s + 1) << aligned_key_shift(v)), so a token's
    // partial sums and their merge do not depend on the window, width, batch or KV row of the call
    // that carries it. Otherwise the window's key tiles are spread evenly over the active splits.
    // The kernels take the mode as a template argument (Aligned): the aligned_* members serve the
    // aligned instances, active and first_tile the others.
    bool aligned = false;

    // The splits of a window of `visible` keys (not aligned).
    __host__ __device__ int active(int visible) const {
        const int count = (visible + (1 << key_shift) - 1) >> key_shift;
        return count < target ? count : target;
    }

    // The first of `tiles` key tiles of `tile_keys` keys that split `split` of `splits` owns (not
    // aligned: every launch of an aligned partition takes an Aligned instance, which uses
    // aligned_first_tile, and the other instances refuse it on the host); split + 1 gives the end
    // of its range.
    __host__ __device__ int first_tile(int split, int tiles, int splits, int) const {
        return split * tiles / splits;
    }

    // log2 of the keys an aligned split owns for `visible` keys: 9..14, 9 up to 32768 keys, then
    // one more each time the keys double.
    __host__ __device__ static constexpr int aligned_key_shift(int visible) {
        const int keys = visible < kAlignedMaxVisibleKeys ? visible : kAlignedMaxVisibleKeys;
        int shift      = kAlignedMinKeyShift;
        while ((kAlignedSplits << shift) < keys) ++shift;
        return shift;
    }

    // The aligned splits a token seeing `visible` keys runs (at most kAlignedSplits).
    __host__ __device__ static constexpr int aligned_active(int visible) {
        const int shift = aligned_key_shift(visible);
        return (visible + (1 << shift) - 1) >> shift;
    }

    // The first of `tiles` key tiles of `tile_keys` keys that aligned split `split` owns over a
    // window of `window` keys; split + 1 gives the end of its range.
    __host__ __device__ static int aligned_first_tile(int split, int tiles, int tile_keys,
                                                      int window) {
        const int tile = (split << aligned_key_shift(window)) / tile_keys;
        return tile < tiles ? tile : tiles;
    }

    // The aligned splits of the query row at `position` (negative: a row that stores none).
    __host__ __device__ static CausalAlignedRow aligned_row(int position) {
        if (position < 0) return {kAlignedMinKeyShift, 0};
        return {aligned_key_shift(position + 1), aligned_active(position + 1)};
    }

    // The splits a window of `visible` keys runs, in either mode (the host's checks).
    __host__ __device__ int splits(int visible) const {
        return aligned ? aligned_active(visible) : active(visible);
    }

    // The most aligned splits a token seeing up to max_visible_keys keys runs: 64 at 32768 keys
    // and past them (every v > 32768 runs at most 64), fewer below.
    static constexpr int aligned_capacity(int max_visible_keys) {
        const int keys  = (1 << kAlignedMinKeyShift) - 1;
        const int count = (max_visible_keys + keys) >> kAlignedMinKeyShift;
        return count < kAlignedSplits ? count : kAlignedSplits;
    }

    // The launch capacity a partition needs for calls seeing up to max_visible_keys keys.
    int capacity_for(int max_visible_keys) const {
        return aligned ? aligned_capacity(max_visible_keys) : active(max_visible_keys);
    }

    static CausalKvPartition aligned_to_positions(int max_visible_keys) {
        CausalKvPartition partition{1, kMaxSplits, kAlignedMinKeyShift, true};
        partition.capacity = aligned_capacity(max_visible_keys);
        return partition;
    }
};

inline constexpr int causal_partition_target(std::int64_t cta_budget, int independent_tiles) {
    return static_cast<int>(
        std::clamp<std::int64_t>(cta_budget / independent_tiles, 1, CausalKvPartition::kMaxSplits));
}


struct Bf16KvLivePartition {
    int splits;
    int keys_per_split;
};

// Capture fixes capacity; producer and merge derive the same partition from
// the live row length, including ragged batches and Graph replay.
struct Bf16KvPartition {
    int capacity      = 1;
    int normal_target = 1;
    int long_target   = 1;
    int key_rows      = 32;
    // Aligned (the invariant route profile): a token seeing v keys splits them every
    // 2^CausalKvPartition::aligned_key_shift(v) keys from position 0, as
    // CausalKvPartition::aligned_to_positions does (the kernels' Aligned instances, aligned_live).
    // Otherwise the window is spread over the targets (live).
    bool aligned     = false;

    __host__ __device__ Bf16KvLivePartition live(int visible) const {
        const int target  = visible >= 32768 ? long_target : normal_target;
        const int rounded = round_up(div_up(visible, target), key_rows);
        const int keys    = rounded < 64 ? 64 : rounded;
        return {div_up(visible, keys), keys};
    }

    __host__ __device__ static Bf16KvLivePartition aligned_live(int visible) {
        const int keys = 1 << CausalKvPartition::aligned_key_shift(visible);
        return {div_up(visible, keys), keys};
    }

    // Between key-tile rounding points, the split count grows with length. A
    // complete target*chunk boundary reaches target; otherwise high is maximal.
    int interval_capacity(int low, int high, int target) const {
        if (low > high) return 0;
        const int boundary = high / (target * key_rows) * (target * key_rows);
        if (boundary >= low && boundary >= target * 64) return target;
        return live(high).splits;
    }
};


// The natural merges' column chunk (causal_merge.cuh, dense/causal_cache/bf16/merge.cuh). A CTA
// merges DChunk output columns of one query head and token over every split, so the grid is
// query heads x 256 / DChunk x tokens CTAs of 256 threads (kernel-proposals.md, entry O).
//
// The chunk is chosen by the law of entry O, Variant 3: the time of the most loaded SM at each
// chunk, from two of its terms.
// - Issue. Every CTA runs the same fixed work whatever its chunk: the prologue, the two-stage
//   fetch, the head's statistics, a stage's store and the epilogue. The SASS of the W = 1
//   instances counts it at kCausalMergeFixedWarpInstructions a warp, and 8 warps a CTA. Each
//   further stage adds kCausalMergeStageWarpInstructions a warp, and each split
//   kCausalMergeSplitInstructions a warp that owns columns (DChunk / 32 warps). An SM issues at
//   most 4 warp instructions a clock, so its k CTAs take at least k x instructions / 4 clocks.
// - Bytes. Its k CTAs stream k x splits x DChunk x 4 bytes at one SM's fill rate of 32 B/clk
//   (sm_rate_facts.json).
// k = ceil(CTAs / SMs). The narrow chunk divides the bytes and the chain by four, but every narrow
// CTA repeats the fixed work. So it pays only where each narrow CTA has an SM to itself, or where
// the wide chunk's bytes cost more than the fixed work repeated on a shared SM.
//
// The RTX 3060 refuted the bytes-only rule this replaced (#867): at a decode token it ran 64
// narrow CTAs on 28 SMs, three a SM, and was slower than at 256 columns. With the law, a decode
// token of 16 query heads narrows on the boards from 64 SMs up and keeps 256 columns below that.
// The L2 round trip that both chunks share is left out, so a tie within it can fall either way.
// A merge that stores whole rotated rows (whole_rows: the NVFP4 and K8V4 inverse rotation) keeps
// 256 columns. The chunk changes which CTA sums a column, never the order of its sum: the output
// is the same bits either way.
inline constexpr int kCausalMergeNarrowDChunk = 64;
// SASS counts, per warp, of the 256-thread merge. Their source (#867):
// - the instances: causal_natural_merge_kernel<CausalGeometry<256, 16, 4>, D, false, false,
//   false, false> at D = 64 and 256 (the decode-token form; both chunks give the same counts);
// - the commands: `nvcc -std=c++20 -O3 -cubin -arch=sm_XX` (CUDA 13.2) of a file that takes their
//   addresses, then `cuobjdump -sass` (CUDA 13.1);
// - fixed work: the static instructions from the entry to the end of the first stage's refetch
//   (the twelfth LDG.E.128), plus those from the last barrier to the final EXIT. That is
//   sm_75 500, sm_86 497, sm_89 497, sm_120a 391 (CUDA 13.2); CUDA 13.4 (the stands' and the
//   release's nvcc) makes sm_75's 501 (RTX 2080 Ti, ninferno_causal_merge_counts_test); the other
//   three were not recounted under 13.4 (their builds' test checks them against F); CUDA 12.8 (the
//   sm_70 build's nvcc: CUDA 13 compiles no sm_70) makes sm_70's 515, stage 67 (Quadro GV100);
// - a further stage: from the barrier after the first chain to the sixteenth LDG.E.128. That is
//   sm_75 65, sm_86 74, sm_89 74, sm_120a 67, rounded to 70;
// - a split: the chain's x16 body is 60 instructions (weight, test, value, FFMA), 3.75 a split,
//   rounded up to 4.
// One F = 515 serves every architecture, the largest count, so a board is never priced as
// narrowing more cheaply than its SASS says. sm_120a's own 391 is deliberately not used: on the
// RTX 5090 and 5070 Ti it changes no decision at W 1-11 with the wave partition's splits. At
// W = 1 a board's decision moves only for F under 210 (RTX 4070 Ti; 119 on the 4060 Ti, 61 on the
// 3060), far below every count. At large split counts F moves the narrow-versus-wide boundary of
// a call (256 columns on 28 SMs narrow from 148 splits at F 501, from 152 at 515:
// test_causal_merge_order's asserts). ninferno_causal_merge_counts_test checks them on every build
// (tools/kernel_facts/merge_counts.py, #872): it counts the two instances in the build's own
// binary by the rule above and fails where the fixed work exceeds F or a stage lies more than
// 10 % from 70, so a compiler bump or a kernel edit that moves them is seen.
inline constexpr std::int64_t kCausalMergeFixedWarpInstructions = 515;
inline constexpr std::int64_t kCausalMergeStageWarpInstructions = 70;
inline constexpr std::int64_t kCausalMergeSplitInstructions     = 4;
// One stage: CausalMergeColumns::kStageFloats.
inline constexpr std::int64_t kCausalMergeStageFloats = 4096;

// The most loaded SM's clocks at `d_chunk` columns, by the issue and bytes terms above. The CTAs
// are counted at 256 columns (ctas_at_256 = query heads x columns), and `splits` is the
// partition's capacity.
[[nodiscard]] constexpr std::int64_t causal_merge_sm_clocks(int d_chunk, std::int64_t ctas_at_256,
                                                            int splits, int sms) {
    const std::int64_t ctas      = ctas_at_256 * (256 / d_chunk);
    const std::int64_t per_sm    = (ctas + sms - 1) / sms;
    const std::int64_t s         = splits < 1 ? 1 : splits;
    const std::int64_t per_stage = kCausalMergeStageFloats / d_chunk;
    const std::int64_t stages    = (s + per_stage - 1) / per_stage;
    const std::int64_t warp_instructions =
        8 * (kCausalMergeFixedWarpInstructions + kCausalMergeStageWarpInstructions * (stages - 1)) +
        (d_chunk / 32) * kCausalMergeSplitInstructions * s;
    const std::int64_t issue = per_sm * warp_instructions / 4;
    const std::int64_t bytes = per_sm * s * d_chunk * 4 / 32;
    return issue > bytes ? issue : bytes;
}

[[nodiscard]] constexpr int causal_merge_d_chunk(int schedule_d_chunk, bool whole_rows,
                                                 int query_heads, std::int64_t columns, int splits,
                                                 int sms) {
    if (whole_rows || schedule_d_chunk != 256 || sms < 1) return schedule_d_chunk;
    const std::int64_t ctas = static_cast<std::int64_t>(query_heads) * columns;
    return causal_merge_sm_clocks(kCausalMergeNarrowDChunk, ctas, splits, sms) <
                   causal_merge_sm_clocks(256, ctas, splits, sms)
               ? kCausalMergeNarrowDChunk
               : schedule_d_chunk;
}

template <class G>
__device__ __forceinline__ std::int64_t causal_q_index(int head, int d, int token = 0) {
    return d + static_cast<std::int64_t>(G::kHeadDim) *
                   (head + static_cast<std::int64_t>(G::QHeads) * token);
}

template <class G>
__device__ __forceinline__ std::int64_t causal_new_index(int head, int d, int token = 0) {
    return d + static_cast<std::int64_t>(G::kHeadDim) *
                   (head + static_cast<std::int64_t>(G::KVHeads) * token);
}

template <class G>
__device__ __forceinline__ std::int64_t causal_partial_index(int head, int d, int token, int split,
                                                             int tokens) {
    return d + static_cast<std::int64_t>(G::kHeadDim) *
                   (head + static_cast<std::int64_t>(G::QHeads) *
                               (token + static_cast<std::int64_t>(tokens) * split));
}

template <class G>
__device__ __forceinline__ std::int64_t causal_stat_index(int head, int token, int split,
                                                          int tokens) {
    return head + static_cast<std::int64_t>(G::QHeads) *
                      (token + static_cast<std::int64_t>(tokens) * split);
}

// The attention result, times sigmoid(*gate) when gate is set, bit-exact with ops::sigmoid_mul
// applied after the Op: that kernel reads the stored BF16 result, so this rounds first, widens
// back, multiplies in FP32 and rounds to nearest. Keeping the FP32 value would be more accurate
// and would move tokens. A masked column's zero is multiplied as well: 0 * sigmoid(g) is zero
// for every finite g, but the standalone multiply propagates a NaN gate.
__device__ __forceinline__ __nv_bfloat16 causal_gated_output(float value,
                                                             const __nv_bfloat16* gate) {
    const __nv_bfloat16 rounded = __float2bfloat16(value);
    if (gate == nullptr) return rounded;
    return __float2bfloat16_rn(__bfloat162float(rounded) * sigmoid(__bfloat162float(*gate)));
}

// The same, with the gate already loaded (the merges load it before their split loop): `gated`
// stands for a set gate pointer, `gate` for the value it holds.
__device__ __forceinline__ __nv_bfloat16 causal_gated_output(float value, bool gated,
                                                             __nv_bfloat16 gate) {
    const __nv_bfloat16 rounded = __float2bfloat16(value);
    if (!gated) return rounded;
    return __float2bfloat16_rn(__bfloat162float(rounded) * sigmoid(__bfloat162float(gate)));
}

struct CausalPartialView {
    float* acc;
    float* maximum;
    float* sum;
};

template <int DChunk, int Threads = 256>
struct Bf16KvMergeSchedule {
    static_assert(Threads == 128 || Threads == 256);
    static_assert(DChunk > 0 && DChunk <= Threads);
    static constexpr int kDChunk  = DChunk;
    static constexpr int kThreads = Threads;
    static constexpr int kWarps   = Threads / 32;
};


// Only warp zero computes the short row's maximum and denominator.
// Its lane-zero sum has the same tree as the block reduction. The
// block's remaining warp totals would be zero. All threads still load
// the column panels, join this barrier and consume the same weights.
template <bool Natural>
__device__ __forceinline__ float causal_merge_one_warp_stats(float stored_m, float stored_l,
                                                             int splits, float* weights,
                                                             float* scalars) {
    const int tid = threadIdx.x;
    if (tid < 32) {
        const float m       = tid < splits ? stored_m : -CUDART_INF_F;
        const float maximum = warp_max(m);
        const float l       = tid < splits ? stored_l : 0.f;
        const float weight  = l > 0.f && maximum > -CUDART_INF_F
                                  ? (Natural ? expf(m - maximum) : exp2_approx(m - maximum))
                                  : 0.f;
        const float denom   = warp_reduce_sum(l * weight);
        const float total   = __shfl_sync(0xffffffffu, denom, 0);
        if (tid == 0) scalars[1] = total;
        if (tid < splits) weights[tid] = total > 0.f ? weight : 0.f;
    }
    __syncthreads();
    return scalars[1];
}

// The split loop of the natural merges (causal_merge.cuh, dense/causal_cache/bf16/merge.cuh). The
// thread that owns output column d sums partial_acc[split][d] x weights[split] over the splits in
// split order and skips a split whose weight is zero, exactly as the per-thread loop this replaced
// did (one FFMA a split into one accumulator), so a column's sum keeps its bits. What changes is
// who reads the partials: every thread of the CTA loads 16-byte vectors of the next two stages of
// splits into registers while the owners sum the current stage out of shared memory. The old loop
// kept four 4-byte loads a thread in flight (sm_120a SASS: the x8 body issues two rounds of four),
// one L2 round trip a fourth of the splits; here a stage is 16 KiB a CTA and two are in flight,
// which is more than one SM's fill rate times its L2 latency on every card in gpu_facts, so the
// loop runs at the SM's fill rate (kernel-proposals.md, entry O).
//
// The loads are not gated by the weights: the first two stages go out before the statistics run,
// so their latency hides behind them. They read every split below `splits`, all inside the
// partials' allocation (the partition's capacity); a split with no keys for this row (its weight
// is zero) may hold another call's values, which the owners skip as before. The merges' statistics
// are read the same way, every split below the capacity before the live count is known. Both
// reads past the live splits are discarded, so compute-sanitizer --tool initcheck flags them where
// the attention kernel left those splits unwritten.
template <class Geometry, int DChunk, int Threads, bool Direct = false>
class CausalMergeColumns {
public:
    static_assert(DChunk % 4 == 0 && Geometry::kHeadDim % DChunk == 0 && DChunk <= Threads);
    static constexpr int kStageFloats = 4096; // 16 KiB of shared memory
    static constexpr int kStageSplits = kStageFloats / DChunk;
    static constexpr int kRowVectors  = DChunk / 4;
    static constexpr int kLoads       = kStageFloats / 4 / Threads;
    static_assert(kLoads >= 1 && kLoads * 4 * Threads == kStageFloats);

    // Issues the loads of the first two stages. `acc` is the token's batch row of the partials,
    // 16-byte aligned; `splits` is the CTA's live split count (uniform over the CTA).
    __device__ __forceinline__ CausalMergeColumns(const float* acc, int q_head, int d_start,
                                                  int token, int tokens, int splits)
        : acc_(acc), q_head_(q_head), d_start_(d_start), token_(token), tokens_(tokens),
          splits_(splits) {
        // Each split reads one contiguous scalar per owner. The 16
        // independent reads go out before the separate statistics warp.
        if constexpr (Direct) {
            static_assert(DChunk == Threads && DChunk == 256);
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                direct_[s] = s < splits_
                                 ? acc_[causal_partial_index<Geometry>(
                                       q_head_, d_start_ + int(threadIdx.x), token_, s, tokens_)]
                                 : 0.f;
            }
        } else {
            fetch(first_, 0);
            fetch(second_, kStageSplits);
        }
    }

    // Column d_start + threadIdx.x's weighted sum (meaningful for threadIdx.x < DChunk). Every
    // thread of the CTA calls it, after the weights are published (a barrier); `stage` holds
    // kStageFloats floats of shared memory.
    __device__ __forceinline__ float numerator(const float* weights, float* stage) {
        float sum = 0.0f;
        if constexpr (Direct) {
#pragma unroll
            for (int s = 0; s < 16; ++s) {
                if (s < splits_ && weights[s] != 0.f) sum += direct_[s] * weights[s];
            }
        } else {
            for (int base = 0; base < splits_; base += 2 * kStageSplits) {
                sum = consume(first_, base, weights, stage, sum);
                if (base + kStageSplits >= splits_) break;
                sum = consume(second_, base + kStageSplits, weights, stage, sum);
            }
        }
        return sum;
    }

private:
    __device__ __forceinline__ void fetch(float4 (&vectors)[kLoads], int base) const {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kLoads; ++j) {
            const int vector = tid + j * Threads;
            const int split  = base + vector / kRowVectors;
            const int d      = d_start_ + (vector % kRowVectors) * 4;
            vectors[j] =
                split < splits_
                    ? *reinterpret_cast<const float4*>(
                          acc_ + causal_partial_index<Geometry>(q_head_, d, token_, split, tokens_))
                    : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    // Sums the stage at `base` (held in `vectors`) into `sum`, and refills `vectors` with the
    // stage two ahead while the owners sum.
    __device__ __forceinline__ float consume(float4 (&vectors)[kLoads], int base,
                                             const float* weights, float* stage, float sum) {
        const int tid = static_cast<int>(threadIdx.x);
#pragma unroll
        for (int j = 0; j < kLoads; ++j)
            reinterpret_cast<float4*>(stage)[tid + j * Threads] = vectors[j];
        __syncthreads();
        fetch(vectors, base + 2 * kStageSplits);
        if (tid < DChunk) {
            const int count = splits_ - base < kStageSplits ? splits_ - base : kStageSplits;
            for (int s = 0; s < count; ++s) {
                const float weight = weights[base + s];
                if (weight != 0.0f) sum += stage[s * DChunk + tid] * weight;
            }
        }
        __syncthreads();
        return sum;
    }

    const float* acc_;
    int q_head_, d_start_, token_, tokens_, splits_;
    float direct_[Direct ? 16 : 1];
    float4 first_[kLoads], second_[kLoads];
};

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
template <class T, class V>
__device__ __forceinline__ void store_vec(T* ptr, V value) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    *reinterpret_cast<V*>(ptr) = value;
}

// Merge one query/head's split statistics once per CTA, from this thread's split's stored maximum
// and sum (loaded beside the positions; thread `tid` holds split `tid`). Published scalars are
// separate from the reduction/weight storage, so later writes cannot race another warp's scalar
// read.
template <class Schedule>
__device__ __forceinline__ float bf16_kv_merge_statistics(float stored_m, float stored_l,
                                                          int splits, float* weights,
                                                          float* warp_sums, float* scalars) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float m      = tid < splits ? stored_m : -CUDART_INF_F;
    const float warp_m = warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(tid < Schedule::kWarps ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? stored_l : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? exp2_approx(m - maximum) : 0.0f;
    const float denominator = block_reduce_sum<Schedule::kThreads>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

template <int Columns>
__device__ __forceinline__ void hadamard_d32_columns_inplace(float (&values)[Columns], int lane) {
    constexpr unsigned FullMask = 0xffffffffu;

    // (-value) + peer rounds exactly as peer - value, signed zeros included, so the lane's side of
    // the butterfly is a sign rather than a branch: a lane-dependent select around the shuffles
    // made ptxas guard each one with its own divergent branch (a short
    // prompt launch on an RTX 3090 43.7 -> 33.5 us).
#pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        const float sign = (lane & stride) == 0 ? 1.0f : -1.0f;
#pragma unroll
        for (int column = 0; column < Columns; ++column) {
            const float value = values[column];
            const float peer  = __shfl_xor_sync(FullMask, value, stride);
            values[column]    = __fadd_rn(__fmul_rn(sign, value), peer);
        }
    }
}

// Factorized H256 support for latency-oriented kernels that distribute one D256 row across four
// G64 warps. The H64 fragments are intentionally unnormalized; the final H4 leaf applies 2^-4.
__device__ __forceinline__ void hadamard_d64_fragment_inplace(float (&values)[2], int lane) {
    hadamard_d32_columns_inplace(values, lane);
    const float low  = values[0];
    const float high = values[1];
    values[0]        = __fadd_rn(low, high);
    values[1]        = __fsub_rn(low, high);
}

__device__ __forceinline__ float
normalized_hadamard_d256_group_value_from_h64(float x0, float x1, float x2, float x3, int group) {
    const float y0  = (group & 1) == 0 ? __fadd_rn(x0, x1) : __fsub_rn(x0, x1);
    const float y1  = (group & 1) == 0 ? __fadd_rn(x2, x3) : __fsub_rn(x2, x3);
    const float out = (group & 2) == 0 ? __fadd_rn(y0, y1) : __fsub_rn(y0, y1);
    return __fmul_rn(out, 0x1p-4f);
}

// One full warp owns one D256 row. Lane l carries dimensions l+32*r in values[r]. The fixed
// normalized Sylvester transform is shared by persistent K preparation and transient Q
// preparation; it never materializes an intermediate row outside registers.
__device__ __forceinline__ void normalized_hadamard_d256_inplace(float (&values)[8], int lane) {
    hadamard_d32_columns_inplace(values, lane);

#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }

#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}

// The same transform of several rows, row r's values at 8 r. Stage by stage over all of them: a
// warp issues the shuffles of the other rows while it waits for those of one.
template <int Values>
__device__ __forceinline__ void normalized_hadamard_d256_rows_inplace(float (&values)[Values],
                                                                      int lane) {
    static_assert(Values % 8 == 0);
    hadamard_d32_columns_inplace(values, lane);
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < Values; base += 2 * span) {
#pragma unroll
            for (int offset = 0; offset < span; ++offset) {
                const float low              = values[base + offset];
                const float high             = values[base + offset + span];
                values[base + offset]        = __fadd_rn(low, high);
                values[base + offset + span] = __fsub_rn(low, high);
            }
        }
    }
#pragma unroll
    for (float& value : values) { value = __fmul_rn(value, 0x1p-4f); }
}

constexpr int kCausalHeadDim=256;
__device__ __forceinline__ void causal_store_output(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}
// A warp converts one normalized row from the represented rotated V coordinates.
template <class G>
__device__ __forceinline__ void
causal_store_inverse_rotated_row(const float* row, __nv_bfloat16* out, int head, int token) {
    static_assert(G::kHeadDim == kCausalHeadDim);
    const int lane = threadIdx.x & 31;
    float values[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) values[r] = row[lane + 32 * r];
    normalized_hadamard_d256_inplace(values, lane);
#pragma unroll
    for (int r = 0; r < 8; ++r)
        causal_store_output(out + causal_q_index<G>(head, lane + 32 * r, token), values[r]);
}

template<int H>struct Geo{static constexpr int kHeadDim=256,QHeads=H;};
// The splits' maximum, the weights (published to `weights`, zero for a split that adds nothing)
// and their sum, from this thread's split's stored maximum and sum (loaded beside the positions,
// before the live split count is known; thread `tid` holds split `tid`).
__device__ __forceinline__ float causal_merge_natural_statistics(float stored_m, float stored_l,
                                                                 int splits, float* weights,
                                                                 float* warp_sums, float* scalars) {
    static_assert(CausalKvPartition::kMaxSplits <= 256);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const float m      = tid < splits ? stored_m : -CUDART_INF_F;
    const float warp_m = warp_max(m);
    if (lane == 0) warp_sums[warp] = warp_m;
    __syncthreads();
    if (warp == 0) {
        const float maximum = warp_max(tid < 8 ? warp_sums[tid] : -CUDART_INF_F);
        if (tid == 0) scalars[0] = maximum;
    }
    __syncthreads();
    const float maximum     = scalars[0];
    const float l           = tid < splits ? stored_l : 0.0f;
    const float weight      = l > 0.0f && maximum > -CUDART_INF_F ? expf(m - maximum) : 0.0f;
    const float denominator = block_reduce_sum<256>(l * weight, warp_sums);
    if (tid == 0) scalars[1] = denominator;
    __syncthreads();
    const float total = scalars[1];
    if (tid < splits) weights[tid] = total > 0.0f ? weight : 0.0f;
    __syncthreads();
    return total;
}

// One CTA merges DChunk output columns of one query head and token over the live splits. The
// loads that do not depend on each other go out together: the positions, the splits' maxima and
// sums, the gate and the first two stages of partials (CausalMergeColumns), so a call waits on
// about two L2 round trips before its split loop, not five.
template <class Geometry, int DChunk, bool MultiBatch, bool Masked, bool InverseRotation,
          bool Aligned = false, bool ShortStats = false, bool DirectColumns = false>
__launch_bounds__(256) __global__
    void causal_natural_merge_kernel(const float* partial_acc, const float* partial_m,
                                     const float* partial_l, const std::int32_t* positions,
                                     const std::int32_t* valid_columns, std::int32_t tokens,
                                     std::int32_t batch_size, CausalKvPartition partition,
                                     __nv_bfloat16* out, const __nv_bfloat16* gate) {
    static_assert(Geometry::kHeadDim == kCausalHeadDim);
    static_assert(DChunk > 0 && DChunk <= kCausalHeadDim);
    static_assert(!InverseRotation || DChunk == kCausalHeadDim);
    using Columns = CausalMergeColumns<Geometry, DChunk, 256, DirectColumns>;
    static_assert(Columns::kStageFloats == kCausalMergeStageFloats); // the chunk law's stage
    const int q_head      = static_cast<int>(blockIdx.x);
    const int d_start     = static_cast<int>(blockIdx.y) * DChunk;
    const int flat_column = static_cast<int>(blockIdx.z);
    int batch             = 0;
    int token             = flat_column;
    if constexpr (MultiBatch) {
        batch = flat_column / tokens;
        token = flat_column - batch * tokens;
    }
    const int tid         = static_cast<int>(threadIdx.x);
    const int split_count = partition.capacity;
    if (q_head >= Geometry::QHeads || token >= tokens) return;
    if constexpr (MultiBatch) {
        if (batch >= batch_size) return;
    }
    if constexpr (MultiBatch) {
        positions += static_cast<std::int64_t>(batch) * tokens;
        partial_acc +=
            static_cast<std::int64_t>(batch) * 256 * Geometry::QHeads * tokens * split_count;
        partial_m += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
        partial_l += static_cast<std::int64_t>(batch) * Geometry::QHeads * tokens * split_count;
    }
    // Every split the partials hold (the capacity), before the live count is known.
    const auto stat_index = causal_stat_index<Geometry>(q_head, token, tid, tokens);
    const float stored_m  = tid < split_count ? partial_m[stat_index] : -CUDART_INF_F;
    const float stored_l  = tid < split_count ? partial_l[stat_index] : 0.0f;
    // Aligned: each column merges the splits its own position runs
    // (CausalKvPartition::aligned_row), as a decode of that column alone does. Otherwise the
    // call's window sets the partition.
    const int window  = Aligned ? positions[token] + 1 : positions[tokens - 1] + 1;
    int output_column = token;
    if constexpr (MultiBatch) output_column += batch * tokens;
    const int d      = d_start + tid;
    const bool owner = tid < DChunk && d < 256;
    __nv_bfloat16 gate_value{};
    if constexpr (!InverseRotation) {
        if (gate && owner) gate_value = gate[causal_q_index<Geometry>(q_head, d, output_column)];
    }
    if constexpr (Masked) {
        const int absolute_column = token;
        if (absolute_column >= valid_columns[batch]) {
            if (owner) {
                const auto index = causal_q_index<Geometry>(q_head, d, output_column);
                out[index]       = causal_gated_output(0.0f, gate ? gate + index : nullptr);
            }
            return;
        }
    }

    const int active_splits =
        Aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    Columns columns(partial_acc, q_head, d_start, token, tokens, active_splits);
    __shared__ float weights[256], warp_sums[8], scalars[2];
    __shared__ __align__(16) float stage[Columns::kStageFloats];
    const float head_l =
        ShortStats
            ? causal_merge_one_warp_stats<true>(stored_m, stored_l, active_splits, weights, scalars)
            : causal_merge_natural_statistics(stored_m, stored_l, active_splits, weights, warp_sums,
                                              scalars);
    const float numerator = columns.numerator(weights, stage);
    if (!owner) return;

    const float value = head_l > 0.0F ? numerator / head_l : 0.0F;
    if constexpr (InverseRotation) {
        __shared__ float normalized[kCausalHeadDim];
        normalized[tid] = value;
        __syncthreads();
        if (tid < 32)
            causal_store_inverse_rotated_row<Geometry>(normalized, out, q_head, output_column);
    } else {
        const auto index = causal_q_index<Geometry>(q_head, d, output_column);
        out[index]       = causal_gated_output(value, gate != nullptr, gate_value);
    }
}

// Four or fewer partials. Each lane retains the eight columns it
// needs for the inverse H256 transform. No inter-warp row handoff.
template <class G>
__global__ void causal_short_rotated_kernel(CausalPartialView partial,
                                            const std::int32_t* positions,
                                            const std::int32_t* valid_columns, int width,
                                            CausalKvPartition partition, __nv_bfloat16* out) {
    constexpr int Slots = 4;
    const int lane = threadIdx.x, head = blockIdx.x, t = blockIdx.y, b = blockIdx.z;
    const int column = b * width + t;
    const auto dst   = causal_q_index<G>(head, lane, column);
    if (valid_columns && t >= valid_columns[b]) {
#pragma unroll
        for (int j = 0; j < 8; ++j) out[dst + 32 * j] = __float2bfloat16(0.f);
        return;
    }
    const auto stride = static_cast<std::int64_t>(width) * G::QHeads;
    const auto base   = stride * partition.capacity * b;
    const auto idx    = base + causal_stat_index<G>(head, t, lane, width);
    const float raw_m = lane < partition.capacity ? partial.maximum[idx] : -CUDART_INF_F;
    const float raw_l = lane < partition.capacity ? partial.sum[idx] : 0.f;
    const int window  = positions[b * width + (partition.aligned ? t : width - 1)] + 1;
    const int active =
        partition.aligned ? CausalKvPartition::aligned_active(window) : partition.active(window);
    const auto start = partial.acc + base * 256 + causal_partial_index<G>(head, lane, t, 0, width);
    float v[Slots][8]{};
#pragma unroll
    for (int i = 0; i < Slots; i++) {
        if (i < active) {
#pragma unroll
            for (int j = 0; j < 8; j++) v[i][j] = start[i * stride * 256 + 32 * j];
        }
    }
    const float m     = lane < active ? raw_m : -CUDART_INF_F;
    const float l     = lane < active ? raw_l : 0.f;
    const float max_m = warp_max<Slots>(fmaxf(m, -CUDART_INF_F));
    const float w     = l > 0.f && max_m > -CUDART_INF_F ? expf(m - max_m) : 0.f;
    const float total = __shfl_sync(kFullWarpMask, warp_reduce_sum<Slots>(l * w), 0);
    float x[8]{};
#pragma unroll
    for (int i = 0; i < Slots; ++i) {
        const float scale = __shfl_sync(kFullWarpMask, w, i);
        if (scale != 0.f) {
#pragma unroll
            for (int j = 0; j < 8; ++j) x[j] += v[i][j] * scale;
        }
    }
#pragma unroll
    for (float& a : x) a = total > 0.f ? a / total : 0.f;
    normalized_hadamard_d256_inplace(x, lane);
#pragma unroll
    for (int j = 0; j < 8; ++j) causal_store_output(out + dst + 32 * j, x[j]);
}

template<int H>
void run_case(int W,int batch,int cap,bool aligned,bool gated,bool masked,bool natural,int off,int variant){
    using G=Geo<H>;
    int nr=W*batch*H,n=nr*256;
    int window_unit=aligned?512:64;
    // K8V4 wave target. Choose H16 with K2 and H8 with K2.
    const int groups=(W+7)/8*(H==24?4:2)*batch;
    const bool two=W==1 || sms/groups*groups<sms*9/10;
    const int target=std::min(256,std::max(1,(two?2:1)*sms/groups));
    if(!aligned&&cap>target)return;
    const bool select=nr>=3*sms&&cap<=4;
    CausalKvPartition np{cap,aligned?256:target,aligned?9:6,aligned};
    Bf16KvPartition bp{cap,cap,cap,32,aligned};
    Buf<float> m(nr*cap),l(nr*cap),acc(n*cap);
    Buf<int> pos(W*batch),valid(batch);
    Buf<B> gate(n+off),out(n+off);
    std::vector<int> p(pos.n),live(batch,W);
    for(int b=0;b<batch;b++){
        if(masked)live[b]=b==batch-1&&batch>1?0:std::max(1,W-b-1);
        int last=(b==0?cap:std::max(1,cap-b))*window_unit;
        for(int j=0;j<W;j++)p[b*W+j]=last-W+j;
    }
    auto smax=vals<float>(m.n,2.f),sden=vals<float>(l.n),u=vals<float>(acc.n,.5f);
    auto gates=vals<B>(gate.n,2.f);
    for(size_t i=0;i<m.n;i++){
        int h=i%H;
        smax[i]=std::round(8.f*smax[i])*.125f;
        sden[i]=1.f+std::abs(sden[i]);
        if(h==0||(i%13)==9){smax[i]=-INFINITY;sden[i]=0;std::fill_n(u.data()+256*i,256,NAN);}
    }
    m.up(smax);l.up(sden);acc.up(u);pos.up(p);valid.up(live);gate.up(gates);
    auto partial=CausalPartialView{acc.p,m.p,l.p};
    auto* g=gated?gate.p+off:nullptr;
    auto* cols=masked?valid.p:nullptr;
    auto launch=[&](bool cand){
        if(cand&&select){
            causal_short_rotated_kernel<G><<<dim3(H,W,batch),32,0,s>>>(partial,pos.p,cols,W,np,out.p+off);
        }else{
            dim3 grid(H,1,W*batch);
            auto choose=[&]<bool M,bool Mask,bool A>(){
                auto fn=cap<=16?(cap>=8?causal_natural_merge_kernel<G,256,M,Mask,true,A,true,true>:
                                        causal_natural_merge_kernel<G,256,M,Mask,true,A,true>):
                                         causal_natural_merge_kernel<G,256,M,Mask,true,A>;
                fn<<<grid,256,0,s>>>(acc.p,m.p,l.p,pos.p,cols,W,batch,np,out.p+off,nullptr);
            };
            auto route=[&]<bool M,bool Mask>(){
                if(aligned)choose.template operator()<M,Mask,true>();
                else choose.template operator()<M,Mask,false>();
            };
            if(batch==1){
                if(masked)route.template operator()<false,true>();
                else route.template operator()<false,false>();
            }else{
                if(masked)route.template operator()<true,true>();
                else route.template operator()<true,false>();
            }
        }
    };
    std::vector<B> gold;
    check(launch,[&](bool candidate){
        auto y=out.get();
        if(!candidate)gold=y;else compare(y,gold);
        out.reset();
    });
    for(int b=0;b<batch;b++)for(int t=0;t<W;t++)for(int h=0;h<H;h++){
        const int row=(b*W+t)*H+h;
        int nlive=0;
        if(t<live[b]){
            int end=aligned?t:natural?W-1:live[b]-1;
            nlive=(p[b*W+end]+window_unit)/window_unit;
        }
        VALID(nlive<=cap);
        const int base=((b*cap)*W+t)*H+h;
        double mx=-INFINITY;
        for(int i=0;i<nlive;i++)mx=std::max(mx,double(smax[base+i*W*H]));
        double den=0,num[256]={};
        for(int i=0;i<nlive;i++){
            int idx=base+i*W*H;
            if(!sden[idx])continue;
            double w=natural?std::exp(smax[idx]-mx):std::exp2(smax[idx]-mx);
            den+=w*sden[idx];
            for(int j=0;j<256;j++)num[j]+=w*u[idx*256+j];
        }
        for(int step=1;step<256;step*=2)for(int j=0;j<256;j++)if(!(j&step)){
            double a=num[j],b=num[j+step];
            num[j]=a+b; num[j+step]=a-b;
        }
        for(int j=0;j<256;j++){
            int idx=off+row*256+j;
            double want=den?num[j]/(16.*den):0.;
            if(gated)want=float(B(float(want)))/(1.+std::exp(-double(gates[idx])));
            VALID(std::abs(double(gold[idx])-want)<=.013*std::abs(want)+.000002);
        }
    }
    if(!off)bench("ac29f",W,batch,H,cap,(gated?1:0)+(masked?2:0)+(aligned?4:0)+(select?8:0),W*batch>=12?8:24,launch);
}
template<int H>
void sweep(){
    for(int W:{1,5,8,11,16})for(int batch:{1,2,4,8})for(int cap:{1,2,3,4,5})
    for(bool aligned:{false,true})for(bool masked:{false,true}){

        run_case<H>(W,batch,cap,aligned,false,masked,true,0,29);
    }
}
void run(){sweep<8>();sweep<16>();sweep<24>();}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");fold::run();CK(cudaStreamDestroy(s));return 0;}
