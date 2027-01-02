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

template <int Pairs>
struct alignas(Pairs* static_cast<int>(sizeof(__nv_bfloat162))) Bf16PairPack {
    static_assert(Pairs == 1 || Pairs == 2 || Pairs == 4);
    __nv_bfloat162 pair[Pairs];
};

using Bf16x4Pack = Bf16PairPack<2>;
using Bf16x8Pack = Bf16PairPack<4>;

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
namespace pdl {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define NINFERNO_HAS_PDL 1
#else
#define NINFERNO_HAS_PDL 0
#endif

__device__ __forceinline__ void trigger_dependents() {
#if NINFERNO_HAS_PDL
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}
inline constexpr int kSigmoidGateMulPairsPerThread = 4;

__device__ __forceinline__ __nv_bfloat162 sigmoid_gate_mul_pair(__nv_bfloat162 gate,
                                                                __nv_bfloat162 x) {
    const float r0 = __low2float(x) * sigmoid(__low2float(gate));
    const float r1 = __high2float(x) * sigmoid(__high2float(gate));
    return __floats2bfloat162_rn(r0, r1);
}

__global__ void sigmoid_gate_mul_scalar_kernel(const __nv_bfloat16* gate, __nv_bfloat16* x,
                                               std::int64_t n) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * sigmoid(__bfloat162float(gate[i])));
    }
}

__launch_bounds__(256) __global__
    void sigmoid_gate_mul_bf16x8_kernel(const Bf16x8Pack* gate, Bf16x8Pack* x, std::int64_t packs) {
    // A programmatic dependent (the attention output projection at decode) may launch now: it
    // waits for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const Bf16x8Pack gv = load_vec<Bf16x8Pack>(gate + i);
        Bf16x8Pack xv       = load_vec<Bf16x8Pack>(x + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            xv.pair[pair] = sigmoid_gate_mul_pair(gv.pair[pair], xv.pair[pair]);
        }
        store_vec(x + i, xv);
    }
}

struct G {static constexpr int kHeadDim=256,QHeads=16;};
__device__ __forceinline__ void causal_store_output(__nv_bfloat16* out, float value) {
    *out = __float2bfloat16(value);
}
inline constexpr int kMxfp8TiledQueryRows = 128;
inline constexpr int kMxfp8TiledMaxSplits = 8;

// Minimize waves per KV partition, retaining fewer partitions on a tie.
// The bound limits FP32 partial traffic; live rows cap the count at
// ceil(visible_keys / 512). Count changes work and storage, never kernel topology.
inline CausalKvPartition mxfp8_tiled_partition(int heads, int width, int visible_capacity,
                                               int multiprocessor_count) {
    const std::int64_t tiles =
        (static_cast<std::int64_t>(width) + kMxfp8TiledQueryRows - 1) / kMxfp8TiledQueryRows;
    const std::int64_t ctas = heads * tiles;
    const std::int64_t sms  = multiprocessor_count;
    int selected            = 1;
    auto waves              = (ctas + sms - 1) / sms;
    for (int splits = 2; splits <= kMxfp8TiledMaxSplits; ++splits) {
        const auto next = (ctas * splits + sms - 1) / sms;
        if (next * selected < waves * splits) {
            selected = splits;
            waves    = next;
        }
    }
    CausalKvPartition partition{1, selected, 9};
    partition.capacity = partition.active(visible_capacity);
    return partition;
}

inline constexpr int kQwen4QsaRowKeys   = 4 * (512 + 1); // of a row's own: its pools and its tail
inline constexpr int kQwen4QsaDenseKeys = kQwen4QsaRowKeys - 1; // a row of so many selects them all
inline constexpr int kQwen4QsaUnionRows = 8; // that the union-sparse kernel takes at a time

// The visible keys of a call's rows, on average.
[[nodiscard]] constexpr double qwen4_qsa_seen_keys(int width, double keys) {
    return std::max(1.0, keys - width / 2.0);
}

// The path of a call over FP8 keys, a fixed rule of its shape (never of the data): the kernel that
// multiplies less. The dense prompt kernel with the key mask multiplies a row by every visible key,
// N - W / 2 of them on average in a call of W rows ending at N keys, and does no less for a few
// rows than for half a tile's 64. The union-sparse kernel takes 8 rows at a time over the union of
// their blocks: for rows choosing their 513 blocks independently (a real text's neighbours overlap
// more) U(N) = N (1 - (1 - 2052 / N)^8) keys. A row by a key costs it 1.5x. Measured on the RTX
// 4070 Ti and the RTX 4060 Ti, 244 shapes of 16 to 2048 rows, 1.5K to 24K keys, rows choosing
// nearly alike and far apart; us, dense / sparse on the RTX 4070 Ti at 6K keys, rows far apart:
//   W   16:  163 /   71
//   W   48:  157 /  187
//   W  256:  339 /  807
//   W 2048: 2785 / 4809
// Any ratio from 1.4 to 1.6 loses 5.4 % to the better kernel by the mean of the shapes, the
// union-sparse kernel alone 33 %.
[[nodiscard]] inline bool qwen4_qsa_fp8_masked_takes(int width, double keys) {
    constexpr int kLeastRows   = 64; // kMxfp8TiledQueryRows / 2
    constexpr double kOverMask = 1.5;
    const double n             = std::max(keys, 1.0);
    const double row           = std::min<double>(n, kQwen4QsaRowKeys);
    const double unions        = n * (1.0 - std::pow(1.0 - row / n, kQwen4QsaUnionRows));
    const int grouped = (width + kQwen4QsaUnionRows - 1) / kQwen4QsaUnionRows * kQwen4QsaUnionRows;
    return kOverMask * grouped * unions >=
           std::max(width, kLeastRows) * qwen4_qsa_seen_keys(width, n);
}

template <class G, bool InverseRotation, bool Packed = false>
__launch_bounds__(256) __global__
    void causal_tiled_merge_kernel(CausalPartialView partial, const std::int32_t* positions,
                                   const std::int32_t* valid_columns, int width,
                                   CausalKvPartition partition, __nv_bfloat16* out) {
    const int lane  = threadIdx.x & 31;
    const int row   = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int head  = row % G::QHeads;
    const int token = row / G::QHeads;
    if (token >= width) return;
    if (valid_columns && token >= valid_columns[0]) {
#pragma unroll
        for (int d = lane; d < 256; d += 32)
            causal_store_output(out + causal_q_index<G>(head, d, token), 0.0F);
        return;
    }
    const int splits        = partition.active(positions[width - 1] + 1);
    const auto stat         = causal_stat_index<G>(head, token, lane, width);
    {
        const float m           = lane < splits ? partial.maximum[stat] : -CUDART_INF_F;
        const float l           = lane < splits ? partial.sum[stat] : 0.0F;
        const float maximum     = warp_max(m);
        const float weight      = l > 0.0F ? expf(m - maximum) : 0.0F;
        const float denominator = warp_sum(l * weight);
        float values[8]{};
        for (int split = 0; split < splits; ++split) {
            const float w     = __shfl_sync(0xffffffffU, weight, split);
            const auto offset = causal_partial_index<G>(head, lane, token, split, width);
#pragma unroll
            for (int i = 0; i < 8; ++i) values[i] += partial.acc[offset + i * 32] * w;
        }
        const float inverse = denominator > 0.0F ? __frcp_rn(denominator) : 0.0F;
#pragma unroll
        for (float& value : values) value *= inverse;

#pragma unroll
        for (int i = 0; i < 8; ++i)
            causal_store_output(out + causal_q_index<G>(head, lane + i * 32, token), values[i]);
    }
}

namespace u31f {
// Fold eight D256 rows per CTA and gate the rounded BF16 result.
// A masked row still multiplies zero by its gate (including NaN).
__global__ __launch_bounds__(256) void qsa_fp8_gated_merge_kernel(
    CausalPartialView partial, const std::int32_t* positions, const std::int32_t* valid, int width,
    CausalKvPartition partition, __nv_bfloat16* out, const __nv_bfloat16* gate) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    const int head = row % G::QHeads, token = row / G::QHeads;
    if (token >= width) return;
    const auto dst = causal_q_index<G>(head, lane * 8, token);
    const auto gv  = load_vec<Bf16x8Pack>(gate + dst);
    float x[8]{};
    if (!valid || token < valid[0]) {
        const int splits        = partition.active(positions[width - 1] + 1);
        const auto stat         = causal_stat_index<G>(head, token, lane, width);
        const float m           = lane < splits ? partial.maximum[stat] : -CUDART_INF_F;
        const float l           = lane < splits ? partial.sum[stat] : 0.f;
        const float maximum     = warp_max(m);
        const float weight      = l > 0.f ? expf(m - maximum) : 0.f;
        const float denominator = warp_sum(l * weight);
#    pragma unroll 2
        for (int split = 0; split < splits; ++split) {
            const float w = __shfl_sync(0xffffffffU, weight, split);
            const auto at = causal_partial_index<G>(head, 8 * lane, token, split, width);
#    pragma unroll
            for (int h = 0; h < 8; h += 4) {
                const auto v = load_vec<float4>(partial.acc + at + h);
                x[h] += v.x * w;
                x[h + 1] += v.y * w;
                x[h + 2] += v.z * w;
                x[h + 3] += v.w * w;
            }
        }
        const float inverse = denominator > 0.f ? __frcp_rn(denominator) : 0.f;
#    pragma unroll
        for (float& v : x) v *= inverse;
    }
    Bf16x8Pack result;
#    pragma unroll
    for (int i = 0; i < 4; i++) {
        const auto g = gv.pair[i];
        result.pair[i] =
            __halves2bfloat162(causal_gated_output(x[2 * i], true, __low2bfloat16(g)),
                               causal_gated_output(x[2 * i + 1], true, __high2bfloat16(g)));
    }
    store_vec(out + dst, result);
}

}
void trial(int W,int N,int batch,int mask,bool tight){
 if(W>N||!qwen4_qsa_fp8_masked_takes(W,N))return;
 auto split=mxfp8_tiled_partition(16,W,N,sms);
 split.target=tight?1:split.capacity;
 split.capacity=split.active(N);
 int cap=split.capacity,R=W*16,S=R*cap,T=R*256;
 if(int64_t(T)*cap>27000000)return;
 Buf<int> pos(W*batch),valid(batch);
 Buf<float> m(S),l(S),x(S*256);
 Buf<B> gate(T*batch),out(T*batch);
 auto weights=vals<B>(4093,5.f);auto init=vals<float>(16381,2.f);
 std::vector<B> gv(gate.n);for(size_t i=0;i<gv.size();++i)gv[i]=weights[i%weights.size()];
 std::vector<float> acc(x.n);for(size_t i=0;i<acc.size();++i)acc[i]=init[i%init.size()];
 auto maximum=vals<float>(m.n,2.f),sums=vals<float>(l.n,1.f);
 std::vector<int> pp(pos.n),live(batch);
 for(int b=0;b<batch;++b){
  live[b]=!mask?W:mask==1?W/2+b:0;
  if(mask)gv[(b+1)*T-1]=B(NAN);
  for(int j=0;j<W;++j)pp[b*W+j]=N-W+j;
 }
 for(int i=0;i<S;++i){
  sums[i]=std::abs(sums[i])+0.75f;
  if((i%R)%97==7||(i%5==1&&i>=R)){
   maximum[i]=-INFINITY;sums[i]=0;std::fill_n(acc.data()+i*256,256,0.f);
  }
 }
 acc[1]=-0.f;acc[2]=-1.e-38f;gv[4]=B(-96.f);gv[5]=B(86.f);
 gate.up(gv);x.up(acc);pos.up(pp);valid.up(live);m.up(maximum);l.up(sums);
 CausalPartialView p{x.p,m.p,l.p};
 for(int op:{31}){
  auto launch=[&](bool cand){
   cand = cand && W<=kMxfp8TiledQueryRows;
   for(int b=0;b<batch;++b){
    const int* vv=mask?valid.p+b:nullptr;
    if(!cand)causal_tiled_merge_kernel<G,false><<<R/8,256,0,s>>>(p,pos.p+b*W,vv,W,split,out.p+b*T);
    else{
     auto fn=u31f::qsa_fp8_gated_merge_kernel;
     fn<<<R/8,256,0,s>>>(p,pos.p+b*W,vv,W,split,out.p+b*T,gate.p+b*T);
    }
   }
   if(!cand){
    int packs=gate.n/8;
    sigmoid_gate_mul_bf16x8_kernel<<<std::min(4096,(packs+255)/256),256,0,s>>>((const Bf16x8Pack*)gate.p,(Bf16x8Pack*)out.p,packs);
   }
  };
  std::vector<B> gold;
  check(launch,[&](bool cand){
    auto y=out.get();
    if(cand)compare(y,gold);else gold=y;
    out.reset();
  });
  for(int b=0;b<batch;++b)for(int r=0;r<R;++r){
   if(r>31&&r+16<R&&r%347)continue;
   double high=-INFINITY,total=0;
   for(int j=0;j<cap;++j)high=std::max(high,double(maximum[j*R+r]));
   for(int j=0;j<cap;++j)if(sums[j*R+r]>0)total+=sums[j*R+r]*exp(maximum[j*R+r]-high);
   for(int i=0;i<256;++i){
    int at=b*T+r*256+i;
    double z=0;
    for(int j=0;j<cap;++j)if(sums[j*R+r]>0)z+=acc[(j*R+r)*256+i]*exp(maximum[j*R+r]-high);
    double value=total>0&&r/16<live[b]?z/total:0.;
    double want=value/(1.+exp(-double(float(gv[at]))));
    if(std::isnan(want)){VALID(std::isnan(float(gold[at])));continue;}
    VALID(std::abs(want-float(gold[at]))<.00001+.009*std::abs(want));
   }
  }
  std::string tag="u"+std::to_string(op)+"f";
  bench(tag.c_str(),W,batch,cap,N,mask+4*int(tight),W>=700?4:11,launch);
 }
}
void run(){
 for(int n:{2333,3874,5701,8117,9977,12038})for(int w:{41,47,50,59,64,69,76,88,103,114,121,125,127,128,130,177,264,333}){
   for(int b:{1,3})for(int mask:{0,1})trial(w,n,b,mask,false);
   if(w<160&&n==3874){trial(w,n,1,2,false);trial(w,n,1,0,true);}
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");fold::run();CK(cudaStreamDestroy(s));return 0;}
