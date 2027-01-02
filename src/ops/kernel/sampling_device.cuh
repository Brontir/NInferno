#pragma once

// Shared implementation primitives for include/ninferno/ops/sampling.h and
// include/ninferno/ops/speculative_round.h. The ordering key is exact for finite BF16
// logits (including numeric-zero ties); candidate storage is bounded by the
// semantic top-64 cap (top-20 on the single-block fallback) and all global staging is supplied by
// the caller.

#include "ops/common/math.h"
#include "ops/kernel/sampling_merge.cuh"
#include "ops/common/sampling_workspace.h"
#include "ops/common/score_id_order.cuh"
#include "ops/common/warp.cuh"
#include "ninferno/ops/sampling.h"

#include <cuda_bf16.h>
#include <climits>
#include <cstdint>
#include <math_constants.h>
#include <type_traits>

namespace ninferno::ops {

inline constexpr int kSamplingTileWarps              = kSamplerBlock / 32;

// The maximum over the lanes of a mask of the low power-of-two lanes. NINFERNO-SPECIAL(arch:sm75):
// redux.sync (__reduce_max_sync) is sm_80; Turing reduces by butterfly shuffles over the same
// lanes.
template <unsigned Mask>
__device__ __forceinline__ unsigned int lanes_max(unsigned int value) {
    static_assert(Mask != 0 && (Mask & (Mask + 1)) == 0, "a mask of the low lanes");
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    // The set bits of Mask, counted at compile time (std::popcount is host-only in device code,
    // __builtin_popcount is not MSVC's).
    constexpr int kLanes = [] {
        int n = 0;
        for (unsigned m = Mask; m != 0; m >>= 1) { n += static_cast<int>(m & 1U); }
        return n;
    }();
    static_assert((kLanes & (kLanes - 1)) == 0, "a power-of-two lane count");
#    pragma unroll
    for (int offset = kLanes / 2; offset > 0; offset /= 2)
        value = max(value, __shfl_xor_sync(Mask, value, offset));
    return value;
#else
    return __reduce_max_sync(Mask, value);
#endif
}
inline constexpr int kSamplingTileIndexBits          = 9;
inline constexpr unsigned int kSamplingTileIndexMask = (1u << kSamplingTileIndexBits) - 1u;
static_assert(kSamplerPartialTileItems == (1 << kSamplingTileIndexBits));

struct SamplingTileTopKStorage {
    unsigned long long candidates[kSamplingTileWarps * 8];
};

union SamplingPartialTopKStorage {
    SamplingTileTopKStorage small;
    unsigned long long fp32[(2 * kSamplingTileWarps - 2) * kSamplerCandidateCap];
    unsigned int bf16[(2 * kSamplingTileWarps - 2) * kSamplerCandidateCap];
};

__device__ inline unsigned long long sampling_block_max_key(unsigned long long key,
                                                            unsigned long long* warp_keys) {
    constexpr unsigned int kMask = 0xffffffffu;
    for (int offset = 16; offset > 0; offset >>= 1) {
        const unsigned long long other = __shfl_down_sync(kMask, key, offset);
        if (other > key) { key = other; }
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) { warp_keys[warp] = key; }
    __syncthreads();
    key = (warp == 0 && lane < (blockDim.x >> 5)) ? warp_keys[lane] : 0ull;
    if (warp == 0) {
        for (int offset = 16; offset > 0; offset >>= 1) {
            const unsigned long long other = __shfl_down_sync(kMask, key, offset);
            if (other > key) { key = other; }
        }
    }
    return key;
}

// A raw BF16 score and tile id fit one word. An adjusted FP32 score retains both.
// NINFERNO-SPECIAL(arch:sm75): before redux.sync, reduce full keys as in the group pass.
template <class Key>
__device__ __forceinline__ Key sampling_tile_max(Key key, Key* warp_keys) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    if constexpr (sizeof(Key) == 8) { return sampling_block_max_key(key, warp_keys); }
#endif
    const auto winner = [](Key k) {
        if constexpr (sizeof(Key) == 4) {
            return lanes_max<0xffffffffu>(k);
        } else {
            const auto high = static_cast<unsigned int>(k >> 32);
            const auto best = lanes_max<0xffffffffu>(high);
            const auto low =
                lanes_max<0xffffffffu>(high == best ? static_cast<unsigned int>(k) : 0u);
            return (static_cast<unsigned long long>(best) << 32) | low;
        }
    };
    key = winner(key);
    if ((threadIdx.x & 31) == 0) { warp_keys[threadIdx.x >> 5] = key; }
    __syncthreads();
    if (threadIdx.x < 32) {
        key = winner(threadIdx.x < kSamplingTileWarps ? warp_keys[threadIdx.x] : Key{});
    }
    return key;
}

__device__ __forceinline__ unsigned long long sampling_splitmix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

// Sixty-four random bits of (seed, position, purpose, sub). Pure function of
// its inputs so it is safe under CUDA-graph replay (no mutable RNG state).
__device__ __forceinline__ unsigned long long
sampling_random_bits(unsigned long long seed, int position, int purpose, unsigned int sub) {
    unsigned long long key = seed;
    key                    = sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(position)) *
               0xD1B54A32D192ED03ull));
    return sampling_splitmix64(
        key ^ (static_cast<unsigned long long>(static_cast<unsigned int>(purpose)) << 21) ^
        (static_cast<unsigned long long>(sub) * 0x2545F4914F6CDD1Dull));
}

// Uniform float in [0,1) of the same key.
__device__ __forceinline__ float sampling_uniform(unsigned long long seed, int position,
                                                  int purpose, unsigned int sub) {
    const unsigned int bits =
        static_cast<unsigned int>(sampling_random_bits(seed, position, purpose, sub) >> 40);
    return static_cast<float>(bits) * (1.0f / 16777216.0f);
}

// A token's noise at a position: a draw of the unit exponential distribution, > 0. The token of
// the least noise over probability is a draw from the probabilities (sampling.h), the same as the
// largest log probability plus a Gumbel draw, -log(noise).
__device__ __forceinline__ float sampling_noise(unsigned long long seed, int position, int purpose,
                                                int token) {
    const auto bits = static_cast<unsigned int>(
        sampling_random_bits(seed, position, purpose, static_cast<unsigned int>(token)) >> 32);
    return -log1pf(-(static_cast<float>(bits) + 0.5f) * (1.0f / 4294967296.0f));
}

// The rank a support draws: the least noise over probability, equal ones the lower lane's. One
// warp calls, its lanes 0..31; every lane returns the rank.
__device__ __forceinline__ int sampling_draw_rank(const int* cand_idx, const float* prob, int n,
                                                  const SamplingConfig& cfg, int position,
                                                  int purpose) {
    static_assert(kSamplerCandidateCap == 64);
    const int lane = threadIdx.x & 31;
    float best     = CUDART_INF_F;
    int rank       = 0;
#pragma unroll
    for (int j = lane; j < kSamplerCandidateCap; j += 32) {
        if (j >= n) { break; }
        const float score = sampling_noise(cfg.seed, position, purpose, cand_idx[j]) / prob[j];
        if (score < best) {
            best = score;
            rank = j;
        }
    }
    const float least      = -warp_max(-best);
    const unsigned winners = __ballot_sync(0xffffffffu, best == least);
    return __shfl_sync(0xffffffffu, rank, __ffs(winners) - 1);
}

// Candidate ordering: higher value wins (NaN as -inf, rank_score), ties broken by lower vocab
// index.
__device__ __forceinline__ bool sampling_better(float v, int i, float bv, int bi) {
    v  = rank_score(v);
    bv = rank_score(bv);
    return v > bv || (v == bv && i < bi);
}

__device__ __forceinline__ unsigned long long sampling_sort_key(float v, int idx) {
    return score_id_order_key(v, idx);
}

__device__ __forceinline__ unsigned int sampling_bf16_tile_sort_key(__nv_bfloat16 v,
                                                                    int tile_index) {
    unsigned int bits = __bfloat16_as_ushort(v);
    if ((bits & 0x7fffu) == 0u) { bits = 0u; }
    const unsigned int ordered = (bits & 0x8000u) ? ((~bits) & 0xffffu) : (bits ^ 0x8000u);
    return (ordered << kSamplingTileIndexBits) |
           (kSamplingTileIndexMask - static_cast<unsigned int>(tile_index));
}

__device__ __forceinline__ unsigned long long sampling_expand_bf16_tile_sort_key(unsigned int key,
                                                                                 int tile_start) {
    if (key == 0u) { return 0ull; }
    const unsigned int ordered = key >> kSamplingTileIndexBits;
    const unsigned int bits    = (ordered & 0x8000u) ? (ordered ^ 0x8000u) : ((~ordered) & 0xffffu);
    const int token            = tile_start + static_cast<int>(kSamplingTileIndexMask) -
                      static_cast<int>(key & kSamplingTileIndexMask);
    return sampling_sort_key(__uint_as_float(bits << 16), token);
}

__device__ __forceinline__ float sampling_key_float(unsigned long long key) {
    return score_from_order_key(key);
}

__device__ __forceinline__ int sampling_key_index(unsigned long long key) {
    return id_from_order_key(key);
}

__device__ __forceinline__ int sampling_candidate_cap(const SamplingConfig& cfg,
                                                      std::int32_t vocab) {
    // top_k is clamped to the pipeline cap: top_k <= 0 (no explicit limit) or a
    // top_k larger than the cap both select the full kSamplerCandidateCap set.
    int cap = kSamplerCandidateCap;
    if (cfg.top_k > 0 && cfg.top_k < cap) { cap = cfg.top_k; }
    if (vocab < cap) { cap = vocab; }
    return cap;
}

__device__ __forceinline__ int sampling_partial_offset(const SamplingWorkspace& workspace, int col,
                                                       int partial, int j) {
    return ((col * workspace.partial_stride + partial) * kSamplerCandidateCap) + j;
}

__device__ inline void sampling_store_tile_topk(unsigned long long (&keys)[kSamplerItemsPerThread],
                                                int cap, SamplingWorkspace workspace, int col,
                                                int partial, SamplingTileTopKStorage& storage) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    static_assert(kSamplingTileWarps == 8);
    // Oppositely ordered 8-key runs give a bitonic pair. Discard its
    // lower half and order the remaining eight at each merge.
    const auto finish = [&](unsigned long long key) {
#pragma unroll
        for (int d = 4; d; d /= 2) {
            const auto other = __shfl_xor_sync(0xffffffffu, key, d);
            key              = (lane & d) ? min(key, other) : max(key, other);
        }
        return key;
    };
    const auto combine = [&](unsigned long long a, unsigned long long b) {
        auto x = finish(max(a, b));
        x      = finish(max(x, __shfl_xor_sync(0xffffffffu, x, 15)));
        return finish(max(x, __shfl_xor_sync(0xffffffffu, x, 31)));
    };
    auto a = keys[0], b = keys[1];
#pragma unroll
    for (int width = 2; width <= 8; width *= 2) {
#pragma unroll
        for (int d = width / 2; d; d /= 2) {
            const auto x   = __shfl_xor_sync(0xffffffffu, a, d);
            const auto y   = __shfl_xor_sync(0xffffffffu, b, d);
            const bool low = bool(lane & width) != bool(lane & d);
            a              = low ? min(a, x) : max(a, x);
            b              = low ? max(b, y) : min(b, y);
        }
    }
    const auto local = combine(a, b);
    if (lane < 8) storage.candidates[8 * warp + lane] = local;
    __syncthreads();
    if (warp != 0) return;
    const int base = 16 * (lane / 8);
    const auto key =
        combine(storage.candidates[base + (lane & 7)], storage.candidates[base + 15 - (lane & 7)]);
    if (lane < cap) {
        const int off               = sampling_partial_offset(workspace, col, partial, lane);
        workspace.partial_keys[off] = key;
    }
}

// A loser of oppositely paired lists of Width is outside the first Width.
// At four ranks all eight warp lists can be folded by warp zero.
template <int Width, class Key>
__device__ __forceinline__ Key sampling_tile_short(Key a, Key b, Key* scratch) {
    const int lane    = threadIdx.x & 31;
    const int warp    = threadIdx.x >> 5;
    const auto finish = [&](Key x) {
#pragma unroll
        for (int delta = Width / 2; delta; delta /= 2) {
            const Key other = __shfl_xor_sync(0xffffffffu, x, delta);
            x               = lane & delta ? min(x, other) : max(x, other);
        }
        return x;
    };
#pragma unroll
    for (int width = 2; width <= Width; width *= 2) {
#pragma unroll
        for (int delta = width / 2; delta; delta /= 2) {
            const bool low = bool(lane & width) != bool(lane & delta);
            const Key x    = __shfl_xor_sync(0xffffffffu, a, delta);
            const Key y    = __shfl_xor_sync(0xffffffffu, b, delta);
            a              = low ? min(a, x) : max(a, x);
            b              = low ? max(b, y) : min(b, y);
        }
    }
    const auto collapse = [&](Key key) {
#pragma unroll
        for (int d = 2 * Width; d <= 32; d *= 2)
            key = finish(max(key, __shfl_xor_sync(0xffffffffu, key, d - 1)));
        return key;
    };
    a = collapse(finish(max(a, b)));
    if constexpr (Width == 4) {
        if (lane < 4) scratch[warp * 4 + lane] = a;
        __syncthreads();
        if (warp == 0) a = collapse(scratch[lane]);
    } else {
        static_assert(Width == 16);
#pragma unroll
        for (int n = kSamplingTileWarps; n > 1; n /= 2) {
            if (warp < n && lane < 16) scratch[warp * 16 + lane] = a;
            __syncthreads();
            if (warp < n / 2) {
                const Key* pair = scratch + warp * 32;
                a               = finish(max(pair[lane], pair[31 - lane]));
            }
            scratch += n * 16;
        }
    }
    return a;
}

template <class Key, bool Exact = false>
__device__ __forceinline__ void sampling_store_tile(Key (&keys)[kSamplerItemsPerThread], int cap,
                                                    int tile_start, SamplingWorkspace workspace,
                                                    int col, int partial, Key* scratch) {
    static_assert(kSamplerItemsPerThread == 2 && kSamplingTileWarps == 8);
    const int lane = threadIdx.x & 31;
    // Create a bitonic 64-key run from two oppositely ordered halves in each warp.
    Key a = keys[0], b = keys[1];
    if (cap <= 4) {
        a = sampling_tile_short<4>(a, b, scratch);
    } else if (cap <= 16) {
        a = sampling_tile_short<16>(a, b, scratch);
    } else {
#pragma unroll
        for (int width = 2; width <= 32; width *= 2) {
#pragma unroll
            for (int delta = width / 2; delta; delta /= 2) {
                const Key other_a = __shfl_xor_sync(0xffffffffu, a, delta);
                const Key other_b = __shfl_xor_sync(0xffffffffu, b, delta);
                const bool low    = bool(lane & width) != bool(lane & delta);
                a                 = low ? min(a, other_a) : max(a, other_a);
                b                 = low ? max(b, other_b) : min(b, other_b);
            }
        }
        // At most a warp of survivors per tile. The two halves are
        // oppositely sorted, so each pair's loser has at least 32
        // keys ahead of it. Discard it before sorting the winning run.
        if (cap <= 32) {
            a = max(a, b);
            sampling_order_run<32>(a, b);
            sampling_merge_lists<kSamplingTileWarps, 32>(scratch, a, b);
        } else {
            sampling_order_run(a, b);
            sampling_merge_lists<kSamplingTileWarps>(scratch, a, b);
        }
    }
    if (threadIdx.x >= 32) return;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int rank = lane + 32 * i;
        if (rank < cap) {
            const Key key = i ? b : a;
            const int off = sampling_partial_offset(workspace, col, partial, rank);
            if constexpr (Exact) {
                // Restore the nine discarded score bits and the full inverted id.
                const auto score = (key & ~511u) | (key >> 31 ? 0u : 511u);
                const auto id    = static_cast<unsigned>(tile_start) + 511u - (key & 511u);
                workspace.partial_keys[off] =
                    key ? (static_cast<unsigned long long>(score) << 32) | ~id : 0ull;
            } else if constexpr (sizeof(Key) == 4) {
                workspace.partial_keys[off] = sampling_expand_bf16_tile_sort_key(key, tile_start);
            } else {
                workspace.partial_keys[off] = key;
            }
        }
    }
}

// A sparse bias or count history often leaves whole tiles exactly
// representable. Test the unmodified FP32 residue, after all penalties and masks.
// Ordering complements the trailing zeroes on negative scores.
__device__ __forceinline__ bool
sampling_exact_tile(const unsigned long long (&keys)[kSamplerItemsPerThread], unsigned residue,
                    int cap, int start, SamplingWorkspace workspace, int col, int partial,
                    SamplingPartialTopKStorage& storage) {
    static_assert(kSamplerItemsPerThread == 2 && kSamplingTileIndexBits == 9);
    if (__syncthreads_or((residue & 511u) != 0)) return false;
    unsigned compact[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const unsigned high = static_cast<unsigned>(keys[i] >> 32);
        const unsigned low  = static_cast<unsigned>(keys[i]) & 511u;
        compact[i]          = (high & ~511u) | low;
    }
    sampling_store_tile<unsigned, true>(compact, cap, start, workspace, col, partial, storage.bf16);
    return true;
}

union SamplingMergeScratch {
    struct {
        unsigned int words[(kSamplerPartialsPerGroup - 2) * kSamplerCandidateCap];
        unsigned int ids[kSamplerPartialsPerGroup * kSamplerCandidateCap];
    } compact;
    unsigned long long keys[(kSamplerPartialsPerGroup - 2) * kSamplerCandidateCap];
};

// Fold up to 32 already sorted sublists into a sorted shortlist on warp zero. Only cap
// entries per list are initialized. Missing lists and tail ranks must not issue a load.
template <int Width, bool Compact = false>
__device__ __forceinline__ void
sampling_merge_group_width(SamplingWorkspace workspace, int col, int begin, int count, int cap,
                           SamplingMergeScratch& storage,
                           unsigned long long (&keys)[kSamplerGroupItemsPerThread]) {
    static_assert(kSamplerPartialsPerGroup == 32 && kSamplerGroupItemsPerThread == 2);
    const int lane       = threadIdx.x & 31;
    const int warp       = threadIdx.x >> 5;
    using Word           = std::conditional_t<Compact, unsigned int, unsigned long long>;
    static_assert(Width == 8 || Width == 16 || Width == 32 || Width == 64);
    constexpr int lanes = Width < 32 ? Width : 32;
    const int pair      = threadIdx.x / lanes;
    const int rank      = threadIdx.x % lanes;
    const auto order    = [&](Word v) {
#pragma unroll
        for (int d = Width / 2; d; d /= 2) {
            const auto other = __shfl_xor_sync(0xffffffffu, v, d);
            v                = rank & d ? min(v, other) : max(v, other);
        }
        return v;
    };
    // Finish all private runs of this warp, leaving duplicate copies
    // of its descending prefix in every participating lane subgroup.
    const auto collapse = [&](Word v) {
#pragma unroll
        for (int d = 2 * Width; d <= 32; d *= 2)
            v = order(max(v, __shfl_xor_sync(0xffffffffu, v, d - 1)));
        return v;
    };
    Word a = 0, b = 0;
    if (pair < kSamplerPartialsPerGroup / 2) {
        const auto read = [&](int p, int j) {
            const auto v =
                p < count && j < cap
                    ? workspace.partial_keys[sampling_partial_offset(workspace, col, begin + p, j)]
                    : 0ull;
            if constexpr (Compact) {
                // Both levels merge sorted lists spanning disjoint, increasing token ranges.
                // For equal scores, the earlier list wins, then the earlier rank within it.
                // The high 16 ordered bits fully distinguish unadjusted BF16 scores.
                static_assert(kSamplerPartialsPerGroup * kSamplerCandidateCap < 65536);
                // Each input slot has one writer. The first merge barrier publishes the ids.
                storage.compact.ids[p * kSamplerCandidateCap + j] = static_cast<unsigned>(v);
                return (static_cast<unsigned>(v >> 32) & 0xffff0000u) |
                       (65535u - unsigned(p * kSamplerCandidateCap + j));
            } else {
                return v;
            }
        };
        a = max(read(2 * pair, rank), read(2 * pair + 1, Width - 1 - rank));
        if constexpr (Width == 64)
            b = max(read(2 * warp, 32 + lane), read(2 * warp + 1, 31 - lane));
        if constexpr (Width >= 32)
            sampling_order_run<Width>(a, b);
        else
            a = collapse(order(a));
    }
    Word* scratch;
    if constexpr (Compact)
        scratch = storage.compact.words;
    else
        scratch = storage.keys;
    if constexpr (Width >= 32) {
        sampling_merge_lists<kSamplerPartialsPerGroup / 2, Width>(scratch, a, b);
    } else {
        // Four runs of eight or eight runs of sixteen. Each exchange
        // writes a fresh range so that producers cannot clobber readers.
        if (warp < Width / 2 && lane < Width) scratch[warp * Width + lane] = a;
        __syncthreads();
        if constexpr (Width == 16) {
            if (warp < 2) {
                const int off = warp * 64 + 2 * (lane / 16) * 16;
                const Word v  = collapse(order(max(scratch[off + rank], scratch[off + 31 - rank])));
                if (lane < 16) scratch[128 + warp * 16 + lane] = v;
            }
            __syncthreads();
            scratch += 128;
        }
        if (warp == 0) a = collapse(scratch[lane]);
    }
    if constexpr (Compact) {
        const auto expand = [&](unsigned v) {
            // Padding has no score bits. Even ordered minus infinity has nonzero
            // high bits. A negative BF16 score has 16 trailing ones after ordering.
            if (!(v & 0xffff0000u)) return 0ull;
            const int index    = 65535 - (v & 65535);
            const auto ordered = (v & 0xffff0000u) | (v >> 31 ? 0u : 0xffffu);
            return (static_cast<unsigned long long>(ordered) << 32) | storage.compact.ids[index];
        };
        if (warp != 0) return;
        keys[0] = expand(a);
        keys[1] = expand(b);
    } else {
        keys[0] = a;
        keys[1] = b;
    }
}

template <bool Speculative = false>
__device__ __forceinline__ void
sampling_merge_group(SamplingWorkspace workspace, int col, int begin, int count, int cap,
                     SamplingMergeScratch& storage,
                     unsigned long long (&keys)[kSamplerGroupItemsPerThread]) {
// Keep the 64-key network on Blackwell and in ordinary pre-Ampere
// sampling. Both lost time on wider supports with a runtime branch.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
    if constexpr (Speculative || __CUDA_ARCH__ >= 800) {
        if (cap <= 32) {
            sampling_merge_group_width<32>(workspace, col, begin, count, cap, storage, keys);
            return;
        }
    }
#endif
    sampling_merge_group_width<64>(workspace, col, begin, count, cap, storage, keys);
}

__device__ __forceinline__ void
sampling_merge_ordinary_group(bool adjusted, SamplingWorkspace workspace, int col, int begin,
                              int count, int cap, SamplingMergeScratch& storage,
                              unsigned long long (&keys)[kSamplerGroupItemsPerThread]) {
    if (cap <= 8) {
        if (adjusted)
            sampling_merge_group_width<8>(workspace, col, begin, count, cap, storage, keys);
        else
            sampling_merge_group_width<8, true>(workspace, col, begin, count, cap, storage, keys);
    } else if (cap <= 16) {
        if (adjusted)
            sampling_merge_group_width<16>(workspace, col, begin, count, cap, storage, keys);
        else
            sampling_merge_group_width<16, true>(workspace, col, begin, count, cap, storage, keys);
    } else if (adjusted) {
        sampling_merge_group(workspace, col, begin, count, cap, storage, keys);
    } else if (cap <= 32) {
        sampling_merge_group_width<32, true>(workspace, col, begin, count, cap, storage, keys);
    } else {
        sampling_merge_group_width<64, true>(workspace, col, begin, count, cap, storage, keys);
    }
}

__device__ inline void
sampling_store_group_topk(unsigned long long (&keys)[kSamplerGroupItemsPerThread], int cap,
                          SamplingWorkspace workspace, int col, int slot) {
    if (threadIdx.x >= 32) return;
#pragma unroll
    for (int item = 0; item < kSamplerGroupItemsPerThread; ++item) {
        const int rank = static_cast<int>(threadIdx.x) + 32 * item;
        if (rank < cap) {
            workspace.partial_keys[sampling_partial_offset(workspace, col, slot, rank)] = keys[item];
        }
    }
}

// With only a token mask the sole replacement score is minus infinity,
// exactly representable in BF16. Keep padding separate from all real ids.
__device__ __forceinline__ void sampling_store_masked_tile(const __nv_bfloat16* logits, int vocab,
                                                           int start, int cap,
                                                           const std::uint32_t* stage,
                                                           SamplingWorkspace workspace, int col,
                                                           int partial, bool packed_singleton,
                                                           SamplingPartialTopKStorage& storage) {
    unsigned keys[kSamplerItemsPerThread];
#pragma unroll
    for (int i = 0; i < kSamplerItemsPerThread; ++i) {
        const int local = threadIdx.x + i * kSamplerBlock;
        const int v     = start + local;
        keys[i]         = 0u;
        if (v < vocab) {
            const bool live  = (stage[local >> 5] & (1u << (local & 31))) != 0;
            const auto raw   = live ? logits[v] : __ushort_as_bfloat16(0xff80u);
            const auto score = (__bfloat16_as_ushort(raw) & 0x7fffu) > 0x7f80u
                                   ? __ushort_as_bfloat16(0xff80u)
                                   : raw;
            keys[i]          = sampling_bf16_tile_sort_key(score, local);
        }
    }
    if (cap == 1) {
        const auto best = sampling_tile_max(max(keys[0], keys[1]), storage.bf16);
        if (threadIdx.x == 0) {
            const int off               = packed_singleton
                                              ? sampling_partial_offset(workspace, col, 0, 0) + partial
                                              : sampling_partial_offset(workspace, col, partial, 0);
            workspace.partial_keys[off] = sampling_expand_bf16_tile_sort_key(best, start);
        }
        return;
    }
    sampling_store_tile(keys, cap, start, workspace, col, partial, storage.bf16);
}

__device__ __forceinline__ int sampling_dist_offset(int col, int j) {
    return col * kSamplerCandidateCap + j;
}

// Only count-based penalties need committed counts and the speculative prefix. A bias
// or a mask alone still takes the adjusted route.
__device__ __forceinline__ bool sampling_uses_counts(const SamplingConfig& c) {
    return c.presence_penalty != 0.0f || c.frequency_penalty != 0.0f ||
           c.repetition_penalty != 1.0f;
}

__device__ __forceinline__ bool sampling_has_penalties(const SamplingConfig& c) {
    return sampling_uses_counts(c) || c.logit_bias != nullptr;
}

__device__ __forceinline__ bool sampling_adjusts(const SamplingConfig& c) {
    return sampling_has_penalties(c) || c.token_mask != nullptr;
}

__device__ __forceinline__ std::uint32_t sampling_load_acquire_system(const std::uint32_t* p) {
    std::uint32_t value;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
}

__device__ __forceinline__ std::uint32_t sampling_load_relaxed_system(const std::uint32_t* p) {
    std::uint32_t value;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(value) : "l"(p) : "memory");
    return value;
}

// A wait that lasted this long reads the host's progress counter once, the baseline for the
// first expiry.
inline constexpr unsigned long long kTokenMaskProgressReadingNs = 1'000'000ULL;

__device__ __forceinline__ unsigned long long sampling_global_timer_ns() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

// All threads of the block call this before reading c.token_mask. One thread waits until the
// host released this call's mask epoch (system-scope acquire); the barrier orders every other
// thread's subsequent mask loads after that observation. The wait is bounded so a host failure
// cannot hang the device: on expiry the fault flag is raised and the call proceeds. A host that
// is slow but still computing masks (a large grammar over a wide verify window) advances the
// progress counter, and each advance seen at expiry renews the bound up to the overall one. The
// counter lives in mapped host memory, so it is read only once a wait has outlasted a normal
// release (one reading after a millisecond, then one per expiry).
__device__ inline void sampling_acquire_token_mask(const SamplingConfig& c) {
    if (c.token_mask == nullptr) { return; }
    if (threadIdx.x == 0) {
        const unsigned long long first = sampling_global_timer_ns();
        unsigned long long start       = first;
        std::uint32_t progress         = 0;
        bool watched                   = false;
        for (;;) {
            const std::uint32_t released = sampling_load_acquire_system(c.token_mask_release);
            if (static_cast<std::int32_t>(released - c.token_mask_epoch) >= 0) { break; }
            const unsigned long long now = sampling_global_timer_ns();
            if (c.token_mask_progress != nullptr && !watched &&
                now - first > kTokenMaskProgressReadingNs) {
                progress = sampling_load_relaxed_system(c.token_mask_progress);
                watched  = true;
            }
            if (now - start > kTokenMaskReleaseWaitNs && watched &&
                now - first < kTokenMaskReleaseMaxWaitNs) {
                const std::uint32_t seen = sampling_load_relaxed_system(c.token_mask_progress);
                if (seen != progress) {
                    progress = seen;
                    start    = now;
                }
            }
            if (now - start > kTokenMaskReleaseWaitNs) {
                if (c.token_mask_fault != nullptr) {
                    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" ::"l"(c.token_mask_fault),
                                 "r"(1u)
                                 : "memory");
                }
                break;
            }
            __nanosleep(1000);
        }
    }
    __syncthreads();
}

// Mask words are read with cache-volatile loads: the mask may live in mapped host memory that
// the host rewrites between calls, so no cached line from an earlier call may be reused.
__device__ __forceinline__ bool sampling_token_allowed(const SamplingConfig& c, int column, int v) {
    const std::uint32_t word =
        __ldcv(c.token_mask + static_cast<std::int64_t>(column) * c.token_mask_words + (v >> 5));
    return ((word >> (v & 31)) & 1u) != 0u;
}

// A banned token's logit (logit_bias -100): far below any real logit, and finite after division by
// a temperature down to 1e-18.
inline constexpr float kBannedLogit = -1.0e20f;

// The tokens of the current speculative round before a column, which the global `token_counts` does
// not hold yet: the first `length` drafts of the row's chain (statically known: column i of the
// chain is only consumed when every earlier draft was accepted) and, in the column of a side draft,
// its own token. The penalty at each column then sees the prefix a per-token sampler would.
// Non-speculative callers have none.
struct SamplingRoundPrefix {
    const std::int32_t* chain = nullptr;
    int length                = 0;
    int own                   = -1;
};

__device__ __forceinline__ float sampling_apply_penalties(float x, const SamplingConfig& c,
                                                          float bias, int stored, int added) {
    if (c.logit_bias != nullptr) {
        // -100 (kLogitBiasLimit) is OpenAI's ban: the token loses to every token that is not
        // banned, whatever its logit and whatever a repetition_penalty below 1 would make of a
        // shifted one (the tool-call opener under tool_choice none is in the prompt,
        // kPromptTokenSeen). It stays finite, above a mask's -inf: where a constraint leaves only
        // banned tokens, the choice is still one the constraint allows (and a distribution over
        // them stays defined) rather than a tie of -inf candidates.
        if (bias <= -100.0f) { return kBannedLogit; }
        x += bias;
    }
    const int cnt = (stored & ~kPromptTokenSeen) + added;
    if (c.repetition_penalty != 1.0f && (cnt > 0 || (stored & kPromptTokenSeen) != 0)) {
        x = x > 0.0f ? x / c.repetition_penalty : x * c.repetition_penalty;
    }
    if (cnt > 0) { x -= c.presence_penalty; }
    if (c.frequency_penalty != 0.0f) { x -= c.frequency_penalty * static_cast<float>(cnt); }
    return x;
}

// The caller handles token masks. Count draft occurrences only for count-based penalties.
__device__ __forceinline__ float sampling_penalized_logit(float raw, int v, const SamplingConfig& c,
                                                          const SamplingRoundPrefix& prefix) {
    if (!sampling_has_penalties(c)) { return raw; }
    const float bias  = c.logit_bias != nullptr ? c.logit_bias[v] : 0.0f;
    const bool counts = sampling_uses_counts(c);
    const int stored  = counts && c.token_counts != nullptr ? c.token_counts[v] : 0;
    int added         = 0;
    if (counts) {
        for (int j = 0; j < prefix.length; ++j) { added += prefix.chain[j] == v; }
        added += prefix.own == v;
    }
    return sampling_apply_penalties(raw, c, bias, stored, added);
}

// What the penalties and the bias add to the logit of a token that a drafter weighs, from the
// counts as the last round left them. A banned token keeps nothing of its chance and stays a
// number.
__device__ __forceinline__ float draft_adjustment(float logit, int token, const SamplingConfig& c) {
    constexpr float kRuledOut = -80.0F;
    return max(sampling_penalized_logit(logit, token, c, {}) - logit, kRuledOut);
}

// Load both stripe tokens, their biases and their counts before consuming either. The draft
// prefix belongs to the column, so one walk supplies both counts.
__device__ __forceinline__ unsigned
sampling_adjusted_tile_keys(const __nv_bfloat16* logits, int vocab, int start,
                            const SamplingConfig& cfg, const std::uint32_t* stage,
                            unsigned long long (&keys)[kSamplerItemsPerThread],
                            const SamplingRoundPrefix& prefix = {}) {
    unsigned residue = 0;
    static_assert(kSamplerItemsPerThread == 2);
    const int first   = start + threadIdx.x;
    const bool counts = sampling_uses_counts(cfg);
    float raw[2] = {}, bias[2] = {};
    int stored[2] = {}, added[2] = {};
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = first + i * kSamplerBlock;
        if (v < vocab) {
            raw[i] = __bfloat162float(logits[v]);
            if (cfg.logit_bias) bias[i] = cfg.logit_bias[v];
            if (counts && cfg.token_counts) stored[i] = cfg.token_counts[v];
        }
    }
    if (counts) {
        if (prefix.length > 0) {
            // Read the prefix once per warp. Most warps own neither
            // stripe of any draft token. Keep repeated ids as separate votes.
            const int lane = threadIdx.x & 31;
            for (int base = 0; base < prefix.length; base += 32) {
                const bool valid = base + lane < prefix.length;
                const int token  = valid ? prefix.chain[base + lane] : -1;
                const unsigned at =
                    static_cast<unsigned>(token) - static_cast<unsigned>(first - lane);
                unsigned matching =
                    __ballot_sync(0xffffffffu, valid && (at < 32 || at - kSamplerBlock < 32));
                while (matching) {
                    const int id = __shfl_sync(0xffffffffu, token, __ffs(matching) - 1);
                    added[0] += id == first;
                    added[1] += id == first + kSamplerBlock;
                    matching &= matching - 1;
                }
            }
        }
        added[0] += prefix.own == first;
        added[1] += prefix.own == first + kSamplerBlock;
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v        = first + i * kSamplerBlock;
        const int offset   = v - start;
        const bool allowed = stage == nullptr || (stage[offset / 32] & (1u << (offset % 32)));
        const float x      = allowed
                                 ? sampling_apply_penalties(raw[i], cfg, bias[i], stored[i], added[i])
                                 : -CUDART_INF_F;
        residue |= __float_as_uint(x);
        keys[i]            = v < vocab ? sampling_sort_key(x, v) : 0ull;
    }
    return residue;
}

__device__ __forceinline__ float sampling_adjusted_logit(float raw, int v, const SamplingConfig& c,
                                                         const SamplingRoundPrefix& prefix = {},
                                                         int column                        = 0) {
    if (c.token_mask != nullptr && !sampling_token_allowed(c, column, v)) { return -CUDART_INF_F; }
    return sampling_penalized_logit(raw, v, c, prefix);
}

// Staged mask access. Reading the mask word of every token straight from (mapped) memory costs
// one dependent memory round trip per loop iteration; instead a block copies the words covering
// the tokens it is about to visit into shared memory with independent coalesced loads, then
// tests bits there. `stage` covers tokens [stage_first, stage_first + 32 * staged words).
// first_token must be a multiple of 128 (whole 16-byte groups of words); rows are 32-byte
// aligned because token_mask_words is a multiple of 8. The stage must hold
// round_up(ceil(tokens / 32), 4) words.
__device__ inline void sampling_stage_mask_words(const SamplingConfig& c, int column,
                                                 int first_token, int tokens,
                                                 std::uint32_t* stage) {
    constexpr int kBatch = 4; // independent 16-byte loads in flight per thread
    const std::uint32_t* row =
        c.token_mask + static_cast<std::int64_t>(column) * c.token_mask_words;
    const int first_group = first_token >> 7;
    const int groups      = (tokens + 127) >> 7;
    const int row_groups  = c.token_mask_words >> 2;
    const uint4* source   = reinterpret_cast<const uint4*>(row);
    uint4* target         = reinterpret_cast<uint4*>(stage);
    for (int base = threadIdx.x; base < groups; base += kBatch * blockDim.x) {
        uint4 value[kBatch];
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
            const int g = base + j * static_cast<int>(blockDim.x);
            value[j]    = (g < groups && first_group + g < row_groups)
                              ? __ldcv(source + first_group + g)
                              : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int j = 0; j < kBatch; ++j) {
            const int g = base + j * static_cast<int>(blockDim.x);
            if (g < groups) { target[g] = value[j]; }
        }
    }
    __syncthreads();
}

// A partial CTA owns exactly four aligned mask vectors. Fold an
// emptiness check into the same barrier that publishes the words.
// Padding bits may force the full path, never a false empty tile.
__device__ __forceinline__ bool sampling_stage_tile_mask(const SamplingConfig& c, int column,
                                                         int tile, std::uint32_t* stage) {
    static_assert(kSamplerPartialTileItems == 512);
    unsigned any = 0;
    if (threadIdx.x < 4) {
        const int group = tile * 4 + threadIdx.x;
        const auto* row = c.token_mask + static_cast<std::int64_t>(column) * c.token_mask_words;
        const auto x    = group < (c.token_mask_words >> 2)
                              ? __ldcv(reinterpret_cast<const uint4*>(row) + group)
                              : make_uint4(0u, 0u, 0u, 0u);
        reinterpret_cast<uint4*>(stage)[threadIdx.x] = x;
        any                                          = x.x | x.y | x.z | x.w;
    }
    return __syncthreads_or(any != 0);
}

__device__ __forceinline__ float sampling_staged_logit(float raw, int v, const SamplingConfig& c,
                                                       const std::uint32_t* stage, int stage_first,
                                                       const SamplingRoundPrefix& prefix = {}) {
    if (stage != nullptr) {
        const int offset = v - stage_first;
        if (((stage[offset >> 5] >> (offset & 31)) & 1u) == 0u) { return -CUDART_INF_F; }
    }
    return sampling_penalized_logit(raw, v, c, prefix);
}

// Visits tokens [0, vocab) as `for (v = tid; v < vocab; v += blockDim.x)` would, calling
// body(v, stage, stage_first). With a mask the vocabulary is walked in chunks whose mask words
// are staged in `stage` (capacity stage_words); without one stage is null. All threads of the
// block must call; the call ends with a barrier when a mask is present.
template <class Body>
__device__ inline void sampling_for_each_token(const SamplingConfig& c, int column, int vocab,
                                               std::uint32_t* stage, int stage_words, Body body) {
    if (c.token_mask == nullptr) {
        for (int v = threadIdx.x; v < vocab; v += blockDim.x) { body(v, nullptr, 0); }
        return;
    }
    const int chunk = stage_words * 32;
    for (int first = 0; first < vocab; first += chunk) {
        const int tokens = vocab - first < chunk ? vocab - first : chunk;
        __syncthreads(); // every reader of the previous chunk is done
        sampling_stage_mask_words(c, column, first, tokens, stage);
        for (int v = first + threadIdx.x; v < first + tokens; v += blockDim.x) {
            body(v, stage, first);
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void sampling_insert_candidate(float* vals, int* idxs, int cap, float v,
                                                          int idx) {
    if (cap <= 0 || !sampling_better(v, idx, vals[cap - 1], idxs[cap - 1])) { return; }
    int pos = cap - 1;
    while (pos > 0 && sampling_better(v, idx, vals[pos - 1], idxs[pos - 1])) {
        vals[pos] = vals[pos - 1];
        idxs[pos] = idxs[pos - 1];
        --pos;
    }
    vals[pos] = v;
    idxs[pos] = idx;
}

__device__ inline void sampling_sort_tile_desc(float* vals, int* idxs) {
    const int tid = threadIdx.x;
    for (int size = 2; size <= kSamplerTileItems; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int other = tid ^ stride;
            __syncthreads();
            if (other > tid) {
                const float ov        = vals[other];
                const int oi          = idxs[other];
                const bool descending = ((tid & size) == 0);
                const bool swap       = descending ? sampling_better(ov, oi, vals[tid], idxs[tid])
                                                   : sampling_better(vals[tid], idxs[tid], ov, oi);
                if (swap) {
                    const float tv = vals[tid];
                    const int ti   = idxs[tid];
                    vals[tid]      = ov;
                    idxs[tid]      = oi;
                    vals[other]    = tv;
                    idxs[other]    = ti;
                }
            }
            __syncthreads();
        }
    }
}

__device__ inline void sampling_normalize_support(const SamplingConfig& cfg, float* cand_val,
                                                  int* cand_idx, float* prob, int* n_support,
                                                  int n) {
    const int tid = threadIdx.x;
    if (n == 1) {
        if (tid == 0) {
            const float inv = 1.0f / cfg.temperature;
            const float m   = cand_val[0] * inv;
            const float e   = __expf(cand_val[0] * inv - m);
            prob[0]         = e * (1.0f / e);
            *n_support      = 1;
        }
        __syncthreads();
        return;
    }
    const bool valid = tid < n && cand_val[tid] > -CUDART_INF_F;
    if (tid < n) {
        const float inv = 1.0f / cfg.temperature;
        const float m   = cand_val[0] * inv;
        prob[tid]       = __expf(cand_val[tid] * inv - m);
    }
    __syncthreads();
    // A lane computes its own prefix in the original sequential order. Reusing the
    // consumed logits slots makes the exact full and retained masses available to all.
    float prior = 0.0f;
    if (tid < n) {
#pragma unroll 8
        for (int j = 0; j < tid; ++j) { prior += prob[j]; }
        cand_val[tid] = prior + prob[tid];
    }
    __syncthreads();
    // The retained prefix ends at the first disallowed token, the first rank below min-p
    // or just after top-p is reached. The best token is always retained.
    const float cutoff  = cfg.min_p > 0.0f ? cfg.min_p * prob[0] : -1.0f;
    const bool included = tid == 0 || (valid && !(cutoff >= 0.0f && prob[tid] < cutoff) &&
                                       !(cfg.top_p < 1.0f && prior >= cfg.top_p * cand_val[n - 1]));
    const int support   = __syncthreads_count(included);
    if (tid < support) prob[tid] *= 1.0f / cand_val[support - 1];
    if (tid == 0) *n_support = support;
    __syncthreads();
}

// All threads of the block must call. Small-column exact truncated support
// builder used by unit tests and any <=256-token column. It sorts one shared
// tile and then applies the same top-p/min-p renormalization as the large path.
__device__ inline void
sampling_build_truncated_small(const __nv_bfloat16* logits, std::int64_t base, std::int32_t vocab,
                               const SamplingConfig& cfg, float* tile_val, int* tile_idx,
                               float* cand_val, int* cand_idx, float* prob, int* n_support,
                               const SamplingRoundPrefix& prefix = {}, int column = 0) {
    const int tid = threadIdx.x;
    const int cap = sampling_candidate_cap(cfg, vocab);
    if (tid < kSamplerTileItems) {
        if (tid < vocab) {
            const float x = sampling_adjusted_logit(__bfloat162float(logits[base + tid]), tid, cfg,
                                                    prefix, column);
            tile_val[tid] = x;
            tile_idx[tid] = tid;
        } else {
            tile_val[tid] = -CUDART_INF_F;
            tile_idx[tid] = INT_MAX;
        }
    }
    __syncthreads();
    sampling_sort_tile_desc(tile_val, tile_idx);
    if (tid < cap) {
        cand_val[tid] = tile_val[tid];
        cand_idx[tid] = tile_idx[tid];
    }
    __syncthreads();
    sampling_normalize_support(cfg, cand_val, cand_idx, prob, n_support, cap);
}

// Single-block fallback for large columns when the finite multi-block workspace
// route cannot represent the launch. It still reads each vocab entry once and
// keeps a bounded per-thread top-20 (kSamplerFastCandidates: a larger top_k is served at 20 here),
// so it avoids a top_k*vocab global reread.
__device__ inline void sampling_build_truncated_block_fast(
    const __nv_bfloat16* logits, std::int64_t base, std::int32_t vocab, const SamplingConfig& cfg,
    float* merge_val, int* merge_idx, float* cand_val, int* cand_idx, float* prob, int* n_support,
    const SamplingRoundPrefix& prefix = {}, int column = 0) {
    const int tid = threadIdx.x;
    const int cap = min(sampling_candidate_cap(cfg, vocab), kSamplerFastCandidates);

    float local_val[kSamplerFastCandidates];
    int local_idx[kSamplerFastCandidates];
#pragma unroll
    for (int j = 0; j < kSamplerFastCandidates; ++j) {
        local_val[j] = -CUDART_INF_F;
        local_idx[j] = INT_MAX;
    }

    const int fast_cap = cap;
    if (cfg.token_mask == nullptr) {
        for (int v = tid; v < vocab; v += blockDim.x) {
            const float x =
                sampling_penalized_logit(__bfloat162float(logits[base + v]), v, cfg, prefix);
            sampling_insert_candidate(local_val, local_idx, fast_cap, x, v);
        }
    } else {
        // merge_val (16-byte aligned by every caller) doubles as the mask stage until the merge.
        sampling_for_each_token(cfg, column, vocab, reinterpret_cast<std::uint32_t*>(merge_val),
                                kSamplerBlock * kSamplerFastCandidates,
                                [&](int v, const std::uint32_t* stage, int stage_first) {
                                    const float x =
                                        sampling_staged_logit(__bfloat162float(logits[base + v]), v,
                                                              cfg, stage, stage_first, prefix);
                                    sampling_insert_candidate(local_val, local_idx, fast_cap, x,
                                                              v);
                                });
    }

    for (int j = 0; j < kSamplerFastCandidates; ++j) {
        const int off  = tid * kSamplerFastCandidates + j;
        merge_val[off] = local_val[j];
        merge_idx[off] = local_idx[j];
    }
    __syncthreads();

    if (tid == 0) {
        for (int j = 0; j < cap; ++j) {
            cand_val[j] = -CUDART_INF_F;
            cand_idx[j] = INT_MAX;
        }
        const int merge_n = blockDim.x * kSamplerFastCandidates;
        for (int p = 0; p < merge_n; ++p) {
            const int idx = merge_idx[p];
            if (idx == INT_MAX) { continue; }
            sampling_insert_candidate(cand_val, cand_idx, fast_cap, merge_val[p], idx);
        }
    }
    __syncthreads();
    sampling_normalize_support(cfg, cand_val, cand_idx, prob, n_support, fast_cap);
}

} // namespace ninferno::ops
