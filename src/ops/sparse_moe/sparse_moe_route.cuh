#pragma once

#include "ops/common/score_id_order.cuh"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"

#include <cuda_runtime.h>

namespace ninferno::ops::detail {

inline constexpr int kSparseMoeExperts = 256;
inline constexpr int kSparseMoeTopK    = 8;

struct SparseMoeRankedValue {
    float value;
    int id;
};

// The ranking compares with bitwise operators: `||` and `&&` may lower to a branch, and the router
// runs one warp a token, where nothing covers a data-dependent branch while it resolves. NaN ranks
// as -inf (rank_score): a NaN router logit can neither leave an expert unselected nor let the
// Gemma 4 network's padding (ids past the experts) win.
__device__ __forceinline__ bool sparse_moe_ranked_better(const SparseMoeRankedValue& a,
                                                         const SparseMoeRankedValue& b) {
    const float av = rank_score(a.value);
    const float bv = rank_score(b.value);
    return (av > bv) | ((av == bv) & (a.id < b.id));
}

// Leaves the better of the pair in `a`, through selects rather than a swap under an `if`.
__device__ __forceinline__ void sparse_moe_order_pair(SparseMoeRankedValue& a,
                                                      SparseMoeRankedValue& b) {
    const SparseMoeRankedValue x = a;
    const SparseMoeRankedValue y = b;
    const bool keep              = sparse_moe_ranked_better(x, y);
    a                            = keep ? x : y;
    b                            = keep ? y : x;
}

__device__ __forceinline__ SparseMoeRankedValue sparse_moe_keep_better(SparseMoeRankedValue value,
                                                                       SparseMoeRankedValue mirror,
                                                                       int partner) {
    SparseMoeRankedValue other;
    other.value = __shfl_xor_sync(kFullWarpMask, mirror.value, partner);
    other.id    = __shfl_xor_sync(kFullWarpMask, mirror.id, partner);
    return sparse_moe_ranked_better(value, other) ? value : other;
}

__device__ __forceinline__ std::uint64_t sparse_moe_keep_better(std::uint64_t value,
                                                                std::uint64_t mirror, int partner) {
    const auto other = __shfl_xor_sync(kFullWarpMask, mirror, partner);
    return value > other ? value : other;
}

__device__ __forceinline__ void sparse_moe_order_pair(std::uint64_t& a, std::uint64_t& b) {
    const auto x = a, y = b;
    a = x > y ? x : y;
    b = x > y ? y : x;
}

// Sort the packed keys with the same 19-exchange odd-even network.
__device__ __forceinline__ void
sparse_moe_sort_eight_descending(std::uint64_t (&run)[kSparseMoeTopK]) {
    static_assert(kSparseMoeTopK == 8);
    constexpr int kPairs[19][2] = {{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {1, 3}, {4, 6},
                                   {5, 7}, {1, 2}, {5, 6}, {0, 4}, {1, 5}, {2, 6}, {3, 7},
                                   {2, 4}, {3, 5}, {1, 2}, {3, 4}, {5, 6}};
#pragma unroll
    for (int p = 0; p < 19; ++p) sparse_moe_order_pair(run[kPairs[p][0]], run[kPairs[p][1]]);
}

// Merges the descending run of each lane with the run of its xor partner and keeps the better
// half. The eight exchanges of a step do not depend on each other, so the warp reaches the
// warp-wide top-8 in five merge steps instead of eight dependent reduction rounds. Ranking is a
// total order over distinct expert ids, so the selected set and its order are the same as the
// ones any other correct selection produces.
template <class Rank>
__device__ __forceinline__ void sparse_moe_merge_ranked_runs(Rank (&run)[kSparseMoeTopK]) {
#pragma unroll
    for (int partner = 1; partner < 32; partner <<= 1) {
        Rank merged[kSparseMoeTopK];
#pragma unroll
        for (int rank = 0; rank < kSparseMoeTopK; ++rank) {
            const auto mirror = run[kSparseMoeTopK - 1 - rank];
            merged[rank]      = sparse_moe_keep_better(run[rank], mirror, partner);
        }
        // The kept half is bitonic; three compare-exchange stages restore descending order.
#pragma unroll
        for (int stride = kSparseMoeTopK / 2; stride > 0; stride >>= 1) {
#pragma unroll
            for (int rank = 0; rank < kSparseMoeTopK; ++rank) {
                if ((rank & stride) != 0) { continue; }
                sparse_moe_order_pair(merged[rank], merged[rank | stride]);
            }
        }
#pragma unroll
        for (int rank = 0; rank < kSparseMoeTopK; ++rank) { run[rank] = merged[rank]; }
    }
}

// The first eight lanes return their selected ID for fused route histograms.
template <bool PublishShared = true>
__device__ __forceinline__ int sparse_moe_select_top8_warp(const float* scores, int* ids,
                                                           float* alpha, float* shared_scale,
                                                           float* selected_logits) {
    const int lane = static_cast<int>(threadIdx.x) & 31;
    float input[kSparseMoeTopK];
    std::uint64_t run[kSparseMoeTopK];
#pragma unroll
    for (int i = 0; i < kSparseMoeTopK; ++i) {
        const int e = lane + 32 * i;
        input[i]    = scores[e];
        run[i]      = score_id_order_key(input[i], e);
    }
    sparse_moe_sort_eight_descending(run);
    sparse_moe_merge_ranked_runs(run);
    int id = 0;
#pragma unroll
    for (int i = 0; i < kSparseMoeTopK; ++i) {
        if (lane == i) id = id_from_order_key(run[i]);
    }
    // A ranking key folds signed zero and NaNs. Fetch the winner's original
    // bits, preserving the selected logit used by the softmax.
    float value = 0.0F;
#pragma unroll
    for (int i = 0; i < kSparseMoeTopK; ++i) {
        const float candidate = __shfl_sync(kFullWarpMask, input[i], id & 31);
        if ((id >> 5) == i) value = candidate;
    }
    if (lane < kSparseMoeTopK) {
        ids[lane]             = id;
        selected_logits[lane] = value;
    }
    __syncwarp();

    float exponential = 0.0f;
    if (lane < kSparseMoeTopK) { exponential = expf(selected_logits[lane] - selected_logits[0]); }
    float denominator = warp_reduce_sum(exponential);
    denominator       = __shfl_sync(kFullWarpMask, denominator, 0);
    if (lane < kSparseMoeTopK) { alpha[lane] = exponential / denominator; }
    if constexpr (PublishShared) {
        if (lane == 0) { *shared_scale = sigmoid(scores[kSparseMoeExperts]); }
    }
    return id;
}

// The prefill score plane is read-only for the lifetime of the selection.
// One reduction chooses the exact score, another chooses the lowest expert ID
// with that score. No lane owns a contiguous range of IDs here.
__device__ __forceinline__ int sparse_moe_select_prefill(const float* scores, int* ids,
                                                         float* alpha, float* shared_scale,
                                                         float* selected_logits) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int lane = static_cast<int>(threadIdx.x) & 31;
    static_assert(kSparseMoeExperts == 32 * kSparseMoeTopK);
    unsigned keys[kSparseMoeTopK];
#    pragma unroll
    for (int i = 0; i < kSparseMoeTopK; ++i) {
        keys[i] = ordered_score_bits(scores[lane + 32 * i]);
    }
    int id = 0;
#    pragma unroll
    for (int rank = 0; rank < kSparseMoeTopK; ++rank) {
        unsigned best = 0;
#    pragma unroll
        for (int i = 0; i < kSparseMoeTopK; ++i) { best = max(best, keys[i]); }
        best               = __reduce_max_sync(kFullWarpMask, best);
        unsigned candidate = kSparseMoeExperts;
#    pragma unroll
        for (int i = kSparseMoeTopK - 1; i >= 0; --i) {
            if (keys[i] == best) { candidate = lane + 32 * i; }
        }
        const unsigned winner = __reduce_min_sync(kFullWarpMask, candidate);
        if (lane == rank) { id = static_cast<int>(winner); }
        // Zero is strictly below even the ordered key of negative infinity.
#    pragma unroll
        for (int i = 0; i < kSparseMoeTopK; ++i) {
            if (static_cast<unsigned>(lane + 32 * i) == winner) { keys[i] = 0; }
        }
    }
    // A ranking key folds signed zeros and NaNs. Reload just the original
    // winners. The softmax keeps the original lane order and FP32 sum.
    const float value = lane < kSparseMoeTopK ? scores[id] : 0.0F;
    const float first = __shfl_sync(kFullWarpMask, value, 0);
    float exponential = 0.0F;
    if (lane < kSparseMoeTopK) {
        ids[lane]   = id;
        exponential = expf(value - first);
    }
    const float sum         = warp_reduce_sum(exponential);
    const float denominator = __shfl_sync(kFullWarpMask, sum, 0);
    if (lane < kSparseMoeTopK) { alpha[lane] = exponential / denominator; }
    if (lane == 0) { *shared_scale = sigmoid(scores[kSparseMoeExperts]); }
    return id;
#else
    return sparse_moe_select_top8_warp(scores, ids, alpha, shared_scale, selected_logits);
#endif
}

} // namespace ninferno::ops::detail
