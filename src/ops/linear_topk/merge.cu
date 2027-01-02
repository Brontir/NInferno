#include "ops/linear_topk/linear_topk_launch.h"

#include "core/device.h"
#include "ops/common/score_id_order.cuh"
#include "ops/common/top16.cuh"
#include "ops/linear_topk/linear_topk_workspace.h"

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

inline constexpr int kMergeThreads = 256;

// The only producer emitting unsorted keys is the direct, sixteen-row Q4 head.
template <bool Sorted, bool Wide>
__device__ __forceinline__ std::uint64_t merge_lists(const std::uint64_t* keys, int groups,
                                                     std::uint64_t* scratch) {
    const int tid   = threadIdx.x;
    const int group = tid >> 4;
    const int rank  = tid & 15;
    const int first = group * 2;
    auto a          = first < groups ? keys[first * kLinearTopK + rank] : std::uint64_t(0);
    auto b = first + 1 < groups ? keys[(first + 1) * kLinearTopK + (Sorted ? 15 - rank : rank)]
                                : std::uint64_t(0);
    if constexpr (!Sorted) {
        a = top16::sort(a);
        b = top16::sort<true>(b);
    }
    auto v = top16::finish(a > b ? a : b);
    if constexpr (Wide) return top16::reduce<32>(v, scratch);
    if (groups <= 2) return v;
    if (groups <= 4) return top16::reduce<2>(v, scratch);
    if (groups <= 8) return top16::reduce<4>(v, scratch);
    if (groups <= 16) return top16::reduce<8>(v, scratch);
    return top16::reduce<16>(v, scratch);
}

template <bool Finalize, bool Remap = false, bool Wide = false>
__global__
__launch_bounds__(Wide ? kMergeThreads * 2 : kMergeThreads, 2) void linear_topk_merge_kernel(
    const std::uint64_t* __restrict__ input_keys, std::uint64_t* __restrict__ output_keys,
    std::int32_t* __restrict__ candidate_ids, float* __restrict__ candidate_scores,
    std::int32_t input_groups, bool sorted, const std::int32_t* __restrict__ id_map = nullptr,
    std::int32_t rows = 0) {
    static_assert(!Wide || Finalize);
    static_assert(kLinearTopK == 16 && kLinearTopKMergeFanIn == 32);
    const std::int64_t column = blockIdx.y;
    const int first           = blockIdx.x * kLinearTopKMergeFanIn;
    const int tid             = threadIdx.x;
    __shared__ std::uint64_t scratch[kMergeThreads * (Wide ? 4 : 2)];
    const auto* src = input_keys + (column * input_groups + first) * kLinearTopK;
    const int count = input_groups - first;
    const auto key  = sorted ? merge_lists<true, Wide>(src, count, scratch)
                             : merge_lists<false, Wide>(src, count, scratch);
    if (tid >= kLinearTopK) return;
    if constexpr (Finalize) {
        const auto index = column * kLinearTopK + tid;
        auto id          = id_from_order_key(key);
        if constexpr (Remap) {
            // Projected shortlist keys break ties by local row. Translate
            // only the final winners, never an intermediate list.
            if (id >= 0 && id < rows) id = id_map[id];
        }
        candidate_ids[index]    = id;
        candidate_scores[index] = score_from_order_key(key);
    } else {
        output_keys[(column * gridDim.x + blockIdx.x) * kLinearTopK + tid] = key;
    }
}

// Every projected group contains descending BF16 scores over a
// separate row range. Equal scores are in id order across the
// concatenated lists. The input position is a lossless tie break.
__global__ __launch_bounds__(512) void projected_shortlist(const std::uint64_t* input, int* ids,
                                                           float* scores, int groups,
                                                           const int* id_map, int rows) {
    static_assert(kLinearTopK == 16);
    constexpr int threads = 512;
    constexpr int pairs   = 2048 / threads;
    __shared__ unsigned scratch[2 * threads];

    const auto column = static_cast<std::int64_t>(blockIdx.x);
    const auto* src   = input + column * groups * kLinearTopK;
    const int tid     = threadIdx.x;
    const int rank    = tid & 15;
    auto read         = [&](int g, int r) {
        if (g >= groups) return 0u;
        const int pos  = g * kLinearTopK + r;
        const auto key = src[pos];

        return key == 0 ? 0u : (static_cast<unsigned>(key >> 32) & 0xffff0000u) | (0xffffu - pos);
    };
    unsigned lists[pairs];
#pragma unroll
    for (int p = 0; p < pairs; p++) {
        const int g      = (tid / 16 + p * (threads / 16)) * 2;
        const unsigned a = read(g, rank), b = read(g + 1, 15 - rank);
        lists[p] = max(a, b);
    }
    const auto combine = [](unsigned first, unsigned second) {
        const auto a = top16::finish(first), b = top16::finish<true>(second);
        return max(a, b);
    };
    auto v = combine(lists[0], lists[1]);
    if constexpr (pairs == 4) v = combine(v, combine(lists[2], lists[3]));
    v = top16::reduce<threads / 16>(top16::finish(v), scratch);
    if (tid >= 16) return;
    const auto index = column * 16 + tid;
    const auto key   = src[~v & 4095u];
    const int id     = id_from_order_key(key);
    ids[index]       = id_map && id >= 0 && id < rows ? id_map[id] : id;
    scores[index]    = score_from_order_key(key);
}

} // namespace

void linear_topk_merge_launch(const LinearTopKWorkspace& workspace, Tensor& candidate_ids,
                              Tensor& candidate_scores, cudaStream_t stream, const Tensor* id_map) {
    auto* input     = static_cast<std::uint64_t*>(workspace.partial_keys.data);
    auto* output    = static_cast<std::uint64_t*>(workspace.group_keys.data);
    auto* alternate = static_cast<std::uint64_t*>(workspace.secondary_keys.data);
    int groups      = workspace.producer_groups;
    bool sorted     = workspace.rows_per_producer != kLinearTopKDirectRows;
    if (workspace.rows_per_producer == kLinearTopKProjectedRows && groups > 64 && groups <= 256) {
        projected_shortlist<<<workspace.columns, 512, 0, stream>>>(
            input, static_cast<int*>(candidate_ids.data),
            static_cast<float*>(candidate_scores.data), groups,
            id_map ? static_cast<const int*>(id_map->data) : nullptr, id_map ? id_map->ne[0] : 0);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    // The stream orders the levels. Once a level has consumed its input that
    // storage is free for the following level, including for very wide heads.
    // With 33..64 lists left, two 256-thread blocks and a final merge
    // cost an extra launch and round trip. One double-width block uses
    // the same pairwise network and keeps its intermediate keys on chip.
    while (groups > 2 * kLinearTopKMergeFanIn) {
        const int next = 1 + (groups - 1) / kLinearTopKMergeFanIn;
        const dim3 grid(next, workspace.columns);
        linear_topk_merge_kernel<false>
            <<<grid, kMergeThreads, 0, stream>>>(input, output, nullptr, nullptr, groups, sorted);
        CUDA_CHECK(cudaGetLastError());
        input     = output;
        output    = alternate;
        alternate = input;
        groups    = next;
        sorted    = true;
    }
    const dim3 grid(1, workspace.columns);
    auto* ids    = static_cast<std::int32_t*>(candidate_ids.data);
    auto* scores = static_cast<float*>(candidate_scores.data);
    auto finish  = [&]<bool Wide>() {
        constexpr int threads = Wide ? 2 * kMergeThreads : kMergeThreads;
        if (id_map) {
            linear_topk_merge_kernel<true, true, Wide><<<grid, threads, 0, stream>>>(
                input, nullptr, ids, scores, groups, sorted,
                static_cast<const std::int32_t*>(id_map->data), id_map->ne[0]);
        } else {
            linear_topk_merge_kernel<true, false, Wide>
                <<<grid, threads, 0, stream>>>(input, nullptr, ids, scores, groups, sorted);
        }
    };
    if (groups > kLinearTopKMergeFanIn) {
        finish.template operator()<true>();
    } else {
        finish.template operator()<false>();
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
