// The projected route of linear_topk: vocabulary logits already computed by Linear (BF16 [N,U]),
// reduced to the stable top sixteen per column. Each producer CTA sorts one column's
// kLinearTopKProjectedRows rows by (score desc, id asc) and keeps its first sixteen keys; the
// shared merge tree does the rest.
#include "ops/linear_topk/linear_topk_launch.h"

#include "core/device.h"
#include "ops/common/score_id_order.cuh"
#include "ops/common/top16.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

inline constexpr int kProducerThreads = 256;
inline constexpr int kProducerItems   = kLinearTopKProjectedRows / kProducerThreads;

__device__ __forceinline__ void order_pair(unsigned& a, unsigned& b, bool ascending) {
    unsigned x = min(a, b), y = max(a, b);
    a = ascending ? x : y;
    b = ascending ? y : x;
}

__device__ __forceinline__ void finish_four(unsigned* v, bool ascending) {
    order_pair(v[0], v[2], ascending);
    order_pair(v[1], v[3], ascending);
    order_pair(v[0], v[1], ascending);
    order_pair(v[2], v[3], ascending);
}

template <int Step>
__device__ __forceinline__ void exchange_columns(unsigned& a, unsigned& b) {
    const bool high = (threadIdx.x & Step) != 0;
    const auto peer = __shfl_xor_sync(0xffffffffU, high ? a : b, Step);
    if (high)
        a = peer;
    else
        b = peer;
}

// A list starts in four lanes separated by four, rank = (lane & 12) + register.
// One local four-sort followed by bitonic merges of eight and sixteen.
__device__ __forceinline__ void sort_projected_lists(unsigned* v) {
    const int tid = threadIdx.x;
    order_pair(v[0], v[1], false);
    order_pair(v[2], v[3], true);
    finish_four(v, tid & 4);
#pragma unroll
    for (int i = 0; i < 4; i++) v[i] = top16::compare<4, false>(v[i], tid & 8);
    finish_four(v, tid & 8);
#pragma unroll
    for (int i = 0; i < 4; i++) {
        v[i] = top16::compare<8, false>(v[i], tid & 1);
        v[i] = top16::compare<4, false>(v[i], tid & 1);
    }
    finish_four(v, tid & 1);
    // Exchange the two register bits with the low lane bits. Rank now
    // equals the half-warp lane, list number is the register.
    exchange_columns<1>(v[0], v[1]);
    exchange_columns<1>(v[2], v[3]);
    exchange_columns<2>(v[0], v[2]);
    exchange_columns<2>(v[1], v[3]);
}
__global__ __launch_bounds__(kProducerThreads) void linear_topk_projected_kernel(
    const __nv_bfloat16* __restrict__ logits, std::int32_t rows, std::int32_t valid_rows,
    std::uint64_t* __restrict__ partial_keys, std::int32_t producer_groups) {
    static_assert(kProducerItems == 4 && kLinearTopK == 16);
    const int group           = blockIdx.x;
    const int tid             = threadIdx.x;
    const int first           = group * kLinearTopKProjectedRows;
    const std::int64_t column = blockIdx.y;
    __shared__ unsigned scratch[2 * kProducerThreads];
    // In a 1,024-row group both the ordered BF16 and the inverse row offset fit
    // in 16 bits. Only the sixteen winners ever need full score/id keys.
    unsigned v[kProducerItems];
#pragma unroll
    for (int i = 0; i < kProducerItems; ++i) {
        const int offset = i * kProducerThreads + tid;
        const int row    = first + offset;
        v[i]             = row < valid_rows
                               ? (ordered_score_bits(__bfloat162float(logits[column * rows + row])) &
                      0xffff0000U) |
                         (0xffffU - offset)
                               : 0U;
    }
    sort_projected_lists(v);
    const auto a = v[0], b = v[1], c = v[2], d = v[3];
    const auto u   = top16::finish(max(a, b));
    const auto w   = top16::finish<true>(max(c, d));
    const auto key = top16::reduce<kProducerThreads / 16>(top16::finish(max(u, w)), scratch);
    if (tid < kLinearTopK) {
        const auto row    = static_cast<unsigned>(first) + ((~key) & 0xffffU);
        const auto dst    = (column * producer_groups + group) * kLinearTopK + tid;
        partial_keys[dst] = top16::expand(key, row);
    }
}

} // namespace

void linear_topk_projected_launch(const Tensor& logits, std::int32_t valid_rows,
                                  const LinearTopKWorkspace& workspace, cudaStream_t stream) {
    const dim3 grid(static_cast<unsigned>(workspace.producer_groups),
                    static_cast<unsigned>(workspace.columns), 1U);
    linear_topk_projected_kernel<<<grid, kProducerThreads, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(logits.data), logits.ne[0], valid_rows,
        static_cast<std::uint64_t*>(workspace.partial_keys.data), workspace.producer_groups);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
