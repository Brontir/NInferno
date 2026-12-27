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
    const auto a   = top16::sort(v[0]);
    const auto b   = top16::sort<true>(v[1]);
    const auto c   = top16::sort(v[2]);
    const auto d   = top16::sort<true>(v[3]);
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
