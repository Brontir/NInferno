// Implements: include/ninferno/ops/mtp_round.h
// Match: validated request-major K=1..63 MTP round transition.
#include "ops/launcher/mtp_round.h"

#include "core/device.h"
#include "ops/common/math.h"
#include "ops/kernel/mtp_round.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail {

void mtp_prepare_next_round_launch(const Tensor& verify_ids, const Tensor& next_anchors,
                                   const Tensor& accepted, const Tensor& updated_frontiers,
                                   const Tensor& remaining_budgets, const Tensor& licensed_counts,
                                   const Tensor& rope_deltas, Tensor& alignment_ids,
                                   Tensor& next_extents, Tensor& ar_positions,
                                   Tensor& ar_rope_positions, Tensor& ar_valid_columns,
                                   std::int32_t max_context, std::int32_t draft_depth,
                                   const MtpContinuation* continuation, cudaStream_t stream) {
    constexpr int kBlock = 32;
    const int k          = verify_ids.ne[0] - 1;
    const int batch      = verify_ids.ne[1];
    const int ar_step_stride =
        static_cast<int>(ar_positions.nb[1] / static_cast<std::int64_t>(sizeof(std::int32_t)));
    const auto launch = [&]<class Element>(int tiles, int block,
                                           SpeculativeHiddenColumns<Element> columns) {
        mtp_prepare_next_round_kernel<Element><<<dim3(tiles, batch), block, 0, stream>>>(
            static_cast<const std::int32_t*>(verify_ids.data),
            static_cast<const std::int32_t*>(next_anchors.data),
            static_cast<const std::int32_t*>(accepted.data),
            static_cast<const std::int32_t*>(updated_frontiers.data),
            static_cast<const std::int32_t*>(remaining_budgets.data),
            static_cast<const std::int32_t*>(licensed_counts.data),
            static_cast<const std::int32_t*>(rope_deltas.data),
            static_cast<std::int32_t*>(alignment_ids.data),
            static_cast<std::int32_t*>(next_extents.data),
            static_cast<std::int32_t*>(ar_positions.data),
            static_cast<std::int32_t*>(ar_rope_positions.data),
            static_cast<std::int32_t*>(ar_valid_columns.data), k, draft_depth, ar_step_stride,
            max_context, columns);
    };
    if (!continuation) {
        launch((k + kBlock) / kBlock, kBlock, SpeculativeHiddenColumns<void>{});
    } else {
        const auto& c    = *continuation;
        const auto bases = reinterpret_cast<std::uintptr_t>(c.hidden.data) |
                           reinterpret_cast<std::uintptr_t>(c.selected.data) |
                           reinterpret_cast<std::uintptr_t>(c.store.data);
        const int rows   = c.hidden.ne[0];
        const auto fused = [&]<class Element>(int width, int block) {
            launch(1 + div_up(width, block), block,
                   SpeculativeHiddenColumns<Element>{
                       static_cast<const Element*>(c.hidden.data),
                       static_cast<const std::int32_t*>(c.selectors.data),
                       static_cast<const std::int32_t*>(c.destinations.data),
                       static_cast<Element*>(c.selected.data), static_cast<Element*>(c.store.data),
                       width, k + 1});
        };
        if (rows % 8 == 0 && bases % alignof(uint4) == 0) {
            fused.template operator()<uint4>(rows / 8, 128);
        } else {
            fused.template operator()<__nv_bfloat16>(rows, 256);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
