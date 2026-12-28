#pragma once

// Implements: include/ninferno/ops/mtp_round.h
// Match: request-major fixed K=1..63 autoregressive MTP round transition.

#include "ops/common/speculative_hidden.cuh"

#include <cstdint>
#include <type_traits>

namespace ninferno::ops {

template <class Element = void>
__global__ void mtp_prepare_next_round_kernel(
    const std::int32_t* verify_ids, const std::int32_t* next_anchors, const std::int32_t* accepted,
    const std::int32_t* updated_frontiers, const std::int32_t* remaining_budgets,
    const std::int32_t* licensed_counts, const std::int32_t* rope_deltas,
    std::int32_t* alignment_ids, std::int32_t* next_extents, std::int32_t* ar_positions,
    std::int32_t* ar_rope_positions, std::int32_t* ar_valid_columns, std::int32_t k,
    std::int32_t depth, std::int32_t ar_step_stride, std::int32_t max_context,
    SpeculativeHiddenColumns<Element> continuation = {}) {
    if constexpr (!std::is_void_v<Element>) {
        // Block zero prepares metadata. All other blocks own disjoint hidden tiles.
        if (blockIdx.x != 0) {
            continuation.copy(blockIdx.y, (blockIdx.x - 1) * blockDim.x + threadIdx.x);
            return;
        }
    }
    const int row = static_cast<int>(blockIdx.y);
    const int T   = k + 1;
    const int j   = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= T) return;
    const int a                = min(k, max(0, accepted[row]));
    const int frontier         = updated_frontiers[row];
    const int remaining        = remaining_budgets[row] - licensed_counts[row];
    const int delta            = rope_deltas[row];
    const int anchor           = next_anchors[row];
    const int next             = max(0, min(depth, min(max_context - frontier - 1, remaining - 1)));
    alignment_ids[row * T + j] = j < a ? verify_ids[row * T + j + 1] : anchor;
    if (j == 0) next_extents[row] = next;
    if (j < max(depth - 1, 1)) {
        const int offset = j * ar_step_stride + row;
        // Invalid steps still execute on replay and must stay within the context.
        const int position        = min(frontier + j, max_context - 1);
        ar_positions[offset]      = position;
        ar_rope_positions[offset] = position + delta;
        ar_valid_columns[offset]  = j + 1 < next ? 1 : 0;
    }
}

} // namespace ninferno::ops
