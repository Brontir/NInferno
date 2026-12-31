#pragma once

// The chain of drafts at the end of an MTP round, the same for every family's drafter.

#include "core/decode_graph.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "ninferno/ops/draft_choices.h"

#include <cstdint>
#include <functional>

namespace ninferno::models::qwen3_5::execution {

// A row whose own chain has less than this chance to hold ends it, whatever the others' do.
inline constexpr float kRowChainFloor = 0.2F;

// What draft step `step` reports of the frame's rows: every MTP step does, for its draft is weighed
// with the noise of the target's draw (DECISIONS 288, 359).
[[nodiscard]] inline ops::DraftChoices step_choices(const qwen3_5::MtpDecodeState& rows,
                                                    std::uint32_t step) {
    static_assert(ops::kDraftChoices == qwen3_5::detail::kDraftStepChoices);
    const auto i     = static_cast<std::int32_t>(step);
    const auto batch = rows.next_extents.ne[0];
    return {rows.next_choices.slice(2, i, 1).view({ops::kDraftChoices, batch}),
            rows.next_probabilities.slice(2, i, 1).view({ops::kDraftChoices, batch}),
            rows.choices_arrived,
            {rows.sampling, rows.base_frontiers, i, qwen3_5::detail::kDraftNoise}};
}

// Runs draft(0), draft(1), ... to `depth` steps for the frame's rows. With a chain_floor each step
// past the first is a part of the graph inside the one before, which the device runs or skips by
// what the step before reported (ops::draft_chain_continue), and next_extents end where the chains
// do. Outside a graph every step runs.
inline void draft_chain(const MtpBatchContext& state, const qwen3_5::MtpDecodeState& rows,
                        std::uint32_t depth, const std::function<void(std::uint32_t)>& draft) {
    const cudaStream_t s                          = state.execution.device.stream;
    const std::function<void(std::uint32_t)> from = [&](std::uint32_t step) {
        draft(step);
        if (step + 1U >= depth) { return; }
        if (state.chain_floor <= 0.0F) {
            from(step + 1U);
            return;
        }
        DecodeGraphDefinition::part(
            s,
            [&](cudaGraphConditionalHandle next) {
                Tensor held    = rows.chain_held;
                Tensor extents = rows.next_extents;
                ops::draft_chain_continue(step_choices(rows, step).probabilities,
                                          static_cast<std::int32_t>(step) + 1, state.chain_floor,
                                          kRowChainFloor, rows.draft_caps, rows.run_all_steps, held,
                                          extents, next, s);
            },
            [&] { from(step + 1U); });
    };
    from(0);
}

} // namespace ninferno::models::qwen3_5::execution
