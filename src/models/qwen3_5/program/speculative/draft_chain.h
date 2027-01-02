#pragma once

// The chain of drafts at the end of an MTP round, the same for every family's drafter.

#include "core/decode_graph.h"
#include "models/qwen3_5/program/context.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "ninferno/ops/draft_choices.h"
#include "ninferno/ops/logit_softcap.h"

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

// The drafts of a DFlash block without a selector, frame.draft_tokens of its first `batch` rows,
// from the logits of `steps` columns a row: each is weighed as an MTP step's (step_choices). What
// each place might hold instead stays in the frame, for the choice of the round's columns.
inline void block_drafts(Tensor logits, std::int32_t rows, const std::int32_t* id_map,
                         const qwen3_5::DFlashDecodeState& frame, std::int32_t steps,
                         std::int32_t batch, WorkspaceArena& work, cudaStream_t stream,
                         float cap = 0.0F, float scale = 1.0F) {
    const std::int32_t columns = steps * batch;
    Tensor drafts              = frame.draft_tokens.slice(1, 0, batch).view({columns});
    ops::DraftChoices choices{
        frame.candidate_ids.slice(2, 0, batch).view({ops::kDraftChoices, columns}),
        frame.proposal_q.slice(2, 0, batch).view({ops::kDraftChoices, columns}),
                              frame.choices_arrived,
                              {frame.sampling, frame.execution_frontiers.slice(0, 0, batch), 0,
                               qwen3_5::detail::kDraftNoise, steps}};
    if (cap > 0.0F) {
        if (ops::try_capped_draft_choices(logits, rows, id_map, drafts, choices, work, cap, scale,
                                          stream))
            return;
        ops::logit_softcap(logits, cap, stream, scale);
    }
    ops::draft_choices(logits, rows, id_map, drafts, choices, work, stream);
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
