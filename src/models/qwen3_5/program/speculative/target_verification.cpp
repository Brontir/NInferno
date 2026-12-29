#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/qwen3_5_execution.h"
#include "models/qwen3_5/program/context.h"
#include "ninferno/ops/speculative_round.h"

namespace ninferno::models::qwen3_5::execution {

void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::CausalAttentionExecutionEnvelope envelope) {
    if (frame.replay_records == nullptr) {
        throw std::logic_error("speculative target verify has no ReplaySSM record storage");
    }
    card.set_gdn_state_action(GdnStateAction::RecordForReplay, frame.replay_records);
    ops::GdnSideColumns columns;
    if (frame.side_drafts != nullptr) {
        columns = {.places = frame.side_drafts->places, .chain_columns = frame.chain_columns};
    }
    const ops::GdnSideColumns* beside = frame.side_drafts != nullptr ? &columns : nullptr;
    if (frame.feature_sink != nullptr) {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.state_source_slots,
                                 envelope, frame.target_hidden, frame.target_logits,
                                 frame.target_tokens, frame.sampling, *frame.feature_sink, beside);
    } else {
        card.target_verify_batch(frame.ids, frame.cache_positions, frame.rope_positions,
                                 frame.valid_columns, frame.kv_table_rows, frame.state_source_slots,
                                 envelope, frame.target_hidden, frame.target_logits,
                                 frame.target_tokens, frame.sampling, beside);
    }
    if (frame.proposal_q.data != nullptr) { // drawn drafts: no round with side drafts has them
        ops::speculative_accept_sparse_drafts(
            frame.target_tokens, frame.target_logits, frame.drafts, frame.candidate_ids,
            frame.proposal_q, frame.current_extents, frame.frontiers, frame.anchors,
            frame.licensed_tokens, frame.licensed_counts, frame.accepted_drafts,
            dimension(
                qwen3_5::detail::qwen_parameters(execution).model.resources().public_token_count),
            frame.sampling, {false}, execution.work, execution.device.stream);
    } else {
        ops::speculative_accept_greedy_drafts(
            frame.target_tokens, frame.target_logits, frame.drafts, frame.current_extents,
            frame.frontiers, frame.anchors, frame.licensed_tokens, frame.licensed_counts,
            frame.accepted_drafts,
            dimension(
                qwen3_5::detail::qwen_parameters(execution).model.resources().public_token_count),
            frame.sampling, execution.work, execution.device.stream, frame.side_drafts);
    }
    if (frame.side_drafts != nullptr) {
        // An accepted side draft takes its place in the row's text, where the drafter, the
        // continuation and the next rounds read it.
        if (frame.feature_sink) {
            ops::speculative_place_scatter_features(
                frame.ids, frame.target_hidden, frame.accepted_drafts,
                frame.side_drafts->last_columns, frame.state_destination_slots,
                frame.selected_hidden, continuation_hidden_store,
                *frame.feature_sink->batch_features, *frame.feature_sink->batch_lanes,
                execution.device.stream);
        } else {
            ops::speculative_place_scatter_hidden(
                frame.ids, frame.target_hidden, frame.accepted_drafts,
                frame.side_drafts->last_columns, frame.state_destination_slots,
                frame.selected_hidden, continuation_hidden_store, execution.device.stream);
        }
        card.move_text_keys(frame.kv_table_rows, frame.side_drafts->moved_from,
                            frame.side_drafts->moved_to);
    }
    if (qwen3_5::detail::qwen_parameters(execution).qwen4) {
        // Qwen4: the PLE history and the QSA tails advance along the accepted rows.
        card.qwen4_commit_round(frame.ids, frame.cache_positions, frame.rope_positions,
                                frame.valid_columns, frame.kv_table_rows, frame.state_source_slots,
                                frame.state_destination_slots, frame.accepted_drafts);
    }
    if (!frame.side_drafts) {
        ops::speculative_select_scatter_hidden(frame.target_hidden, frame.accepted_drafts,
                                               frame.state_destination_slots, frame.selected_hidden,
                                               continuation_hidden_store, execution.device.stream);
    }
}

} // namespace ninferno::models::qwen3_5::execution
