#pragma once
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/program/planning/speculation_load.h"

#include "core/arena.h"
#include "core/decode_graph.h"
#include "core/device.h"
#include "ninferno/ops/kv_cache_append.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/ops/sliding_window_attention.h"
#include "ninferno/ops/speculative_round.h"
#include "ninferno/ops/softmax_attention.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/state_image.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>

namespace ninferno::models::qwen3_5::detail {
class ModelExecution;
}

namespace ninferno::models::qwen3_5::execution {

using qwen3_5::PreparedPromptData;
using detail::DFlashPersistentState;
using qwen3_5::PromptModality;

struct ExecutionCore {
    DeviceContext& device;
    const detail::ModelExecution& model;
    WorkspaceArena& work;
    StateImageDevicePool& state_images;
    const GdnReplayRecords* replay_records;
    qwen3_5::RoundState& io;
    Tensor& prefill_hidden;
    std::uint32_t prefill_chunk;
    // The session's context: the plan's capacity, the resolved max_context (a LongRoPE model's
    // rotation mode follows it, models/dense/config.h).
    std::uint32_t capacity;
    ProposalHead proposal_head;
    // The DFlash drafter's width per round: SpeculativeOptions::draft_width and the load bounds
    // (dflash_draft_width below).
    DFlashDraftWidth draft_width;
    const std::vector<SpeculationLoad>* speculation_load;
    // The program's Qwen4 state (null for other models): each TextContext it makes binds it.
    Qwen4RuntimeState* qwen4_state = nullptr;
    // Who reads the weights ahead of the graphs captured with this core (null: nobody).
    WeightWalk* weight_walk = nullptr;
};

// The width a DFlash round of `rows` rows drafts at (detail::dflash_draft_width).
[[nodiscard]] inline DFlashDraftWidth dflash_draft_width(const ExecutionCore& core,
                                                         std::int32_t rows) {
    static const std::vector<SpeculationLoad> kNoBounds;
    return detail::dflash_draft_width(core.draft_width,
                                      core.speculation_load ? *core.speculation_load : kNoBounds,
                                      rows > 0 ? static_cast<std::size_t>(rows) : 0U);
}

struct PrefillContext {
    ExecutionCore execution;
    qwen3_5::PagedKVCacheView text_kv;
    qwen3_5::PagedKVCacheView mtp_kv;
    const qwen3_5::PagedKVCache& text_cache;
    const qwen3_5::PagedKVCache* mtp_cache;
    DFlashPersistentState* dflash;
    std::uint32_t text_kv_base;
    const ops::SamplingConfig* sampling;
    Tensor* rewrite_checkpoint_hidden;
    std::int32_t state_source_slot      = 0;
    std::int32_t state_destination_slot = 0;
    std::uint32_t mtp_proposal_extent   = 0;
    std::int32_t dflash_kv_table_row    = 0;
    std::int32_t text_kv_table_row      = 0; // of a joint call's row (JointPrefillRow)
    // The RoPE position offset a cached multimodal prefix leaves (the sequence's): a text-only
    // suffix or forced tokens continue it in fresh cards, which would otherwise start at 0.
    std::int32_t rope_delta = 0;
    // Of a joined call (ModelTraits::joined_prefill): the capture frontiers inside it, ascending.
    // The model leaves the recurrent state at the first of them in the destination slot, those at
    // the next ones and after the call in the slots of `passed_states` in turn, and appends the
    // drafter's context up to the first.
    std::span<const std::uint32_t> passed_frontiers;
    LinearAttentionStatePool* passed_states = nullptr;
    Tensor passed_history;        // Qwen4's state planes of the same slots, [channels, rows, slots]
    std::int32_t passed_slot = 0; // the first of this call's there
    // The prompt's execution frontiers, ascending (ModelExecution::joined_call_tokens).
    std::span<const std::uint32_t> execution_frontiers;
};

// A request's tokens in one call with those of others (ModelTraits::joint_prompts): `tokens` of its
// prompt `ids` from state.text_kv_base on, which end where the sequence stops next, at a capture or
// at the prompt's end.
struct JointPrefillRow {
    PrefillContext state;
    std::span<const TokenId> ids;
    std::uint32_t tokens = 0;

    [[nodiscard]] bool finalizes() const noexcept {
        return state.text_kv_base + tokens == ids.size();
    }
};

// The columns of a prefill call of `columns` tokens whose rows of a drafter's context the call
// appends itself: those before the first frontier it passes
// (ModelExecution::append_prefill_context).
[[nodiscard]] inline std::int32_t appended_columns(const PrefillContext& state,
                                                   std::int32_t columns) {
    return state.passed_frontiers.empty()
               ? columns
               : static_cast<std::int32_t>(state.passed_frontiers.front() - state.text_kv_base);
}

struct OrdinaryBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    qwen3_5::OrdinaryDecodeState& frame;
    const qwen3_5::OrdinaryDecodeIngress& host_ingress;
    qwen3_5::OrdinaryDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
};

struct MtpBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    // The drafter's own KV; null for a drafter that reads only the target's.
    const qwen3_5::PagedKVCache* mtp_cache;
    qwen3_5::MtpDecodeState& frame;
    const qwen3_5::MtpDecodeIngress& host_ingress;
    qwen3_5::MtpDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // The depth the drafter proposes for the next round; 0: the round's draft window (a copy
    // window and one with side drafts verify more drafts than the drafter proposes).
    std::uint32_t draft_depth = 0;
    // The engine's rounds verify side drafts (SpeculativeOptions::side_draft_tokens): the round
    // accepts them.
    bool side_drafts = false;
    // One row's copy alone (detail::LaunchWindowShape::alone): a chain without side drafts.
    bool alone = false;
    // The least chance a chain goes on at, to draft_depth (SpeculativeOptions::sure_chains); 0:
    // every chain is as deep as that.
    float chain_floor = 0.0F;

    [[nodiscard]] bool verifies_sides() const noexcept { return side_drafts && !alone; }
};

struct DFlashBatchContext {
    ExecutionCore execution;
    const qwen3_5::PagedKVCache& text_cache;
    DFlashPersistentState& dflash;
    qwen3_5::DFlashDecodeState& frame;
    const qwen3_5::DFlashDecodeIngress& host_ingress;
    qwen3_5::DFlashDecodeEgress& host_egress;
    Tensor& continuation_hidden_store;
    // As MtpBatchContext::side_drafts; the round itself chooses them (DFlashDecodeIngress).
    bool side_drafts = false;
    // As MtpBatchContext::alone: the round runs no drafter, its drafts are the host's copies.
    bool alone = false;

    [[nodiscard]] bool verifies_sides() const noexcept { return side_drafts && !alone; }
};

struct DFlashAppendContext {
    ExecutionCore execution;
    DFlashPersistentState& dflash;
};

struct MtpCausalAttentionEnvelopes {
    ops::CausalAttentionExecutionEnvelope target_verify;
    ops::CausalAttentionExecutionEnvelope batch;
    // One per autoregressive draft step after the first, for the Program's widest MTP round.
    std::array<ops::CausalAttentionExecutionEnvelope, kMtpDecodeMaximumDrafts - 1> ar;
};

struct DFlashEnvelopes {
    ops::SlidingWindowAttentionExecutionEnvelope local;
    ops::ContextAttentionExecutionEnvelope full;
    ops::KVCacheAppendPrefixExecutionEnvelope append;
};

struct TargetVerifyFrameView {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor target_hidden;
    Tensor target_logits;
    Tensor target_tokens;
    Tensor drafts;
    Tensor current_extents;
    Tensor frontiers;
    Tensor anchors;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor selected_hidden;
    const GdnReplayRecords* replay_records = nullptr;
    const ops::SamplingConfig* sampling    = nullptr;
    const std::int32_t* raw_columns        = nullptr;
    DFlashFeatureSink* feature_sink        = nullptr;
    // The rows verify side drafts after their chains' chain_columns[b] columns. An accepted one's
    // id, hidden, keys and values then stand in its own place, as a chain's would.
    const ops::SpeculativeSideDrafts* side_drafts = nullptr;
    Tensor chain_columns;
};

// A verify round's rows as its frame still holds them in the round's tail.
struct VerifiedRows {
    Tensor ids;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor valid_columns;
    Tensor text_kv_table_rows;
    Tensor mtp_kv_table_rows; // empty: no MTP round
    Tensor state_destination_slots;
};

void configure_text_card(TextContext& card, const ExecutionCore& execution,
                         const ops::SamplingConfig* sampling, std::int32_t state_source_slot,
                         std::int32_t state_destination_slot, std::uint32_t mtp_proposal_extent);
void target_verify_accept(ExecutionCore& execution, Tensor& continuation_hidden_store,
                          TextContext& card, TargetVerifyFrameView frame,
                          ops::CausalAttentionExecutionEnvelope envelope);

// One call over `rows`, of one Program and no Qwen4 (TextContext::prefill_rows, which also says
// where the first tokens and drafts go). The caller waits for the device.
void prefill_joint(std::span<JointPrefillRow> rows);
[[nodiscard]] PrefillChunkResult prefill_text_chunk(PrefillContext& state,
                                                    std::span<const TokenId> ids,
                                                    std::uint32_t nominal_length,
                                                    std::optional<std::uint32_t> split_frontier,
                                                    bool finalize_at_end);

[[nodiscard]] PrefillChunkResult
prefill_multimodal_chunk(PrefillContext& state, const PreparedPromptData& prompt,
                         VisionPrefillSession& vision, std::uint32_t nominal_length,
                         std::optional<std::uint32_t> split_frontier, bool finalize_at_end);

struct MtpBridgeInput {
    const Tensor* previous_hidden = nullptr;
    std::int32_t position         = 0;
    std::array<std::int32_t, 3> rope_position{};
};

void mtp_bridge_and_propose(PrefillContext& state, const Tensor& next_token,
                            const Tensor& previous_hidden, std::int32_t position,
                            std::span<const std::int32_t> rope_position, bool build_proposal,
                            const Tensor* next_embedding = nullptr);
void mtp_bridge_multimodal(PrefillContext& state, const PreparedPromptData& prompt,
                           VisionPrefillSession& vision, const MtpBridgeInput& bridge);

// Executes one exact-B ordinary decode traversal. All request rows enter through the stable
// ordinary ingress, share one model schedule, publish continuation hidden by selector, and leave
// through one compact egress transfer.
void capture_ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                                   ops::CausalAttentionExecutionEnvelope envelope,
                                   DecodeGraphDefinition& definition);
void ordinary_decode_batch(OrdinaryBatchContext& state, std::int32_t batch_size,
                           ops::CausalAttentionExecutionEnvelope envelope,
                           DecodeGraphExecutable* executable);

// Executes one exact-B MTP verification/alignment/proposal transaction. Each row may carry a
// different current and next proposal extent while the model traversal remains batched.
void capture_mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                              MtpCausalAttentionEnvelopes envelopes,
                              DecodeGraphDefinition& definition);
void mtp_decode_batch(MtpBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                      MtpCausalAttentionEnvelopes envelopes, DecodeGraphExecutable* executable);

[[nodiscard]] DFlashFeatureSink
dflash_feature_sink(PrefillContext& state, DFlashFeatureSink::PrefillConsumer consume_prefill = {});
void dflash_append_context(DFlashAppendContext& state, const Tensor& features,
                           const Tensor& positions, const Tensor& commit_counts,
                           const Tensor& lanes, const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
// ModelExecution::append_prefill_context.
void append_prefill_context(PrefillContext& state, const Tensor& features, const Tensor& positions);
void dflash_append_context(PrefillContext& state, const Tensor& features, const Tensor& positions,
                           const Tensor& commit_counts, const Tensor& lanes,
                           const Tensor& table_rows,
                           ops::KVCacheAppendPrefixExecutionEnvelope envelope);
void capture_dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size,
                                 std::uint32_t k, DFlashEnvelopes envelopes,
                                 ops::CausalAttentionExecutionEnvelope target_envelope,
                                 DecodeGraphDefinition& definition);
void dflash_decode_batch(DFlashBatchContext& state, std::int32_t batch_size, std::uint32_t k,
                         DFlashEnvelopes envelopes,
                         ops::CausalAttentionExecutionEnvelope target_envelope,
                         DecodeGraphExecutable* executable);

} // namespace ninferno::models::qwen3_5::execution
