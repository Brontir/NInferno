#pragma once

#include "core/layout.h"
#include "core/tensor.h"
#include "models/qwen3_5/program/planning/side_drafts.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/types.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

namespace ninferno::models::qwen3_5 {

// The Program's MTP round domain: transfer formats, envelopes and round state hold up to the widest
// verify it runs (15 drafts, 16 columns: DFlash's as well). A family's own MTP may draft fewer
// (validate_program_options: Qwen 3.5's MTP layer stops at kMaximumMtpDraftTokens).
inline constexpr std::uint32_t kMtpDecodeMaximumDrafts    = 15;
inline constexpr std::uint32_t kMtpDecodeMaximumWidth     = kMtpDecodeMaximumDrafts + 1;
inline constexpr std::uint32_t kDFlashDecodeMaximumDrafts = 15;
inline constexpr std::uint32_t kDFlashDecodeMaximumWidth  = kDFlashDecodeMaximumDrafts + 1;
static_assert(kMtpDecodeMaximumDrafts == kDFlashDecodeMaximumDrafts);

// Whether the transfer formats hold `rows` rows of `drafts` drafts: as many as kMaximumConcurrency
// rows of the widest window, or fewer rows of a wider one (one row's copy alone,
// detail::LaunchWindowShape::alone).
[[nodiscard]] constexpr bool holds_rows(std::uint64_t rows, std::uint64_t drafts) noexcept {
    return rows != 0 && rows <= kMaximumConcurrency && drafts != 0 &&
           rows * drafts <= std::uint64_t{kMaximumConcurrency} * kMtpDecodeMaximumDrafts;
}

static_assert(holds_rows(1, detail::kMaximumCopyDrafts));

struct RoundStateSpec {
    std::int32_t hidden          = 0;
    std::int32_t output_rows     = 0;
    std::uint32_t batch_capacity = 1;
    std::uint32_t draft_window   = 0; // the most drafts an MTP prompt's first proposal has
    // The verify columns a speculative round's frame holds, those of all its rows together: each
    // launch window lays its rows out in them (MtpDecodeState::laid_out).
    std::uint32_t columns      = 0;
    SpeculativeBackend backend = SpeculativeBackend::None;
    bool causal_scoring        = false;
};

// The most ordinary decode steps one round runs back to back (ProgramImpl::launch_ordinary).
inline constexpr std::uint32_t kMaximumOrdinaryDecodeSteps = kMaximumDecodeSteps;

// Stable pinned/device transfer format for ordinary decode. The full fixed-size object is copied
// once per step; only its exact-B prefixes are consumed by the model schedule.
struct OrdinaryDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> tokens{};
    std::array<std::int32_t, kMaximumConcurrency> cache_positions{};
    std::array<std::int32_t, kMaximumConcurrency> rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
};

// sampled_tokens holds the last step's tokens. A round of several steps records step
// j < steps - 1 in step_tokens[j * kMaximumConcurrency + row] as the next step takes it as input.
struct OrdinaryDecodeEgress {
    std::array<TokenId, kMaximumConcurrency> sampled_tokens{};
    std::array<TokenId, kMaximumConcurrency*(kMaximumOrdinaryDecodeSteps - 1)> step_tokens{};
    // The last step's log probabilities of the rows that asked (SamplingConfig::logprobs >= 0); a
    // round with such a row runs one step.
    std::array<ops::TokenLogprobs, kMaximumConcurrency> logprobs{};
};

// The ingress prefix each later step of a multi-step round takes from the device: its tokens and
// cache and RoPE positions, contiguous at the start of the ingress.
inline constexpr std::size_t kOrdinaryDecodeFeedBytes =
    offsetof(OrdinaryDecodeIngress, text_kv_table_rows);
static_assert(offsetof(OrdinaryDecodeIngress, tokens) == 0 &&
              offsetof(OrdinaryDecodeIngress, cache_positions) ==
                  sizeof(OrdinaryDecodeIngress::tokens) &&
              offsetof(OrdinaryDecodeIngress, rope_positions) +
                      sizeof(OrdinaryDecodeIngress::rope_positions) ==
                  kOrdinaryDecodeFeedBytes);

// Stable pinned/device transfer formats for concurrent MTP decode. The arrays use the maximum
// product domain; RoundState binds only the configured [K,C] and [K+1,C] prefixes.
//
// A row verifies its anchor, the current_extents[b] drafts of its chain, and its side drafts after
// them (LaunchWindow::sides): verify_extents[b] drafts in all, target_valid_columns[b]
// of them and the anchor. Column j's keys and values go to base_frontiers[b] + j. In the row's text
// it stands at target_places[j,b], a position like those, a side draft's one past its parent's;
// target_rope_positions[j,b] is the same place on the RoPE axis (rope_deltas).
struct MtpDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> base_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> remaining_budgets{};
    // The most drafts a row's next round takes: a depth its request named. Its chain ends there
    // where chains stop themselves (ops::draft_chain_continue).
    std::array<std::int32_t, kMaximumConcurrency> draft_caps{};
    std::array<std::int32_t, kMaximumConcurrency> current_extents{};
    std::array<std::int32_t, kMaximumConcurrency> verify_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts> current_drafts{};
    std::array<std::int32_t, kMaximumConcurrency * kMtpDecodeMaximumWidth> target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency * kMtpDecodeMaximumWidth> target_places{};
    std::array<std::int32_t, kMaximumConcurrency> chain_columns{}; // current_extents[b] + 1
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> mtp_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<std::int32_t, kMaximumConcurrency> rope_deltas{};
    // Not 0: every draft step of a chain that stops itself runs, wherever the chain ends
    // (DecodeGraphExecutable::parts_unrun).
    std::int32_t run_all_steps = 0;
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // Append to keep all established offsets. Warmup and unprepared
    // calls use every raw id until the host supplies this round's limits.
    std::array<std::int32_t, kMaximumConcurrency> raw_columns = [] {
        std::array<std::int32_t, kMaximumConcurrency> out{};
        out.fill(INT32_MAX);
        return out;
    }();
};

struct MtpDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Step-major: the rows of proposal step 0, then those of step 1, etc., as many a step as the
    // launch window's frame holds (MtpDecodeState::laid_out).
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts> next_drafts{};
    std::array<std::int32_t, kMaximumConcurrency> next_extents{};
    // What the accept of a round with side drafts (MtpBatchContext::side_drafts) says of each row
    // (ops::SpeculativeSideDrafts), then each step's best tokens and their probabilities
    // (detail::DraftStepChoices), step-major as next_drafts with the rank fastest, and
    // ops::draft_choices' counters, which only the device reads.
    std::array<std::int32_t, kMaximumConcurrency> last_columns{};
    std::array<std::int32_t, kMaximumConcurrency> moved_from{};
    std::array<std::int32_t, kMaximumConcurrency> moved_to{};
    std::array<TokenId, kMaximumConcurrency * kMtpDecodeMaximumDrafts * detail::kDraftStepChoices>
        next_choices{};
    std::array<float, kMaximumConcurrency * kMtpDecodeMaximumDrafts * detail::kDraftStepChoices>
        next_probabilities{};
    std::array<std::int32_t, kMaximumConcurrency> choices_arrived{};
    // Each row's chance to hold so far (ops::draft_chain_continue); the device's own.
    std::array<float, kMaximumConcurrency> chain_held{};
};

static_assert(detail::kMaximumRowDrafts == kMtpDecodeMaximumDrafts);

// Prefill binds the current chunk independently of the compact decode batch.
struct DFlashPrefillIngress {
    std::int32_t append_count           = 0;
    std::int32_t state_destination_slot = 0;
    std::int32_t full_kv_table_row      = 0;
};

// Stable pinned/device transfer formats for one exact-B DFlash transaction. The proposal is
// produced and verified in the same round, so no draft state crosses the round boundary.
//
// In an engine with side drafts the round itself gives a row's columns, draft_room[b] past the
// pending token's, to the likeliest of the choices its drafter weighed and of the row's copy
// (ops::speculative_prepare_draft_columns; whole_chains[b]: to its chain alone), and works out
// every column's RoPE position from the first one's. The copy (detail::CopyDrafts) has
// copy_counts[b] tokens, each with the chance that it misses.
struct DFlashDecodeIngress {
    std::array<TokenId, kMaximumConcurrency> anchors{};
    std::array<std::int32_t, kMaximumConcurrency> execution_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> context_frontiers{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_extents{};
    std::array<std::int32_t, kMaximumConcurrency> target_valid_columns{};
    std::array<std::int32_t, kMaximumConcurrency> proposal_valid_columns{};
    // DFlash uses logical positions for its own attention. Target verification carries a separate
    // continuation RoPE position so multimodal rows retain their per-sequence rope_delta.
    std::array<std::int32_t, kMaximumConcurrency * kDFlashDecodeMaximumWidth>
        target_rope_positions{};
    std::array<std::int32_t, kMaximumConcurrency> draft_room{};
    std::array<std::int32_t, kMaximumConcurrency> whole_chains{};
    // The row's drafts wait for the host, which writes in them what the row's grammar dictates
    // (DFlashDecodeEgress::dictated).
    std::array<std::int32_t, kMaximumConcurrency> dictates{};
    std::array<TokenId, kMaximumConcurrency * kDFlashDecodeMaximumDrafts> copies{};
    std::array<float, kMaximumConcurrency * kDFlashDecodeMaximumDrafts> copy_misses{};
    std::array<std::int32_t, kMaximumConcurrency> copy_counts{};
    std::array<std::int32_t, kMaximumConcurrency> text_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> dflash_kv_table_rows{};
    std::array<std::int32_t, kMaximumConcurrency> active_lanes{};
    std::array<std::int32_t, kMaximumConcurrency> state_source_slots{};
    std::array<std::int32_t, kMaximumConcurrency> state_destination_slots{};
    std::array<ops::SamplingConfig, kMaximumConcurrency> sampling{};
    // Stamped on the round's drafts when they reach the host (DFlashDecodeEgress::drafts).
    std::uint32_t round_epoch = 0;
    // Append to keep all established offsets. Warmup and unprepared
    // calls use every raw id until the host supplies this round's limits.
    std::array<std::int32_t, kMaximumConcurrency> raw_columns = [] {
        std::array<std::int32_t, kMaximumConcurrency> out{};
        out.fill(INT32_MAX);
        return out;
    }();
};

struct DFlashDecodeEgress {
    std::array<TokenId, kMaximumConcurrency * kDFlashDecodeMaximumWidth> licensed_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> licensed_counts{};
    std::array<std::int32_t, kMaximumConcurrency> accepted_drafts{};
    // Of an engine with side drafts: the drafts of row b's chain it verified, those of them that
    // are its copy's alone, its columns with the side drafts', and what the accept says of it
    // (ops::SpeculativeSideDrafts).
    std::array<std::int32_t, kMaximumConcurrency> chain_extents{};
    std::array<std::int32_t, kMaximumConcurrency> copied_drafts{};
    std::array<std::int32_t, kMaximumConcurrency> valid_columns{};
    std::array<std::int32_t, kMaximumConcurrency> last_columns{};
    std::array<std::int32_t, kMaximumConcurrency> moved_from{};
    std::array<std::int32_t, kMaximumConcurrency> moved_to{};
    // Mid-round, before the target verifies: the drafts (row r's k drafts at r * k), then the
    // ingress round_epoch, so a constrained row's verify masks can follow them along its grammar.
    // Not part of the copy at the round's end (kDFlashDecodeRoundEgressBytes).
    std::array<TokenId, kMaximumConcurrency * kDFlashDecodeMaximumDrafts> drafts{};
    std::uint32_t drafts_epoch = 0;
    // Written by the host, read by the round (ops::speculative_take_dictated_drafts): the chains
    // the rows with DFlashDecodeIngress::dictates verify, laid out as `drafts`, then the
    // round_epoch.
    std::array<TokenId, kMaximumConcurrency * kDFlashDecodeMaximumDrafts> dictated{};
    std::uint32_t dictated_epoch = 0;
};

inline constexpr std::size_t kDFlashDecodeRoundEgressBytes = offsetof(DFlashDecodeEgress, drafts);

struct OrdinaryDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion logits;
    TensorRegion hidden;
};

struct MtpPrefillStateLayout {
    TensorRegion position;
    TensorRegion ar_hidden;
    TensorRegion draft_tokens;
    TensorRegion target_input_ids;
    TensorRegion target_positions;
};

struct DFlashPrefillStateLayout {
    LayoutRegion ingress;
    TensorRegion local_append_count;
};

struct MtpDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion verify_ids;
    TensorRegion target_positions;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
    TensorRegion proposal_logits;
    TensorRegion alignment_ids;
    TensorRegion alignment_hidden;
    TensorRegion ar_hidden;
    TensorRegion next_hidden;
    TensorRegion ar_positions;
    TensorRegion ar_rope_positions;
    TensorRegion ar_valid_columns;
};

struct DFlashDecodeStateLayout {
    LayoutRegion ingress;
    LayoutRegion egress;
    TensorRegion proposal_ids;
    TensorRegion proposal_positions;
    TensorRegion verify_positions;
    TensorRegion verify_places;
    TensorRegion verify_drafts;
    TensorRegion chain_columns;
    std::optional<TensorRegion> candidate_ids;
    std::optional<TensorRegion> proposal_q;
    std::optional<TensorRegion> choices_arrived;
    TensorRegion append_positions;
    TensorRegion append_counts;
    TensorRegion draft_tokens;
    TensorRegion verify_ids;
    TensorRegion target_argmax;
    TensorRegion target_logits;
    TensorRegion target_hidden;
    TensorRegion target_continuation_hidden;
};

struct RoundStateLayout {
    RoundStateSpec spec;
    std::optional<OrdinaryDecodeStateLayout> ordinary;
    TensorRegion token;
    TensorRegion pos;
    TensorRegion rope_pos;
    TensorRegion rope_delta;
    TensorRegion logits;
    TensorRegion text_kv_table_row;
    TensorRegion backend_kv_table_row;
    std::optional<MtpPrefillStateLayout> mtp;
    std::optional<DFlashPrefillStateLayout> dflash_prefill;
    std::optional<MtpDecodeStateLayout> mtp_decode;
    std::optional<DFlashDecodeStateLayout> dflash_decode;
    std::optional<LayoutRegion> token_logprobs;
    bool complete = false;
};

struct OrdinaryDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor tokens;
    Tensor cache_positions;
    Tensor rope_positions;
    Tensor text_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor sampled_tokens;
    Tensor step_tokens; // I32 [kMaximumConcurrency * (kMaximumOrdinaryDecodeSteps - 1)]
    ops::TokenLogprobs* logprobs = nullptr; // the egress's
    Tensor logits;
    Tensor hidden;

    OrdinaryDecodeState() = default;
    OrdinaryDecodeState(DeviceSpan backing, const OrdinaryDecodeStateLayout& layout,
                        std::uint32_t batch_capacity);
};

// The two planning calls expose one deliberate exact-target extension seam after scalar logits.
// This lets a target retain its schedule-sized prefill activation at the established physical
// address without making that activation part of the family round contract.
[[nodiscard]] RoundStateLayout begin_round_state_layout(LayoutBuilder& builder,
                                                        const RoundStateSpec& spec);
void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout);

struct MtpPrefillState {
    Tensor position;
    Tensor ar_hidden;
    Tensor draft_tokens;
    Tensor target_input_ids;
    Tensor target_positions;

    MtpPrefillState() = default;
    MtpPrefillState(DeviceSpan backing, const MtpPrefillStateLayout& layout);
};

struct DFlashPrefillState {
    DeviceSpan ingress;
    Tensor append_count;
    Tensor state_destination_slot;
    Tensor full_kv_table_row;
    // Oversized chunks retain only their tail locally; full KV still uses append_count.
    Tensor local_append_count;

    DFlashPrefillState() = default;
    DFlashPrefillState(DeviceSpan backing, const DFlashPrefillStateLayout& layout);
};

struct MtpDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor base_frontiers;
    Tensor remaining_budgets;
    Tensor draft_caps;
    Tensor current_extents;
    Tensor verify_extents;
    Tensor target_valid_columns;
    Tensor current_drafts;
    Tensor target_rope_positions;
    Tensor target_places;
    Tensor chain_columns;
    Tensor text_kv_table_rows;
    Tensor mtp_kv_table_rows;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    Tensor rope_deltas;
    Tensor run_all_steps; // [1]
    const std::int32_t* raw_columns     = nullptr;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor next_drafts;
    Tensor next_extents;
    Tensor last_columns;
    Tensor moved_from;
    Tensor moved_to;
    Tensor next_choices;       // I32 [kDraftStepChoices, B, K]
    Tensor next_probabilities; // FP32 [kDraftStepChoices, B, K]
    Tensor choices_arrived;
    Tensor chain_held;
    Tensor verify_ids;
    Tensor target_positions;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    Tensor proposal_logits;
    Tensor alignment_ids;
    Tensor alignment_hidden;
    Tensor ar_hidden;
    Tensor next_hidden;
    Tensor ar_positions;
    Tensor ar_rope_positions;
    Tensor ar_valid_columns;

    MtpDecodeState() = default;
    // The storage: its column-shaped tensors are one run of columns until laid_out().
    MtpDecodeState(DeviceSpan backing, const MtpDecodeStateLayout& layout,
                   std::uint32_t batch_capacity);

    // The frame of the launches of up to `rows` rows that verify `drafts` drafts a row and whose
    // drafter proposes `depth` for the next round: every draft- or column-shaped tensor a dense
    // [drafts + 1, rows] prefix of its storage, the host's transfer rows strided alike.
    [[nodiscard]] MtpDecodeState laid_out(std::uint32_t rows, std::uint32_t drafts,
                                          std::uint32_t depth) const;

    // The same frame for its first `rows` batch rows: every batch-shaped tensor sliced along its
    // batch axis (what one decode body of that batch size reads and writes).
    [[nodiscard]] MtpDecodeState rows(std::int32_t rows) const;

private:
    // The tensors in the host's transfer formats, for `batch` rows of `drafts` drafts.
    void bind_transfers(std::int32_t batch, std::int32_t drafts, std::int32_t depth);
};

struct DFlashDecodeState {
    DeviceSpan ingress;
    DeviceSpan egress;
    Tensor anchors;
    Tensor execution_frontiers;
    Tensor context_frontiers;
    Tensor proposal_extents;
    Tensor target_valid_columns;
    Tensor proposal_valid_columns;
    Tensor target_rope_positions;
    Tensor draft_room;
    Tensor whole_chains;
    Tensor dictates;
    Tensor round_epoch;
    Tensor copies;
    Tensor copy_misses;
    Tensor copy_counts;
    Tensor text_kv_table_rows;
    Tensor dflash_kv_table_rows;
    Tensor active_lanes;
    Tensor state_source_slots;
    Tensor state_destination_slots;
    const std::int32_t* raw_columns     = nullptr;
    const ops::SamplingConfig* sampling = nullptr;
    Tensor licensed_tokens;
    Tensor licensed_counts;
    Tensor accepted_drafts;
    Tensor chain_extents;
    Tensor copied_drafts;
    Tensor verified_columns;
    Tensor last_columns;
    Tensor moved_from;
    Tensor moved_to;
    Tensor proposal_ids;
    Tensor proposal_positions;
    Tensor verify_positions;
    // Of an engine with side drafts: the columns' places in the row's text, the drafts behind them
    // (the chain's, then the side drafts) and the columns up to the chain's last.
    Tensor verify_places;
    Tensor verify_drafts;
    Tensor chain_columns;
    Tensor candidate_ids;
    Tensor proposal_q;
    // Of a drafter whose block has no selector (DFlash): ops::draft_choices' counters.
    Tensor choices_arrived;
    Tensor append_positions;
    Tensor append_counts;
    Tensor draft_tokens;
    Tensor verify_ids;
    Tensor target_argmax;
    Tensor target_logits;
    Tensor target_hidden;
    Tensor target_continuation_hidden;
    // The drafter's per-lane pending target features ([features, window + 1, lanes], a view of
    // DFlashPersistentState::pending_features at this frame's width); unset: the whole buffer.
    Tensor pending_features;

    DFlashDecodeState() = default;
    DFlashDecodeState(DeviceSpan backing, const DFlashDecodeStateLayout& layout,
                      std::uint32_t batch_capacity);

    // As MtpDecodeState::laid_out(), for launches whose drafter drafts `chain` of the `drafts`
    // tokens a row verifies (the rest are side drafts and copies), or none of them (0: they are the
    // host's copies), and which append up to `append` columns of the round before to its context.
    [[nodiscard]] DFlashDecodeState laid_out(std::uint32_t rows, std::uint32_t drafts,
                                             std::uint32_t chain, std::uint32_t append) const;

private:
    void bind_transfers(std::int32_t batch, std::int32_t drafts);
};

struct RoundState {
    std::optional<OrdinaryDecodeState> ordinary;
    Tensor token;
    Tensor pos;
    Tensor rope_pos;
    Tensor rope_delta;
    Tensor logits;
    Tensor text_kv_table_row;
    Tensor backend_kv_table_row;
    std::optional<MtpPrefillState> mtp;
    std::optional<DFlashPrefillState> dflash_prefill;
    std::optional<MtpDecodeState> mtp_decode;
    std::optional<DFlashDecodeState> dflash_decode;
    // The step token's log probabilities (one row), when its sampler config asked.
    ops::TokenLogprobs* token_logprobs = nullptr;

    RoundState() = default;
    RoundState(DeviceSpan backing, const RoundStateLayout& layout);
};

} // namespace ninferno::models::qwen3_5
