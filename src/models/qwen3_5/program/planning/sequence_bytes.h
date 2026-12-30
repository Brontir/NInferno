#pragma once

// The byte arithmetic of a sequence plan that needs no bound weights, shared by a start and the
// plan without the weights (runtime/engine/plan_dry_run.h):
//
//   sequence_planning_inputs   the planner's inputs from the Engine options (the copy window and
//                              the side drafts resolved, the launch windows, the load bounds'
//                              batches, the codecs);
//   sequence_page_range        the Main KV page groups a plan of a context and concurrency spans;
//   sequence_plan_shell        a candidate plan at a page count, before its layouts;
//   plan_persistent_layout     every family's persistent state (ModelExecution::persistent_layout
//                              lays its model's StateShape out here): the paged KV of the full
//                              layers and of the MTP layer, the StateImage pool (recurrent states,
//                              sliding rings, a DFlash drafter's ring), the replay records, a
//                              DFlash drafter's paged KV and features, the Program's buffers;
//   plan_graph_allowance       the CUDA graph allowance of the plan's launch configurations.
//
// What is not here: the workspace (ModelExecution::workspace_plan), whose transient Op scratch the
// bound weights' routes size. No CUDA, no weights.

#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "models/qwen3_5/program/planning/state_shape.h"

#include <cstdint>
#include <memory>
#include <string_view>

namespace ninferno::models::qwen3_5::detail {

// The Program buffers' share of a family's traits (ModelTraits: hidden, output_rows,
// public_tokens).
struct ProgramBufferShape {
    std::int32_t hidden        = 0;
    std::int32_t output_rows   = 0;
    std::int32_t public_tokens = 0;
};

// The Program's own persistent buffers, planned after a family's state: the round state, the
// prefill hidden, the causal-score staging and the sampling state. Finishes the layout (out.bytes).
void plan_program_buffers(LayoutBuilder& builder, const SequencePlanImpl& plan,
                          const ProgramBufferShape& traits, PersistentLayout& out);

// The persistent layout of `plan` for a model of `shape` (its family's rules).
[[nodiscard]] PersistentLayout plan_persistent_layout(const StateShape& shape,
                                                      const SequencePlanImpl& plan);

// Whether a laid-out plan's one-byte KV rows (Fp8E4M3Row256) hold int8 codes, not E4M3
// (MemorySummary::kv_rows_int8, #991): the full pool's key plane is I8 (the head-major pool of an
// sm_75..88 build; the Qwen 3.5 paged pool stays E4M3), or the sliding rings take the one-byte rows
// of an int8-codec build. The ring clause needs no family test: only a model with sliding rings,
// all of them head-major one-byte rows, takes a ring storage other than BF16
// (validate_state_storage refuses --sliding-kv-dtype fp8 for Qwen 3.5 and any model without
// sliding layers).
[[nodiscard]] bool plan_kv_rows_int8(const SequencePlanImpl& plan) noexcept;

// The storage a ring decoder (the dense family, Gemma 4) offers: BF16 or FP8 keys and values in
// the paged pool and the sliding rings, and no recurrent state. `family` names it in the refusal.
void validate_ring_decoder_storage(const EngineOptions& options, std::string_view family);

// The KV and ring storage a family lays out for a model of `shape` (the family's validate_options
// refuses the rest with these words): Qwen 3.5 any KV codec and no ring; the ring decoders BF16 or
// FP8 (a dense decoder without sliding layers no ring codec); NemotronH BF16 or FP8 and no ring.
void validate_state_storage(const StateShape& shape, const EngineOptions& options);

// The recurrent state's element type a --state-dtype names.
[[nodiscard]] DType recurrent_state_dtype(RecurrentStateStorage storage) noexcept;

// The copies a family's rounds run (ModelTraits::copy_rounds: the families' traits take it from
// here): Qwen 3.5 / 3.6 / 3.8, Qwen4, Gemma 4 and the dense decoders behind DFlash2.
[[nodiscard]] constexpr models::CopyRounds family_copy_rounds(models::StateFamily family) noexcept {
    switch (family) {
    case models::StateFamily::Qwen35:
    case models::StateFamily::Qwen4:
    case models::StateFamily::Gemma4:
        return models::CopyRounds::Tree;
    case models::StateFamily::DenseDecoder:
        return models::CopyRounds::Alone;
    case models::StateFamily::NemotronH:
    case models::StateFamily::Inkling2:
        break;
    }
    return models::CopyRounds::None;
}

// Whether a family's MTP or DFlash2 round runs side drafts (ModelTraits::side_drafts: the families'
// traits take it from here): Qwen 3.5 / 3.6 / 3.8, Gemma 4 and the dense decoders.
[[nodiscard]] constexpr bool family_side_drafts(models::StateFamily family) noexcept {
    return family == models::StateFamily::Qwen35 || family == models::StateFamily::Gemma4 ||
           family == models::StateFamily::DenseDecoder;
}

// Whether a family's MTP steps report the chances of their drafts, which chains that stop
// themselves go by (SpeculativeOptions::sure_chains): Qwen 3.5 / 3.6 / 3.8, Qwen4 and Gemma 4, the
// families whose rounds hold copies in their trees. So ModelTraits::copy_rounds says this too.
[[nodiscard]] constexpr bool family_draft_chances(models::StateFamily family) noexcept {
    return family_copy_rounds(family) == models::CopyRounds::Tree;
}

// Whether rounds of `speculative` verify copies on a family that runs `copy_rounds`: MTP's, whose
// columns the host chooses, and DFlash2's where the round itself chooses them (side drafts) or the
// family takes a copy alone.
[[nodiscard]] constexpr bool copies_run(const SpeculativeOptions& speculative,
                                        models::CopyRounds copy_rounds) noexcept {
    return copy_rounds != models::CopyRounds::None &&
           (speculative.backend == SpeculativeBackend::Mtp ||
            (speculative.backend == SpeculativeBackend::DFlash2 &&
             (speculative.side_draft_tokens != 0 || copy_rounds == models::CopyRounds::Alone)));
}

// The copy window (SpeculativeOptions::ngram_draft_tokens) a plan takes: an automatic one
// (kCopyWindowAuto) is the widest one (kMaximumCopyDrafts) where rounds verify copies (copies_run)
// and ngram_min_match is positive, and none otherwise; an explicit one stays.
[[nodiscard]] SpeculativeOptions resolve_copy_window(SpeculativeOptions speculative,
                                                     models::CopyRounds copy_rounds);

// The speculation of `options` with its launch windows resolved: no side drafts where the family's
// round runs none (`side_drafts`, ModelTraits::side_drafts) or under --activations exact
// (validate_program_options refuses a count asked for there), then the copy window
// (resolve_copy_window).
[[nodiscard]] SpeculativeOptions resolve_windows(const EngineOptions& options,
                                                 models::CopyRounds copy_rounds, bool side_drafts);

// The planner's inputs of `options` (validated by the family) on a family that runs `copy_rounds`
// (ModelTraits::copy_rounds), and side drafts or not (`side_drafts`): the
// windows resolved here (resolve_windows), for a start and the plan without the weights alike. No
// model (`model` null: the caller sets it).
[[nodiscard]] SequencePlanningInputs sequence_planning_inputs(const EngineOptions& options,
                                                              models::CopyRounds copy_rounds,
                                                              std::int32_t multiprocessor_count,
                                                              bool graph_memory_held,
                                                              bool side_drafts = false);

// The Main KV page groups of a plan: every lane's whole context at most, at least one context and
// a page a lane.
struct SequencePageRange {
    std::uint32_t minimum = 0;
    std::uint32_t maximum = 0;
};

[[nodiscard]] SequencePageRange sequence_page_range(std::uint32_t capacity,
                                                    std::uint32_t max_concurrency);

// A candidate plan of `inputs` at `main_page_groups`, its layouts and allowance not yet planned.
[[nodiscard]] std::unique_ptr<SequencePlanImpl>
sequence_plan_shell(const SequencePlanningInputs& inputs, std::uint32_t main_page_groups);

// Plans the CUDA graph allowance of `plan` (graph_allowance_bytes, launch_window_graph_bytes):
// none when graphs are off or the driver already holds their memory.
void plan_graph_allowance(SequencePlanImpl& plan, bool graph_memory_held);

// The widest call a ring decoder's sliding ring holds beyond its window: a prefill chunk or a
// speculative verify of the draft window.
[[nodiscard]] std::uint32_t ring_decoder_widest_call(const SequencePlanImpl& plan) noexcept;

// The same with a family's short rings (StateShape::ring_call, nonzero): the chunk capped at
// ring_call, never below a verify of the draft window.
[[nodiscard]] std::uint32_t ring_widest_call(std::uint32_t ring_call,
                                             const SequencePlanImpl& plan) noexcept;

// Rings kept in pages (KvRingSpec::table_blocks): a slot's rows, whole pages of them, and the pages
// spare for all the slots, which hold what a prefill call reads and leaves past a capture
// (joined_prefill_call) where a slot's own cannot.
struct RingPages {
    std::uint32_t capacity    = 0;
    std::uint32_t spare_pages = 0;
};

// `widest_call`: ring_widest_call's; `chunk`: the prefill chunk.
[[nodiscard]] RingPages ring_pages(std::uint32_t window, std::uint32_t widest_call,
                                   std::uint32_t chunk, std::uint32_t context);

// The pages of the pool that `images` StateImages take theirs from: `image_pages` for each (0:
// whole rings, of `capacity` rows), and at least one whole ring, which any request can grow to.
[[nodiscard]] std::uint32_t ring_pool_pages(std::uint32_t capacity, std::uint32_t image_pages,
                                            std::uint32_t images) noexcept;

// The pages of a whole ring where a plan may give the images fewer (EngineOptions::ring_pages); 0
// where the model has no such rings. A ring that holds a whole prefill call follows the chunk and
// stays whole.
[[nodiscard]] std::uint32_t shared_ring_pages(const StateShape& shape);

} // namespace ninferno::models::qwen3_5::detail
