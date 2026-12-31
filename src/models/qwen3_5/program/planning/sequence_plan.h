#pragma once

// The plan of one sequence configuration (SequencePlanImpl) and its persistent and workspace
// layouts, without the model: a family's ModelExecution fills them at a start, and the plan
// without the weights lays the persistent share out from a StateShape (sequence_bytes.h).

#include "core/cyclic_kv_cache.h"
#include "core/dtype.h"
#include "core/gdn_replay_records.h"
#include "core/layout.h"
#include "core/tensor.h"
#include "models/load_options.h"
#include "models/qwen3_5/program/planning/state_shape.h"
#include "models/qwen3_5/program/planning/speculation_load.h"
#include "models/qwen3_5/program/round_buffers.h"
#include "models/qwen3_5/state/decoder_state.h"
#include "models/qwen3_5/state/state_image.h"
#include "ninferno/ops/linear.h"
#include "ninferno/ops/token_distribution.h"
#include "ninferno/ops/weight_input.h"
#include "ninferno/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

class ModelExecution;

using TensorLayout                              = TensorRegion;
inline constexpr std::uint32_t kCausalScoreTile = 1024;

// The workspace of one causal scoring tile (ProgramImpl::causal_score's flush) for a family whose
// output head is `head` over `logit_rows` rows: the tile's BF16 logits, its target ids and
// log-probabilities, the four top-K / given-id planes of the distribution detail, and the head's
// linear scratch over up to kCausalScoreTile columns at its own policy and at A16 (--activations
// exact). A family's ModelExecution gives it as WorkspacePlan::causal_score when the plan scores.
[[nodiscard]] inline std::size_t
causal_score_workspace_bytes(std::int32_t logit_rows, const ops::SingleProjectionWeight& head) {
    constexpr std::size_t kAlign = 256;
    const auto allocation        = [](std::size_t bytes) {
        return (bytes + kAlign - 1) / kAlign * kAlign + kAlign;
    };
    const auto tile   = static_cast<std::size_t>(kCausalScoreTile);
    std::size_t bytes = allocation(static_cast<std::size_t>(logit_rows) * tile * 2) +
                        2 * allocation(tile * 4) +
                        4 * allocation(static_cast<std::size_t>(ops::kTokenTopkMax) * tile * 4);
    std::size_t scratch = 0;
    for (const auto policy : {head.policy, ops::LinearPolicy::A16Only}) {
        scratch = std::max(scratch, ops::linear_workspace_capacity_bytes(
                                        head.weight.qtype, head.weight.n, head.weight.k, policy, 1,
                                        static_cast<std::int32_t>(kCausalScoreTile)));
    }
    return bytes + scratch + kAlign;
}

struct DFlashPersistentLayout {
    std::optional<qwen3_5::PagedKVCacheLayout> full;
    TensorLayout prefill_features;
    TensorLayout prefill_positions;
    TensorLayout pending_features;

    [[nodiscard]] std::size_t kv_payload_bytes() const noexcept {
        return full ? full->payload_bytes() : 0;
    }
};

// What a prefill call computed past the first capture frontier it ran over, which the sequence
// takes stop by stop, at the next captures and at the call's end, after each capture
// (RequestControl::Prefill::ahead): one prompt's at a time.
struct PrefillAheadLayout {
    // The hidden of the token before each stop, [hidden, runtime_support::kPassedCaptures].
    TensorLayout hidden;
    // The recurrent state at each stop, a slot a stop (none: no recurrent layer).
    std::optional<LinearAttentionStatePoolLayout> recurrent;
    // A DFlash drafter's features of the columns past the first frontier, [rows, columns]: its ring
    // holds one window, so their context rows would take the place of ones the checkpoint needs.
    std::optional<TensorLayout> features;
};

struct PersistentLayout {
    StateShape model; // what it lays out
    qwen3_5::DecoderStateLayout decoder;
    qwen3_5::StateImageDeviceLayout state_images;
    std::optional<GdnReplayRecordLayout> replay_records;
    std::optional<DFlashPersistentLayout> dflash;
    qwen3_5::RoundStateLayout round;
    TensorLayout prefill_hidden;
    std::optional<PrefillAheadLayout> prefill_ahead; // where the family's prefill calls join
    std::optional<TensorLayout> score_hidden;
    std::optional<TensorLayout> token_counts;
    std::optional<TensorLayout> sampling_config;
    std::optional<TensorLayout> logit_bias;
    std::size_t bytes            = 0;
    std::size_t kv_payload_bytes = 0;
};

struct VisionWorkspacePlan {
    std::int32_t output_hidden         = 0;
    std::uint32_t max_merged_tokens    = 0;
    std::size_t general_capacity_bytes = 0;
    std::size_t encode_peak_bytes      = 0;
    std::size_t handoff_offset_bytes   = 0;
    std::size_t handoff_capacity_bytes = 0;
    std::size_t capacity_bytes         = 0;
};

struct WorkspacePlan {
    std::size_t text_prefill   = 0;
    std::size_t ordinary_round = 0;
    std::size_t mtp_prefill    = 0;
    std::size_t mtp_round      = 0;
    std::size_t dflash_context = 0; // a prefill chunk's append of its features
    std::size_t dflash_round   = 0;
    // A round's append of its compacted features, the widest batch (within dflash_round).
    std::size_t dflash_round_append = 0;
    std::size_t causal_score        = 0;
    std::size_t general_capacity    = 0;
    std::optional<VisionWorkspacePlan> vision;
    std::size_t capacity = 0;
    std::size_t signals  = 0; // beside the capacity: ArenaPage::signals of the arena
    // The text prefill arena's regions in the order the chunk takes them (#615 W5): every
    // activation and scratch region with the op that takes it ("L03.gdn.output", "output_head").
    std::vector<WorkspaceRegion> text_prefill_regions;
    // The regions of Qwen4's MTP block over a prompt chunk, within the MTP prefill arena, named the
    // same way ("mtp.stem", "mtp.indexer"; "mtp.chunk": held to the chunk's end); empty for every
    // other model.
    std::vector<WorkspaceRegion> mtp_chunk_regions;
};

struct SequencePlanningInputs {
    const ModelExecution* model   = nullptr;
    std::uint32_t capacity        = 0;
    std::uint32_t max_concurrency = 1;
    std::uint32_t prefill_chunk   = 0;
    // The speculative window (the widest launch window any batch runs) and the drafts a row
    // verifies in every launch window, ascending by chain (launch_window_shapes): the draft depths
    // whose speculative graphs are captured (SpeculativeOptions::draft_tokens, request_draft_tokens
    // and the nonzero load bounds), each with its side drafts. default_draft_depth: a request's
    // depth unless it chooses one.
    std::uint32_t draft_window = 0;
    // The drafts of one row's copy alone (LaunchWindowShape::alone); 0: no such window.
    std::uint32_t copy_window = 0;
    std::vector<std::uint32_t> launch_windows;
    // The shape of each: beside its drafts, how many of them are side drafts and the speculative
    // batches its graphs are for: from one row on for the menu's depths, from a load bound's lanes
    // on for a depth only a bound asks (a step of fewer rows runs the next wider window), the
    // batches with as many side drafts. Every window stops at speculative_batch_limit.
    std::vector<LaunchWindowShape> launch_window_shapes;
    // Per launch window, the speculative batches it runs under the load bounds, as bit (batch - 1)
    // (launch_window_batches): its graphs, workspace and frame are for those batches only.
    std::vector<std::uint32_t> launch_window_batches;
    // The widest speculative launch: a load bound of 0 turns every row of a step that wide plain,
    // so no speculative graph or round workspace is planned from its lanes on (max_concurrency
    // without one).
    std::uint32_t speculative_batch_limit  = 0;
    std::uint32_t default_draft_depth      = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    KvCacheStorage kv_storage              = KvCacheStorage::BFloat16;
    KvCacheStorage ring_storage            = KvCacheStorage::BFloat16; // sliding rings
    DType recurrent_state_dtype            = DType::FP32;              // --state-dtype, GDN layers
    ProposalHead proposal_head             = ProposalHead::Full;
    DFlashDraftWidth draft_width           = DFlashDraftWidth::Default; // SpeculativeOptions
    double acceptance_floor                = 0.0; // SpeculativeOptions watchdog
    std::vector<SpeculationStep> step_down;       // SpeculativeOptions::step_down
    std::vector<SpeculationLoad> load;            // SpeculativeOptions::load
    std::uint32_t context_limit       = 0;        // SpeculativeOptions::context_limit
    std::uint32_t watchdog_window     = 32;
    std::uint32_t watchdog_min_rounds = 16;
    double shared_trip_floor          = 1.0; // SpeculativeOptions::shared_trip_floor
    std::uint32_t ngram_draft_tokens  = 0;   // SpeculativeOptions: the deepest copy
    std::uint32_t ngram_min_match     = 0;   // SpeculativeOptions::ngram_min_match
    std::vector<CopyCosts> copy_costs;       // SpeculativeOptions::copy_costs
    bool side_drafts                  = false; // rounds may have side drafts (choose_draft_columns)
    std::vector<SureChains> sure_chains;       // SpeculativeOptions::sure_chains
    bool keep_chains                  = false; // SpeculativeOptions::keep_chains
    std::uint32_t kv_lease_window     = 0;   // EngineOptions::kv_lease_window
    bool prefill_chunk_automatic      = false; // EngineOptions: a call may be wider (lent_prompt.h)
    double prompt_rate                = 0;     // EngineOptions::prompt_rate
    std::uint32_t ring_pages          = 0;   // EngineOptions::ring_pages
    DecodePacingOptions decode_pacing;       // EngineOptions::pacing
    models::LoadOptions features;
    bool use_cuda_graph               = true;
    WeightWalkMode weight_walk        = WeightWalkMode::Auto;
    bool causal_scoring               = false;
    int device                        = 0;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    // The driver already holds the memory of this plan's CUDA graphs: construction's kernel warm-up
    // instantiated the same graph set in a probe Program, and the driver keeps a destroyed graph
    // executable's memory for the next one (rebuilding a destroyed set takes nothing more).
    // The plan then reserves no graph allowance.
    bool graph_memory_held = false;
};

struct SequencePlanImpl {
    const ModelExecution* model    = nullptr;
    std::uint32_t capacity         = 0;
    std::uint32_t kv_capacity      = 0;
    std::uint32_t main_page_groups = 0;
    std::uint32_t max_concurrency  = 1;
    std::uint32_t prefill_chunk    = 0;
    std::uint32_t draft_window     = 0;                  // SequencePlanningInputs
    std::uint32_t copy_window      = 0;                  // SequencePlanningInputs
    std::vector<std::uint32_t> launch_windows;           // SequencePlanningInputs
    std::vector<LaunchWindowShape> launch_window_shapes; // SequencePlanningInputs
    std::vector<std::uint32_t> launch_window_batches;    // SequencePlanningInputs
    bool side_drafts                       = false;      // as SequencePlanningInputs'
    std::vector<SureChains> sure_chains;                 // SequencePlanningInputs
    bool keep_chains                       = false;      // SequencePlanningInputs
    std::uint32_t speculative_batch_limit  = 0;         // SequencePlanningInputs
    std::uint32_t default_draft_depth      = 0;
    SpeculativeBackend speculative_backend = SpeculativeBackend::None;
    KvCacheStorage kv_storage              = KvCacheStorage::BFloat16;
    KvCacheStorage ring_storage            = KvCacheStorage::BFloat16; // sliding rings
    DType recurrent_state_dtype            = DType::FP32;              // --state-dtype, GDN layers
    ProposalHead proposal_head             = ProposalHead::Full;
    DFlashDraftWidth draft_width           = DFlashDraftWidth::Default; // SpeculativeOptions
    double acceptance_floor                = 0.0; // SpeculativeOptions watchdog
    std::vector<SpeculationStep> step_down;       // SpeculativeOptions::step_down
    std::vector<SpeculationLoad> load;            // SpeculativeOptions::load
    std::uint32_t context_limit       = 0;        // SpeculativeOptions::context_limit
    std::uint32_t watchdog_window     = 32;
    std::uint32_t watchdog_min_rounds = 16;
    double shared_trip_floor          = 1.0; // SpeculativeOptions::shared_trip_floor
    std::uint32_t ngram_draft_tokens  = 0;   // SpeculativeOptions: the deepest copy
    std::uint32_t ngram_min_match     = 0;   // SpeculativeOptions::ngram_min_match
    std::vector<CopyCosts> copy_costs;       // SpeculativeOptions::copy_costs
    std::uint32_t kv_lease_window     = 0;   // EngineOptions::kv_lease_window
    bool prefill_chunk_automatic      = false; // EngineOptions: a call may be wider (lent_prompt.h)
    double prompt_rate                = 0;     // EngineOptions::prompt_rate
    std::uint32_t ring_pages          = 0;   // EngineOptions::ring_pages
    DecodePacingOptions decode_pacing;       // EngineOptions::pacing
    models::LoadOptions features;
    bool use_cuda_graph               = true;
    WeightWalkMode weight_walk        = WeightWalkMode::Auto;
    bool causal_scoring               = false;
    int device                        = 0;
    // The card it is for, major * 10 + minor (0: this thread's, core/device_class.h).
    int compute_capability            = 0;
    std::int32_t multiprocessor_count = 0;
    ContextCacheOptions context_cache;
    PersistentLayout persistent;
    WorkspacePlan workspace;
    std::size_t graph_allowance_bytes = 0;
    // The part of it each launch window's speculative graphs take, in launch_windows' order.
    std::vector<std::size_t> launch_window_graph_bytes;
    std::size_t device_reservation_bytes = 0;
};

// Whether an MTP round's drafter reports each step's best tokens and their chances
// (ops::draft_choices): for side drafts, and for chains that stop themselves.
[[nodiscard]] inline bool reports_choices(const SequencePlanImpl& plan) noexcept {
    return plan.side_drafts || !plan.sure_chains.empty();
}

// The most drafts a row verifies in any launch window.
[[nodiscard]] inline std::uint32_t widest_window(const SequencePlanImpl& plan) noexcept {
    return std::max(plan.draft_window, plan.copy_window);
}

// The most a row verifies in a round of the drafter's own: a copy window runs where a copy promises
// more than that, so what most rounds cost, and what a row that takes no copies does, follows this.
[[nodiscard]] inline std::uint32_t drafter_window(const SequencePlanImpl& plan) noexcept {
    std::uint32_t widest = 0;
    for (const LaunchWindowShape& window : plan.launch_window_shapes) {
        if (!window.copies) { widest = std::max(widest, window.drafts); }
    }
    return widest;
}

// The deepest chain a masked drafter proposes: the widest window's drafts, but for its side drafts
// (nothing is proposed in one row's copy alone).
[[nodiscard]] inline std::uint32_t masked_draft_chain(const SequencePlanImpl& plan) noexcept {
    if (!plan.features.masked_draft()) { return 0; }
    std::uint32_t out = 0;
    for (const LaunchWindowShape& window : plan.launch_window_shapes) {
        if (!window.alone) { out = std::max(out, window_chain(window)); }
    }
    return out == 0 ? plan.draft_window : out;
}

// How many rows a speculative round's workspace is planned for: the widest speculative launch.
[[nodiscard]] inline std::uint32_t
speculative_round_batches(const SequencePlanImpl& plan) noexcept {
    return plan.speculative_batch_limit != 0 ? plan.speculative_batch_limit : plan.max_concurrency;
}

// The widest launch window a speculative round of `batch` rows is planned for (0: none runs). The
// rows of a launch are all capped by the step's load bound, so a batch runs only the windows whose
// masks hold it (launch_window_batches); what a DFlash row still has to append of a wider round
// goes in a launch of its own (ProgramImpl::append_past).
[[nodiscard]] inline std::uint32_t speculative_round_window(const SequencePlanImpl& plan,
                                                            std::uint32_t batch) noexcept {
    if (batch == 0 || batch > speculative_round_batches(plan)) { return 0; }
    if (plan.launch_window_batches.size() != plan.launch_windows.size()) {
        return batch == 1 ? widest_window(plan) : plan.draft_window;
    }
    std::uint32_t widest = 0;
    for (std::size_t w = 0; w < plan.launch_windows.size(); ++w) {
        if (window_runs_batch(plan.launch_window_batches[w], batch)) {
            widest = std::max(widest, plan.launch_windows[w]);
        }
    }
    return widest;
}

// The most verify columns (rows times the window's width) any speculative round is planned for.
[[nodiscard]] inline std::uint32_t
speculative_round_columns(const SequencePlanImpl& plan) noexcept {
    std::uint32_t columns = 0;
    for (std::uint32_t batch = 1; batch <= speculative_round_batches(plan); ++batch) {
        const std::uint32_t window = speculative_round_window(plan, batch);
        if (window != 0) { columns = std::max(columns, batch * (window + 1U)); }
    }
    return columns;
}

// The verify columns a round's frame and replay records hold, those of all its rows together: each
// launch window lays its rows out in them. 0 without speculation.
[[nodiscard]] inline std::uint32_t frame_columns(const SequencePlanImpl& plan) noexcept {
    return plan.speculative_backend == SpeculativeBackend::None
               ? 0U
               : std::max(speculative_round_columns(plan), widest_window(plan) + 1U);
}

// The columns a launch that `rows` rows were in verified for each: those of every window with a
// batch of so many or more. What the rows of it that end append to a DFlash drafter's context.
[[nodiscard]] inline std::vector<std::uint32_t> launched_widths(const SequencePlanImpl& plan,
                                                                std::uint32_t rows) {
    std::vector<std::uint32_t> out;
    for (std::size_t w = 0; w < plan.launch_windows.size(); ++w) {
        if (w >= plan.launch_window_batches.size() ||
            static_cast<std::uint32_t>(std::bit_width(plan.launch_window_batches[w])) >= rows) {
            out.push_back(plan.launch_windows[w] + 1U);
        }
    }
    return out;
}

} // namespace ninferno::models::qwen3_5::detail
