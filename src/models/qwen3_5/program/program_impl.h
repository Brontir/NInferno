#pragma once
#include "models/qwen3_5/program/planning/graph_profiles.h"
#include "models/qwen3_5/program/internal.h"

#include "core/arena.h"
#include "core/gdn_replay_records.h"
#include "core/host_kv_arena.h"
#include "ninferno/ops/gdn_replay.h"
#include "ninferno/ops/sampling.h"
#include "ninferno/score_detail.h"
#include "core/decode_graph.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "runtime/contract/token_mask_staging.h"
#include "spec/watchdog.h"

#include "models/qwen3_5/program/model_family.h"
#include "models/qwen3_5/program/lent_prompt.h"
#include "models/qwen3_5/program/numeric_status.h"
#include "models/qwen3_5/program/round_pacing.h"
#include "models/qwen3_5/program/planning/copy_finder.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/storage/draft_context.h"
#include "models/qwen3_5/program/storage/host_kv_store.h"
#include "models/qwen3_5/program/storage/kv_store.h"
#include "models/qwen3_5/program/storage/state_store.h"
#include "models/qwen3_5/program/prefix_identity.h"
#include "models/qwen3_5/program/planning/resource_projection.h"
#include "models/qwen3_5/program/planning/prefill_exact.h"
#include "models/qwen3_5/program/planning/prefill_unit.h"
#include "models/qwen3_5/execution/text.h"
#include "models/qwen3_5/execution/qwen4_engram.h"
#include "models/qwen3_5/execution/vision.h"
#include "models/qwen3_5/program/vision_prefill.h"

#include <cstdlib>
#include <functional>
#include <string_view>
#include <algorithm>
#include <cstdint>
#include <array>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

using PreparedPromptData    = qwen3_5::PreparedPromptData;
using RewriteCheckpointKind = qwen3_5::RewriteCheckpointKind;
using RewriteCheckpointSpec = qwen3_5::RewriteCheckpointSpec;

using ReusePath = ninferno::PrefixReusePath;

// A restore that consumes (or forks) the resident endpoint's own StateImage: the endpoint itself,
// or its KV cut back to a frontier below it (supports_truncated_reuse models).
[[nodiscard]] constexpr bool is_endpoint_reuse(ReusePath path) noexcept {
    return path == ReusePath::PrivateEndpoint || path == ReusePath::PrivateTruncatedEndpoint;
}

[[nodiscard]] constexpr bool is_rewrite_checkpoint_restore(ReusePath path) noexcept {
    return path == ReusePath::PrivateTurnClosure || path == ReusePath::PrivateResponseReplay;
}

// A restore from a checkpoint below the endpoint: what the sequence holds past it goes when the
// request takes the sequence over.
[[nodiscard]] constexpr bool is_inner_checkpoint_restore(ReusePath path) noexcept {
    return is_rewrite_checkpoint_restore(path) || path == ReusePath::PrivateLongAnchor;
}

[[nodiscard]] constexpr ReusePath restore_path(RewriteCheckpointKind kind) noexcept {
    return kind == RewriteCheckpointKind::TurnClosure ? ReusePath::PrivateTurnClosure
                                                      : ReusePath::PrivateResponseReplay;
}

[[nodiscard]] constexpr runtime::CheckpointKind
checkpoint_kind(RewriteCheckpointKind kind) noexcept {
    return kind == RewriteCheckpointKind::TurnClosure ? runtime::CheckpointKind::TurnClosure
                                                      : runtime::CheckpointKind::ResponseReplay;
}

enum class RewriteCheckpointDisposition : std::uint8_t {
    RetainExisting,
    ReplaceAtCommittedFrontier,
    DropOptional,
};

struct PreparedCaptureBacking {
    std::vector<TokenId> ledger;
    qwen3_5::detail::ResidentPrefixIdentity prefix_identity;
};

struct PreparedCaptureIdentity {
    std::shared_ptr<const PreparedCaptureBacking> backing;
    qwen3_5::PrefixShortlistKey shortlist_key;
    runtime::PrefillWork rebuild_work;

    [[nodiscard]] std::span<const TokenId> ledger() const noexcept {
        if (!backing || shortlist_key.frontier > backing->ledger.size()) { return {}; }
        return std::span<const TokenId>(backing->ledger).first(shortlist_key.frontier);
    }

    [[nodiscard]] const qwen3_5::detail::ResidentPrefixIdentity* prefix_identity() const noexcept {
        return backing ? &backing->prefix_identity : nullptr;
    }

    [[nodiscard]] bool prefix_equals(const PreparedCaptureIdentity& other) const {
        const std::span<const TokenId> left  = ledger();
        const std::span<const TokenId> right = other.ledger();
        const auto* left_identity            = prefix_identity();
        const auto* right_identity           = other.prefix_identity();
        return left_identity != nullptr && right_identity != nullptr &&
               left.size() == right.size() && std::equal(left.begin(), left.end(), right.begin()) &&
               left_identity->prefix_equals(*right_identity, left.size());
    }
};

struct CaptureGroup {
    std::shared_ptr<const PreparedCaptureIdentity> identity;
    std::optional<RewriteCheckpointKind> rewrite;
    std::uint32_t frontier                  = 0;
    std::uint32_t input_order               = 0;
    bool shared                             = false;
    bool long_anchor                        = false;
    SharedCandidateEvidence shared_evidence = SharedCandidateEvidence::None;
};

enum class MtpBridgeMode : std::uint8_t {
    None,
    BeforeSuffix,
    AfterExactHit,
};

} // namespace ninferno::models::qwen3_5::detail

namespace ninferno::models::qwen3_5::detail {

// What pressure does to the StateImage of a checkpoint it keeps: free the Host slot of one that is
// on the Device as well. Which checkpoints hold the Device images is the pool's rule, not a
// pressure decision (storage/state_store.h).
enum class PressureStateDecision : std::uint8_t {
    None,
    DropEndpointHostDuplicate,
    DropRewriteHostDuplicate,
    DropSharedHostDuplicate,
};

enum class PressureKVDecisionKind : std::uint8_t {
    None,
    DropDeviceDuplicate,
    DemoteToHost,
    DropHostDuplicate,
};

struct PressureKVDecision {
    std::uint32_t begin_page    = 0;
    std::uint32_t page_count    = 0;
    PressureKVDecisionKind kind = PressureKVDecisionKind::None;

    [[nodiscard]] friend constexpr bool operator==(PressureKVDecision,
                                                   PressureKVDecision) noexcept = default;
};

// How a dropped checkpoint comes back: from `kept`, the nearest one its owner has left below it, or
// from the root where that is null.
struct CheckpointRebuild {
    std::optional<runtime::CheckpointRef> kept;
    runtime::PrefillWork work;

    [[nodiscard]] friend bool operator==(const CheckpointRebuild&,
                                         const CheckpointRebuild&) noexcept = default;
};

// One Program-private complete outcome for one eligible owner. It may combine State, Main KV,
// Backend KV, and checkpoint changes; common scheduling never observes these physical decisions.
struct PressureDecision {
    std::uint64_t id = 0;
    std::vector<PressureStateDecision> state_changes;
    std::vector<PressureKVDecision> main_kv_changes;
    std::vector<PressureKVDecision> backend_kv_changes;
    std::vector<runtime::CheckpointRef> dropped_checkpoints;
    std::vector<CheckpointRebuild> dropped_rebuilds; // of dropped_checkpoints, by index
    PhysicalDelta checkpoint_drop_effect;
    PhysicalDelta effect;
    std::vector<runtime::ContextTransferRequirement> transfer_requirements;
    std::uint32_t checkpoint_drops = 0;
    bool evicts_continuation       = false;
    bool shared_owner              = false;

    [[nodiscard]] friend bool operator==(const PressureDecision&,
                                         const PressureDecision&) noexcept = default;
};

struct PressureCheckpointRecoveryProjection {
    runtime::PlanningOwnerId owner;
    runtime::CheckpointRef checkpoint;
    std::uint32_t alternative_offset = 0;
    std::uint32_t alternative_count  = 0;
    bool survives                    = true;
};

// The checkpoints a capture replaces: the session's previous one, an anchor, a shared prefix.
struct CaptureReplacements {
    std::array<std::optional<StateImageHandle>, 3> states;
    // The one of the sequence's own whose image it goes on in after the capture.
    std::optional<StateImageHandle> recycled;

    [[nodiscard]] std::uint32_t references(StateImageHandle state) const noexcept {
        return static_cast<std::uint32_t>(std::count(states.begin(), states.end(), state));
    }
};

// The checkpoints that move to Host for an admission or a capture (ProgramImpl::
// plan_checkpoint_moves).
struct CheckpointMovePlan {
    // The ring pages of each that can, in the order they go: ProgramImpl::movable_checkpoints.
    std::vector<std::uint32_t> movable;
    PhysicalResources peak_before; // PhysicalDemand::physical_peak_additional without the moves
    // The copies of those that do: one requirement, or none.
    std::vector<runtime::ContextTransferRequirement> transfers;

    [[nodiscard]] std::uint32_t planned() const noexcept {
        return transfers.empty() ? 0U : transfers.front().units;
    }
};

struct CaptureAssessmentImpl {
    PhysicalDemand demand;
    PhysicalResources capacity_preparation_removed;
    // The capture fits once the anchor it replaces is gone: reserve_active_capture lets it go
    // first.
    bool anchor_goes_first = false;
    // The capture's own copies: CaptureAssessment::transfer_requirements without checkpoint_moves.
    std::vector<runtime::ContextTransferRequirement> transfers;
    CaptureReplacements replacements;
    CheckpointMovePlan checkpoint_moves;
};

// A request's speculation as its lane runs it (ExecutionOptions::speculation, else the engine's
// default depth and floor): its draft depth (0: plain decode) and acceptance watchdog floor.
struct RequestSpeculationPlan {
    std::uint32_t draft_depth = 0;
    double acceptance_floor   = 0.0;
    std::vector<SpeculationStep> step_down; // shallower depths a watchdog trip moves it to
    bool caps_drafts = false;               // RequestSpeculation::caps_drafts
};

struct RequestBasePlanImpl {
    runtime::RequestPlanSummary summary;
    detail::PhysicalDemand root_demand;
    runtime::PrefillWork root_rebuild_work;
    std::uint32_t root_rebuild_tail_begin = 0;
    qwen3_5::PreparedContextCache context_cache;
    ops::SamplingConfig sampling;
    std::vector<LogitBias> logit_bias;
    std::uint32_t answered_tokens = 0; // ResolvedExecutionOptions::answered_tokens
    RequestSpeculationPlan speculation;
    std::uint32_t text_kv_page_entitlement    = 0;
    std::uint32_t backend_kv_page_entitlement = 0;
    // The pages of positions the image's rings are for: what the request reserves, or the prompt's
    // and a first page where the images share their ring pages (StateImageStore::shares_rings).
    std::uint32_t ring_page_entitlement = 0;
    std::shared_ptr<const qwen3_5::VisionControlPlan> vision_control_plan;
    std::optional<qwen3_5::RewriteCheckpointSpec> rewrite_checkpoint;
    std::vector<CaptureGroup> capture_groups;
    std::vector<CaptureGroup> shared_candidates;
    qwen3_5::detail::PrefixShortlistDigests prefix_digests;
    std::uint32_t prefix_identity_tag = 0;
    bool allow_prefix_reuse           = false;
};

// Program-owned physical planning state shared by request materialization and active capture.
// Request scheduling fields never enter this record, and capture never becomes an admission type.
struct ResourceCandidateState {
    runtime::RequestPlanSummary summary;
    runtime::IdentityMaterializationAssessment identity_assessment;
    runtime::ProgramResourceRevision planning_revision;
    // Pressure outcomes are canonicalized against the candidate's identity peak.  Composition
    // rewrites demand to the selected post-pressure peak, so regenerating an outcome from that
    // rewritten demand would compare it against a different problem at seal time.
    detail::PhysicalResources identity_pressure_deficit;
    // A structurally valid pressure target can still be blocked by Host extent geometry even when
    // aggregate free bytes are sufficient. Keep the blocked allocation work explicit so a child
    // target can release Host replicas instead of being mistaken for a structurally invalid node.
    std::size_t blocked_host_allocation_bytes = 0;
    detail::PhysicalDemand demand;
    detail::CheckpointMovePlan checkpoint_moves;
    detail::CaptureReplacements replacements; // a capture's
    // Resources released by consuming this private owner alone. Shared aliases are intentionally
    // absent; complete pressure targets settle their joint reference graph separately.
    detail::PhysicalResources source_resources;
    ReusePath reuse                                  = ReusePath::Root;
    std::uint32_t reuse_base                         = 0;
    RewriteCheckpointDisposition rewrite_disposition = RewriteCheckpointDisposition::DropOptional;
    bool has_source                                  = false;
    bool has_shared_source                           = false;
    std::optional<runtime::CheckpointRef> selected_checkpoint;
    std::uint32_t source_index             = 0;
    std::uint64_t source_generation        = 0;
    std::uint32_t shared_source_index      = 0;
    std::uint64_t shared_source_generation = 0;
    runtime::PrefillWork remaining_prefill_work;
    std::vector<runtime::ContextTransferRequirement> transfer_requirements;
    runtime::PrivateSourceMode source_mode = runtime::PrivateSourceMode::ConsumeToActive;
    detail::PhysicalResources active_optional_resources;
    bool state_fork_required          = false;
    bool text_prefix_fork_required    = false;
    bool backend_prefix_fork_required = false;
    bool needs_transfer               = false;
    std::vector<qwen3_5::detail::PressureDecision> pressure_options;
    std::vector<runtime::PlanningOwnerId> pressure_owner_ids;
    std::vector<std::uint32_t> pressure_indices;
    std::vector<std::uint64_t> pressure_generations;
    std::vector<qwen3_5::detail::PressureDecision> shared_pressure_options;
    std::vector<runtime::PlanningOwnerId> shared_pressure_owner_ids;
    std::vector<std::uint32_t> shared_pressure_indices;
    std::vector<std::uint64_t> shared_pressure_generations;
};

struct AdmissionCandidateImpl : ResourceCandidateState {
    MtpBridgeMode mtp_bridge = MtpBridgeMode::None;
    bool prepare_mtp         = false;
    std::optional<VisionPrefillPlan> vision;
    std::vector<CaptureGroup> capture_groups;
    std::vector<CaptureGroup> shared_candidates;
    ops::SamplingConfig sampling;
    std::vector<LogitBias> logit_bias;
    std::uint32_t answered_tokens = 0;
    RequestSpeculationPlan speculation;
    std::uint32_t text_kv_page_entitlement    = 0;
    std::uint32_t backend_kv_page_entitlement = 0;
    // The pages of positions the image's rings are for: what the request reserves, or the prompt's
    // and a first page where the images share their ring pages (StateImageStore::shares_rings).
    std::uint32_t ring_page_entitlement = 0;
    runtime::LaneId destination{};
    std::uint64_t destination_epoch = 0;
    runtime::PrefillWork root_rebuild_work;
    std::uint32_t root_rebuild_tail_begin = 0;
    bool text_retained_tail_release       = false;
    bool backend_retained_tail_release    = false;
};

struct CapturePressureCandidateImpl : ResourceCandidateState {};

} // namespace ninferno::models::qwen3_5::detail

namespace ninferno::models::qwen3_5::detail {

using AdmissionCandidateImpl       = qwen3_5::detail::AdmissionCandidateImpl;
using CapturePressureCandidateImpl = qwen3_5::detail::CapturePressureCandidateImpl;
using ResourceCandidateState       = qwen3_5::detail::ResourceCandidateState;
using RequestBasePlanImpl          = qwen3_5::detail::RequestBasePlanImpl;
using CapturePressureCandidate     = qwen3_5::CapturePressureCandidate;

enum class PendingKind : std::uint8_t {
    None,
    Begin,
    Ordinary,
    Speculative,
};

struct PendingCandidate {
    PendingKind kind            = PendingKind::None;
    std::uint32_t base_E        = 0;
    std::uint32_t base_S        = 0;
    std::uint32_t prompt_tokens = 0;
    std::uint32_t produced      = 0;
    // Speculative: the row of the round's speculative launch that holds this candidate (the
    // launch's egress, frames and replay records are indexed by it), the launch's window (its
    // place in ProgramImpl::launch_windows), and the verify column that drew the last token.
    std::uint32_t launch_row    = 0;
    std::uint32_t launch_window = 0;
    std::uint32_t last_column   = 0;
};

enum class Lifecycle : std::uint8_t {
    Empty,
    Prefilling,
    Active,
    Pending,
    Finishable,
};

enum class ContinuationSlotRole : std::uint8_t {
    Free,
    ReservedMaterialization,
    Active,
    Catalogued,
};

struct ContinuationSlot {
    ContinuationSlotRole role = ContinuationSlotRole::Free;
    std::uint64_t generation  = 1;
};

// A checkpoint's tail_hidden_valid: its image holds the hidden of the token before its frontier
// (captured where the prefill wrote it, or at the prompt frontier after the tail copy), so a prompt
// that ends exactly at the frontier samples from it without a prefill.
struct RewriteCheckpoint {
    bool valid                 = false;
    RewriteCheckpointKind kind = RewriteCheckpointKind::TurnClosure;
    std::uint32_t frontier     = 0;
    runtime::PrefillWork rebuild_work;
    bool tail_hidden_valid = false;
};

struct LongAnchorCheckpoint {
    StateImageHandle state;
    std::uint32_t frontier = 0;
    std::uint32_t ordinal  = 0;
    runtime::PrefillWork rebuild_work;
    bool tail_hidden_valid = false;
};

struct SequenceKVBundle {
    KVAddressSpaceHandle text;
    std::optional<KVAddressSpaceHandle> backend;
};

struct DecodeGraphProfile {
    std::uint32_t batch_size             = 1;
    std::uint32_t min_execution_frontier = 0;
    std::uint32_t max_execution_frontier = 0;
    std::uint32_t topology_class         = 0;
    DecodeGraphDefinition definition;
};

struct DecodeGraphTopology {
    std::uint32_t topology_class = 0;
    std::uint32_t batch_size     = 1;
    DecodeGraphExecutable executable;
    std::optional<std::size_t> installed_profile;
    // CUDA refused an update between its profiles once (reported once; install_graph_profile).
    bool update_refused = false;
};

struct DecodeGraphFamily {
    std::vector<DecodeGraphProfile> profiles;
    std::vector<DecodeGraphTopology> topologies;
};

// --host-table disk (Qwen4EngramStage): the reads a call keeps in flight. A missed row is two 4 KiB
// pages (its codes and its scales lie in two planes); an MTP round of 4 columns at C=1 misses ~40
// of its 64 rows on a cold cache: 64 reads in flight take them in about one NVMe latency, 16 took
// five (RTX 3090: decode -4.6 % at 16). Its RAM row cache holds
// EngineOptions::host_table_cache_percent of the rows (on code, English and Russian text 75 % of
// the reads at 1 %, 80 % at 3 %, 83 % at 10 %: the rest are n-grams seen for the first time; 3 %
// of Qwen4's 160M rows is ~0.35 GB).
inline constexpr std::uint32_t kEngramIoThreads = 64;

// One speculative launch window: a draft depth whose speculative graphs are captured at start,
// with the round frame, replay records and replay fold laid out for its rows at its width (views
// of the engine's storage).
struct LaunchWindow {
    std::uint32_t drafts = 0; // a row verifies them and its pending token
    std::uint32_t sides  = 0; // of them side drafts (LaunchWindowShape)
    // MTP: the depth its drafter proposes for the next round. The window's chain, except in the
    // copy window (copy = true), whose rounds verify copies deeper than it and draft the deepest
    // other window's depth, and for rows whose chains stop themselves (ProgramImpl::sure_chains).
    std::uint32_t depth     = 0;
    bool copy               = false;
    // One row's copy alone (LaunchWindowShape::alone): no drafter runs before its verify, and an
    // MTP drafter proposes one draft after it.
    bool alone = false;
    // DFlash: the columns of the round before that a row can append to its drafter's context.
    std::uint32_t append    = 0;
    std::uint32_t min_batch = 1; // the smallest speculative batch its graphs cover
    std::uint32_t rows      = 0; // the batches it is for (LaunchWindowShape)
    std::uint32_t batches   = 0; // the batches its graphs cover, bit (batch - 1)
    std::size_t graph_bytes = 0; // its part of the graph allowance
    DecodeGraphFamily graphs;
    std::optional<qwen3_5::MtpDecodeState> mtp;
    std::optional<qwen3_5::DFlashDecodeState> dflash;
    std::optional<GdnReplayRecords> records;
    std::optional<ops::GdnReplayFoldPlan> fold;
    ModelExecution::ReplayFold family_fold; // set instead of `fold` by a family that folds itself
};

// Target model continuation for one logical sequence. This state remains meaningful after the
// request which produced it has finished, so it is deliberately separate from request lifecycle,
// output, sampling, and round-control state.
struct SequenceState {
    std::optional<SequenceKVBundle> kv;
    ActiveStateBinding state;
    std::optional<StateImageHandle> rewrite_state;
    std::optional<StateImageHandle> reserved_state;
    Tensor tail_hidden;
    Tensor rewrite_checkpoint_hidden;
    std::uint32_t lane = 0;

    std::uint32_t execution_frontier = 0;
    std::uint32_t ledger_frontier    = 0;
    std::vector<TokenId> ledger;
    qwen3_5::detail::ResidentPrefixIdentity prefix_identity;
    qwen3_5::detail::PrefixShortlistDigests prefix_digests;
    std::int32_t rope_delta               = 0;
    std::uint32_t text_kv_valid           = 0;
    // The end of the leading Text KV region whose rows a cold prefill wrote (calls of a prompt's
    // execution, not the T = 1 decode routes, whose bytes differ). Never above text_kv_valid. A
    // root starts at 0 and grows with its prefill chunks; a restore at `base` keeps
    // min(source value, base), so the next prefill chunk extends it exactly when `base` lay inside
    // the exact region; decode and forced-token rows leave it behind text_kv_valid.
    std::uint32_t prefill_exact_frontier  = 0;
    std::uint32_t mtp_kv_valid            = 0;
    std::uint32_t dflash_context_frontier = 0;
    std::array<TokenId, qwen3_5::kMtpDecodeMaximumDrafts> mtp_drafts{};
    std::uint32_t mtp_draft_count = 0;
    // Beside mtp_drafts, what the drafter's steps might have drafted: the first mtp_choice_count
    // steps', none where the drafts are a prefill's, not the last round's drafter's.
    std::array<DraftStepChoices, qwen3_5::kMtpDecodeMaximumDrafts> mtp_choices{};
    std::uint32_t mtp_choice_count = 0;
    bool tail_hidden_valid        = false;
    bool endpoint_valid           = false;
    RewriteCheckpoint rewrite_checkpoint;
    std::vector<LongAnchorCheckpoint> long_anchors;
    // What a running sequence holds in use until it finishes: the shared prefixes it resumed from
    // or published, and the conversation it branched from (its continuation slot).
    std::vector<std::uint32_t> shared_prefix_references;
    std::optional<std::uint32_t> branched_from;
    runtime::PrefillWork rebuild_work;
    std::uint32_t rebuild_tail_begin = 0;
};

struct SharedPrefixState {
    std::optional<SequenceKVBundle> kv;
    StateImageHandle state;
    std::shared_ptr<const PreparedCaptureIdentity> identity;
    std::uint32_t frontier         = 0;
    // As SequenceState::prefill_exact_frontier, of the captured rows [0, frontier).
    std::uint32_t prefill_exact_frontier = 0;
    std::uint32_t backend_frontier       = 0;
    std::int32_t rope_delta        = 0;
    bool tail_hidden_valid         = false;
    runtime::PrefillWork rebuild_work;
    std::uint32_t active_references = 0;
};

enum class SharedPrefixSlotRole : std::uint8_t {
    Free,
    ReservedCapture,
    ReservedReplacement,
    Catalogued,
};

struct SharedPrefixSlot {
    SharedPrefixSlotRole role = SharedPrefixSlotRole::Free;
    std::uint64_t generation  = 1;
};

// Request/round control is not retained with a reusable SequenceState. A later concurrent Engine
// gives every occupied request slot its own instance of this state.
struct RequestControl {
    Lifecycle lifecycle = Lifecycle::Empty;
    PendingCandidate pending;
    ops::SamplingConfig sampling_host;
    GenerationTimings timings;
    SpeculativeStats speculative_stats;
    spec::AcceptanceWatchdog watchdog; // SpeculativeOptions::acceptance_floor, per request
    // In a speculative engine: this request's draft depth, and whether it decodes plainly (it
    // chose depth 0, its watchdog tripped with no shallower depth left, or a step's load bound of
    // 0 turned it plain). A plain request's
    // drafter state (MTP KV, DFlash context) stops where it stopped speculating, so it never
    // speculates again and its endpoint is not catalogued for reuse. step_down: the shallower
    // depths still ahead of a trip, deepest first (the depth sizes a round's launch window; a row
    // drafts at the launch's width unless caps_drafts, RequestSpeculation::caps_drafts, holds it
    // at its depth, so a row changes depth between rounds freely).
    std::uint32_t draft_depth = 0;
    std::vector<SpeculationStep> step_down;
    bool caps_drafts          = false;
    bool plain                = false;
    // A load bound of 0 turned it plain in a step at least the bound's lanes wide (drafting or
    // watchdog-stopped): while it decodes, a request that joins it decodes plainly as well (not
    // set for such a joiner, so the latch ends with the rows the bound itself turned plain).
    bool load_latch_origin    = false;
    // The rounds its watchdog judges, and the drafts they accepted: the rounds verified at no
    // fewer drafts than its depth (a load-capped round is judged by no floor of the request's).
    std::uint64_t judged_rounds   = 0;
    std::uint64_t judged_accepted = 0;
    // Its watchdog tripped with no shallower depth left: it drafts no more. While another row of
    // its steps drafts, it verifies in their speculative launch with no drafts (a fallback step,
    // its drafter state following); the first step where no row drafts turns it plain.
    bool drafting_stopped = false;
    // The copy its round in flight may verify (find_copies,
    // SpeculativeOptions::ngram_draft_tokens): copy_count tokens behind copy_match equal ones, and
    // those of an MTP round's chain that are the copy's alone; what the request's copies did so
    // far.
    std::array<TokenId, kMaximumCopyDrafts> copy{};
    std::uint32_t copy_count    = 0;
    std::uint32_t copy_match    = 0;
    std::uint32_t copied_drafts = 0;
    // `copy` is the row's whole chain, its drafter's with what its constraint dictates
    // (runtime::MaskedUnit::dictate) from place dictated_from on.
    bool dictated               = false;
    std::uint32_t dictated_from = 0;
    CopyRecord copies;
    // Where its text copies from, and what its prompt says of that.
    CopyFinder copy_finder;
    CopyHints copy_hints;

    [[nodiscard]] CopyDrafts copy_drafts() const noexcept {
        return {.tokens = {copy.data(), copy_count}, .match = copy_match, .miss = copies.miss()};
    }

    bool publish_continuation = true;
    // KV lease (kv_lease_window): the largest frontier its entitlement may grow to; set when it can
    // grow no further (the request then finishes where its lease covers, with its output limit),
    // and whether pool space stopped it, with the entitlements its full and smallest steps wanted,
    // so the engine can release cached context and resume it.
    std::uint32_t lease_ceiling = 0;
    bool lease_settled          = false;
    bool lease_space_limited    = false;
    qwen3_5::DeviceKVPages lease_full_target;
    qwen3_5::DeviceKVPages lease_minimum_target;

    struct Prefill {
        PreparedPromptData prompt;
        std::optional<VisionPrefillPlan> vision_plan;
        std::unique_ptr<execution::VisionPrefill> vision;
        std::vector<CaptureGroup> capture_groups;
        std::size_t next_capture            = 0;
        std::uint64_t pending_capture_offer = 0;
        std::uint32_t base                  = 0;
        std::uint32_t cursor                = 0;
        std::uint32_t prompt_tokens         = 0;
        std::uint32_t initial_mtp_extent    = 0;
        double elapsed_seconds              = 0.0;
        bool prepare_mtp                    = false;
        // The prompt was at every capture so far. One that was not is read to its end and fails
        // there, and nothing more of it is kept.
        bool finite                         = true;
        ReusePath reuse                     = ReusePath::Root;
        MtpBridgeMode mtp_bridge            = MtpBridgeMode::None;
        // The checkpoint on Host alone whose copy the sequence starts from, until
        // keep_restored_checkpoints has looked at it.
        StateImageHandle restored;

        // What the prompt's end leaves on the host: the first token, its log probabilities where
        // the request asks for them, whether its row faulted, and the first drafts.
        struct Begin {
            TokenId token      = 0;
            std::uint8_t fault = 0;
            std::optional<ops::TokenLogprobs> logprobs;
            std::array<TokenId, qwen3_5::kMtpDecodeMaximumDrafts> drafts{};
        };

        // What a call computed past the capture frontier it left the sequence at
        // (runtime_support::joined_prefill_call): where the sequence stands next, each stop after
        // the capture at the one before it. The last is the call's end, with `begin` where that is
        // the prompt's. The states there are ProgramImpl::prefill_ahead's, by the stop's index.
        struct Ahead {
            std::array<std::uint32_t, runtime_support::kPassedCaptures> stops{};
            std::uint32_t count = 0;
            std::uint32_t next  = 0;
            std::uint32_t first = 0; // where the call left the sequence
            std::int32_t slot   = 0; // the first stop's place in PrefillAhead::hidden and its pool
            std::int32_t column = 0; // of the token at `first` in PrefillAhead::features
            std::optional<Begin> begin;
        };

        std::optional<Ahead> ahead;

        // What a call with other requests' prompts did for this one (ProgramImpl::prefill_joint):
        // the sequence stands at `cursor` already, a capture's frontier or the prompt's end, and
        // its next step tells the Engine.
        struct Joint {
            std::uint32_t tokens = 0;
            runtime::PrefillWork work; // the whole call's, with one of its requests
            runtime::ExecutionTiming timing;
            std::optional<Begin> begin;
        };

        std::optional<Joint> joint;
    };

    std::optional<Prefill> prefill;
};

class ProgramImpl {
public:
    struct PressureRecoveryScratch {
        struct StatePlacement {
            StateImageHandle state;
            bool device = false;
            bool host   = false;
        };

        struct OwnerProjection {
            const SequenceState* sequence                     = nullptr;
            const SharedPrefixState* shared                   = nullptr;
            const qwen3_5::detail::PressureDecision* decision = nullptr;
            runtime::PlanningOwnerId owner;
        };

        struct CheckpointProjection {
            qwen3_5::CheckpointSummary checkpoint;
            StateImageHandle state;
            bool survives = true;
        };

        std::vector<StatePlacement> state_placements;
        std::vector<OwnerProjection> owners;
        std::vector<CheckpointProjection> checkpoints;
        std::vector<std::optional<runtime::CheckpointRecoveryAlternativeWork>> direct_work;
        qwen3_5::ContinuationSummary continuation_summary;
    };

    ProgramImpl(const ModelExecution& model, const SequencePlanImpl& plan, DeviceContext& device,
                const StartupObserver& startup_observer, HostTierPins&& host_pins,
                const RoundTrial& trial);
    ~ProgramImpl() noexcept;

    [[nodiscard]] RequestBasePlan plan_request(const PreparedPromptData& prompt,
                                               const runtime::ResolvedExecutionOptions& options);
    [[nodiscard]] std::vector<float> causal_score(PreparedPromptData&& prompt,
                                                  std::uint32_t first_target,
                                                  const ScoreDetailRequest& request,
                                                  ScoreDetail& detail);
    [[nodiscard]] std::optional<AdmissionCandidate>
    inspect_admission(const PreparedPromptData& prompt, const RequestBasePlan& base,
                      runtime::LaneId destination, const ContinuationHandle* source,
                      const SharedPrefixHandle* shared_source,
                      std::optional<runtime::CheckpointRef> checkpoint,
                      bool must_retain_private_source, bool truncated_endpoint = false);
    // Only attention layers keep per-token state: no linear layers, no sliding rings, no DFlash
    // local state, no drafter. The KV of such a sequence is valid for any shorter prefix.
    [[nodiscard]] bool supports_truncated_reuse() const noexcept;
    [[nodiscard]] std::uint32_t truncated_reuse_bound(const RequestBasePlan& base,
                                                      const ContinuationHandle& source) const;
    [[nodiscard]] std::optional<AdmissionCandidate> seal_materialization(
        const AdmissionCandidate& admission, const PreparedPromptData& prompt,
        std::span<const ContinuationHandle* const> pressure_owners,
        std::span<const runtime::PlanningOwnerId> pressure_owner_ids,
        std::span<const qwen3_5::detail::PressureDecision* const> pressure_options,
        std::span<const SharedPrefixHandle* const> shared_pressure_owners,
        std::span<const runtime::PlanningOwnerId> shared_pressure_owner_ids,
        std::span<const qwen3_5::detail::PressureDecision* const> shared_pressure_options);
    [[nodiscard]] std::unique_ptr<CapturePressureCandidateImpl>
    make_capture_physical_candidate(const CaptureAssessment& assessment) const;
    void select_shared_captures(AdmissionCandidate& candidate, const PreparedPromptData& prompt,
                                std::span<const std::uint32_t> frontiers);
    // Where a prefill of the prompt from `begin` on ends a call whatever the chunk, ascending: at
    // its captures but those a call passes, and at the prompt's execution frontiers where the
    // model's calls do not join.
    [[nodiscard]] std::vector<std::uint32_t>
    prefill_boundaries(const PreparedPromptData& prompt, std::uint32_t begin,
                       std::span<const CaptureGroup> captures) const;
    [[nodiscard]] runtime::PrefillWork
    shared_capture_split_prefill_work(const AdmissionCandidate& candidate,
                                      const PreparedPromptData& prompt,
                                      std::span<const std::uint32_t> frontiers);
    [[nodiscard]] runtime::PreflightStatus
    revalidate_materialization(const AdmissionCandidate& plan,
                               const PreparedPromptData& prompt) const;
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_materialization(AdmissionCandidate&& plan, PreparedPromptData&& prompt,
                            runtime::CancellationFlagView cancellation);
    [[nodiscard]] bool
    persistent_backfill_safe(const RequestBasePlan& blocked_head,
                             const AdmissionCandidate& candidate,
                             std::span<const SequenceHandle> persistent_borrowers) const;
    [[nodiscard]] ContextTransactionProgress
    progress_context_transaction(runtime::CancellationFlagView cancellation);
    void finalize_context_transaction() noexcept;
    [[nodiscard]] bool has_context_transaction() const noexcept;
    [[nodiscard]] bool has_unsettled_state_fork() const noexcept;
    [[nodiscard]] PrefillProgress advance_prefill(SequenceHandle sequence,
                                                  runtime::ExecutionTiming* failed_timing,
                                                  runtime::TokenMaskSource* masks        = nullptr,
                                                  std::uint32_t widest                   = 0,
                                                  std::span<const SequenceHandle> beside = {});
    [[nodiscard]] std::uint32_t shared_with_prefilling(const PreparedPromptData& prompt) const;
    [[nodiscard]] std::uint32_t joint_prefill_tokens(SequenceHandle sequence) const;
    [[nodiscard]] JointPrefillCalls joint_prefill_calls(SequenceHandle sequence) const;
    // The captures left before a prompt's end, as many of them as fit in `frontiers`; and whether
    // one call reads the rest of the prompt past them (joined_prefill_call).
    std::size_t captures_inside(const RequestControl::Prefill& staged,
                                std::span<std::uint32_t> frontiers) const;
    [[nodiscard]] bool passes_captures(const RequestControl::Prefill& staged) const;
    [[nodiscard]] bool passes_beside(const RequestControl::Prefill& staged) const;
    [[nodiscard]] bool prefill_read_ahead(SequenceHandle sequence) const;
    [[nodiscard]] bool joint_prefill_waits(SequenceHandle sequence) const;
    void settle_forks_by_copy();
    // One call over the prompts of `lanes` up to where each stops next
    // (RequestControl::Prefill::Joint).
    void prefill_joint(std::span<const std::uint32_t> lanes);
    // Of a prefill call: the sequence as it stands, in this work memory.
    [[nodiscard]] execution::PrefillContext prefill_context(SequenceState& sequence,
                                                            const RequestControl::Prefill& staged,
                                                            WorkspaceArena& call_work,
                                                            Tensor& hidden, std::uint32_t chunk);
    // Gives the sequence an image of its own, where it still reads another's.
    void settle_fork_by_copy(SequenceState& sequence);
    // The same before a bridge that writes the heads' state in the image (heads_write_image).
    void settle_fork_for_bridge(SequenceState& sequence, const RequestControl::Prefill& staged);
    // The MTP head's row before a reused prefix's end, whose next token the prompt brings.
    void bridge_before_suffix(SequenceState& sequence, RequestControl::Prefill& staged,
                              execution::PrefillContext& context);
    // The scheduler units a prompt takes at most from `begin` on (projected_service_work).
    [[nodiscard]] std::uint64_t prefill_units_left(const RequestControl::Prefill& staged,
                                                   std::uint32_t begin) const;
    [[nodiscard]] CaptureAssessment
    inspect_capture(const CaptureOffer& offer, const SharedPrefixHandle* exact_shared,
                    const SharedPrefixHandle* replacement,
                    std::optional<runtime::CheckpointRef> private_replacement,
                    bool permit_shared_publication, std::uint32_t waiting_admissions) const;
    [[nodiscard]] std::vector<runtime::CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const ContinuationHandle& owner,
                             runtime::CheckpointRef checkpoint) const;
    [[nodiscard]] std::vector<runtime::CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const SharedPrefixHandle& owner,
                             runtime::CheckpointRef checkpoint) const;
    [[nodiscard]] bool shared_capture_matches(const CaptureOffer& offer,
                                              const SharedPrefixHandle& shared) const;
    void release_sources(const CaptureOffer& offer);
    void skip_capture(CaptureOffer&& offer);
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_active_capture(CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
                           const SharedPrefixHandle* replacement,
                           std::optional<runtime::CheckpointRef> private_replacement,
                           bool permit_shared_publication, std::uint32_t waiting_admissions,
                           runtime::CancellationFlagView cancellation);
    [[nodiscard]] runtime::ContextTransactionReserveStatus reserve_active_capture_with_pressure(
        CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
        const SharedPrefixHandle* replacement,
        std::optional<runtime::CheckpointRef> private_replacement, bool permit_shared_publication,
        std::uint32_t waiting_admissions, CapturePressureCandidate&& pressure,
        runtime::CancellationFlagView cancellation);
    [[nodiscard]] PendingBatch decode(std::span<const SequenceHandle> sequences,
                                      std::span<const runtime::RoundBudget> budgets,
                                      runtime::ExecutionTiming* failed_timing,
                                      runtime::TokenMaskSource* masks = nullptr);
    [[nodiscard]] runtime::ExecutionTiming
    append_forced_tokens(std::span<const SequenceHandle> sequences,
                         std::span<const TokenId> row_major_tokens, std::uint32_t row_stride,
                         std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
                         runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] CommitResult commit(PendingBatch&& pending,
                                      std::span<const runtime::CommitDecision> decisions,
                                      runtime::CommitObservation observation,
                                      runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] DiscardResult abort_pending(PendingBatch&& pending) noexcept;
    [[nodiscard]] FinishResult finish(SequenceHandle sequence) noexcept;
    [[nodiscard]] FinishResult finish_cancelled(SequenceHandle sequence) noexcept;
    [[nodiscard]] FinishResult finish_terminal(SequenceHandle sequence, bool cancelled) noexcept;
    [[nodiscard]] AbortResult abort(SequenceHandle sequence) noexcept;
    [[nodiscard]] std::optional<std::uint32_t>
    device_kv_lease_settlement_tokens(SequenceHandle sequence,
                                      std::uint32_t forced_span_tokens) const noexcept;
    [[nodiscard]] std::optional<qwen3_5::DeviceKVLeaseShortfall>
    device_kv_lease_shortfall(SequenceHandle sequence) const noexcept;
    [[nodiscard]] bool resume_device_kv_lease(SequenceHandle sequence) noexcept;
    [[nodiscard]] bool move_checkpoints_for_rings(std::uint32_t pages);
    [[nodiscard]] qwen3_5::DeviceKVPages
    retained_device_kv_pages(const ContinuationHandle& continuation) const noexcept;
    [[nodiscard]] qwen3_5::DeviceKVPages
    retained_device_kv_pages(const SharedPrefixHandle& shared) const noexcept;
    [[nodiscard]] bool gives_way(const ContinuationHandle& continuation,
                                 const qwen3_5::DeviceKVPages& lacking) const noexcept;
    [[nodiscard]] bool gives_way(const SharedPrefixHandle& shared,
                                 const qwen3_5::DeviceKVPages& lacking) const noexcept;
    void forget_source(const ContinuationHandle& continuation) noexcept;
    void forget_source(const SharedPrefixHandle& shared) noexcept;
    [[nodiscard]] bool drop_running_checkpoint(SequenceHandle needing);
    [[nodiscard]] qwen3_5::DeviceKVPages idle_device_kv_pages() const noexcept;
    [[nodiscard]] ReleaseResult release_continuation(ContinuationHandle&& continuation) noexcept;
    [[nodiscard]] ReleaseResult release_shared_prefix(SharedPrefixHandle&& shared) noexcept;
    void fail_all_cleanup() noexcept;
    void copy_checkpoints_ahead(std::uint32_t requests);
    void keep_restored_checkpoints();
    void report_copies_ahead(RuntimeStats& out) const noexcept;
    [[nodiscard]] detail::PhysicalResources admission_capacity() const noexcept;
    [[nodiscard]] bool isolated_request_feasible(const RequestBasePlan& base) const noexcept;

    [[nodiscard]] runtime::ProgramResourceRevision resource_revision() const noexcept {
        return resource_revision_;
    }

    [[nodiscard]] qwen3_5::PhysicalUsageSnapshot physical_usage() const noexcept;
    [[nodiscard]] TransferWork
    state_copy_work(std::optional<std::uint64_t> frontier) const noexcept;

    [[nodiscard]] MemorySummary memory_summary() const noexcept;

    void reset_memory_peaks() noexcept;

    friend struct qwen3_5::detail::PressurePlanningSessionImpl;

    // The model under this Program: its planning facts and every entry point into it.
    const ModelExecution& model;
    DeviceContext& device;
    const std::uint32_t capacity;
    const std::uint32_t kv_capacity;
    const std::uint32_t max_concurrency;
    const ContextCacheOptions context_cache;
    const std::uint32_t continuation_capacity;
    const std::uint32_t shared_prefix_capacity;
    const std::uint32_t prefill_chunk;
    const std::uint32_t kv_lease_window; // EngineOptions::kv_lease_window (0: the whole output)
    const std::uint32_t draft_window;    // the widest launch window any batch runs
    const std::uint32_t own_window;      // the widest of the drafter's own (drafter_window)
    const std::uint32_t default_draft_depth; // a request's depth unless it chooses one
    const SpeculativeBackend speculative_backend;
    const KvCacheStorage kv_storage;
    // The full layers' or the rings' one-byte rows hold int8 codes (MemorySummary::kv_rows_int8).
    const bool kv_rows_int8;
    const ProposalHead proposal_head;
    const DFlashDraftWidth draft_width; // SpeculativeOptions::draft_width
    const spec::WatchdogPolicy watchdog_policy;
    const double shared_trip_floor; // SpeculativeOptions::shared_trip_floor
    // Copies: the deepest one (SpeculativeOptions::ngram_draft_tokens; 0: none) and the shortest
    // suffix a copy proposal matches.
    const std::uint32_t copy_window_drafts;
    const std::uint32_t copy_min_match;
    const std::vector<CopyCosts> copy_costs; // SpeculativeOptions::copy_costs
    const bool side_drafts; // rounds give their columns to side drafts too (choose_draft_columns)
    const std::vector<SureChains> sure_chains;            // SpeculativeOptions::sure_chains
    const bool keep_chains;                               // SpeculativeOptions::keep_chains
    const std::vector<SpeculationStep> default_step_down; // SpeculativeOptions::step_down
    const std::vector<SpeculationLoad> speculation_load;  // SpeculativeOptions::load
    const std::uint32_t speculation_context_limit;        // SpeculativeOptions::context_limit
    const std::uint32_t speculative_batch_limit;          // the widest speculative launch
    const bool vision_enabled;
    const bool use_cuda_graph;
    const bool causal_scoring;
    const std::size_t kv_payload_bytes;
    const std::size_t graph_allowance_bytes;
    const GraphRules graph_rules;         // of the graphs it captures (planning/graph_profiles.h)
    std::size_t graph_shapes         = 0; // the executables they took
    std::size_t graph_shapes_planned = 0; // and the plan has memory for
    const WorkspacePlan workspace_plan;
    const WeightWalkMode weight_walk_mode;

    DeviceArena persistent;
    DeviceArena workspace_storage;
    WorkspaceArena work;
    std::unique_ptr<qwen3_5::DecoderState> decoder;
    // Declared before the KV stores that page into it: a DFlash drafter's full layers are the
    // backend KV (backend_kv_cache), whose address store returns its leased execution rows to
    // these tables when destroyed. Members go in reverse order, so the tables must outlive the
    // stores - also when the constructor unwinds a refusal with rows still leased (a kernel
    // warm-up refused on an A10 freed into destroyed tables and corrupted the heap).
    std::optional<DFlashPersistentState> dflash;
    std::unique_ptr<HostKVArena> host_kv_arena;
    std::unique_ptr<LogicalKVPageStore> text_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> text_kv_addresses;
    std::unique_ptr<LogicalKVPageStore> backend_kv_pages;
    std::unique_ptr<KVAddressSpaceStore> backend_kv_addresses;
    std::unique_ptr<HostKVExtentStore> host_kv_extents;
    std::size_t text_host_kv_page_stride    = 0;
    std::size_t backend_host_kv_page_stride = 0;
    std::unique_ptr<qwen3_5::StateImageDevicePool> state_images;
    // Qwen4: the working state over state_images' history plane (execution/qwen4.h), this
    // program's own.
    // Made with the program (every ExecutionCore it builds carries the pointer from the start);
    // empty for other models.
    std::unique_ptr<execution::Qwen4RuntimeState> qwen4_state =
        std::make_unique<execution::Qwen4RuntimeState>();
    // --host-table disk: the engram rows the host stages before every call (qwen4_state->engram
    // points at it), and the n-gram contexts of a launch's columns it stages them from.
    std::unique_ptr<execution::Qwen4EngramStage> engram_stage;
    std::vector<std::int32_t> engram_contexts;
    std::unique_ptr<qwen3_5::HostStatePool> host_state_images;
    std::unique_ptr<StateImageStore> state_store;
    // Every speculative round's, laid out by its launch window (LaunchWindow::records).
    std::optional<GdnReplayRecords> replay_records;
    qwen3_5::RoundState io;
    Tensor prefill_hidden;
    // The wider prompt calls that an expert cache's memory can hold (lent_prompt.h).
    std::vector<LentWidth> lent_prompt_widths;
    LentPrices lent_prompt_prices;

    // RequestControl::Prefill::ahead on the device (PrefillAheadLayout), for the lanes that one
    // call left it to.
    struct PrefillAhead {
        Tensor hidden;
        std::optional<LinearAttentionStatePool> recurrent;
        Tensor history;
        Tensor features;
    };

    std::optional<PrefillAhead> prefill_ahead;
    bool prompt_states_on_host = false; // Program::prompt_states_on_host
    std::optional<Tensor> score_hidden;
    Tensor sampling_config;
    Tensor token_counts;
    // Host words of what a request's token counts begin with (install_sampling).
    std::vector<std::int32_t> token_counts_host_;
    // Per-lane logit_bias tables [public_tokens, lanes] f32, and their host staging.
    Tensor logit_bias_table;
    std::vector<float> logit_bias_host_;

    std::vector<SequenceState> continuation_states;
    std::vector<ContinuationSlot> continuation_slots;
    std::vector<SharedPrefixState> shared_prefix_states;
    std::vector<SharedPrefixSlot> shared_prefix_slots;
    std::array<std::uint32_t, kMaximumConcurrency> active_continuations{};
    std::array<RequestControl, kMaximumConcurrency> requests;
    std::array<std::uint64_t, kMaximumConcurrency> lane_epochs{};

    // The companion of the graphs below, which launch it: it outlives them. Null where the board
    // has none (weight_walk_rule) or --weight-walk is off.
    std::unique_ptr<WeightWalk> weight_walk;
    DecodeGraphFamily ordinary_graphs;
    // As the plan lays them out (launch_window_shapes), ascending by chain. A step's speculative
    // launch runs in the first that covers its rows (launch_window_index).
    std::vector<LaunchWindow> launch_windows;
    std::size_t launch_window_index = 0;

    // round_host: the step token, then (8-aligned) its log probabilities.
    static constexpr std::size_t kRoundHostLogprobsOffset = 8;
    std::optional<PinnedHostBuffer> round_host;
    std::optional<PinnedHostBuffer> score_logprobs_host;
    TokenId* host_tokens = nullptr;
    // The prefill token's log probabilities (pinned, in round_host after the token).
    ops::TokenLogprobs* host_token_logprobs = nullptr;
    std::optional<PinnedHostBuffer> ordinary_host;
    qwen3_5::OrdinaryDecodeIngress* ordinary_host_ingress = nullptr;
    qwen3_5::OrdinaryDecodeEgress* ordinary_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> mtp_host;
    qwen3_5::MtpDecodeIngress* mtp_host_ingress = nullptr;
    qwen3_5::MtpDecodeEgress* mtp_host_egress   = nullptr;
    std::optional<PinnedHostBuffer> dflash_host;
    qwen3_5::DFlashDecodeIngress* dflash_host_ingress = nullptr;
    qwen3_5::DFlashDecodeEgress* dflash_host_egress   = nullptr;
    // A step that mixes speculative and plain rows publishes its tokens here, row-major at the
    // speculative launch's width.
    std::array<TokenId, kMaximumConcurrency*(kMaximumCopyDrafts + 1)> step_tokens{};
    std::array<std::int32_t, kMaximumConcurrency> step_counts{};
    // The step's log probabilities where a row asked, as runtime::GeneratedRound::logprobs, and the
    // pinned records of a speculative launch's rows (read_speculative_logprobs).
    std::vector<ops::TokenLogprobs> round_logprobs;
    std::optional<PinnedHostBuffer> verify_logprobs_host;
    // Rows whose final hidden held a NaN or an infinity, in the step's row order (publish_step).
    NumericStatus numeric_status;
    std::array<std::uint8_t, kMaximumConcurrency> step_faults{};
    // Rows of the step whose sampled or licensed tokens left the public domain (collect_*), in the
    // step's row order; publish_step folds them into step_faults.
    std::array<std::uint8_t, kMaximumConcurrency> domain_faults{};
    std::uint8_t prefill_fault = 0;

    // Round pacing (round_pacing.h) in a CUDA Graph engine; the timer measures each
    // round's device time, and a stalling host may block on its stop event instead of spinning (in
    // a speculative engine, the pacing's only choice). A round runs several steps only where rows
    // past a stop leave nothing to undo (ModelExecution::uncommitted_row_limit, at most that many
    // rows).
    std::uint32_t uncommitted_row_limit = 0;
    // Set by any Program work other than a timed round (a prefill, a request started or
    // finished): the next round's wall time since the previous one's end is not its own.
    bool round_after_other_work = true;
    std::optional<RoundPacing> round_pacing;
    std::optional<CudaEventTimer> round_timer;
    DecodePacingFacts decode_pacing;
    // A round of several ordinary steps publishes its tokens here, row-major at its step count.
    std::array<TokenId, kMaximumConcurrency * qwen3_5::kMaximumOrdinaryDecodeSteps>
        ordinary_run_tokens{};

    // Constrained decoding: per-lane mask rows the sampling kernels read in place, and the
    // Engine's mask source for the execution unit in progress (null when no row is constrained).
    std::unique_ptr<runtime::TokenMaskStaging> token_masks;
    runtime::TokenMaskSource* active_masks = nullptr;

    std::size_t workspace_logical_peak_bytes = 0;
    std::size_t vision_handoff_peak_bytes    = 0;

private:
    void advance_resource_revision() noexcept {
        if (++resource_revision_.value == 0) { ++resource_revision_.value; }
    }

    runtime::ProgramResourceRevision resource_revision_{.value = 1};
    std::uint32_t pressure_planning_generation_ = 0;
    bool pressure_planning_active_              = false;

    struct PressurePageScratchSlot {
        std::uint32_t generation     = 0;
        std::uint32_t selected_index = std::numeric_limits<std::uint32_t>::max();
        std::uint64_t host_group     = 0;
        bool projected               = false;
        bool device                  = false;
        bool host                    = false;
        bool pressure_targeted       = false;
    };

    struct PressureSelectedPage {
        LogicalKVPageHandle page;
        std::uint32_t references = 0;
    };

    struct PressureSelectedState {
        StateImageHandle state;
        bool device = false;
        bool host   = false;
    };

    mutable std::uint32_t pressure_page_scratch_generation_ = 0;
    mutable std::vector<PressurePageScratchSlot> pressure_text_page_scratch_;
    mutable std::vector<PressurePageScratchSlot> pressure_backend_page_scratch_;
    mutable std::vector<PressureSelectedPage> pressure_text_selected_pages_;
    mutable std::vector<PressureSelectedPage> pressure_backend_selected_pages_;
    mutable std::vector<std::uint8_t> pressure_private_owner_scratch_;
    mutable std::vector<std::uint8_t> pressure_shared_owner_scratch_;
    mutable std::vector<std::vector<runtime::CheckpointRef>> pressure_private_drop_scratch_;
    mutable std::vector<PressureSelectedState> pressure_state_scratch_;
    mutable std::vector<StateImageHandle> pressure_changed_states_;

    void begin_pressure_page_scratch() const noexcept;
    [[nodiscard]] PressurePageScratchSlot& pressure_page_scratch(const LogicalKVPageStore& store,
                                                                 LogicalKVPageHandle page) const;
    [[nodiscard]] const PressurePageScratchSlot*
    find_pressure_page_scratch(const LogicalKVPageStore& store, LogicalKVPageHandle page) const;

    struct MaterializationSourceProtection {
        struct StateOwnershipCandidate {
            StateImageHandle state;
            std::uint32_t source_checkpoint_references = 0;
        };

        std::optional<std::uint32_t> private_source_index;
        bool consumed_private_source = false;
        std::optional<StateImageHandle> state;
        std::uint32_t consumed_state_references = 0;
        bool state_fork_required                = false;
        std::vector<StateOwnershipCandidate> state_ownership_candidates;
        std::optional<KVAddressSpaceHandle> text;
        std::uint32_t text_pages          = 0;
        std::uint32_t text_transfer_pages = 0;
        bool text_prefix_fork_required    = false;
        std::optional<KVAddressSpaceHandle> backend;
        std::uint32_t backend_pages          = 0;
        std::uint32_t backend_transfer_pages = 0;
        bool backend_prefix_fork_required    = false;
    };

    struct PendingTransaction {
        std::uint64_t id = 0;
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<std::uint64_t, kMaximumConcurrency> epochs{};
        std::size_t size = 0;
    };

    std::optional<PendingTransaction> pending_transaction_;
    std::uint64_t next_transaction_id_ = 1;

    enum class PressureTransitionPhase : std::uint8_t {
        HostReleases,
        CopyPreparation,
        CopiesInFlight,
        CopyPublication,
        Committed,
    };

    struct PressureTransition {
        PressureTransitionPhase phase = PressureTransitionPhase::HostReleases;
        std::array<TransferWork, 3> transfer_work{};
        std::array<std::uint32_t, 3> transfer_pages{};
        std::uint64_t state_images = 0;
        std::uint8_t timer_mask    = 0;
    };

    struct MaterializationTransaction {
        struct KVRestorePage {
            LogicalKVPageHandle logical;
            HostKVExtentCapability extent;
            std::uint32_t extent_page = 0;
        };

        struct PressureWork {
            struct KVChangeWork {
                std::vector<LogicalKVPageHandle> pages;
                std::vector<DeviceKVPageHandle> sources;
                std::optional<HostKVExtentReservation> backup;
                bool host_released = false;
            };

            qwen3_5::detail::PressureDecision option;
            std::uint32_t continuation_index      = 0;
            std::uint64_t continuation_generation = 0;
            bool shared_owner                     = false;
            std::vector<KVChangeWork> main_kv_changes;
            std::vector<KVChangeWork> backend_kv_changes;
            detail::PhysicalDelta committed_delta;
            bool submitted                 = false;
            bool completed                 = false;
            bool checkpoint_drop_published = false;
            bool mutation_published        = false;
            std::uint64_t spill_pages      = 0;
        };

        // A checkpoint that moves to Host for this admission or capture; one with a Host replica
        // has no transfer.
        struct CheckpointMove {
            StateImageHandle state;
            std::optional<StateImageTransfer> transfer;
        };

        std::uint64_t id = 0;
        runtime::LaneId destination;
        bool has_source                        = false;
        bool has_shared_source                 = false;
        runtime::PrivateSourceMode source_mode = runtime::PrivateSourceMode::ConsumeToActive;
        std::uint32_t source_index             = 0;
        std::uint64_t source_generation        = 0;
        std::uint32_t shared_source_index      = 0;
        std::uint64_t shared_source_generation = 0;
        std::optional<MaterializationSourceResult> source_result;
        std::optional<MaterializationSharedSourceResult> shared_source_result;
        std::vector<std::uint32_t> victim_indices;
        std::vector<std::uint64_t> victim_generations;
        std::vector<bool> victim_released;
        std::vector<PressureWork> pressure;
        std::vector<MaterializationVictimResult> pressure_results;
        std::size_t pressure_cursor = 0;
        std::size_t victim_count    = 0;
        std::vector<std::uint32_t> shared_victim_indices;
        std::vector<std::uint64_t> shared_victim_generations;
        std::vector<bool> shared_victim_released;
        std::vector<MaterializationSharedVictimResult> shared_pressure_results;
        std::vector<PressureWork> shared_pressure;
        std::size_t shared_pressure_cursor = 0;
        std::size_t shared_victim_count    = 0;
        std::vector<CheckpointMove> checkpoint_moves;
        PressureTransition pressure_transition;
        std::optional<AdmissionCandidate> plan;
        std::optional<std::uint32_t> root_continuation_index;
        bool root_waiting_for_victim = false;
        std::array<StateImageHandle, 2> reserved_states{};
        std::size_t reserved_state_count = 0;
        std::optional<StateImageHandle> state_fork_destination;
        std::optional<KVAddressSpaceHandle> root_text_address;
        std::optional<KVAddressSpaceHandle> root_backend_address;
        std::optional<KVActivationReservation> text_activation;
        std::optional<KVActivationReservation> backend_activation;
        std::optional<DeviceKVPageReservation> text_source_restore_reservation;
        std::optional<DeviceKVPageReservation> backend_source_restore_reservation;
        std::optional<KVPrefixForkReservation> text_prefix_fork;
        std::optional<KVPrefixForkReservation> backend_prefix_fork;
        std::optional<LogicalKVPageHandle> text_retained_tail;
        std::optional<LogicalKVPageHandle> backend_retained_tail;
        std::optional<HostKVExtentReservation> text_retained_tail_backup;
        std::optional<HostKVExtentReservation> backend_retained_tail_backup;
        std::optional<std::uint32_t> text_activation_frontier;
        std::optional<std::uint32_t> backend_activation_frontier;
        std::optional<StateImageTransfer> state_restore;
        // The checkpoint the request resumes from has a Host replica and gives the request its
        // Device image, no copy between images.
        bool source_gives_image   = false;
        bool split_state_identity = false;
        std::vector<KVRestorePage> text_restores;
        std::vector<DeviceKVPageHandle> text_restore_destinations;
        std::vector<KVRestorePage> backend_restores;
        std::vector<DeviceKVPageHandle> backend_restore_destinations;
        std::vector<runtime::ContextTransferObservation> transfer_observations;
        runtime::ContextOperationCounts operations;
        bool state_restored                 = false;
        bool transfer_submitted             = false;
        std::uint8_t transfer_timer_mask    = 0;
        bool prefix_tail_submitted          = false;
        bool retained_tail_backup_submitted = false;
        bool prefix_forks_ready             = false;
        bool source_prepared                = false;
        bool cancel_pending                 = false;
        bool prepared                       = false;
        bool terminal                       = false;
    };

    std::uint64_t next_materialization_id_ = 1;
    CudaCompletionEvent context_source_ready_;
    CudaCompletionEvent context_completion_;

    // The copies of copy_checkpoints_ahead, copy i on clock i modulo their number; all that have
    // ended, and the moves that needed no other.
    struct CopyAheadClock {
        CudaCompletionEvent completion;
        CudaEventTimer timer;
    };

    std::vector<CopyAheadClock> copy_ahead_clocks_;
    // Of their own: on transfer_stream a request's copies would stand behind all of them.
    std::optional<CudaStream> copy_ahead_stream_;
    std::uint64_t copies_ahead_  = 0;
    double copies_ahead_seconds_ = 0;
    std::uint64_t moves_ahead_   = 0;
    bool restored_lacks_image_   = false; // keep_restored_checkpoints found none that could go
    // Completion of the last steady speculative commit tail (ReplaySSM fold) on device.stream.
    CudaCompletionEvent speculative_tail_ready_;
    std::vector<TokenId> materialization_ledger_;
    qwen3_5::detail::ResidentPrefixIdentity materialization_identity_;
    qwen3_5::detail::PrefixShortlistDigests materialization_prefix_digests_;

    struct ActiveCaptureTransaction {
        std::uint64_t id         = 0;
        std::uint32_t lane       = 0;
        std::uint64_t lane_epoch = 0;
        CaptureGroup group;
        bool publish_private = false;
        bool publish_shared  = false;
        bool replaces_shared = false;
        std::optional<runtime::CheckpointRef> private_replacement;
        std::optional<std::uint32_t> shared_index;
        std::uint64_t replacement_generation = 0;
        StateImageHandle source_state;
        StateImageHandle destination_state;
        qwen3_5::CaptureStatePlacement state_placement = qwen3_5::CaptureStatePlacement::DeviceFork;
        std::optional<StateImageTransfer> state_snapshot;
        std::optional<KVAddressSpaceHandle> active_text_destination;
        std::optional<KVAddressSpaceHandle> active_backend_destination;
        std::optional<KVActiveSnapshotReservation> text_snapshot;
        std::optional<KVActiveSnapshotReservation> backend_snapshot;
        detail::PhysicalDelta resource_delta;
        detail::PhysicalResources capacity_preparation_removed;
        detail::CaptureReplacements replacements;
        std::uint32_t planned_checkpoint_moves = 0;
        std::vector<MaterializationTransaction::CheckpointMove> checkpoint_moves;
        ContinuationSummary active_summary;
        std::vector<runtime::ContextTransferRequirement> transfer_requirements;
        std::vector<runtime::ContextTransferObservation> transfer_observations;
        runtime::ContextOperationCounts operations;
        std::vector<std::uint32_t> victim_indices;
        std::vector<std::uint64_t> victim_generations;
        std::vector<MaterializationTransaction::PressureWork> pressure;
        std::vector<MaterializationVictimResult> pressure_results;
        std::vector<std::uint32_t> shared_victim_indices;
        std::vector<std::uint64_t> shared_victim_generations;
        std::vector<MaterializationTransaction::PressureWork> shared_pressure;
        std::vector<MaterializationSharedVictimResult> shared_pressure_results;
        PressureTransition pressure_transition;
        bool replacement_removed           = false;
        bool prepared                      = false;
        std::uint64_t recycled_state_epoch = 0;
        DeviceImages recycled_images; // what the recycled checkpoint held
        bool transfer_enqueue_pending      = false;
        bool transfer_submitted            = false;
        std::uint8_t transfer_timer_mask   = 0;
        bool published                     = false;
    };

    std::uint64_t next_capture_offer_id_ = 1;

    using ContextTransaction =
        std::variant<std::monostate, MaterializationTransaction, ActiveCaptureTransaction>;
    ContextTransaction context_transaction_;

    [[nodiscard]] MaterializationResult
    progress_materialization_transaction(runtime::CancellationFlagView cancellation);
    [[nodiscard]] ActiveCaptureResult
    progress_active_capture_transaction(runtime::CancellationFlagView cancellation);
    [[nodiscard]] runtime::ContextTransactionReserveStatus
    reserve_active_capture_impl(CaptureOffer&& offer, const SharedPrefixHandle* exact_shared,
                                const SharedPrefixHandle* replacement,
                                std::optional<runtime::CheckpointRef> private_replacement,
                                bool permit_shared_publication, std::uint32_t waiting_admissions,
                                std::optional<CapturePressureCandidate> pressure,
                                runtime::CancellationFlagView cancellation);

    std::array<CudaEventTimer, 3> context_transfer_timers_;

    [[nodiscard]] std::optional<AdmissionCandidate>
    inspect_lane(std::uint32_t lane, const PreparedPromptData& prompt, const RequestBasePlan& base,
                 const SequenceState* source, const SharedPrefixState* shared_source,
                 std::optional<runtime::CheckpointRef> checkpoint, bool must_retain_private_source,
                 bool truncated_endpoint = false);
    [[nodiscard]] StartResult start_request(MaterializationTransaction& transaction);
    void prepare_materialization(MaterializationTransaction& transaction);
    void enqueue_materialization_transfers(MaterializationTransaction& transaction);
    void record_materialization_transfer_observations(MaterializationTransaction& transaction);
    void publish_materialization_transfers(MaterializationTransaction& transaction);
    void prepare_prefix_forks(MaterializationTransaction& transaction);
    void prepare_consumed_source(MaterializationTransaction& transaction);
    void abort_materialization_transfers(MaterializationTransaction& transaction) noexcept;
    void prepare_pressure_bookkeeping(MaterializationTransaction::PressureWork& work);
    void prepare_pressure_work(MaterializationTransaction::PressureWork& work,
                               runtime::ContextResourceClass resource);
    void publish_pressure_host_releases(MaterializationTransaction::PressureWork& work);
    void publish_pressure_work(MaterializationTransaction::PressureWork& work) noexcept;
    void abort_pressure_work(MaterializationTransaction::PressureWork& work) noexcept;
    // What is enqueued on device.transfer_stream from now on comes after all the compute stream was
    // given. Every batch of copies there begins with it, with its timer or alone: what they read or
    // write over may have work left, a capture, or the zeroed image of a prompt closed as it began,
    // whose slot is free since and somebody else's (#2256).
    void order_transfers() { order_transfers(device.transfer_stream); }

    void order_transfers(cudaStream_t stream);
    void start_context_transfer_timer(runtime::ContextResourceClass resource);
    void stop_context_transfer_timer(runtime::ContextResourceClass resource);
    [[nodiscard]] runtime::ContextTransferObservation context_transfer_observation(
        runtime::ContextResourceClass resource, runtime::ContextTransferDirection direction,
        TransferWork work, std::uint32_t page_count = 0, std::uint64_t state_images = 1) const;

    struct PhysicalReleaseResult {
        runtime::ConsumeStatus status = runtime::ConsumeStatus::InvariantMismatch;
        detail::PhysicalDelta delta;
    };

    [[nodiscard]] PhysicalReleaseResult
    release_materialization_victim(MaterializationTransaction& transaction, std::size_t position);
    void start_sequence(std::uint32_t lane, SequenceState& sequence,
                        MaterializationTransaction& transaction);
    void release_materialization_staging(MaterializationTransaction& transaction) noexcept;
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill_raw(std::uint32_t lane, std::uint32_t chunk,
                        runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::BatchedGeneratedRound
    decode_raw(std::span<const std::uint32_t> lanes, std::span<const runtime::RoundBudget> budgets,
               runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_prefill_raw(std::uint32_t lane, bool terminal, runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::ExecutionTiming resolve_pending_raw(
        std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
        std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> cancelled,
        std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
        runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::ExecutionTiming resolve_speculative_pending(
        std::span<const std::uint32_t> lanes, std::span<const std::uint32_t> accepted_tokens,
        std::span<const std::uint8_t> terminal, std::span<const std::uint8_t> cancelled,
        std::span<const std::optional<std::uint32_t>> prefix_execution_splits,
        runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] bool valid_sequence(SequenceHandle handle) const noexcept;
    [[nodiscard]] bool valid_continuation(const ContinuationHandle& handle) const noexcept;
    [[nodiscard]] bool valid_shared_prefix(const SharedPrefixHandle& handle) const noexcept;
    [[nodiscard]] bool valid_capture_offer(const CaptureOffer& offer) const noexcept;
    [[nodiscard]] bool materialization_pins(std::uint32_t index,
                                            std::uint64_t generation) const noexcept;
    [[nodiscard]] bool valid_pending(const PendingBatch& pending) const noexcept;
    // Per-owner resources are intentionally distinct from global physical occupancy: an aliased
    // allocation contributes only when removing this owner would release it.
    [[nodiscard]] detail::PhysicalResources
    owner_exclusive_resources(const SequenceState& sequence) const;
    [[nodiscard]] detail::PhysicalResources
    owner_exclusive_resources(const SharedPrefixState& shared) const;
    // The images of a sequence's checkpoints among them.
    [[nodiscard]] detail::PhysicalResources
    checkpoint_exclusive_resources(const SequenceState& sequence) const noexcept;
    // What the request of a lane holds: the lane, and what its sequence owns alone. Counted when
    // asked: a page or an image it shares becomes its own whenever the others let go of it, by an
    // eviction, by a checkpoint they drop or by another request's end.
    [[nodiscard]] detail::PhysicalResources lane_resources(std::uint32_t lane) const;
    [[nodiscard]] detail::PhysicalResources physical_occupancy() const noexcept;
    // The checkpoint an admission resumes from; an invalid handle without one.
    [[nodiscard]] StateImageHandle
    resumed_checkpoint(const ResourceCandidateState& admission) const;
    // The checkpoints that move to Host for an admission or a capture (storage/context.cpp; the
    // pool's rule is in storage/state_store.h). One that goes with a consumed source, or that the
    // capture replaces, is not among them. A plan counts them before its pressure ran
    // (`before_pressure`): what that releases is gone when they move.
    [[nodiscard]] std::vector<StateImageHandle>
    movable_checkpoints(const ResourceCandidateState& candidate,
                        bool before_pressure = false) const;
    [[nodiscard]] std::vector<StateImageHandle>
    movable_checkpoints(const detail::CaptureReplacements& replacements) const;
    [[nodiscard]] bool replaced_by_capture(const detail::CaptureReplacements& replacements,
                                           StateImageHandle state) const;
    // checkpoint_has_place's `kept` for a capture of `capturing`: without what it replaces.
    [[nodiscard]] std::uint32_t
    kept_checkpoints(const SequenceState& capturing,
                     const detail::CaptureReplacements& replacements) const;
    // The peak of `plan` with `pressure` applied and with the checkpoints on Host already that move
    // for the Device StateImages it still lacks, `movable` at most; their number.
    [[nodiscard]] std::pair<detail::PhysicalResources, std::uint32_t>
    peak_with_moves(const detail::CheckpointMovePlan& plan, const detail::PhysicalDelta& pressure,
                    std::span<const std::uint32_t> movable) const;
    // What an image holds, on Device and on Host.
    [[nodiscard]] detail::PhysicalResources state_resources(StateImageHandle state) const;
    // The ring pages of images on Device, in their order.
    [[nodiscard]] std::vector<std::uint32_t>
    ring_pages_of(std::span<const StateImageHandle> states) const;
    void plan_checkpoint_moves(detail::PhysicalDemand& demand, detail::CheckpointMovePlan& plan,
                               const detail::PhysicalDelta& pressure = {}) const;
    void end_copies_ahead(); // takes note of those that have completed
    // Move the first `planned` of `states`: start the copies that are not made ahead on
    // device.transfer_stream (whether one runs there now), and publish them. `kept`: the checkpoint
    // whose image the request takes over.
    using CheckpointMove = MaterializationTransaction::CheckpointMove;
    [[nodiscard]] bool begin_checkpoint_moves(std::vector<StateImageHandle> states,
                                              std::uint32_t planned,
                                              std::vector<CheckpointMove>& moves,
                                              PressureTransition& transition);
    void publish_checkpoint_moves(std::vector<CheckpointMove>& moves, StateImageHandle kept = {});
    void abort_checkpoint_moves(std::vector<CheckpointMove>& moves) noexcept;
    // An admission counts the image of a checkpoint that nobody but its source holds.
    void recount_moved_checkpoint(const SequenceState& sequence, const CheckpointMove& move,
                                  detail::PhysicalResources& optional,
                                  detail::PhysicalResources& active) const;
    [[nodiscard]] bool physical_peak_fits(detail::PhysicalResources peak) const noexcept;
    [[nodiscard]] StateImageHandle
    selected_state(const SequenceState& sequence, ReusePath reuse,
                   std::optional<runtime::CheckpointRef> checkpoint) const;
    // Whether the image of `sequence`'s selected private checkpoint holds the hidden of the token
    // before its frontier (see RewriteCheckpoint).
    [[nodiscard]] static bool
    checkpoint_tail_hidden_valid(const SequenceState& sequence,
                                 std::optional<runtime::CheckpointRef> checkpoint);
    // References to `state` that go when an admission consumes `sequence` down to `reuse_base`.
    [[nodiscard]] static std::uint32_t
    consumed_state_references(const SequenceState& sequence, StateImageHandle state,
                              RewriteCheckpointDisposition rewrite_disposition,
                              std::uint32_t reuse_base) noexcept;
    [[nodiscard]] std::uint32_t
    selected_state_consumed_references(const SequenceState& sequence, ReusePath reuse,
                                       RewriteCheckpointDisposition rewrite_disposition,
                                       std::optional<runtime::CheckpointRef> checkpoint,
                                       std::uint32_t reuse_base) const;
    [[nodiscard]] bool
    selected_state_requires_fork(const SequenceState& sequence, ReusePath reuse,
                                 RewriteCheckpointDisposition rewrite_disposition,
                                 std::optional<runtime::CheckpointRef> checkpoint,
                                 std::uint32_t reuse_base) const;
    // Whether an active lane may keep one more optional state on the Device and still leave a
    // Device state slot for every lane (storage/context.cpp).
    [[nodiscard]] bool device_slot_spare_for_optional_state() const noexcept;
    [[nodiscard]] bool can_retain_rewrite_checkpoint(const PreparedPromptData& prompt,
                                                     const RewriteCheckpointSpec& desired,
                                                     const SequenceState& sequence, ReusePath reuse,
                                                     std::uint32_t reuse_base) const;
    [[nodiscard]] std::uint32_t device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                       KVAddressSpaceHandle address,
                                                       std::uint32_t frontier) const;
    [[nodiscard]] std::uint32_t shared_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                       KVAddressSpaceHandle address,
                                                       std::uint32_t frontier) const;
    [[nodiscard]] std::uint32_t shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                                              KVAddressSpaceHandle address,
                                                              std::uint32_t frontier) const;
    [[nodiscard]] bool partial_tail_cow_required(const KVAddressSpaceStore& addresses,
                                                 KVAddressSpaceHandle address,
                                                 std::uint32_t frontier) const;
    [[nodiscard]] std::uint32_t
    missing_shared_device_kv_prefix_pages(const KVAddressSpaceStore& addresses,
                                          KVAddressSpaceHandle address,
                                          std::uint32_t frontier) const;
    [[nodiscard]] std::size_t host_kv_prefix_bytes(const KVAddressSpaceStore& addresses,
                                                   KVAddressSpaceHandle address,
                                                   std::uint32_t frontier) const noexcept;
    [[nodiscard]] qwen3_5::CheckpointSummary
    checkpoint_summary(const SequenceState& sequence, runtime::CheckpointRef checkpoint,
                       StateImageHandle state, runtime::PrefillWork rebuild_work) const;
    [[nodiscard]] qwen3_5::ContinuationSummary
    continuation_summary(const SequenceState& sequence) const;
    void populate_continuation_summary(const SequenceState& sequence,
                                       qwen3_5::ContinuationSummary& summary) const;
    [[nodiscard]] qwen3_5::SharedPrefixSummary
    shared_prefix_summary(const SharedPrefixState& shared) const;
    [[nodiscard]] std::optional<MaterializationSourceProtection>
    materialization_source_protection(const ResourceCandidateState& candidate) const;
    [[nodiscard]] detail::PhysicalResources
    materialization_deficit(const ResourceCandidateState& candidate) const;
    [[nodiscard]] detail::PhysicalResources
    guided_materialization_deficit(const ResourceCandidateState& candidate,
                                   const detail::PhysicalDelta& pressure) const;
    [[nodiscard]] bool
    protected_materialization_page(const MaterializationSourceProtection* protection,
                                   const KVAddressSpaceStore& addresses, std::uint32_t page_offset,
                                   LogicalKVPageHandle page, bool backend) const;
    // The pages and images that the other owners of a pressure target change. A target changes each
    // of them once, so the options of one more owner leave these alone.
    void begin_pressure_changes() const noexcept;
    void add_pressure_changes(const SequenceState* sequence, const SharedPrefixState* shared,
                              const qwen3_5::detail::PressureDecision& decision) const;
    [[nodiscard]] bool pressure_changes(const LogicalKVPageStore& store,
                                        LogicalKVPageHandle page) const;
    [[nodiscard]] bool pressure_changes(StateImageHandle state) const noexcept;
    [[nodiscard]] std::optional<qwen3_5::detail::PressureDecision>
    inspect_pressure_option(const SequenceState& sequence, detail::PhysicalResources deficit,
                            const MaterializationSourceProtection* protection           = nullptr,
                            const qwen3_5::TargetKVRequirement* retained_requirement    = nullptr,
                            std::span<const runtime::CheckpointRef> dropped_checkpoints = {},
                            const qwen3_5::detail::PressureDecision* current = nullptr) const;
    [[nodiscard]] std::vector<qwen3_5::detail::PressureDecision>
    inspect_pressure_successors(const SequenceState& sequence, detail::PhysicalResources residual,
                                const MaterializationSourceProtection* protection,
                                const qwen3_5::detail::PressureDecision* current = nullptr) const;
    // `changes` names state and KV changes only; the answer adds what they free, take and copy.
    [[nodiscard]] qwen3_5::detail::PressureDecision
    inspect_replica_changes(const SequenceState& sequence,
                            qwen3_5::detail::PressureDecision changes) const;
    [[nodiscard]] std::vector<qwen3_5::detail::PressureDecision> inspect_shared_pressure_successors(
        const SharedPrefixState& shared, detail::PhysicalResources residual,
        const MaterializationSourceProtection* protection,
        const qwen3_5::detail::PressureDecision* current = nullptr) const;
    [[nodiscard]] std::optional<qwen3_5::detail::PressureDecision> inspect_shared_pressure_option(
        const SharedPrefixState& shared, detail::PhysicalResources deficit,
        const MaterializationSourceProtection* protection = nullptr,
        const qwen3_5::detail::PressureDecision* current  = nullptr) const;
    [[nodiscard]] std::vector<qwen3_5::detail::PressureDecision> inspect_shared_pressure_options(
        const SharedPrefixState& shared, detail::PhysicalResources deficit,
        const MaterializationSourceProtection* protection = nullptr,
        const qwen3_5::detail::PressureDecision* current  = nullptr) const;
    [[nodiscard]] qwen3_5::detail::PressureDecision
    inspect_eviction_option(const SequenceState& sequence) const;
    [[nodiscard]] qwen3_5::detail::PressureDecision
    inspect_shared_eviction_option(const SharedPrefixState& shared) const;
    [[nodiscard]] std::optional<qwen3_5::detail::PressureDecision>
    inspect_checkpoint_drop_option(const SequenceState& sequence,
                                   std::span<const runtime::CheckpointRef> checkpoints) const;
    [[nodiscard]] bool
    pressure_decision_valid(const SequenceState& sequence,
                            const qwen3_5::detail::PressureDecision& decision,
                            const MaterializationSourceProtection* protection) const;
    [[nodiscard]] bool
    shared_pressure_decision_valid(const SharedPrefixState& shared,
                                   const qwen3_5::detail::PressureDecision& decision,
                                   const MaterializationSourceProtection* protection) const;
    [[nodiscard]] std::vector<runtime::ContextTransferRequirement>
    checkpoint_restore_requirements(const SequenceKVBundle& kv,
                                    const qwen3_5::TargetKVRequirement& requirement,
                                    StateImageHandle state) const;
    [[nodiscard]] bool pressure_checkpoint_recovery_impacts(
        const ResourceCandidateState& candidate,
        std::span<const ContinuationHandle* const> private_owners,
        std::span<const qwen3_5::detail::PressureDecision* const> private_decisions,
        std::span<const runtime::PlanningOwnerId> private_owner_ids,
        std::span<const SharedPrefixHandle* const> shared_owners,
        std::span<const qwen3_5::detail::PressureDecision* const> shared_decisions,
        std::span<const runtime::PlanningOwnerId> shared_owner_ids,
        std::vector<qwen3_5::detail::PressureCheckpointRecoveryProjection>& output,
        std::vector<runtime::CheckpointRecoveryAlternativeWork>& alternatives,
        PressureRecoveryScratch& scratch, std::uint64_t& projection_work) const;
    void publish_checkpoint_drop(SequenceState& sequence, runtime::CheckpointRef checkpoint);
    [[nodiscard]] PrefillProgress wrap_prefill(std::uint32_t lane, runtime::PrefillStepResult step);
    [[nodiscard]] PendingBatch wrap_pending(std::span<const std::uint32_t> lanes,
                                            const runtime::BatchedGeneratedRound& round);
    void invalidate_lane(std::uint32_t lane) noexcept;
    [[nodiscard]] SequenceState& active_sequence(std::uint32_t lane);
    [[nodiscard]] const SequenceState& active_sequence(std::uint32_t lane) const;
    [[nodiscard]] bool can_release_continuation_slot_strict(std::uint32_t index) const;
    void release_continuation_slot_strict(std::uint32_t index) noexcept;
    void release_continuation_slot_best_effort(std::uint32_t index) noexcept;
    void retire_continuation_slot(std::uint32_t index) noexcept;
    void clear_execution_failure_lanes(std::span<const std::uint32_t> lanes) noexcept;
    [[nodiscard]] bool can_clear_lane_strict(const SequenceState& sequence) const;
    [[nodiscard]] bool clear_lane_strict(SequenceState& sequence, RequestControl& request) noexcept;
    void clear_lane_best_effort(SequenceState& sequence, RequestControl& request) noexcept;
    void ordered_reset(SequenceState& sequence);
    // The slots of the sequence's state, the linear part maybe before its last round's fold.
    [[nodiscard]] StateImageSelectors state_slots(const SequenceState& sequence) const;
    // Those a call reads the state from and writes it to: the source is whole, what the last round
    // left of its fold is launched first.
    [[nodiscard]] StateImageSelectors state_selectors(const SequenceState& sequence);
    // For a speculative round, whose calls fold that themselves (folds_launched).
    [[nodiscard]] StateImageSelectors round_state_selectors(const SequenceState& sequence);
    // The state becomes an image that is read only and copied on other streams.
    void freeze_state(StateImageHandle state, std::uint32_t frontier);
    [[nodiscard]] detail::PhysicalResources
    sequence_exclusive_state_resources(const SequenceState& sequence) const;
    [[nodiscard]] std::uint32_t owned_checkpoint_references(const SequenceState& sequence,
                                                            StateImageHandle state) const noexcept;
    // The StateImage of a checkpoint of the sequence; none where it has no such checkpoint.
    [[nodiscard]] static std::optional<StateImageHandle>
    checkpoint_state(const SequenceState& sequence, runtime::CheckpointRef checkpoint);
    [[nodiscard]] bool state_exclusive_to_sequence(const SequenceState& sequence,
                                                   StateImageHandle state) const noexcept;
    [[nodiscard]] bool compose_pressure_candidate(
        ResourceCandidateState& candidate,
        std::span<const ContinuationHandle* const> pressure_owners,
        std::span<const runtime::PlanningOwnerId> pressure_owner_ids,
        std::span<const qwen3_5::detail::PressureDecision* const> pressure_options,
        std::span<const SharedPrefixHandle* const> shared_pressure_owners,
        std::span<const runtime::PlanningOwnerId> shared_pressure_owner_ids,
        std::span<const qwen3_5::detail::PressureDecision* const> shared_pressure_options);
    [[nodiscard]] std::optional<detail::PressureTargetProjection> evaluate_pressure_target(
        const MaterializationSourceProtection* protection,
        std::span<const ContinuationHandle* const> pressure_owners,
        std::span<const qwen3_5::detail::PressureDecision> pressure_options,
        std::span<const SharedPrefixHandle* const> shared_pressure_owners,
        std::span<const qwen3_5::detail::PressureDecision> shared_pressure_options,
        std::vector<HostKVPageReplicaRelease>* released_host_pages) const;
    void refresh_state_views(SequenceState& sequence);
    // `kv_pages`: what the images' rings are for (RequestBasePlanImpl::ring_page_entitlement).
    void reserve_state_entitlement(SequenceState& sequence, std::uint32_t slots,
                                   std::uint32_t kv_pages);
    void settle_state_fork(SequenceState& sequence);
    [[nodiscard]] detail::PhysicalResources
    release_checkpoint_reference(StateImageHandle checkpoint) noexcept;
    // Whether the prefix could be released if no running sequence held it in use.
    [[nodiscard]] bool can_release_unused_prefix(std::uint32_t index,
                                                 SharedPrefixSlotRole expected_role) const;
    // Whether an owner of these states and pages gives way for `lacking` (gives_way).
    [[nodiscard]] bool owner_gives_way(const SequenceKVBundle& kv,
                                       std::span<const StateImageHandle> states,
                                       const qwen3_5::DeviceKVPages& lacking) const;
    [[nodiscard]] bool can_release_shared_prefix_state(std::uint32_t index,
                                                       SharedPrefixSlotRole expected_role) const;
    [[nodiscard]] detail::PhysicalResources
    release_shared_prefix_state_strict(std::uint32_t index,
                                       SharedPrefixSlotRole expected_role) noexcept;
    [[nodiscard]] detail::PhysicalResources
    install_private_capture(SequenceState& sequence, const CaptureGroup& group,
                            StateImageHandle checkpoint,
                            std::optional<runtime::CheckpointRef> replacement);
    void prepare_active_capture(ActiveCaptureTransaction& transaction);
    void enqueue_active_capture_transfers(ActiveCaptureTransaction& transaction);
    void abort_active_capture(ActiveCaptureTransaction& transaction) noexcept;
    [[nodiscard]] ActiveCaptureResult publish_active_capture(ActiveCaptureTransaction& transaction);
    void release_active_shared_references_strict(SequenceState& sequence) noexcept;
    void release_active_shared_references(SequenceState& sequence) noexcept;
    void release_active_sequence_state_strict(SequenceState& sequence) noexcept;
    void release_sequence_state_strict(SequenceState& sequence) noexcept;
    void release_sequence_state(SequenceState& sequence) noexcept;
    void prepare_graphs(const RoundTrial& trial);
    void install_sampling(SequenceState& sequence, RequestControl& request,
                          const ops::SamplingConfig& config, std::span<const LogitBias> logit_bias,
                          std::uint32_t answered_tokens, const RequestSpeculationPlan& speculation);
    void set_device_i32(Tensor& tensor, std::int32_t value);
    void copy_tail(SequenceState& sequence, const Tensor& source);
    [[nodiscard]] bool stands_finite(const SequenceState& sequence);
    void copy_round_token();
    void
    commit_generated_prefix_identity(SequenceState& sequence, std::uint32_t base_ledger_frontier,
                                     std::span<const TokenId> accepted_tokens,
                                     std::optional<std::uint32_t> prefix_execution_split_after);
    [[nodiscard]] runtime::ExecutionTiming
    resolve_non_speculative_pending(SequenceState& sequence, RequestControl& request,
                                    std::uint32_t accepted_tokens, bool terminal,
                                    std::optional<std::uint32_t> prefix_execution_split_after,
                                    runtime::ExecutionTiming* failed_timing);
    [[nodiscard]] runtime::PrefillStepResult
    advance_prefill(SequenceState& sequence, RequestControl& request, std::uint32_t chunk,
                    runtime::ExecutionTiming* failed_timing);
    void append_ahead_context(const SequenceState& sequence,
                              const RequestControl::Prefill::Ahead& ahead, std::uint32_t begin,
                              std::uint32_t end);
    void enqueue_dflash_context_append(std::span<const std::uint32_t> lanes,
                                       std::span<const std::uint32_t> starts,
                                       std::span<const std::uint32_t> counts);
    void validate_licensed_tokens(std::span<const TokenId> tokens) const;
    // Whether every token is inside the public domain; one outside it is replaced with 0 (the row
    // faults: its request ends, the Engine and the other rows go on).
    [[nodiscard]] bool license_tokens(std::span<TokenId> tokens) const noexcept;
    void mark_workspace_usage(std::size_t phase_bytes) noexcept;
    // One launch of a decode step: its rows (positions in the step's membership, which the
    // step's token masks and published tokens use), their lanes and budgets. A launch row is the
    // index into the launch's frames and egress.
    struct LaunchRows {
        std::array<std::uint32_t, kMaximumConcurrency> lanes{};
        std::array<runtime::RoundBudget, kMaximumConcurrency> budgets{};
        std::array<std::uint32_t, kMaximumConcurrency> rows{};
        std::size_t size = 0;

        void add(std::uint32_t lane, const runtime::RoundBudget& budget, std::uint32_t row) {
            lanes[size]   = lane;
            budgets[size] = budget;
            rows[size]    = row;
            ++size;
        }
    };
    // Runs up to `steps` ordinary steps (fewer where a row's budget, the capacity, the graph
    // profile or the uncommitted-row limit ends them sooner) and returns how many it ran.
    [[nodiscard]] std::uint32_t launch_ordinary(const LaunchRows& part, runtime::MaskedUnit& masks,
                                                std::uint32_t steps);
    // `bound`: the step's load bound on a row's drafts (SpeculativeOptions::load).
    // `masks_first`: the rows' masks are filled and released before the round is submitted.
    // The rows' calls are launched, with the folds their states owed.
    void folds_launched(const LaunchRows& part);
    void launch_mtp(const LaunchRows& part, runtime::MaskedUnit& masks, std::uint32_t bound,
                    bool masks_first);
    void launch_dflash(const LaunchRows& part, runtime::MaskedUnit& masks, std::uint32_t bound);
    // Stages the engram rows of a launch whose row `row` (of part.size) feeds `fed` (its anchor,
    // then its drafts; `width` columns a row, column j + width * row) after its ledger.
    void stage_engram(const LaunchRows& part, std::uint32_t width,
                      const std::function<std::int32_t(std::size_t row, std::uint32_t j)>& fed);
    // The load bound of a decode step of `rows` rows: the drafts a row verifies at most (0: plain
    // decode; no bound: the largest value).
    [[nodiscard]] std::uint32_t load_bound(std::size_t rows) const noexcept;
    // The DFlash drafter's width in a launch of `rows` rows (dflash_draft_width).
    [[nodiscard]] DFlashDraftWidth speculation_draft_width(std::size_t rows) const noexcept;
    void fill_launch_masks(const LaunchRows& part, bool mtp_drafts, runtime::MaskedUnit& masks);
    // Waits for the round's DFlash drafts on the host, then masks each constrained row over them.
    void fill_dflash_draft_masks(const LaunchRows& part, runtime::MaskedUnit& masks);
    // Lets the round in flight take its rows' DFlashDecodeEgress::dictated.
    void release_dictated_drafts() noexcept;
    // This round's constrained DFlash rows draft, and the epoch its drafts carry.
    bool dflash_masks_follow_drafts  = false;
    std::uint32_t dflash_round_epoch = 0;
    // The smallest launch window of at least `drafts`.
    [[nodiscard]] std::size_t launch_window_for(std::uint32_t drafts, std::uint32_t batch) const;
    // The target features of `lane` that its DFlash drafter's context still lacks.
    [[nodiscard]] std::uint32_t pending_features_of(std::uint32_t lane) const;
    // Appends the features of the rows that have more than `width` of them, each by a launch of its
    // own, and waits for it.
    void append_past(const LaunchRows& part, std::uint32_t width);
    // A constrained MTP row's chain of `drafts` drafts at most, its drafter's and its copy's with
    // what the constraint dictates: the row's copy from here on (RequestControl::dictated), where
    // the constraint adds anything.
    void dictate_chain(std::uint32_t lane, std::size_t unit_row, const runtime::MaskedUnit& masks,
                       std::uint32_t drafts);
    // Looks up the copy each row of a speculative launch in `window` may verify
    // (RequestControl::copy) and says which window the launch takes for them: that one or a copy
    // window.
    [[nodiscard]] std::size_t find_copies(const LaunchRows& part, const runtime::MaskedUnit& masks,
                                          std::size_t window, std::uint32_t bound);
    // The depth a row asks of its speculative launch: its own under the step's load bound, 0 once
    // its drafting stopped.
    [[nodiscard]] std::uint32_t launch_depth(std::uint32_t lane, std::uint32_t bound) const;

    // How an MTP launch of `rows` rows in `window` drafts: the most drafts, and the least chance a
    // chain goes on at (0: every chain is as deep as that).
    struct Drafting {
        std::uint32_t depth = 0;
        float floor         = 0.0F;
    };

    [[nodiscard]] Drafting drafting_of(const LaunchWindow& window, std::size_t rows) const;
    void collect_ordinary(const LaunchRows& part, double seconds, std::uint32_t steps);
    void collect_speculative(const LaunchRows& part, double seconds);
    // Into round_logprobs, `width` records a step row: those of the tokens that a speculative
    // launch's rows licensed, for the rows that asked, from the logits its verify left.
    void read_speculative_logprobs(const LaunchRows& part, std::size_t width);
    [[nodiscard]] runtime::BatchedGeneratedRound
    publish_step(std::size_t rows, const LaunchRows& speculative, const LaunchRows& plain,
                 std::uint32_t ordinary_steps, runtime::ExecutionTiming timing);
    void resize_sequence_kv_entitlement(SequenceState& sequence, std::uint32_t text_pages,
                                        std::uint32_t backend_pages);
    void bind_sequence_kv(SequenceState& sequence);
    // Uploads the active sequence's Text and backend KV execution rows into the prefill control
    // scalars.
    void publish_kv_rows(const SequenceState& sequence);
    void unbind_sequence_kv(SequenceState& sequence) noexcept;
    void ensure_sequence_kv_mapped(SequenceState& sequence, std::uint32_t main_tokens,
                                   std::uint32_t backend_tokens = 0);

    // The places of the Main KV that the pages a sequence may map hold.
    [[nodiscard]] std::uint32_t entitled_places(const SequenceState& sequence) const {
        return text_kv_addresses->entitlement(sequence.kv->text) *
               static_cast<std::uint32_t>(kPagedKVPageSize);
    }
    // KV lease growth (kv_lease_window != 0) before an active sequence maps past its entitlement:
    // a full window first, then two page groups, then one; a sequence its pools cannot extend settles
    // (RequestControl::lease_settled).
    void ensure_sequence_kv_lease(SequenceState& sequence, std::uint32_t main_tokens,
                                  std::uint32_t backend_tokens);
    // Pages an entitlement keeps beyond the frontier it covers: one round may map a whole draft
    // window (twice, with the backend's own lookahead) past the frontier the last check saw.
    [[nodiscard]] std::uint32_t kv_lease_cushion_pages() const noexcept {
        const auto page = static_cast<std::uint32_t>(kPagedKVPageSize);
        return (2U * draft_window + 2U + page - 1U) / page + 1U;
    }

    // The same of the sliding rings where the images share a pool of their pages: no backend runs
    // ahead there, so what two rounds may write past a frontier.
    [[nodiscard]] std::uint32_t ring_lease_pages(std::uint32_t tokens) const noexcept {
        return paged_kv_pages(tokens) +
               paged_kv_pages(static_cast<std::uint32_t>(2U * draft_window + 2U));
    }
    void trim_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                          std::uint32_t backend_tokens = 0);
    void release_sequence_growth_entitlement(SequenceState& sequence) noexcept;
    void release_active_sequence_kv_strict(SequenceState& sequence) noexcept;
    void release_sequence_kv_strict(SequenceState& sequence) noexcept;
    void release_sequence_kv(SequenceState& sequence) noexcept;
    void commit_sequence_kv(SequenceState& sequence, std::uint32_t main_tokens,
                            std::uint32_t backend_tokens = 0);
    [[nodiscard]] qwen3_5::PagedKVCache* backend_kv_cache() noexcept;
    [[nodiscard]] const qwen3_5::PagedKVCache* backend_kv_cache() const noexcept;
    // The backend KV frontier that goes with a main frontier, in the backend KV store: 0 when the
    // Program keeps no backend KV (Gemma 4's assistant drafts from the target's KV). The drafter's
    // logical frontier (mtp_kv_valid) is kept apart from it.
    [[nodiscard]] std::uint32_t backend_kv_frontier(std::uint32_t main_frontier) const noexcept;
    [[nodiscard]] std::uint32_t backend_kv_valid(const SequenceState& sequence) const noexcept;
    [[nodiscard]] qwen3_5::PagedKVCacheView text_kv_view(const SequenceState& sequence) const;
    [[nodiscard]] qwen3_5::PagedKVCacheView mtp_kv_view(const SequenceState& sequence) const;
};

} // namespace ninferno::models::qwen3_5::detail

namespace ninferno::models::qwen3_5::detail {

struct PressurePlanningSessionImpl {
    using Core                         = ProgramImpl;
    using AdmissionCandidate           = qwen3_5::AdmissionCandidate;
    using CapturePressureCandidate     = qwen3_5::CapturePressureCandidate;
    using AdmissionCandidateImpl       = qwen3_5::detail::AdmissionCandidateImpl;
    using CapturePressureCandidateImpl = qwen3_5::detail::CapturePressureCandidateImpl;
    using CandidateState               = qwen3_5::detail::ResourceCandidateState;
    using ContinuationHandle           = qwen3_5::ContinuationHandle;
    using SharedPrefixHandle           = qwen3_5::SharedPrefixHandle;

    struct Owner {
        const ContinuationHandle* private_handle = nullptr;
        const SharedPrefixHandle* shared_handle  = nullptr;
        runtime::PlanningOwnerId id;
        bool shared = false;
    };

    // What several of the owners hold and nothing else does. It comes free when the last of them
    // lets go, which no owner's own effect counts.
    struct JointHolding {
        struct Holder {
            std::uint32_t owner_index = 0;
            std::optional<runtime::CheckpointRef> checkpoint; // of an image; null: a KV page
        };

        std::vector<Holder> holders;
        detail::PhysicalResources held;
    };

    struct PhysicalCandidateBinding {
        const CandidateState* state                 = nullptr;
        const AdmissionCandidateImpl* admission     = nullptr;
        const CapturePressureCandidateImpl* capture = nullptr;
    };

    struct TargetNode {
        std::uint32_t candidate_index      = 0;
        std::uint32_t victim_choice_offset = 0;
        std::uint32_t victim_choice_count  = 0;
        std::optional<detail::PhysicalResources> assessed_residual;
        std::uint32_t next_expansion_owner = 0;
        std::uint32_t stable_ordinal       = 0;
        bool root_maximal                  = false;
    };

    struct CandidateVictimOptions {
        std::uint32_t owner_index = 0;
        std::vector<PressureDecision> decisions;
        std::uint16_t eviction_choice = 0;
    };

    struct CandidateOptions {
        std::vector<CandidateVictimOptions> victims;
        bool populated = false;
    };

    struct PreparedOwnerDecision {
        std::uint32_t candidate_index = 0;
        std::uint32_t victim_index    = 0;
        std::uint16_t choice          = 0;
        PressureDecision decision;
    };

    struct AssessmentSlot {
        std::vector<runtime::PressureOwnerOutcome> owner_outcomes;
        std::vector<runtime::PressureCheckpointRecoveryImpact> checkpoint_impacts;
        std::vector<runtime::CheckpointRecoveryAlternativeWork> recovery_alternatives;
        std::uint32_t generation = 1;
        bool leased              = false;
    };

    struct ConstructionOption {
        std::size_t victim = 0;
        PressureDecision decision;
        bool identity = false;
    };

    // Of each kind of resource, in the order of guidance_choices' residual, the most that evicting
    // one more owner would free beyond the choices made.
    using Relief = std::array<std::uint64_t, 6>;

    struct ConstructionSlot {
        std::vector<std::uint16_t> choices;
        std::vector<ConstructionOption> options;
        std::size_t next_owner        = 0;
        std::size_t next_option       = 0;
        std::uint32_t candidate_index = 0;
        std::uint32_t generation      = 0;
        std::uint32_t scan_generation = 1;
        detail::PhysicalResources residual; // of `choices`, as `relief` is
        Relief relief{};
        bool restore = false;
        bool leased  = false;
    };

    PressurePlanningSessionImpl(
        Core& owner, std::span<const PhysicalCandidateBinding> physical_candidates,
        std::span<const runtime::PlanningCandidateId> admission_candidate_ids,
        std::span<const ContinuationHandle* const> private_owners,
        std::span<const runtime::PlanningOwnerId> private_owner_ids,
        std::span<const SharedPrefixHandle* const> shared_owners,
        std::span<const runtime::PlanningOwnerId> shared_owner_ids);
    ~PressurePlanningSessionImpl() noexcept;

    [[nodiscard]] qwen3_5::PressureTargetHandle
    identity_target(runtime::PlanningCandidateId candidate) const;
    [[nodiscard]] qwen3_5::PressureTargetHandle
    root_maximal_target(runtime::PlanningCandidateId root_candidate);
    [[nodiscard]] qwen3_5::PressureTargetHandle
    maximal_target(runtime::PlanningCandidateId candidate);
    [[nodiscard]] qwen3_5::PressureConstructionCursor
    begin_construction(qwen3_5::PressureTargetHandle target, bool restore = false);
    [[nodiscard]] runtime::PressureConstructionStep
    next_construction_option(qwen3_5::PressureConstructionCursor& cursor);
    void choose_construction(qwen3_5::PressureConstructionCursor& cursor,
                             runtime::PressureConstructionOptionId option);
    [[nodiscard]] std::optional<qwen3_5::PressureTargetHandle>
    construction_target(const qwen3_5::PressureConstructionCursor& cursor);
    [[nodiscard]] ConstructionSlot&
    construction_slot(const qwen3_5::PressureConstructionCursor& cursor);
    static void release_construction(const void*, std::uint32_t, std::uint32_t) noexcept;
    [[nodiscard]] runtime::PressureTargetGuidance
    guidance_choices(std::uint32_t candidate_index, std::span<const std::uint16_t> choices,
                     const Relief& relief, std::uint32_t ordinal,
                     std::optional<std::size_t> override_owner = std::nullopt,
                     const PressureDecision* override_decision = nullptr);
    [[nodiscard]] Relief additional_relief(std::uint32_t candidate_index,
                                           std::span<const std::uint16_t> choices) const;
    [[nodiscard]] detail::PhysicalResources
    construction_residual(std::uint32_t candidate_index,
                          std::span<const std::uint16_t> choices) const;
    [[nodiscard]] runtime::PressureTargetGuidance guidance(qwen3_5::PressureTargetHandle target);
    [[nodiscard]] qwen3_5::AssessedPressureTarget assess(qwen3_5::PressureTargetHandle target);
    [[nodiscard]] qwen3_5::PreparedPressureExpansion
    prepare_expansion(qwen3_5::PressureTargetHandle parent,
                      std::uint32_t maximum_owners = std::numeric_limits<std::uint32_t>::max());
    [[nodiscard]] qwen3_5::PressureExpansionView
    commit_expansion(qwen3_5::PreparedPressureExpansion&& prepared);
    void discard_expansion(qwen3_5::PreparedPressureExpansion&& prepared) noexcept;
    [[nodiscard]] runtime::PrefillWork
    shared_capture_split_prefill_work(const qwen3_5::AssessedPressureTarget& assessed,
                                      const PreparedPromptData& prompt,
                                      std::span<const std::uint32_t> frontiers) const;
    [[nodiscard]] std::optional<AdmissionCandidate> seal(qwen3_5::AssessedPressureTarget&& assessed,
                                                         const PreparedPromptData& prompt,
                                                         runtime::FinalScheduleIntent intent);
    [[nodiscard]] std::optional<CapturePressureCandidate>
    seal_capture(qwen3_5::AssessedPressureTarget&& assessed);

    [[nodiscard]] bool valid(qwen3_5::PressureTargetHandle target) const noexcept;
    [[nodiscard]] std::uint32_t candidate_index(runtime::PlanningCandidateId candidate) const;
    [[nodiscard]] std::span<const std::uint16_t> victim_choices(const TargetNode& target) const;
    [[nodiscard]] TargetNode* find_target(std::uint32_t candidate_index,
                                          std::span<const std::uint16_t> choices) noexcept;
    [[nodiscard]] const TargetNode*
    find_target(std::uint32_t candidate_index,
                std::span<const std::uint16_t> choices) const noexcept;
    [[nodiscard]] std::uint32_t intern_target(std::uint32_t candidate_index,
                                              std::span<const std::uint16_t> choices,
                                              bool root_maximal = false);
    void index_target(std::uint32_t target_index);
    void populate_options(std::uint32_t candidate_index);
    void find_joint_pages();
    void find_joint_images();
    // By owner index, null for an owner the target leaves alone.
    [[nodiscard]] detail::PhysicalResources
    joint_release(std::span<const PressureDecision* const> decisions) const;
    // What the owner `victim` offers beside the choices of the others.
    [[nodiscard]] std::vector<PressureDecision>
    pressure_successors(const CandidateOptions& options, std::size_t victim,
                        std::span<const std::uint16_t> choices,
                        const detail::PhysicalResources& residual,
                        const Core::MaterializationSourceProtection& protection,
                        const PressureDecision* current) const;
    [[nodiscard]] const SequenceState* private_state(const Owner& owner) const;
    [[nodiscard]] const SharedPrefixState* shared_state(const Owner& owner) const;
    [[nodiscard]] std::uint32_t acquire_assessment_slot();
    static void release_assessment_slot(const void* owner, std::uint32_t slot,
                                        std::uint32_t generation) noexcept;

    Core* program = nullptr;
    runtime::ProgramResourceRevision resource_revision;
    std::uint32_t generation         = 1;
    std::uint32_t scratch_generation = 1;
    std::vector<PhysicalCandidateBinding> candidates;
    std::vector<runtime::PlanningCandidateId> candidate_ids;
    std::unique_ptr<const CapturePressureCandidateImpl> own_capture; // the one of a capture session
    std::vector<Owner> owners;
    std::vector<JointHolding> joint_holdings;
    std::vector<CandidateOptions> candidate_options;
    std::vector<TargetNode> targets;
    std::vector<std::uint16_t> target_choice_arena;
    std::vector<std::uint16_t> choice_scratch;
    std::vector<std::uint32_t> target_hash_table;
    std::vector<TargetNode> expansion_scratch;
    std::vector<PreparedOwnerDecision> prepared_owner_decisions;
    std::vector<qwen3_5::PressureTargetHandle> committed_children;
    std::vector<const ContinuationHandle*> selected_private_owners;
    std::vector<runtime::PlanningOwnerId> selected_private_owner_ids;
    std::vector<const PressureDecision*> selected_private_decisions;
    std::vector<const SharedPrefixHandle*> selected_shared_owners;
    std::vector<runtime::PlanningOwnerId> selected_shared_owner_ids;
    std::vector<const PressureDecision*> selected_shared_decisions;
    std::vector<const ContinuationHandle*> recovery_private_owners;
    std::vector<const PressureDecision*> recovery_private_decisions;
    std::vector<runtime::PlanningOwnerId> recovery_private_owner_ids;
    std::vector<const SharedPrefixHandle*> recovery_shared_owners;
    std::vector<const PressureDecision*> recovery_shared_decisions;
    std::vector<runtime::PlanningOwnerId> recovery_shared_owner_ids;
    std::vector<const PressureDecision*> projected_owner_decisions;
    std::vector<runtime::PressureOwnerOutcome> assessment_outcomes;
    std::vector<PressureCheckpointRecoveryProjection> assessment_impact_projections;
    std::vector<runtime::CheckpointRecoveryAlternativeWork> assessment_recovery_alternatives;
    Core::PressureRecoveryScratch recovery_scratch;
    mutable std::vector<const PressureDecision*> guided_decisions; // by owner index
    std::vector<runtime::PressureOwnerOutcome> guidance_outcomes;
    std::vector<runtime::PressureCheckpointLoss> guidance_checkpoint_losses;
    std::vector<runtime::PressureOwnerRecoveryGuidance> guidance_recovery;
    std::array<ConstructionSlot, 4> construction_slots;
    std::uint32_t construction_generation = 0;
    std::array<AssessmentSlot, 2> assessment_slots;
    std::uint32_t prepared_new_count = 0;
    std::uint32_t prepared_owner_end = 0;
    std::size_t scratch_choice_mark  = 0;
    bool scratch_live                = false;
};



} // namespace ninferno::models::qwen3_5::detail
