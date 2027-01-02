#include "runtime/engine/context_cache/resource_manager.h"
#include "core/fnv.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <map>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <map>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace {

using ninferno::PrefixReusePath;
using ninferno::RuntimeStats;
using ninferno::runtime::CancellationFlagView;
using ninferno::runtime::CheckpointKind;
using ninferno::runtime::CheckpointRecoveryAlternativeWork;
using ninferno::runtime::CheckpointRef;
using ninferno::runtime::CheckpointScope;
using ninferno::runtime::CommitDisposition;
using ninferno::runtime::ConsumeStatus;
using ninferno::runtime::ContextOperationCounts;
using ninferno::runtime::ContextTransactionInProgress;
using ninferno::runtime::ContextTransactionReserveStatus;
using ninferno::runtime::ContextTransactionStatus;
using ninferno::runtime::ContextTransferObservation;
using ninferno::runtime::ContextTransferRequirement;
using ninferno::runtime::FinishDisposition;
using ninferno::runtime::kPaceUnit;
using ninferno::runtime::LaneId;
using ninferno::runtime::MaterializationMachineWork;
using ninferno::runtime::PrefillWork;
using ninferno::runtime::PlanningCandidateId;
using ninferno::runtime::PlanningOwnerId;
using ninferno::runtime::PrivateSourceMode;
using ninferno::runtime::ProgramResourceRevision;
using ninferno::runtime::Readiness;
using ninferno::runtime::RequestPlanSummary;
using ninferno::runtime::RetentionClass;
using ninferno::runtime::VictimDisposition;

int failures = 0;

void require(bool condition, const char* message) {
    if (!condition) { throw std::runtime_error(message); }
}

template <class Test>
void run_test(const char* name, Test&& test) {
    try {
        test();
    } catch (const std::exception& error) {
        ++failures;
        std::cerr << "FAIL " << name << ": " << error.what() << '\n';
    }
}

// 100 ns a token, for sums that are easy to read; `scale` 1000 as on a card, and more where few
// tokens stand for many: a search does no more than there is to win.
ninferno::runtime::ContextMachineCostModel test_cost_model(std::uint64_t scale = 1) {
    ninferno::runtime::ContextMachineCostModel model;
    for (auto& transfer : model.transfer) {
        transfer.batch_ns        = 0;
        transfer.operation_ns    = 0;
        transfer.ns_per_byte_q32 = ninferno::runtime::kContextCostQ32One;
    }
    model.prefill.token_ns_q32          = scale * 100ULL * ninferno::runtime::kContextCostQ32One;
    model.prefill.attention_pair_ns_q32 = ninferno::runtime::kContextCostQ32One;
    model.prefill.vision_item_ns        = 1;
    model.prefill.vision_patch_ns_q32   = ninferno::runtime::kContextCostQ32One;
    return model;
}

void set_fake_machine_costs(MaterializationMachineWork& work, std::uint64_t optimistic_ns,
                            std::uint64_t immediate_ns) {
    work.optimistic_candidate_transfers                  = {};
    work.candidate_transfers                             = {};
    work.pressure_transfers                              = {};
    work.remaining_prefill_work                          = {};
    work.optimistic_candidate_transfers[2].payload_bytes = optimistic_ns;
    work.candidate_transfers[2].payload_bytes            = immediate_ns;
}

CheckpointRecoveryAlternativeWork fake_recovery_work(std::uint64_t ns) {
    CheckpointRecoveryAlternativeWork work;
    work.prefill.attention_pairs = ns;
    return work;
}

struct FakePreparedPrompt {
    std::uint32_t content_key = 0;
};

struct FakeCacheSessionKey {
    std::uint32_t value = 0;

    [[nodiscard]] std::string_view view() const noexcept {
        return {reinterpret_cast<const char*>(&value), sizeof(value)};
    }

    friend bool operator==(FakeCacheSessionKey, FakeCacheSessionKey) = default;
};

struct FakeShortlistKey {
    std::uint32_t digest   = 0;
    std::uint32_t frontier = 0;

    friend bool operator==(FakeShortlistKey, FakeShortlistKey) = default;
};

struct FakeRequiredKV {
    std::uint32_t main_pages    = 1;
    std::uint32_t backend_pages = 0;

    friend bool operator==(FakeRequiredKV, FakeRequiredKV) = default;
};

struct FakeCheckpointSummary {
    CheckpointRef ref;
    CheckpointScope scope = CheckpointScope::Private;
    FakeShortlistKey shortlist_key;
    FakeRequiredKV required_kv;
    PrefillWork rebuild_work;

    friend bool operator==(const FakeCheckpointSummary&, const FakeCheckpointSummary&) = default;
};

struct FakeContinuationSummary {
    std::optional<FakeCheckpointSummary> endpoint;
    std::optional<FakeCheckpointSummary> rewrite;
    std::vector<FakeCheckpointSummary> long_anchors;
    std::uint32_t active_references = 0;
};

struct FakeSharedPrefixSummary {
    FakeCheckpointSummary checkpoint;
    std::uint32_t active_references = 0;

    friend bool operator==(const FakeSharedPrefixSummary&,
                           const FakeSharedPrefixSummary&) = default;
};

FakeCheckpointSummary endpoint(std::uint32_t digest, std::uint32_t frontier) {
    return FakeCheckpointSummary{
        .ref           = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                       .frontier = frontier,
                                       .ordinal  = 0},
        .scope         = CheckpointScope::Private,
        .shortlist_key = FakeShortlistKey{.digest = digest, .frontier = frontier},
        .required_kv   = FakeRequiredKV{.main_pages = 1, .backend_pages = 0},
        .rebuild_work  = PrefillWork{.tokens = frontier},
    };
}

FakeCheckpointSummary rewrite_checkpoint(std::uint32_t digest, std::uint32_t frontier) {
    return FakeCheckpointSummary{
        .ref =
            CheckpointRef{.kind = CheckpointKind::TurnClosure, .frontier = frontier, .ordinal = 0},
        .scope         = CheckpointScope::Private,
        .shortlist_key = FakeShortlistKey{.digest = digest, .frontier = frontier},
        .required_kv   = FakeRequiredKV{.main_pages = 1, .backend_pages = 0},
        .rebuild_work  = PrefillWork{.tokens = frontier},
    };
}

FakeCheckpointSummary long_anchor(std::uint32_t digest, std::uint32_t frontier,
                                  std::uint32_t ordinal) {
    return FakeCheckpointSummary{
        .ref           = CheckpointRef{.kind     = CheckpointKind::LongAnchor,
                                       .frontier = frontier,
                                       .ordinal  = ordinal},
        .scope         = CheckpointScope::Private,
        .shortlist_key = FakeShortlistKey{.digest = digest, .frontier = frontier},
        .required_kv   = FakeRequiredKV{.main_pages = 1, .backend_pages = 0},
        .rebuild_work  = PrefillWork{.tokens = frontier},
    };
}

FakeCheckpointSummary shared_checkpoint(std::uint32_t digest, std::uint32_t frontier) {
    return FakeCheckpointSummary{
        .ref           = CheckpointRef{.kind     = CheckpointKind::SharedStablePrefix,
                                       .frontier = frontier,
                                       .ordinal  = 0},
        .scope         = CheckpointScope::Shared,
        .shortlist_key = FakeShortlistKey{.digest = digest, .frontier = frontier},
        .required_kv   = FakeRequiredKV{.main_pages = 1, .backend_pages = 0},
        .rebuild_work  = PrefillWork{.tokens = frontier},
    };
}

struct FakeContextCache {
    struct Opportunity {
        ninferno::PromptCacheMarkerKind kind = ninferno::PromptCacheMarkerKind::SharedStablePrefix;
        ninferno::SharedCandidateEvidence evidence =
            ninferno::SharedCandidateEvidence::ExplicitBoundary;
        std::uint32_t frontier = 0;
    };

    std::optional<FakeCacheSessionKey> session_key;
    RetentionClass retention  = RetentionClass::RecentPrivate;
    bool update_session_index = true;
    bool kept                 = false;
    std::vector<Opportunity> opportunities;
};

struct FakeRequestBasePlan {
    RequestPlanSummary value;
    FakeContextCache cache;
    std::uint32_t shortlist_digest = 0;
    std::uint32_t question         = 0; // where its last question ends; 0: unknown
    // Where its text is another's up to there: that one's digest.
    std::map<std::uint32_t, std::uint32_t> shared_digests;
    bool allow_shortlist           = true;
    bool isolated_feasible         = true;

    [[nodiscard]] const RequestPlanSummary& summary() const noexcept { return value; }

    [[nodiscard]] std::uint32_t question_end() const noexcept { return question; }

    [[nodiscard]] const FakeContextCache& context_cache() const noexcept { return cache; }

    [[nodiscard]] std::optional<FakeShortlistKey>
    prefix_shortlist_key(std::uint32_t frontier) const noexcept {
        if (!allow_shortlist || frontier == 0) { return std::nullopt; }
        const auto shared = shared_digests.find(frontier);
        return FakeShortlistKey{
            .digest   = shared != shared_digests.end() ? shared->second : shortlist_digest,
            .frontier = frontier,
        };
    }

    [[nodiscard]] std::optional<PrefillWork>
    shared_candidate_rebuild_work(std::uint32_t frontier) const noexcept {
        const auto found =
            std::find_if(cache.opportunities.begin(), cache.opportunities.end(),
                         [&](const auto& opportunity) { return opportunity.frontier == frontier; });
        return found == cache.opportunities.end()
                   ? std::nullopt
                   : std::optional<PrefillWork>(PrefillWork{.tokens = frontier});
    }
};

FakeRequestBasePlan make_base(std::uint32_t digest,
                              std::optional<FakeCacheSessionKey> session = std::nullopt,
                              RetentionClass retention  = RetentionClass::RecentPrivate,
                              bool update_session_index = true) {
    FakeRequestBasePlan out;
    out.value.prompt_tokens           = 64;
    out.value.requested_output_tokens = 8;
    out.value.effective_output_tokens = 8;
    out.value.service_work_quanta     = 64;
    out.value.publish_continuation    = true;
    out.cache.session_key             = session;
    out.cache.retention               = retention;
    out.cache.update_session_index    = update_session_index;
    out.shortlist_digest              = digest;
    return out;
}

struct FakeContinuationHandle {
    std::uint32_t id          = 0;
    std::uint32_t content_key = 0;

    FakeContinuationHandle() = default;

    FakeContinuationHandle(std::uint32_t id_value, std::uint32_t key_value)
        : id(id_value), content_key(key_value) {}

    FakeContinuationHandle(FakeContinuationHandle&& other) noexcept
        : id(std::exchange(other.id, 0)), content_key(other.content_key) {}

    FakeContinuationHandle& operator=(FakeContinuationHandle&& other) noexcept {
        id          = std::exchange(other.id, 0);
        content_key = other.content_key;
        return *this;
    }

    FakeContinuationHandle(const FakeContinuationHandle&)            = delete;
    FakeContinuationHandle& operator=(const FakeContinuationHandle&) = delete;
};

struct FakeSharedPrefixHandle {
    std::uint32_t id          = 0;
    std::uint32_t content_key = 0;
    std::uint32_t frontier    = 0;

    FakeSharedPrefixHandle()                                             = default;
    FakeSharedPrefixHandle(FakeSharedPrefixHandle&&) noexcept            = default;
    FakeSharedPrefixHandle& operator=(FakeSharedPrefixHandle&&) noexcept = default;
    FakeSharedPrefixHandle(const FakeSharedPrefixHandle&)                = delete;
    FakeSharedPrefixHandle& operator=(const FakeSharedPrefixHandle&)     = delete;
};

struct FakeDeviceKVPages {
    std::uint32_t main    = 0;
    std::uint32_t backend = 0;
    std::uint32_t ring    = 0;
};

struct FakeSequenceHandle {
    std::uint32_t id = 0;

    friend bool operator==(FakeSequenceHandle, FakeSequenceHandle) = default;
};

struct FakeCaptureOffer {
    std::uint32_t id = 0;
};

struct FakeAdmissionCandidate {
    RequestPlanSummary value;
    PrefillWork remaining;
    std::vector<ContextTransferRequirement> transfers;
    ninferno::runtime::IdentityMaterializationAssessment identity;
    PrivateSourceMode source_mode           = PrivateSourceMode::ConsumeToActive;
    std::uint32_t private_source_id         = 0;
    std::uint32_t shared_source_id          = 0;
    std::uint32_t shared_source_content_key = 0;
    std::uint32_t shared_source_frontier    = 0;

    [[nodiscard]] const RequestPlanSummary& summary() const noexcept { return value; }

    [[nodiscard]] const ninferno::runtime::IdentityMaterializationAssessment&
    identity_assessment() const noexcept {
        return identity;
    }
};

struct FakeTargetDecision {
    std::uint64_t id                  = 0;
    std::uint64_t immediate_ns        = 100'000'000;
    std::uint32_t degradation_units   = 1;
    std::uint32_t dropped_checkpoints = 0;
    bool evicts_continuation          = false;
    bool shared_owner                 = false;

    friend bool operator==(const FakeTargetDecision&, const FakeTargetDecision&) = default;
};

struct FakePressureTargetHandle {
    std::uint32_t generation = 0;
    std::uint32_t index      = 0;

    friend bool operator==(FakePressureTargetHandle, FakePressureTargetHandle) = default;
};

struct FakePreparedPressureExpansion {
    std::uint32_t generation         = 0;
    std::uint32_t scratch_generation = 0;
    std::uint32_t new_count          = 0;

    FakePreparedPressureExpansion(std::uint32_t generation_value,
                                  std::uint32_t scratch_generation_value,
                                  std::uint32_t new_count_value) noexcept
        : generation(generation_value), scratch_generation(scratch_generation_value),
          new_count(new_count_value) {}

    FakePreparedPressureExpansion(FakePreparedPressureExpansion&&) noexcept            = default;
    FakePreparedPressureExpansion& operator=(FakePreparedPressureExpansion&&) noexcept = default;
    FakePreparedPressureExpansion(const FakePreparedPressureExpansion&)                = delete;
    FakePreparedPressureExpansion& operator=(const FakePreparedPressureExpansion&)     = delete;

    [[nodiscard]] std::uint32_t new_canonical_count() const noexcept { return new_count; }
};

struct FakePressureExpansionView {
    std::span<const FakePressureTargetHandle> children;
    std::uint32_t new_canonical_count = 0;
    bool complete                     = true;
};

class FakeAssessedPressureTarget {
public:
    FakeAssessedPressureTarget(FakeAssessedPressureTarget&&) noexcept            = default;
    FakeAssessedPressureTarget& operator=(FakeAssessedPressureTarget&&) noexcept = default;
    FakeAssessedPressureTarget(const FakeAssessedPressureTarget&)                = delete;
    FakeAssessedPressureTarget& operator=(const FakeAssessedPressureTarget&)     = delete;

    [[nodiscard]] const ninferno::runtime::PressureTargetAssessment& assessment() const noexcept {
        return assessment_;
    }

private:
    FakeAssessedPressureTarget(FakePressureTargetHandle target,
                               ninferno::runtime::PressureTargetAssessment assessment) noexcept
        : target_(target), assessment_(assessment) {}

    FakePressureTargetHandle target_;
    ninferno::runtime::PressureTargetAssessment assessment_;

    friend class FakePressurePlanningSession;
};

struct FakeResourcePlan {
    FakeAdmissionCandidate admission;
    ProgramResourceRevision revision;
    std::vector<FakeTargetDecision> private_actions;
    std::vector<FakeTargetDecision> shared_actions;
    std::vector<std::uint32_t> private_owner_ids;
    std::vector<std::uint32_t> shared_owner_ids;
    std::vector<PlanningOwnerId> private_planning_ids;
    std::vector<PlanningOwnerId> shared_planning_ids;

    FakeResourcePlan() = default;

    FakeResourcePlan(FakeAdmissionCandidate admission_value, ProgramResourceRevision revision_value)
        : admission(std::move(admission_value)), revision(revision_value) {}

    FakeResourcePlan(FakeResourcePlan&&) noexcept            = default;
    FakeResourcePlan& operator=(FakeResourcePlan&&) noexcept = default;
    FakeResourcePlan(const FakeResourcePlan&)                = delete;
    FakeResourcePlan& operator=(const FakeResourcePlan&)     = delete;

    [[nodiscard]] const RequestPlanSummary& summary() const noexcept { return admission.summary(); }

    [[nodiscard]] bool needs_transfer() const noexcept { return !admission.transfers.empty(); }

    [[nodiscard]] ProgramResourceRevision resource_revision() const noexcept { return revision; }
};

struct FakePersistentBackfillProof {
    ProgramResourceRevision revision;

    [[nodiscard]] ProgramResourceRevision resource_revision() const noexcept { return revision; }
};

struct FakeStartResult {
    FakeSequenceHandle sequence;
};

struct FakeMaterializationVictimResult {
    PlanningOwnerId owner;
    VictimDisposition disposition = VictimDisposition::Retained;
    bool pressure_committed       = false;
    std::optional<FakeContinuationSummary> final_summary;
};

struct FakeMaterializationSharedVictimResult {
    PlanningOwnerId owner;
    VictimDisposition disposition = VictimDisposition::Retained;
    bool pressure_committed       = false;
    std::optional<FakeSharedPrefixSummary> final_summary;
};

struct FakeMaterializationSourceResult {
    PrivateSourceMode mode = PrivateSourceMode::Retain;
    std::optional<FakeContinuationSummary> final_summary;
};

struct FakeMaterializationSharedSourceResult {
    std::optional<FakeSharedPrefixSummary> final_summary;
};

struct FakeMaterializationResult {
    ContextTransactionStatus status = ContextTransactionStatus::Aborted;
    std::optional<FakeStartResult> published;
    std::optional<FakeMaterializationSourceResult> source;
    std::optional<FakeMaterializationSharedSourceResult> shared_source;
    std::vector<FakeMaterializationVictimResult> victims;
    std::vector<FakeMaterializationSharedVictimResult> shared_victims;
    std::vector<ContextTransferObservation> transfer_observations;
    ContextOperationCounts operations;
};

struct FakeSharedPrefixPublication {
    FakeSharedPrefixHandle handle;
    FakeSharedPrefixSummary summary;
};

struct FakeActiveCaptureResult {
    ContextTransactionStatus status     = ContextTransactionStatus::Aborted;
    bool capacity_preparation_committed = false;
    FakeContinuationSummary active_summary;
    std::optional<FakeSharedPrefixPublication> shared;
    std::vector<FakeMaterializationVictimResult> victims;
    std::vector<FakeMaterializationSharedVictimResult> shared_victims;
    std::vector<ContextTransferObservation> transfer_observations;
    ContextOperationCounts operations;
};

using FakeContextTransactionProgress =
    std::variant<ContextTransactionInProgress, FakeMaterializationResult, FakeActiveCaptureResult>;

struct FakeOwnAnchor {
    CheckpointRef ref;
    PrefillWork rebuild_work;
};

struct FakeCaptureAssessment {
    FakeShortlistKey shortlist_key;
    ninferno::SharedCandidateEvidence shared_evidence = ninferno::SharedCandidateEvidence::None;
    PrefillWork protected_rebuild_work;
    std::vector<ContextTransferRequirement> transfer_requirements;
    std::vector<CheckpointRecoveryAlternativeWork> projected_recovery_work{fake_recovery_work(0)};
    std::vector<FakeOwnAnchor> own_anchors;
    bool private_replacement_required = false;
    bool last_of_prompt               = true;
    bool publishes_private   = false;
    bool publishes_shared    = false;
    bool needs_transfer      = false;
    bool physically_feasible = true;
    bool crowded                      = false; // nearly every owner has to go for it
};

struct FakeTimings {
    std::uint64_t value = 0;
};

struct FakeSpeculativeStats {
    std::uint64_t value = 0;
};

struct FakeFinishResult {
    ConsumeStatus status          = ConsumeStatus::InvariantMismatch;
    FinishDisposition disposition = FinishDisposition::Released;
    FakeTimings timings;
    FakeSpeculativeStats speculative;
    FakeContinuationSummary summary;
    std::optional<FakeContinuationHandle> continuation;
};

struct FakeAbortResult {
    ConsumeStatus status = ConsumeStatus::InvariantMismatch;
    FakeTimings timings;
    FakeSpeculativeStats speculative;
};

struct FakeReleaseResult {
    ConsumeStatus status = ConsumeStatus::InvariantMismatch;
};

struct FakeCommitRowResult {
    CommitDisposition disposition = CommitDisposition::Active;
};

struct FakeCommitResult {
    std::array<FakeCommitRowResult, ninferno::kMaximumConcurrency> rows{};
    std::size_t row_count = 0;
};

struct FakeDiscardResult {
    ConsumeStatus status  = ConsumeStatus::InvariantMismatch;
    std::size_t row_count = 0;
};

struct FakePhysicalUsage {
    std::uint32_t device_state_slots      = 0;
    std::uint32_t host_state_slots        = 0;
    std::uint32_t device_main_kv_pages    = 0;
    std::uint32_t device_backend_kv_pages = 0;
    std::size_t host_kv_bytes             = 0;
};

class FakeProgram;

class FakePressurePlanningSession {
public:
    FakePressurePlanningSession(FakeProgram& program,
                                std::span<const FakeAdmissionCandidate* const> candidates,
                                std::span<const PlanningCandidateId> candidate_ids,
                                std::span<const FakeContinuationHandle* const> private_owners,
                                std::span<const PlanningOwnerId> private_owner_ids,
                                std::span<const FakeSharedPrefixHandle* const> shared_owners,
                                std::span<const PlanningOwnerId> shared_owner_ids);

    FakePressurePlanningSession(FakePressurePlanningSession&&) noexcept            = default;
    FakePressurePlanningSession& operator=(FakePressurePlanningSession&&) noexcept = default;
    FakePressurePlanningSession(const FakePressurePlanningSession&)                = delete;
    FakePressurePlanningSession& operator=(const FakePressurePlanningSession&)     = delete;

    [[nodiscard]] FakePressureTargetHandle identity_target(PlanningCandidateId candidate) const;
    [[nodiscard]] FakePressureTargetHandle identity_target() const;

    [[nodiscard]] static constexpr PlanningCandidateId candidate_id() noexcept {
        return PlanningCandidateId{.value = 0};
    }

    [[nodiscard]] FakePressureTargetHandle root_maximal_target(PlanningCandidateId candidate);
    struct Cursor;
    [[nodiscard]] FakePressureTargetHandle maximal_target(PlanningCandidateId candidate);
    [[nodiscard]] Cursor begin_construction(FakePressureTargetHandle target, bool restore = false);
    [[nodiscard]] ninferno::runtime::PressureConstructionStep
    next_construction_option(Cursor& cursor);
    void choose_construction(Cursor& cursor,
                             ninferno::runtime::PressureConstructionOptionId option);
    [[nodiscard]] std::optional<FakePressureTargetHandle> construction_target(const Cursor& cursor);
    [[nodiscard]] ninferno::runtime::PressureTargetGuidance
    guidance(FakePressureTargetHandle target);
    [[nodiscard]] FakeAssessedPressureTarget assess(FakePressureTargetHandle target);
    [[nodiscard]] FakePreparedPressureExpansion
    prepare_expansion(FakePressureTargetHandle parent,
                      std::uint32_t maximum_owners = std::numeric_limits<std::uint32_t>::max());
    [[nodiscard]] FakePressureExpansionView
    commit_expansion(FakePreparedPressureExpansion&& prepared);
    void discard_expansion(FakePreparedPressureExpansion&& prepared) noexcept;
    [[nodiscard]] PrefillWork
    shared_capture_split_prefill_work(const FakeAssessedPressureTarget&, const FakePreparedPrompt&,
                                      std::span<const std::uint32_t> frontiers) const;
    [[nodiscard]] std::optional<FakeResourcePlan>
    seal(FakeAssessedPressureTarget&& assessed, const FakePreparedPrompt& prompt,
         ninferno::runtime::FinalScheduleIntent intent);
    [[nodiscard]] std::optional<FakeResourcePlan> seal(FakeAssessedPressureTarget&& assessed);
    [[nodiscard]] std::optional<FakeResourcePlan>
    seal_capture(FakeAssessedPressureTarget&& assessed);

private:
    struct Owner {
        const FakeContinuationHandle* private_handle = nullptr;
        const FakeSharedPrefixHandle* shared_handle  = nullptr;
        PlanningOwnerId id;
        bool shared = false;
    };

    struct Target {
        std::uint32_t candidate_index = 0;
        std::vector<std::uint16_t> choices;
        std::uint32_t stable_ordinal       = 0;
        bool root_maximal                  = false;
        std::uint32_t next_expansion_owner = 0;
    };

public:
    struct Cursor {
        Target target;
        std::vector<Target> options;
        std::size_t next_owner = 0, next_option = 0;
        std::uint32_t generation = 0, scan = 1;
        bool restore = false;
    };
private:
    std::uint32_t construction_generation_ = 0;
    [[nodiscard]] ninferno::runtime::PressureTargetGuidance guidance_for(const Target& target);
    [[nodiscard]] bool valid(FakePressureTargetHandle target) const noexcept;
    [[nodiscard]] std::uint32_t candidate_index(PlanningCandidateId candidate) const;
    void populate_options(std::uint32_t candidate_index);
    [[nodiscard]] bool same_target(const Target& left, const Target& right) const noexcept;
    [[nodiscard]] std::vector<FakeTargetDecision> decisions_for(std::uint32_t candidate_index,
                                                                std::size_t owner_index) const;

    FakeProgram* program_ = nullptr;
    ProgramResourceRevision revision_;
    std::uint32_t generation_         = 0;
    std::uint32_t scratch_generation_ = 0;
    bool scratch_live_                = false;
    std::uint32_t prepared_parent_ = 0, prepared_owner_end_ = 0;
    std::vector<const FakeAdmissionCandidate*> candidates_;
    std::vector<PlanningCandidateId> candidate_ids_;
    std::vector<Owner> owners_;
    std::vector<std::vector<std::vector<FakeTargetDecision>>> options_;
    std::vector<std::uint8_t> options_populated_;
    std::vector<Target> targets_;
    std::vector<Target> expansion_scratch_;
    std::vector<FakePressureTargetHandle> committed_children_;
    std::vector<ninferno::runtime::PressureOwnerOutcome> guidance_outcomes_;
    std::vector<ninferno::runtime::PressureOwnerOutcome> assessment_outcomes_;
    std::vector<ninferno::runtime::PressureCheckpointRecoveryImpact> assessment_impacts_;
    std::vector<CheckpointRecoveryAlternativeWork> assessment_recovery_work_;
};

class FakeProgram {
public:
    friend class FakePressurePlanningSession;

    enum class TransactionKind : std::uint8_t {
        None,
        Materialization,
        Capture,
    };

    [[nodiscard]] bool isolated_request_feasible(const FakeRequestBasePlan& base) const noexcept {
        return base.isolated_feasible;
    }

    [[nodiscard]] std::optional<FakeAdmissionCandidate>
    inspect_admission(const FakePreparedPrompt& prompt, const FakeRequestBasePlan& base, LaneId,
                      const FakeContinuationHandle* source,
                      const FakeSharedPrefixHandle* shared_source,
                      std::optional<CheckpointRef> checkpoint, bool must_retain_source) {
        ++admission_inspections;
        capture_crowded_ = false;
        if (source != nullptr) {
            inspected_private_sources.push_back(source->id);
            if (source->content_key != prompt.content_key || !checkpoint) { return std::nullopt; }
        }
        if (shared_source != nullptr) {
            inspected_shared_sources.push_back(shared_source->id);
            if (shared_source->content_key != prompt.content_key || !checkpoint) {
                return std::nullopt;
            }
        }

        FakeAdmissionCandidate plan;
        plan.value = base.summary();
        if (checkpoint) {
            plan.value.reusable_prompt_tokens = checkpoint->frontier;
            switch (checkpoint->kind) {
            case CheckpointKind::SessionEndpoint:
                plan.value.prefix_reuse_path = PrefixReusePath::PrivateEndpoint;
                break;
            case CheckpointKind::TurnClosure:
                plan.value.prefix_reuse_path = PrefixReusePath::PrivateTurnClosure;
                break;
            case CheckpointKind::ResponseReplay:
                plan.value.prefix_reuse_path = PrefixReusePath::PrivateResponseReplay;
                break;
            case CheckpointKind::LongAnchor:
                plan.value.prefix_reuse_path = PrefixReusePath::PrivateLongAnchor;
                break;
            case CheckpointKind::SharedStablePrefix:
                plan.value.prefix_reuse_path = PrefixReusePath::SharedStablePrefix;
                break;
            }
        } else {
            plan.value.reusable_prompt_tokens = 0;
            plan.value.prefix_reuse_path      = PrefixReusePath::Root;
        }
        plan.remaining.tokens = plan.value.prompt_tokens > plan.value.reusable_prompt_tokens
                                    ? plan.value.prompt_tokens - plan.value.reusable_prompt_tokens
                                    : 0;
        if (source != nullptr) {
            plan.private_source_id = source->id;
            plan.source_mode =
                must_retain_source ? PrivateSourceMode::Retain : PrivateSourceMode::ConsumeToActive;
        } else if (shared_source != nullptr) {
            plan.shared_source_id          = shared_source->id;
            plan.shared_source_content_key = shared_source->content_key;
            plan.shared_source_frontier    = checkpoint->frontier;
            plan.source_mode               = PrivateSourceMode::Retain;
        }
        plan.identity.machine_work.remaining_prefill_work = plan.remaining;
        plan.identity.machine_work.reused_prompt_tokens   = plan.value.reusable_prompt_tokens;
        const bool fits =
            retained_source_fits || plan.private_source_id == 0 || !must_retain_source;
        plan.identity.physical_status =
            fits && target_feasible(std::span<const FakeTargetDecision>{})
                ? ninferno::runtime::MaterializationPhysicalStatus::Feasible
                : ninferno::runtime::MaterializationPhysicalStatus::Infeasible;
        plan.identity.source_mode = plan.source_mode;
        plan.identity.expandable  = plan.identity.physical_status !=
                                   ninferno::runtime::MaterializationPhysicalStatus::Feasible;
        plan.identity.projection_work = 1;
        plan.identity.assessment_digest =
            (static_cast<std::uint64_t>(plan.value.reusable_prompt_tokens) << 32U) ^
            revision_.value;
        return plan;
    }

    // An attention-only Program (Program::supports_truncated_reuse): a prompt which diverges below
    // a catalogued endpoint is served from its KV cut back to `truncated_frontier`, when the
    // Program finds one (none: its exact frontier or the common prefix is too short).
    bool supports_truncated = false;
    std::optional<std::uint32_t> truncated_frontier;
    // What the screen (truncated_reuse_bound) says; the frontier above when unset.
    std::optional<std::uint32_t> truncated_bound;
    std::uint32_t truncated_inspections = 0;

    std::map<std::uint32_t, std::uint32_t> truncated_bound_by_source;

    [[nodiscard]] std::uint32_t
    truncated_reuse_bound(const FakeRequestBasePlan&,
                          const FakeContinuationHandle& source) const noexcept {
        if (!supports_truncated) { return 0U; }
        if (const auto found = truncated_bound_by_source.find(source.id);
            found != truncated_bound_by_source.end()) {
            return found->second;
        }
        return truncated_bound.value_or(truncated_frontier.value_or(0));
    }

    [[nodiscard]] bool supports_truncated_reuse() const noexcept { return supports_truncated; }

    [[nodiscard]] std::optional<FakeAdmissionCandidate>
    inspect_truncated_admission(const FakePreparedPrompt& prompt, const FakeRequestBasePlan& base,
                                LaneId lane, const FakeContinuationHandle& source,
                                CheckpointRef endpoint, bool must_retain_source) {
        ++truncated_inspections;
        if (!supports_truncated || !truncated_frontier ||
            endpoint.kind != CheckpointKind::SessionEndpoint ||
            *truncated_frontier >= endpoint.frontier) {
            return std::nullopt;
        }
        CheckpointRef truncated = endpoint;
        truncated.frontier      = *truncated_frontier;
        std::optional<FakeAdmissionCandidate> plan =
            inspect_admission(prompt, base, lane, &source, nullptr, truncated, must_retain_source);
        if (plan) { plan->value.prefix_reuse_path = PrefixReusePath::PrivateTruncatedEndpoint; }
        return plan;
    }

    [[nodiscard]] std::optional<FakeResourcePlan>
    seal_identity(const FakeAdmissionCandidate& admission, const FakePreparedPrompt&,
                  ninferno::runtime::FinalScheduleIntent intent) {
        if (admission.identity.physical_status !=
            ninferno::runtime::MaterializationPhysicalStatus::Feasible) {
            return std::nullopt;
        }
        selected_shared_capture_frontiers.assign(intent.shared_capture_frontiers.begin(),
                                                 intent.shared_capture_frontiers.end());
        seal_attempts.emplace_back();
        return FakeResourcePlan(admission, revision_);
    }

    [[nodiscard]] FakePressurePlanningSession
    begin_pressure_planning(std::span<const FakeAdmissionCandidate* const> candidates,
                            std::span<const PlanningCandidateId> candidate_ids,
                            std::span<const FakeContinuationHandle* const> private_owners,
                            std::span<const PlanningOwnerId> private_owner_ids,
                            std::span<const FakeSharedPrefixHandle* const> shared_owners,
                            std::span<const PlanningOwnerId> shared_owner_ids);

    [[nodiscard]] PrefillWork
    shared_capture_split_prefill_work(const FakeAdmissionCandidate& candidate,
                                      const FakePreparedPrompt&,
                                      std::span<const std::uint32_t> frontiers) const noexcept {
        PrefillWork work = candidate.identity.machine_work.remaining_prefill_work;
        work.attention_pairs += static_cast<std::uint64_t>(frontiers.size()) * 100U;
        return work;
    }

    [[nodiscard]] bool
    target_feasible(std::span<const FakeTargetDecision> decisions) const noexcept {
        if (pressure_units(decisions) < needed_pressure_actions()) { return false; }
        const bool has_eviction =
            std::any_of(decisions.begin(), decisions.end(),
                        [](const auto& decision) { return decision.evicts_continuation; });
        if (required_action_id && !has_eviction &&
            std::none_of(decisions.begin(), decisions.end(), [&](const auto& decision) {
                return decision.id == *required_action_id;
            })) {
            return false;
        }
        if (require_evictions &&
            std::any_of(decisions.begin(), decisions.end(),
                        [](const auto& decision) { return !decision.evicts_continuation; })) {
            return false;
        }
        return true;
    }

    [[nodiscard]] std::size_t needed_pressure_actions() const noexcept {
        return capture_crowded_ ? crowded_pressure_actions : required_pressure_actions;
    }

    [[nodiscard]] std::size_t
    pressure_units(std::span<const FakeTargetDecision> decisions) const noexcept {
        std::size_t units = 0;
        for (const FakeTargetDecision& decision : decisions) {
            units += decision.evicts_continuation ? eviction_pressure_action_units
                                                  : retained_pressure_action_units;
        }
        return units;
    }

    [[nodiscard]] ContextTransactionReserveStatus
    start_resource_transaction(FakeResourcePlan&& plan, FakePreparedPrompt&& prompt,
                               CancellationFlagView cancellation) {
        ++start_calls;
        started_source_id   = plan.admission.private_source_id;
        started_source_mode = plan.admission.source_mode;
        started_action_ids.clear();
        for (const auto& action : plan.private_actions) { started_action_ids.push_back(action.id); }
        for (const auto& action : plan.shared_actions) { started_action_ids.push_back(action.id); }
        if (cancellation.requested() || abort_start || plan.revision != revision_) {
            return ContextTransactionReserveStatus::Aborted;
        }
        pending_prompt_ = prompt;
        pending_plan_.emplace(std::move(plan));
        transaction_kind_ = TransactionKind::Materialization;
        advance_revision();
        return ContextTransactionReserveStatus::Reserved;
    }

    [[nodiscard]] std::optional<FakePersistentBackfillProof>
    prove_persistent_backfill(const FakeRequestBasePlan&, const FakeResourcePlan& candidate,
                              std::span<const FakeSequenceHandle>) const {
        if (candidate.resource_revision() != revision_) { return std::nullopt; }
        return FakePersistentBackfillProof{.revision = revision_};
    }

    [[nodiscard]] FakeContextTransactionProgress
    progress_context_transaction(CancellationFlagView cancellation) {
        require(transaction_kind_ != TransactionKind::None,
                "fake Program has no context transaction");
        if (progress_in_progress_once) {
            progress_in_progress_once = false;
            return ContextTransactionInProgress{};
        }
        if (transaction_kind_ == TransactionKind::Capture) {
            FakeActiveCaptureResult result;
            result.status =
                cancellation.requested() ? ContextTransactionStatus::Aborted : capture_status;
            if (pending_plan_) {
                for (std::size_t index = 0; index < pending_plan_->private_actions.size();
                     ++index) {
                    const FakeTargetDecision& action = pending_plan_->private_actions[index];
                    FakeMaterializationVictimResult victim{
                        .owner       = pending_plan_->private_planning_ids[index],
                        .disposition = action.evicts_continuation ? VictimDisposition::Evicted
                                                                  : VictimDisposition::Retained,
                        .pressure_committed = action.evicts_continuation ||
                                              result.status == ContextTransactionStatus::Published,
                    };
                    if (!action.evicts_continuation) {
                        const std::uint32_t owner = pending_plan_->private_owner_ids[index];
                        victim.final_summary.emplace();
                        const std::uint32_t content = sequence_content_keys_.at(owner);
                        if (action.dropped_checkpoints == 0 ||
                            malform_private_checkpoint_identity) {
                            victim.final_summary->endpoint = endpoint(content, finish_frontier);
                        }
                        if (finish_with_rewrite && (action.dropped_checkpoints == 0 ||
                                                    !malform_private_checkpoint_identity)) {
                            victim.final_summary->rewrite =
                                rewrite_checkpoint(content, finish_frontier - 1U);
                        }
                    }
                    result.victims.push_back(std::move(victim));
                }
                for (std::size_t index = 0; index < pending_plan_->shared_actions.size(); ++index) {
                    const FakeTargetDecision& action = pending_plan_->shared_actions[index];
                    FakeMaterializationSharedVictimResult victim{
                        .owner       = pending_plan_->shared_planning_ids[index],
                        .disposition = action.evicts_continuation ? VictimDisposition::Evicted
                                                                  : VictimDisposition::Retained,
                        .pressure_committed = action.evicts_continuation ||
                                              result.status == ContextTransactionStatus::Published,
                    };
                    if (!action.evicts_continuation) {
                        const std::uint32_t owner = pending_plan_->shared_owner_ids[index];
                        victim.final_summary      = FakeSharedPrefixSummary{
                                 .checkpoint = shared_checkpoint(owner, finish_frontier),
                        };
                    }
                    result.shared_victims.push_back(std::move(victim));
                }
            }
            if (malform_last_capture_private_victim && !result.victims.empty()) {
                FakeMaterializationVictimResult& victim = result.victims.back();
                victim.disposition                      = VictimDisposition::Evicted;
                victim.pressure_committed               = false;
                victim.final_summary.reset();
            }
            if (reverse_pressure_results) {
                std::reverse(result.victims.begin(), result.victims.end());
                std::reverse(result.shared_victims.begin(), result.shared_victims.end());
            }
            if (result.status == ContextTransactionStatus::Published) {
                result.active_summary = capture_summary;
                result.capacity_preparation_committed =
                    pending_capture_publish_shared_ && pending_capture_replaces_shared_;
                if (pending_capture_publish_shared_) {
                    FakeSharedPrefixHandle handle;
                    handle.id          = next_shared_id_++;
                    handle.content_key = capture_assessment.shortlist_key.digest;
                    handle.frontier    = capture_assessment.shortlist_key.frontier;
                    result.shared      = FakeSharedPrefixPublication{
                             .handle = std::move(handle),
                             .summary =
                            FakeSharedPrefixSummary{
                                     .checkpoint =
                                    shared_checkpoint(capture_assessment.shortlist_key.digest,
                                                           capture_assessment.shortlist_key.frontier),
                                     .active_references = 1,
                            },
                    };
                }
            }
            return result;
        }

        require(pending_plan_.has_value(), "fake materialization plan disappeared");
        const FakeResourcePlan& plan = *pending_plan_;
        FakeMaterializationResult result;
        result.transfer_observations = transfer_observations;
        result.status = (abort_progress || cancellation.requested())
                            ? ContextTransactionStatus::Aborted
                            : ContextTransactionStatus::Published;
        for (std::size_t index = 0; index < plan.private_actions.size(); ++index) {
            const FakeTargetDecision& action = plan.private_actions[index];
            const bool evicted               = action.evicts_continuation;
            FakeMaterializationVictimResult victim{
                .owner       = plan.private_planning_ids[index],
                .disposition = evicted ? VictimDisposition::Evicted : VictimDisposition::Retained,
                .pressure_committed =
                    evicted || result.status == ContextTransactionStatus::Published,
            };
            if (!evicted) {
                const std::uint32_t owner_id = plan.private_owner_ids.at(index);
                victim.final_summary.emplace();
                const std::uint32_t content = sequence_content_keys_.at(owner_id);
                if (action.dropped_checkpoints == 0 || malform_private_checkpoint_identity) {
                    victim.final_summary->endpoint = endpoint(content, finish_frontier);
                }
                if (finish_with_rewrite &&
                    (action.dropped_checkpoints == 0 || !malform_private_checkpoint_identity)) {
                    victim.final_summary->rewrite =
                        rewrite_checkpoint(content, finish_frontier - 1U);
                }
            }
            result.victims.push_back(std::move(victim));
        }
        for (std::size_t index = 0; index < plan.shared_actions.size(); ++index) {
            const FakeTargetDecision& action = plan.shared_actions[index];
            result.shared_victims.push_back(FakeMaterializationSharedVictimResult{
                .owner              = plan.shared_planning_ids[index],
                .disposition        = action.evicts_continuation ? VictimDisposition::Evicted
                                                                 : VictimDisposition::Retained,
                .pressure_committed = action.evicts_continuation ||
                                      result.status == ContextTransactionStatus::Published,
            });
        }
        if (malform_last_private_victim && !result.victims.empty()) {
            FakeMaterializationVictimResult& victim = result.victims.back();
            victim.disposition                      = VictimDisposition::Evicted;
            victim.pressure_committed               = false;
            victim.final_summary.reset();
        }
        if (reverse_pressure_results) {
            std::reverse(result.victims.begin(), result.victims.end());
            std::reverse(result.shared_victims.begin(), result.shared_victims.end());
        }
        if (plan.admission.private_source_id != 0) {
            result.source = FakeMaterializationSourceResult{
                .mode = result.status == ContextTransactionStatus::Aborted
                            ? PrivateSourceMode::Retain
                            : plan.admission.source_mode};
        }
        if (plan.admission.shared_source_id != 0) {
            result.shared_source = FakeMaterializationSharedSourceResult{};
            if (report_shared_source_summary) {
                const std::uint32_t references =
                    result.status == ContextTransactionStatus::Published
                        ? ++reported_shared_active_references
                        : reported_shared_active_references;
                result.shared_source->final_summary = FakeSharedPrefixSummary{
                    .checkpoint        = shared_checkpoint(plan.admission.shared_source_content_key,
                                                           plan.admission.shared_source_frontier),
                    .active_references = references,
                };
            }
        }
        if (result.status == ContextTransactionStatus::Published) {
            const std::uint32_t sequence_id        = next_sequence_id_++;
            sequence_content_keys_.at(sequence_id) = pending_prompt_.content_key;
            result.published = FakeStartResult{.sequence = FakeSequenceHandle{sequence_id}};
        }
        return result;
    }

    void finalize_context_transaction() noexcept {
        transaction_kind_ = TransactionKind::None;
        pending_plan_.reset();
        pending_capture_publish_shared_ = false;
    }

    [[nodiscard]] bool has_context_transaction() const noexcept {
        return transaction_kind_ != TransactionKind::None;
    }

    [[nodiscard]] bool has_unsettled_state_fork() const noexcept { return unsettled_state_fork; }

    [[nodiscard]] FakeCaptureAssessment
    inspect_capture(const FakeCaptureOffer&, const FakeSharedPrefixHandle*,
                    const FakeSharedPrefixHandle* replacement,
                    std::optional<CheckpointRef> replaced_anchor, bool permit_shared_publication,
                    std::uint32_t waiting_admissions) const {
        inspected_capture_waiting = waiting_admissions;
        ++capture_inspections;
        FakeCaptureAssessment assessment = capture_assessment;
        if (!permit_shared_publication) { assessment.publishes_shared = false; }
        assessment.crowded =
            replacement != nullptr && crowded_replacements.contains(replacement->content_key);
        if (replaced_anchor && std::find(anchors_that_free.begin(), anchors_that_free.end(),
                                         replaced_anchor->frontier) != anchors_that_free.end()) {
            assessment.physically_feasible = true;
        }
        return assessment;
    }

    [[nodiscard]] std::vector<CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const FakeContinuationHandle&, CheckpointRef) const {
        return {fake_recovery_work(0)};
    }

    [[nodiscard]] std::vector<CheckpointRecoveryAlternativeWork>
    checkpoint_recovery_work(const FakeSharedPrefixHandle&, CheckpointRef) const {
        return {fake_recovery_work(0)};
    }

    [[nodiscard]] FakePressurePlanningSession
    begin_capture_pressure_planning(const FakeCaptureAssessment& assessment,
                                    std::span<const FakeContinuationHandle* const> private_owners,
                                    std::span<const PlanningOwnerId> private_owner_ids,
                                    std::span<const FakeSharedPrefixHandle* const> shared_owners,
                                    std::span<const PlanningOwnerId> shared_owner_ids) {
        capture_crowded_                  = assessment.crowded;
        capture_pressure_candidate_       = std::make_unique<FakeAdmissionCandidate>();
        FakeAdmissionCandidate& candidate = *capture_pressure_candidate_;
        candidate.value.prompt_tokens     = assessment.shortlist_key.frontier;
        for (const ContextTransferRequirement& transfer : assessment.transfer_requirements) {
            const std::size_t direction = static_cast<std::size_t>(transfer.direction);
            candidate.identity.machine_work.candidate_transfers[direction].payload_bytes +=
                transfer.work.payload_bytes;
            candidate.identity.machine_work.candidate_transfers[direction].copy_operations +=
                transfer.work.copy_operations;
        }
        candidate.identity.machine_work.optimistic_candidate_transfers =
            candidate.identity.machine_work.candidate_transfers;
        candidate.identity.physical_status =
            target_feasible(std::span<const FakeTargetDecision>{})
                ? ninferno::runtime::MaterializationPhysicalStatus::Feasible
                : ninferno::runtime::MaterializationPhysicalStatus::Infeasible;
        candidate.identity.expandable = candidate.identity.physical_status !=
                                        ninferno::runtime::MaterializationPhysicalStatus::Feasible;
        candidate.identity.projection_work = 1;
        candidate.identity.assessment_digest =
            (static_cast<std::uint64_t>(assessment.shortlist_key.frontier) << 32U) ^
            revision_.value;
        const FakeAdmissionCandidate* candidate_handle = &candidate;
        const std::array candidate_ids{FakePressurePlanningSession::candidate_id()};
        return begin_pressure_planning(
            std::span<const FakeAdmissionCandidate* const>(&candidate_handle, 1), candidate_ids,
            private_owners, private_owner_ids, shared_owners, shared_owner_ids);
    }

    [[nodiscard]] bool shared_capture_matches(const FakeCaptureOffer&,
                                              const FakeSharedPrefixHandle&) const {
        return false;
    }

    void release_sources(const FakeCaptureOffer&) { ++released_sources; }

    void skip_capture(FakeCaptureOffer&&) { ++skipped_captures; }

    [[nodiscard]] ContextTransactionReserveStatus
    reserve_active_capture(FakeCaptureOffer&&, const FakeSharedPrefixHandle*,
                           const FakeSharedPrefixHandle*,
                           std::optional<CheckpointRef> replaced_anchor, bool,
                           std::uint32_t waiting_admissions, CancellationFlagView cancellation) {
        reserved_capture_waiting = waiting_admissions;
        reserved_replacement     = replaced_anchor;
        if (cancellation.requested() || abort_capture_start) {
            return ContextTransactionReserveStatus::Aborted;
        }
        pending_plan_.reset();
        pending_capture_publish_shared_  = false;
        pending_capture_replaces_shared_ = false;
        transaction_kind_                = TransactionKind::Capture;
        advance_revision();
        return ContextTransactionReserveStatus::Reserved;
    }

    [[nodiscard]] ContextTransactionReserveStatus reserve_active_capture_with_pressure(
        FakeCaptureOffer&&, const FakeSharedPrefixHandle*,
        const FakeSharedPrefixHandle* replacement, std::optional<CheckpointRef>,
        bool publish_shared, std::uint32_t waiting_admissions, FakeResourcePlan&& pressure,
        CancellationFlagView cancellation) {
        pending_capture_replaces_shared_ = replacement != nullptr;
        replaced_prefix                  = replacement != nullptr ? replacement->content_key : 0;
        pressured_capture_waiting        = waiting_admissions;
        if (cancellation.requested() || abort_capture_start || pressure.revision != revision_) {
            return ContextTransactionReserveStatus::Aborted;
        }
        started_action_ids.clear();
        for (const auto& action : pressure.private_actions) {
            started_action_ids.push_back(action.id);
        }
        for (const auto& action : pressure.shared_actions) {
            started_action_ids.push_back(action.id);
        }
        pending_plan_.emplace(std::move(pressure));
        pending_capture_publish_shared_ = publish_shared;
        transaction_kind_               = TransactionKind::Capture;
        advance_revision();
        return ContextTransactionReserveStatus::Reserved;
    }

    [[nodiscard]] FakeFinishResult finish(FakeSequenceHandle sequence) noexcept {
        ++finish_calls;
        if (finish_fail_next) {
            finish_fail_next = false;
            return {};
        }
        advance_revision();
        FakeFinishResult result;
        result.status = ConsumeStatus::Consumed;
        if (finish_release) {
            result.disposition = FinishDisposition::Released;
            return result;
        }
        result.disposition      = FinishDisposition::Catalogued;
        const std::uint32_t key = sequence_content_keys_[sequence.id];
        result.summary.endpoint = endpoint(key, finish_frontier);
        if (finish_with_rewrite) {
            result.summary.rewrite = rewrite_checkpoint(key, finish_frontier - 1U);
        }
        if (finish_anchor) {
            result.summary.long_anchors.push_back(long_anchor(key, *finish_anchor, 1));
        }
        result.continuation.emplace(sequence.id, key);
        return result;
    }

    [[nodiscard]] FakeFinishResult finish_cancelled(FakeSequenceHandle sequence) noexcept {
        ++finish_cancelled_calls;
        return finish(sequence);
    }

    [[nodiscard]] FakeAbortResult abort(FakeSequenceHandle) noexcept {
        ++abort_calls;
        advance_revision();
        return FakeAbortResult{.status      = ConsumeStatus::Consumed,
                               .timings     = FakeTimings{.value = 7},
                               .speculative = FakeSpeculativeStats{.value = 9}};
    }

    [[nodiscard]] FakeReleaseResult
    release_continuation(FakeContinuationHandle&& continuation) noexcept {
        released_continuations.push_back(continuation.id);
        advance_revision();
        return FakeReleaseResult{.status = ConsumeStatus::Consumed};
    }

    // Device KV pages releasing a cached owner returns: retained_main_pages each, none for a shared
    // prefix a private entry still aliases (the real Program counts exclusive pages only).
    [[nodiscard]] FakeDeviceKVPages
    retained_device_kv_pages(const FakeContinuationHandle&) const noexcept {
        return FakeDeviceKVPages{.main = retained_main_pages};
    }

    [[nodiscard]] FakeDeviceKVPages
    retained_device_kv_pages(const FakeSharedPrefixHandle& shared) const noexcept {
        const auto found = shared_pages.find(shared.id);
        return found != shared_pages.end() ? found->second
                                           : FakeDeviceKVPages{.main = retained_main_pages};
    }

    // Whether an owner holds pages together with another one (give_way_for_lease).
    [[nodiscard]] bool gives_way(const FakeContinuationHandle&,
                                 const FakeDeviceKVPages&) const noexcept {
        return private_gives_way;
    }

    [[nodiscard]] bool gives_way(const FakeSharedPrefixHandle&,
                                 const FakeDeviceKVPages&) const noexcept {
        return shared_gives_way;
    }

    void forget_source(const FakeContinuationHandle&) noexcept { ++forgotten_sources; }

    void forget_source(const FakeSharedPrefixHandle&) noexcept { ++forgotten_sources; }

    [[nodiscard]] bool drop_running_checkpoint(FakeSequenceHandle) noexcept {
        if (running_checkpoints == 0) { return false; }
        --running_checkpoints;
        return true;
    }

    bool private_gives_way = true, shared_gives_way = true;
    std::uint32_t forgotten_sources = 0, running_checkpoints = 0;

    [[nodiscard]] FakeReleaseResult
    release_shared_prefix(FakeSharedPrefixHandle&& shared) noexcept {
        released_shared_prefixes.push_back(shared.id);
        advance_revision();
        return FakeReleaseResult{.status = ConsumeStatus::Consumed};
    }

    [[nodiscard]] ProgramResourceRevision resource_revision() const noexcept { return revision_; }

    [[nodiscard]] FakePhysicalUsage physical_usage() const noexcept { return usage; }

    [[nodiscard]] ninferno::TransferWork state_copy_work() const noexcept { return {}; }

    void invalidate_resources() noexcept { advance_revision(); }

    std::vector<std::pair<std::uint32_t, std::vector<FakeTargetDecision>>> owner_decisions;
    std::size_t required_pressure_actions       = 0;
    std::size_t eviction_pressure_action_units  = 1;
    std::size_t retained_pressure_action_units  = 1; // of a decision that evicts nobody
    std::uint32_t private_pressure_alternatives = 1;
    std::optional<std::size_t> pressure_optional_target_capacity;
    std::uint64_t pressure_action_immediate_ns      = 100'000'000;
    std::uint32_t pressure_action_degradation_units = 1;
    bool include_cumulative_private_target          = false;
    bool combined_target_cancels_pressure_copy      = false;
    std::optional<std::uint64_t> pressure_target_immediate_ns_override;
    std::optional<std::uint64_t> required_action_id;
    // Projection work each pressure assessment reports beyond its outcomes: the planner charges
    // it to the search budget (one work unit, about 1 us nominal, each).
    std::uint32_t pressure_assessment_work               = 0;
    // Sleeps in every pressure assessment: a slow host, which must not change any plan.
    std::uint32_t pressure_assessment_delay_us           = 0;
    std::uint64_t pressure_checkpoint_recovery_ns        = 100;
    bool require_evictions                               = false;
    bool abort_start                                     = false;
    bool abort_progress                                  = false;
    bool malform_last_private_victim                     = false;
    bool malform_last_capture_private_victim             = false;
    bool malform_private_checkpoint_identity             = false;
    bool reverse_pressure_results                        = false;
    bool progress_in_progress_once                       = false;
    bool finish_fail_next                                = false;
    bool finish_release                                  = false;
    bool finish_with_rewrite                             = false;
    bool abort_capture_start                             = false;
    bool unsettled_state_fork                            = false;
    bool report_shared_source_summary                    = false;
    std::uint32_t reported_shared_active_references      = 0;
    ContextTransactionStatus capture_status              = ContextTransactionStatus::Published;
    FakeCaptureAssessment capture_assessment;
    FakeContinuationSummary capture_summary;
    FakePhysicalUsage usage;
    std::vector<ContextTransferObservation> transfer_observations;

    std::uint64_t admission_inspections       = 0;
    std::uint64_t pressure_planning_sessions  = 0;
    std::uint64_t pressure_target_assessments = 0;
    std::uint64_t start_calls                 = 0;
    std::uint64_t finish_calls                = 0;
    std::uint64_t finish_cancelled_calls      = 0;
    std::uint64_t abort_calls                 = 0;
    std::uint64_t skipped_captures            = 0;
    std::uint64_t released_sources                  = 0;
    mutable std::uint32_t inspected_capture_waiting = 0;
    mutable std::uint32_t capture_inspections       = 0;
    std::uint32_t reserved_capture_waiting          = 0;
    std::uint32_t pressured_capture_waiting         = 0;
    std::size_t pressure_target_count_peak    = 0;
    std::uint32_t finish_frontier             = 16;
    std::optional<std::uint32_t> finish_anchor;
    bool retained_source_fits = true;             // beside the request that goes on from it
    std::vector<std::uint32_t> anchors_that_free; // room for a capture, by their frontiers
    std::optional<CheckpointRef> reserved_replacement;
    std::uint32_t replaced_prefix = 0; // content of the shared one whose place a capture took
    std::set<std::uint32_t> crowded_replacements;  // contents whose place is of little use alone
    std::size_t crowded_pressure_actions      = 0; // what a capture needs there
    std::uint32_t started_source_id           = 0;
    PrivateSourceMode started_source_mode     = PrivateSourceMode::ConsumeToActive;
    std::vector<std::uint32_t> inspected_private_sources;
    std::vector<std::uint32_t> inspected_shared_sources;
    std::vector<std::vector<std::uint64_t>> seal_attempts;
    std::vector<std::uint64_t> started_action_ids;
    std::vector<std::uint32_t> selected_shared_capture_frontiers;
    std::vector<std::uint32_t> released_continuations;
    std::vector<std::uint32_t> released_shared_prefixes;
    std::uint32_t retained_main_pages = 1;
    // Pages a shared prefix returns by its id; an alias to a retained owner is {0, 0}.
    std::map<std::uint32_t, FakeDeviceKVPages> shared_pages;

private:
    void advance_revision() noexcept {
        if (++revision_.value == 0) { ++revision_.value; }
    }

    ProgramResourceRevision revision_{.value = 1};
    std::uint32_t planning_generation_ = 0;
    std::uint32_t next_sequence_id_    = 1;
    std::uint32_t next_shared_id_      = 1;
    std::array<std::uint32_t, 256> sequence_content_keys_{};
    TransactionKind transaction_kind_ = TransactionKind::None;
    FakePreparedPrompt pending_prompt_;
    std::optional<FakeResourcePlan> pending_plan_;
    bool capture_crowded_ = false; // of the capture last planned
    std::unique_ptr<FakeAdmissionCandidate> capture_pressure_candidate_;
    bool pending_capture_publish_shared_ = false;
    bool pending_capture_replaces_shared_ = false;
};

FakePressurePlanningSession::FakePressurePlanningSession(
    FakeProgram& program, std::span<const FakeAdmissionCandidate* const> candidates,
    std::span<const PlanningCandidateId> candidate_ids,
    std::span<const FakeContinuationHandle* const> private_owners,
    std::span<const PlanningOwnerId> private_owner_ids,
    std::span<const FakeSharedPrefixHandle* const> shared_owners,
    std::span<const PlanningOwnerId> shared_owner_ids)
    : program_(&program), revision_(program.resource_revision()) {
    require(!candidates.empty() && candidates.size() == candidate_ids.size(),
            "fake pressure session has no candidate identity");
    require(private_owners.size() == private_owner_ids.size() &&
                shared_owners.size() == shared_owner_ids.size(),
            "fake pressure owner arrays are not aligned");
    candidates_.assign(candidates.begin(), candidates.end());
    candidate_ids_.assign(candidate_ids.begin(), candidate_ids.end());
    for (std::size_t index = 0; index < private_owners.size(); ++index) {
        owners_.push_back(Owner{.private_handle = private_owners[index],
                                .id             = private_owner_ids[index],
                                .shared         = false});
    }
    for (std::size_t index = 0; index < shared_owners.size(); ++index) {
        owners_.push_back(Owner{
            .shared_handle = shared_owners[index], .id = shared_owner_ids[index], .shared = true});
    }
    std::sort(owners_.begin(), owners_.end(),
              [](const Owner& left, const Owner& right) { return left.id.value < right.id.value; });
    options_.resize(candidates_.size());
    options_populated_.resize(candidates_.size());
    for (std::size_t index = 0; index < candidates_.size(); ++index) {
        require(candidates_[index] != nullptr, "fake pressure candidate is null");
        targets_.push_back(Target{
            .candidate_index = static_cast<std::uint32_t>(index),
            .choices         = std::vector<std::uint16_t>(owners_.size(), 0),
            .stable_ordinal  = static_cast<std::uint32_t>(index),
        });
    }
    program.pressure_target_count_peak =
        std::max(program.pressure_target_count_peak, targets_.size());
    if (++program.planning_generation_ == 0) { ++program.planning_generation_; }
    ++program.pressure_planning_sessions;
    generation_ = program.planning_generation_;
}

bool FakePressurePlanningSession::valid(FakePressureTargetHandle target) const noexcept {
    return program_ != nullptr && target.generation == generation_ &&
           target.index < targets_.size() && program_->resource_revision() == revision_;
}

std::uint32_t FakePressurePlanningSession::candidate_index(PlanningCandidateId candidate) const {
    const auto found = std::find(candidate_ids_.begin(), candidate_ids_.end(), candidate);
    require(found != candidate_ids_.end(), "fake pressure candidate is foreign");
    return static_cast<std::uint32_t>(found - candidate_ids_.begin());
}

bool FakePressurePlanningSession::same_target(const Target& left,
                                              const Target& right) const noexcept {
    return left.candidate_index == right.candidate_index && left.choices == right.choices;
}

std::vector<FakeTargetDecision>
FakePressurePlanningSession::decisions_for(std::uint32_t selected_candidate,
                                           std::size_t owner_index) const {
    const FakeAdmissionCandidate& candidate = *candidates_.at(selected_candidate);
    const Owner& owner                      = owners_.at(owner_index);
    if ((!owner.shared && candidate.private_source_id != 0 &&
         candidate.private_source_id == owner.private_handle->id) ||
        (owner.shared && candidate.shared_source_id != 0 &&
         candidate.shared_source_id == owner.shared_handle->id)) {
        return {};
    }

    if (!owner.shared) {
        for (const auto& [id, decisions] : program_->owner_decisions) {
            if (id == owner.private_handle->id) { return decisions; }
        }
    }
    std::vector<FakeTargetDecision> decisions;
    if (!owner.shared) {
        for (std::uint32_t index = 0; index < program_->private_pressure_alternatives; ++index) {
            decisions.push_back(FakeTargetDecision{
                .id = 1000U + owner.private_handle->id + 10000U * static_cast<std::uint64_t>(index),
                .immediate_ns      = program_->pressure_action_immediate_ns,
                .degradation_units = program_->pressure_action_degradation_units,
            });
        }
        if (program_->include_cumulative_private_target) {
            decisions.push_back(FakeTargetDecision{
                .id                  = 5000U + owner.private_handle->id,
                .degradation_units   = 2,
                .dropped_checkpoints = 1,
            });
        }
        decisions.push_back(FakeTargetDecision{
            .id                  = 2000U + owner.private_handle->id,
            .degradation_units   = 4,
            .dropped_checkpoints = 1,
            .evicts_continuation = true,
        });
    } else {
        decisions.push_back(FakeTargetDecision{
            .id           = 3000U + owner.shared_handle->id,
            .shared_owner = true,
        });
        decisions.push_back(FakeTargetDecision{
            .id                  = 4000U + owner.shared_handle->id,
            .degradation_units   = 4,
            .dropped_checkpoints = 1,
            .evicts_continuation = true,
            .shared_owner        = true,
        });
    }
    return decisions;
}

void FakePressurePlanningSession::populate_options(std::uint32_t selected_candidate) {
    require(selected_candidate < candidates_.size(), "fake pressure candidate index is invalid");
    if (options_populated_[selected_candidate] != 0) { return; }
    options_[selected_candidate].resize(owners_.size());
    for (std::size_t index = 0; index < owners_.size(); ++index) {
        options_[selected_candidate][index] = decisions_for(selected_candidate, index);
    }
    options_populated_[selected_candidate] = 1;
}

FakePressureTargetHandle
FakePressurePlanningSession::identity_target(PlanningCandidateId candidate) const {
    return FakePressureTargetHandle{.generation = generation_, .index = candidate_index(candidate)};
}

FakePressureTargetHandle FakePressurePlanningSession::identity_target() const {
    require(candidates_.size() == 1, "fake capture pressure domain has multiple candidates");
    return FakePressureTargetHandle{.generation = generation_, .index = 0};
}

FakePressureTargetHandle
FakePressurePlanningSession::root_maximal_target(PlanningCandidateId candidate) {
    const std::uint32_t selected = candidate_index(candidate);
    populate_options(selected);
    Target maximal{
        .candidate_index = selected,
        .choices         = std::vector<std::uint16_t>(owners_.size(), 0),
        .root_maximal    = true,
    };
    for (std::size_t index = 0; index < owners_.size(); ++index) {
        maximal.choices[index] = static_cast<std::uint16_t>(options_[selected][index].size());
    }
    auto found = std::find_if(targets_.begin(), targets_.end(),
                              [&](const Target& target) { return same_target(target, maximal); });
    if (found != targets_.end()) {
        found->root_maximal = true;
        return FakePressureTargetHandle{
            .generation = generation_,
            .index      = static_cast<std::uint32_t>(found - targets_.begin()),
        };
    }
    maximal.stable_ordinal = static_cast<std::uint32_t>(targets_.size());
    targets_.push_back(std::move(maximal));
    return FakePressureTargetHandle{
        .generation = generation_,
        .index      = static_cast<std::uint32_t>(targets_.size() - 1U),
    };
}

FakePressureTargetHandle
FakePressurePlanningSession::maximal_target(PlanningCandidateId candidate) {
    const auto target                   = root_maximal_target(candidate);
    targets_[target.index].root_maximal = false;
    return target;
}

FakePressurePlanningSession::Cursor
FakePressurePlanningSession::begin_construction(FakePressureTargetHandle handle, bool restore) {
    require(valid(handle) && !scratch_live_, "invalid fake construction parent");
    Cursor cursor;
    cursor.target     = targets_[handle.index];
    cursor.restore    = restore;
    cursor.generation = ++construction_generation_;
    populate_options(cursor.target.candidate_index);
    return cursor;
}

ninferno::runtime::PressureConstructionStep
FakePressurePlanningSession::next_construction_option(Cursor& cursor) {
    if (cursor.next_option < cursor.options.size()) {
        auto index = static_cast<std::uint32_t>(cursor.next_option++);
        return {.guidance = guidance_for(cursor.options[index]),
                .option   = {.cursor_generation = cursor.generation,
                             .scan_generation   = cursor.scan,
                             .index             = index}};
    }
    if (cursor.next_owner == owners_.size()) { return {.exhausted = true}; }
    const auto owner         = cursor.next_owner++;
    const auto& alternatives = options_[cursor.target.candidate_index][owner];
    const auto current       = cursor.target.choices[owner];
    for (std::size_t choice = cursor.restore ? 0 : 1; choice <= alternatives.size(); ++choice) {
        if (choice == current) { continue; }
        if (!cursor.restore && current != 0 &&
            (alternatives[current - 1].evicts_continuation ||
             !alternatives[choice - 1].evicts_continuation)) {
            continue;
        }
        Target child         = cursor.target;
        child.choices[owner] = static_cast<std::uint16_t>(choice);
        child.root_maximal   = false;
        cursor.options.push_back(std::move(child));
    }
    return {};
}

void FakePressurePlanningSession::choose_construction(
    Cursor& cursor, ninferno::runtime::PressureConstructionOptionId id) {
    require(id.cursor_generation == cursor.generation && id.scan_generation == cursor.scan &&
                id.index < cursor.options.size(),
            "stale fake construction option");
    cursor.target = cursor.options[id.index];
    cursor.options.clear();
    cursor.next_owner = cursor.next_option = 0;
    ++cursor.scan;
}

std::optional<FakePressureTargetHandle>
FakePressurePlanningSession::construction_target(const Cursor& cursor) {
    auto found = std::find_if(targets_.begin(), targets_.end(), [&](const Target& other) {
        return same_target(other, cursor.target);
    });
    if (found == targets_.end()) {
        if (targets_.size() >= candidates_.size() + 1U + 4096U) { return std::nullopt; }
        auto target           = cursor.target;
        target.stable_ordinal = static_cast<std::uint32_t>(targets_.size());
        targets_.push_back(std::move(target));
        program_->pressure_target_count_peak =
            std::max(program_->pressure_target_count_peak, targets_.size());
        return FakePressureTargetHandle{.generation = generation_,
                                        .index = static_cast<std::uint32_t>(targets_.size() - 1)};
    }
    return FakePressureTargetHandle{.generation = generation_,
                                    .index = static_cast<std::uint32_t>(found - targets_.begin())};
}

ninferno::runtime::PressureTargetGuidance
FakePressurePlanningSession::guidance(FakePressureTargetHandle handle) {
    require(valid(handle) && !scratch_live_, "fake pressure guidance is stale");
    return guidance_for(targets_[handle.index]);
}

ninferno::runtime::PressureTargetGuidance
FakePressurePlanningSession::guidance_for(const Target& target) {
    populate_options(target.candidate_index);
    const FakeAdmissionCandidate& candidate = *candidates_[target.candidate_index];
    guidance_outcomes_.clear();
    std::vector<FakeTargetDecision> selected;
    std::uint32_t degradation_units = 0;
    std::uint32_t dropped           = 0;
    for (std::size_t index = 0; index < owners_.size(); ++index) {
        const std::uint16_t choice = target.choices[index];
        if (choice == 0) { continue; }
        const auto& alternatives = options_[target.candidate_index][index];
        require(choice <= alternatives.size(), "fake pressure guidance choice is invalid");
        const FakeTargetDecision& decision = alternatives[choice - 1U];
        selected.push_back(decision);
        degradation_units += decision.degradation_units;
        dropped += decision.dropped_checkpoints;
        guidance_outcomes_.push_back(ninferno::runtime::PressureOwnerOutcome{
            .owner               = owners_[index].id,
            .disposition         = decision.evicts_continuation ? VictimDisposition::Evicted
                                                                : VictimDisposition::Retained,
            .degradation_units   = decision.degradation_units,
            .dropped_checkpoints = decision.dropped_checkpoints,
        });
    }
    MaterializationMachineWork machine = candidate.identity.machine_work;
    const bool combined_copy_cancelled =
        program_->combined_target_cancels_pressure_copy && selected.size() > 1U &&
        std::none_of(selected.begin(), selected.end(),
                     [](const auto& decision) { return decision.evicts_continuation; });
    if (!selected.empty() && program_->pressure_target_immediate_ns_override) {
        const auto optimistic = machine.optimistic_candidate_transfers;
        set_fake_machine_costs(machine, 0, *program_->pressure_target_immediate_ns_override);
        machine.optimistic_candidate_transfers = optimistic;
    } else if (combined_copy_cancelled) {
        ++machine.pressure_transfers[2].payload_bytes;
    } else {
        for (const FakeTargetDecision& decision : selected) {
            machine.pressure_transfers[2].payload_bytes += decision.immediate_ns;
            ++machine.pressure_transfers[2].copy_operations;
        }
    }
    const std::size_t selected_units = program_->pressure_units(selected);
    const std::size_t needed         = program_->needed_pressure_actions();
    const std::size_t remaining      = selected_units >= needed ? 0 : needed - selected_units;
    return ninferno::runtime::PressureTargetGuidance{
        .physical =
            {
                .unsatisfied_constraints   = remaining == 0 ? 0U : 1U,
                .estimated_remaining_steps = static_cast<std::uint32_t>(remaining),
                .normalized_residual_q20   = static_cast<std::uint64_t>(remaining) << 20U,
            },
        .estimated_machine_work     = machine,
        .owner_outcomes             = guidance_outcomes_,
        .candidate                  = candidate_ids_[target.candidate_index],
        .stable_target_ordinal      = target.stable_ordinal,
        .degradation_units          = degradation_units,
        .dropped_checkpoints        = dropped,
        .source_mode                = candidate.source_mode,
        .recovery_estimate_complete = true,
    };
}

FakeAssessedPressureTarget FakePressurePlanningSession::assess(FakePressureTargetHandle handle) {
    require(valid(handle) && !scratch_live_, "fake pressure assessment is stale");
    if (program_->pressure_assessment_delay_us != 0) {
        std::this_thread::sleep_for(
            std::chrono::microseconds(program_->pressure_assessment_delay_us));
    }
    ++program_->pressure_target_assessments;
    const Target& target = targets_[handle.index];
    populate_options(target.candidate_index);
    const FakeAdmissionCandidate& candidate = *candidates_[target.candidate_index];
    assessment_outcomes_.clear();
    assessment_impacts_.clear();
    assessment_recovery_work_.clear();
    assessment_recovery_work_.reserve(2U * owners_.size());
    std::vector<FakeTargetDecision> selected;
    std::uint32_t degradation_units = 0;
    std::uint32_t dropped           = 0;
    bool expandable                 = false;
    for (std::size_t index = 0; index < owners_.size(); ++index) {
        const std::uint16_t choice = target.choices[index];
        const auto& alternatives   = options_[target.candidate_index][index];
        if (choice == 0) {
            expandable = expandable || !alternatives.empty();
            continue;
        }
        require(choice <= alternatives.size(), "fake pressure target choice is invalid");
        const FakeTargetDecision& decision = alternatives[choice - 1U];
        selected.push_back(decision);
        degradation_units += decision.degradation_units;
        dropped += decision.dropped_checkpoints;
        assessment_outcomes_.push_back(ninferno::runtime::PressureOwnerOutcome{
            .owner               = owners_[index].id,
            .disposition         = decision.evicts_continuation ? VictimDisposition::Evicted
                                                                : VictimDisposition::Retained,
            .degradation_units   = decision.degradation_units,
            .dropped_checkpoints = decision.dropped_checkpoints,
        });
        const auto append_checkpoint_outcome = [&](CheckpointRef checkpoint, bool survives) {
            assessment_recovery_work_.push_back(
                fake_recovery_work(survives ? 0 : program_->pressure_checkpoint_recovery_ns));
            assessment_impacts_.push_back(ninferno::runtime::PressureCheckpointRecoveryImpact{
                .owner                = owners_[index].id,
                .checkpoint           = checkpoint,
                .target_recovery_work = std::span<const CheckpointRecoveryAlternativeWork>(
                    &assessment_recovery_work_.back(), 1),
                .survives = survives,
            });
        };
        const bool endpoint_survives =
            !decision.evicts_continuation && decision.dropped_checkpoints == 0;
        append_checkpoint_outcome(
            CheckpointRef{.kind     = owners_[index].shared ? CheckpointKind::SharedStablePrefix
                                                            : CheckpointKind::SessionEndpoint,
                          .frontier = owners_[index].shared ? owners_[index].shared_handle->frontier
                                                            : program_->finish_frontier,
                          .ordinal  = 0},
            endpoint_survives);
        if (!owners_[index].shared && program_->finish_with_rewrite) {
            append_checkpoint_outcome(CheckpointRef{.kind     = CheckpointKind::TurnClosure,
                                                    .frontier = program_->finish_frontier - 1U,
                                                    .ordinal  = 0},
                                      !decision.evicts_continuation);
        }
        if (!decision.evicts_continuation) { expandable = true; }
    }

    MaterializationMachineWork machine = candidate.identity.machine_work;
    const bool combined_copy_cancelled =
        program_->combined_target_cancels_pressure_copy && selected.size() > 1U &&
        std::none_of(selected.begin(), selected.end(),
                     [](const auto& decision) { return decision.evicts_continuation; });
    if (!selected.empty() && program_->pressure_target_immediate_ns_override) {
        const auto optimistic = machine.optimistic_candidate_transfers;
        set_fake_machine_costs(machine, 0, *program_->pressure_target_immediate_ns_override);
        machine.optimistic_candidate_transfers = optimistic;
    } else if (combined_copy_cancelled) {
        // The complete target removes a transfer required by each partial target.  This models
        // source Move replacing Fork, a later eviction cancelling an earlier D2H, or two physical
        // actions coalescing into one direct stage.  Exact target cost is therefore intentionally
        // non-monotonic along the search edge.
        ++machine.pressure_transfers[2].payload_bytes;
    } else {
        for (const FakeTargetDecision& decision : selected) {
            machine.pressure_transfers[2].payload_bytes += decision.immediate_ns;
            ++machine.pressure_transfers[2].copy_operations;
        }
    }
    const bool identity  = selected.empty();
    std::uint64_t digest = candidate.identity.assessment_digest;
    if (!identity) {
        digest = ninferno::fnv::kOffset;
        for (const std::uint16_t choice : target.choices) {
            digest = ninferno::fnv::mix(digest, choice);
        }
        digest ^= target.candidate_index;
    }
    ninferno::runtime::PressureTargetAssessment assessment{
        .physical_status       = program_->target_feasible(selected)
                                     ? ninferno::runtime::MaterializationPhysicalStatus::Feasible
                                     : ninferno::runtime::MaterializationPhysicalStatus::Infeasible,
        .source_mode           = candidate.source_mode,
        .machine_work          = machine,
        .owner_outcomes        = assessment_outcomes_,
        .checkpoint_impacts    = assessment_impacts_,
        .candidate             = candidate_ids_[target.candidate_index],
        .stable_target_ordinal = target.stable_ordinal,
        .degradation_units     = degradation_units,
        .dropped_checkpoints   = dropped,
        .projection_work   = 1U + assessment_outcomes_.size() + program_->pressure_assessment_work,
        .assessment_digest = digest,
        .expandable        = expandable,
        .root_maximal      = target.root_maximal,
    };
    return FakeAssessedPressureTarget(handle, assessment);
}

FakePreparedPressureExpansion
FakePressurePlanningSession::prepare_expansion(FakePressureTargetHandle handle,
                                               std::uint32_t maximum_owners) {
    require(valid(handle) && !scratch_live_, "fake pressure expansion is stale");
    const Target& parent = targets_[handle.index];
    populate_options(parent.candidate_index);
    expansion_scratch_.clear();
    prepared_parent_    = handle.index;
    prepared_owner_end_ = static_cast<std::uint32_t>(std::min<std::size_t>(
        owners_.size(), static_cast<std::size_t>(parent.next_expansion_owner) + maximum_owners));
    for (std::size_t owner = parent.next_expansion_owner; owner < prepared_owner_end_; ++owner) {
        const std::uint16_t current = parent.choices[owner];
        const auto& alternatives    = options_[parent.candidate_index][owner];
        if (current == 0) {
            for (std::size_t choice = 1; choice <= alternatives.size(); ++choice) {
                Target child               = parent;
                child.choices[owner]       = static_cast<std::uint16_t>(choice);
                child.root_maximal         = false;
                child.next_expansion_owner = 0;
                if (std::none_of(expansion_scratch_.begin(), expansion_scratch_.end(),
                                 [&](const Target& prior) { return same_target(prior, child); })) {
                    expansion_scratch_.push_back(std::move(child));
                }
            }
        } else if (current <= alternatives.size() &&
                   !alternatives[current - 1U].evicts_continuation) {
            Target child               = parent;
            child.choices[owner]       = static_cast<std::uint16_t>(alternatives.size());
            child.root_maximal         = false;
            child.next_expansion_owner = 0;
            if (std::none_of(expansion_scratch_.begin(), expansion_scratch_.end(),
                             [&](const Target& prior) { return same_target(prior, child); })) {
                expansion_scratch_.push_back(std::move(child));
            }
        }
    }
    std::uint32_t new_count = 0;
    for (const Target& child : expansion_scratch_) {
        if (std::none_of(targets_.begin(), targets_.end(),
                         [&](const Target& prior) { return same_target(prior, child); })) {
            ++new_count;
        }
    }
    if (++scratch_generation_ == 0) { ++scratch_generation_; }
    scratch_live_ = true;
    return FakePreparedPressureExpansion(generation_, scratch_generation_, new_count);
}

FakePressureExpansionView
FakePressurePlanningSession::commit_expansion(FakePreparedPressureExpansion&& prepared) {
    require(scratch_live_ && prepared.generation == generation_ &&
                prepared.scratch_generation == scratch_generation_,
            "fake prepared expansion is stale");
    if (program_->pressure_optional_target_capacity) {
        const std::size_t maximum =
            candidates_.size() + 1U + *program_->pressure_optional_target_capacity;
        if (prepared.new_count > maximum - std::min(maximum, targets_.size())) {
            throw std::length_error("prepared pressure expansion exceeds the target arena");
        }
    }
    committed_children_.clear();
    std::uint32_t new_count = 0;
    for (Target& child : expansion_scratch_) {
        auto found          = std::find_if(targets_.begin(), targets_.end(),
                                           [&](const Target& prior) { return same_target(prior, child); });
        std::uint32_t index = 0;
        if (found == targets_.end()) {
            child.stable_ordinal = static_cast<std::uint32_t>(targets_.size());
            targets_.push_back(std::move(child));
            index = static_cast<std::uint32_t>(targets_.size() - 1U);
            ++new_count;
        } else {
            index = static_cast<std::uint32_t>(found - targets_.begin());
        }
        committed_children_.push_back(
            FakePressureTargetHandle{.generation = generation_, .index = index});
    }
    program_->pressure_target_count_peak =
        std::max(program_->pressure_target_count_peak, targets_.size());
    require(new_count == prepared.new_count, "fake expansion count changed before commit");
    expansion_scratch_.clear();
    scratch_live_                                   = false;
    targets_[prepared_parent_].next_expansion_owner = prepared_owner_end_;
    return FakePressureExpansionView{
        .children            = committed_children_,
        .new_canonical_count = new_count,
        .complete            = prepared_owner_end_ == owners_.size(),
    };
}

void FakePressurePlanningSession::discard_expansion(
    FakePreparedPressureExpansion&& prepared) noexcept {
    if (scratch_live_ && prepared.generation == generation_ &&
        prepared.scratch_generation == scratch_generation_) {
        expansion_scratch_.clear();
        scratch_live_ = false;
    }
}

PrefillWork FakePressurePlanningSession::shared_capture_split_prefill_work(
    const FakeAssessedPressureTarget&, const FakePreparedPrompt&,
    std::span<const std::uint32_t> frontiers) const {
    return PrefillWork{.attention_pairs = static_cast<std::uint64_t>(frontiers.size()) * 100U};
}

std::optional<FakeResourcePlan>
FakePressurePlanningSession::seal(FakeAssessedPressureTarget&& assessed, const FakePreparedPrompt&,
                                  ninferno::runtime::FinalScheduleIntent intent) {
    const FakePressureTargetHandle handle = assessed.target_;
    require(valid(handle) && !scratch_live_, "fake pressure seal is stale");
    const Target& target   = targets_[handle.index];
    const auto& assessment = assessed.assessment_;
    if (assessment.physical_status != ninferno::runtime::MaterializationPhysicalStatus::Feasible) {
        return std::nullopt;
    }
    assessed.target_.generation = 0;
    FakeResourcePlan plan(*candidates_[target.candidate_index], revision_);
    std::vector<std::uint64_t> action_ids;
    for (std::size_t index = 0; index < owners_.size(); ++index) {
        const std::uint16_t choice = target.choices[index];
        if (choice == 0) { continue; }
        const FakeTargetDecision& decision = options_[target.candidate_index][index][choice - 1U];
        action_ids.push_back(decision.id);
        if (owners_[index].shared) {
            plan.shared_actions.push_back(decision);
            plan.shared_owner_ids.push_back(owners_[index].shared_handle->id);
            plan.shared_planning_ids.push_back(owners_[index].id);
        } else {
            plan.private_actions.push_back(decision);
            plan.private_owner_ids.push_back(owners_[index].private_handle->id);
            plan.private_planning_ids.push_back(owners_[index].id);
        }
    }
    program_->selected_shared_capture_frontiers.assign(intent.shared_capture_frontiers.begin(),
                                                       intent.shared_capture_frontiers.end());
    program_->seal_attempts.push_back(std::move(action_ids));
    return plan;
}

std::optional<FakeResourcePlan>
FakePressurePlanningSession::seal_capture(FakeAssessedPressureTarget&& assessed) {
    return seal(std::move(assessed), FakePreparedPrompt{}, {});
}

std::optional<FakeResourcePlan>
FakePressurePlanningSession::seal(FakeAssessedPressureTarget&& assessed) {
    return seal_capture(std::move(assessed));
}

FakePressurePlanningSession
FakeProgram::begin_pressure_planning(std::span<const FakeAdmissionCandidate* const> candidates,
                                     std::span<const PlanningCandidateId> candidate_ids,
                                     std::span<const FakeContinuationHandle* const> private_owners,
                                     std::span<const PlanningOwnerId> private_owner_ids,
                                     std::span<const FakeSharedPrefixHandle* const> shared_owners,
                                     std::span<const PlanningOwnerId> shared_owner_ids) {
    return FakePressurePlanningSession(*this, candidates, candidate_ids, private_owners,
                                       private_owner_ids, shared_owners, shared_owner_ids);
}

struct FakeModelContract {
    using Program                    = FakeProgram;
    using PreparedPrompt             = FakePreparedPrompt;
    using RequestBasePlan            = FakeRequestBasePlan;
    using AdmissionCandidate         = FakeAdmissionCandidate;
    using ResourcePlan               = FakeResourcePlan;
    using PersistentBackfillProof    = FakePersistentBackfillProof;
    using SequenceHandle             = FakeSequenceHandle;
    using ContinuationHandle         = FakeContinuationHandle;
    using SharedPrefixHandle         = FakeSharedPrefixHandle;
    using CaptureOffer               = FakeCaptureOffer;
    using ContinuationSummary        = FakeContinuationSummary;
    using SharedPrefixSummary        = FakeSharedPrefixSummary;
    using CaptureAssessment          = FakeCaptureAssessment;
    using CapturePressurePlan        = FakeResourcePlan;
    using ActiveCaptureResult        = FakeActiveCaptureResult;
    using ContextTransactionProgress = FakeContextTransactionProgress;
    using MaterializationResult      = FakeMaterializationResult;
    using StartResult                = FakeStartResult;
    using FinishResult               = FakeFinishResult;
    using AbortResult                = FakeAbortResult;
    using PressureTargetHandle       = FakePressureTargetHandle;
    using AssessedPressureTarget     = FakeAssessedPressureTarget;
    using CommitResult               = FakeCommitResult;
    using DiscardResult              = FakeDiscardResult;
    using CacheSessionKey            = FakeCacheSessionKey;
};

using FakeManager = ninferno::runtime::ResourceManager<FakeModelContract>;

FakeManager make_manager(std::uint32_t lanes = 1, std::uint32_t private_capacity = 4,
                         std::uint32_t shared_capacity = 0, bool cache_enabled = true,
                         std::uint64_t cost_scale = 1) {
    return FakeManager(lanes, private_capacity, shared_capacity, cache_enabled, 2,
                       test_cost_model(cost_scale));
}

struct ActiveRequest {
    LaneId lane;
    FakeSequenceHandle sequence;
};

ActiveRequest start_active(FakeManager& manager, FakeProgram& program, std::uint32_t content_key,
                           const FakeRequestBasePlan& base, std::uint64_t publication_order) {
    auto inspection =
        manager.inspect(program, FakePreparedPrompt{content_key}, base, publication_order);
    require(inspection.choice.has_value(), "request did not produce an admission choice");
    const LaneId lane   = inspection.choice->destination();
    const auto reserved = manager.reserve_materialization(program, std::move(*inspection.choice),
                                                          FakePreparedPrompt{content_key}, {});
    require(reserved == FakeManager::MaterializationReserveResult::Reserved,
            "request materialization was not reserved");
    auto outcome = [&]() -> FakeManager::MaterializationOutcome {
        auto progress = manager.progress_context_transaction(program, {});
        if (!std::holds_alternative<ContextTransactionInProgress>(progress)) {
            return std::get<FakeManager::MaterializationOutcome>(std::move(progress));
        }
        auto completed = manager.progress_context_transaction(program, {});
        return std::get<FakeManager::MaterializationOutcome>(std::move(completed));
    }();
    require(outcome.status == ContextTransactionStatus::Published && outcome.activation,
            "request materialization did not publish");
    auto activation                   = std::move(*outcome.activation);
    const FakeSequenceHandle sequence = activation.sequence();
    manager.adopt(program, std::move(activation));
    require(manager.lane_state(lane) == ninferno::runtime::LogicalLaneState::Active,
            "published lane was not adopted as active");
    return ActiveRequest{.lane = lane, .sequence = sequence};
}

void test_private_portfolio_loss_keeps_checkpoint_identity_fixed() {
    using ninferno::runtime::ContextPortfolioCheckpointValue;
    using ninferno::runtime::ContextPortfolioOwnerPolicy;
    using ninferno::runtime::ContextPortfolioValue;

    const std::array owners{
        ContextPortfolioOwnerPolicy{.owner         = PlanningOwnerId{.value = 0},
                                    .expected_uses = 4 * kPaceUnit},
    };
    const std::array checkpoints{
        ContextPortfolioCheckpointValue{
            .owner                = PlanningOwnerId{.value = 0},
            .rebuild_ns           = 1000,
            .baseline_recovery_ns = 100,
            .target_recovery_ns   = 100,
        },
        ContextPortfolioCheckpointValue{
            .owner                = PlanningOwnerId{.value = 0},
            .rebuild_ns           = 800,
            .baseline_recovery_ns = 100,
            .target_recovery_ns   = 800,
        },
    };
    ContextPortfolioValue value;
    const auto result = value.fold(owners, checkpoints);
    require(result.baseline_public_value == 0 && result.target_public_value == 0 &&
                result.private_transition_loss == 2800 && !result.saturated,
            "a surviving endpoint masked loss of an earlier private checkpoint");
}

void test_portfolio_demand_and_owner_aggregation() {
    using ninferno::runtime::ContextPortfolioCheckpointValue;
    using ninferno::runtime::ContextPortfolioOwnerPolicy;
    using ninferno::runtime::ContextPortfolioValue;

    {
        const std::array owners{ContextPortfolioOwnerPolicy{.owner = PlanningOwnerId{.value = 0}}};
        const std::array checkpoints{
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 0},
                .demand_mask          = 1,
                .rebuild_ns           = 1000,
                .baseline_recovery_ns = 200,
                .target_recovery_ns   = 500,
            },
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 0},
                .demand_mask          = 1,
                .rebuild_ns           = 800,
                .baseline_recovery_ns = 200,
                .target_recovery_ns   = 400,
            },
        };
        ContextPortfolioValue value;
        const auto result = value.fold(owners, checkpoints);
        require(result.baseline_public_value == 800 && result.target_public_value == 500 &&
                    result.private_transition_loss == 0,
                "nested checkpoints counted one empirical demand more than once");
    }

    {
        const std::array owners{
            ContextPortfolioOwnerPolicy{.owner         = PlanningOwnerId{.value = 0},
                                        .expected_uses = 1 * kPaceUnit},
            ContextPortfolioOwnerPolicy{.owner         = PlanningOwnerId{.value = 1},
                                        .expected_uses = 4 * kPaceUnit},
        };
        const std::array checkpoints{
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 0},
                .rebuild_ns           = 1000,
                .baseline_recovery_ns = 100,
                .target_recovery_ns   = 400,
            },
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 1},
                .rebuild_ns           = 1000,
                .baseline_recovery_ns = 100,
                .target_recovery_ns   = 200,
            },
        };
        ContextPortfolioValue value;
        const auto result = value.fold(owners, checkpoints);
        require(result.private_transition_loss == 700,
                "private checkpoint transition losses were not summed across owners");
    }

    // A system prompt that two requests to come may begin with, one of them eight times.
    {
        const std::array owners{ContextPortfolioOwnerPolicy{.owner = PlanningOwnerId{.value = 0}}};
        std::array checkpoints{ContextPortfolioCheckpointValue{
            .owner                = PlanningOwnerId{.value = 0},
            .demand_mask          = 1ULL << 40U | 1ULL,
            .rebuild_ns           = 1000,
            .baseline_recovery_ns = 200,
            .target_recovery_ns   = 1000,
        }};
        ninferno::runtime::PortfolioDemandUses uses;
        uses.of[40]       = 8 * kPaceUnit;
        const auto result = ContextPortfolioValue{}.fold(owners, checkpoints, uses);
        require(result.baseline_public_value == 9 * 800 && result.target_public_value == 0,
                "a request expected eight times counted as another number of requests");
    }

    // A conversation, and the system prompt its last turn began with.
    const std::array owners{
        ContextPortfolioOwnerPolicy{.owner         = PlanningOwnerId{.value = 0},
                                    .expected_uses = 2 * kPaceUnit},
        ContextPortfolioOwnerPolicy{.owner = PlanningOwnerId{.value = 1}},
    };
    const auto losses = [&](bool conversation, bool prompt) {
        const std::array checkpoints{
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 0},
                .demand_mask          = 1,
                .own_demand           = 1,
                .rebuild_ns           = 1000,
                .baseline_recovery_ns = 100,
                .target_recovery_ns   = conversation ? 1000U : 100U,
            },
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 1},
                .demand_mask          = 1,
                .rebuild_ns           = 600,
                .baseline_recovery_ns = 100,
                .target_recovery_ns   = prompt ? 600U : 100U,
            },
        };
        const auto result = ContextPortfolioValue{}.fold(owners, checkpoints);
        return std::pair{result.baseline_public_value - result.target_public_value,
                         result.private_transition_loss};
    };
    require(losses(true, false) == std::pair<std::uint64_t, std::uint64_t>{0, 1800},
            "the last turn of a conversation counted beside the next one expected of it");
    require(losses(false, true) == std::pair<std::uint64_t, std::uint64_t>{0, 0},
            "a system prompt was asked for by a turn that has a state of its own");
    require(losses(true, true) == std::pair<std::uint64_t, std::uint64_t>{500, 1800},
            "a system prompt lost with its conversation was asked for by nobody");

    // A state that one turn in four goes on from stands in for the prompt as often.
    {
        std::array checkpoints{
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 0},
                .demand_mask          = 1,
                .own_demand           = 1,
                .use_share            = kPaceUnit / 4,
                .rebuild_ns           = 1200,
                .baseline_recovery_ns = 0,
                .target_recovery_ns   = 0,
            },
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 1},
                .demand_mask          = 1,
                .rebuild_ns           = 600,
                .baseline_recovery_ns = 0,
                .target_recovery_ns   = 600,
            },
        };
        const auto result = ContextPortfolioValue{}.fold(owners, checkpoints);
        require(result.baseline_public_value - result.target_public_value == 600 - 300,
                "a state that turns seldom go on from stands in for a system prompt");
        checkpoints[0].target_recovery_ns = 1200;
        checkpoints[1].target_recovery_ns = 0;
        require(ContextPortfolioValue{}.fold(owners, checkpoints).private_transition_loss == 600,
                "a state that turns seldom go on from counts for all of them");
    }

    // The other way round, a system prompt is captured: the conversation has no use for it.
    for (const bool kept : {true, false}) {
        const std::array checkpoints{
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 0},
                .demand_mask          = 1,
                .own_demand           = 1,
                .rebuild_ns           = 1000,
                .baseline_recovery_ns = kept ? 100U : 1000U,
                .target_recovery_ns   = kept ? 100U : 1000U,
            },
            ContextPortfolioCheckpointValue{
                .owner                = PlanningOwnerId{.value = 1},
                .demand_mask          = 1,
                .rebuild_ns           = 600,
                .baseline_recovery_ns = 600,
                .target_recovery_ns   = 100,
            },
        };
        const auto result = ContextPortfolioValue{}.fold(owners, checkpoints);
        require(result.target_public_value - result.baseline_public_value == (kept ? 0U : 500U),
                "a captured system prompt serves a turn that has a state of its own");
    }
}

// A forecast looks at what its target changes; the exact price folds the whole portfolio. One rule.
void test_portfolio_loss_of_a_change_is_that_of_the_whole_fold() {
    using namespace ninferno::runtime;
    std::mt19937 random(154);
    const auto draw = [&](std::uint32_t low, std::uint32_t high) {
        return std::uniform_int_distribution<std::uint32_t>(low, high)(random);
    };
    ContextPortfolioLoss loss;
    std::uint32_t lost = 0;
    for (std::uint32_t problem = 0; problem < 2000; ++problem) {
        std::vector<ContextPortfolioOwnerPolicy> owners;
        std::vector<ContextPortfolioCheckpointValue> checkpoints;
        const std::uint32_t count = draw(1, 6), first = draw(0, 2);
        for (std::uint32_t place = 0; place < count; ++place) {
            // Mostly numbered in order, as the ResourceManager does it.
            const PlanningOwnerId owner{.value = first == 2 ? 7 * (count - place) : place};
            const bool shared = draw(0, 2) == 0;
            owners.push_back({.owner                  = owner,
                              .expected_uses          = shared ? 0 : draw(1, 8 * kPaceUnit),
                              .explicit_shared_credit = shared && draw(0, 1) != 0});
            for (std::uint32_t left = draw(0, 3); left != 0; --left) {
                const std::uint32_t rebuild = draw(0, 1000);
                // Six requests to come, by either half of the mask.
                const PortfolioDemandMask demands =
                    PortfolioDemandMask{draw(0, 63) & draw(0, 63)} * 0x4'0000'0001ULL;
                checkpoints.push_back(
                    {.owner       = owner,
                     .demand_mask = demands,
                     .own_demand = shared ? 0 : demands & (PortfolioDemandMask{draw(0, 63)} << 34U),
                     .use_share  = draw(0, kPaceUnit),
                     .rebuild_ns = rebuild,
                     .baseline_recovery_ns = draw(0, rebuild + 10)});
            }
        }
        PortfolioDemandUses uses;
        for (std::uint32_t& of : uses.of) { of = draw(1, 4 * kPaceUnit); }
        loss.begin(owners, checkpoints, uses);
        for (std::uint32_t target = 0; target < 4; ++target) {
            for (auto& checkpoint : checkpoints) {
                checkpoint.target_recovery_ns = checkpoint.baseline_recovery_ns;
            }
            for (const ContextPortfolioOwnerPolicy& owner : owners) {
                if (draw(0, 2) == 0) { continue; }
                for (auto& checkpoint : checkpoints) {
                    if (checkpoint.owner == owner.owner && draw(0, 3) != 0) {
                        checkpoint.target_recovery_ns = draw(0, 1010);
                    }
                }
                loss.change(loss.place_of(owner.owner), [&](std::uint32_t index) {
                    return checkpoints[index].target_recovery_ns;
                });
            }
            const auto whole = ContextPortfolioValue{}.fold(owners, checkpoints, uses);
            const std::uint64_t of_public =
                whole.baseline_public_value > whole.target_public_value
                    ? whole.baseline_public_value - whole.target_public_value
                    : 0;
            const ContextPortfolioLoss::Loss change = loss.take();
            require(change.ns == of_public + whole.private_transition_loss && !change.saturated,
                    "a forecast priced a change differently from the whole portfolio");
            lost += of_public != 0 && whole.private_transition_loss != 0;
        }
    }
    require(lost > 2000, "the random targets lost next to nothing");
}

void test_shared_capture_subtracts_private_transition_loss() {
    using Planner = ninferno::runtime::CapturePublicationPlanner<FakeModelContract>;

    FakeProgram program;
    program.required_pressure_actions             = 1;
    program.require_evictions                     = true;
    program.pressure_target_immediate_ns_override = 0;
    FakeCaptureAssessment capture{
        .shared_evidence     = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .publishes_shared    = true,
        .physically_feasible = false,
    };
    FakeContinuationHandle owner{7, 0};
    const std::array<const FakeContinuationHandle*, 1> private_owners{&owner};
    const std::array<PlanningOwnerId, 1> private_owner_ids{PlanningOwnerId{.value = 0}};
    const std::array<Planner::OwnerPolicy, 1> owner_policies{
        Planner::OwnerPolicy{.owner = PlanningOwnerId{.value = 0}, .expected_uses = 4 * kPaceUnit},
    };
    const std::array<Planner::CheckpointPolicy, 1> checkpoint_policies{
        Planner::CheckpointPolicy{
            .owner                = PlanningOwnerId{.value = 0},
            .checkpoint           = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                                  .frontier = 16,
                                                  .ordinal  = 0},
            .rebuild_ns           = 1000,
            .baseline_recovery_ns = 0,
        },
    };

    Planner planner;
    const auto result = planner.plan(program, test_cost_model(),
                                     Planner::Input{
                                         .capture              = &capture,
                                         .private_owners       = private_owners,
                                         .private_owner_ids    = private_owner_ids,
                                         .shared_owners        = {},
                                         .shared_owner_ids     = {},
                                         .owner_policies       = owner_policies,
                                         .checkpoint_policies  = checkpoint_policies,
                                         .candidate_rebuild_ns = 1000,
                                     });
    require(result && result->immediate_ns == 0 && result->net_gain == 600,
            "shared capture gain did not subtract the private capability transition loss");
}

void test_private_capture_is_priced_by_the_shared_rule() {
    using Planner = ninferno::runtime::CapturePublicationPlanner<FakeModelContract>;

    // One inactive owner (retention weight 4) whose endpoint saves 1000 ns; evicting it leaves a
    // full rebuild (recovery 1000 ns) and loses 4 * 1000. A private checkpoint joining a continuation of the same weight is worth its own
    // saving times 4: it is published only when that is strictly larger than the loss.
    const auto plan = [](std::uint64_t candidate_rebuild_ns) {
        FakeProgram program;
        program.required_pressure_actions             = 1;
        program.require_evictions                     = true;
        program.pressure_target_immediate_ns_override = 0;
        program.pressure_checkpoint_recovery_ns       = 1000;
        const FakeCaptureAssessment capture{
            .publishes_private   = true,
            .physically_feasible = false,
        };
        FakeContinuationHandle owner{7, 0};
        const std::array<const FakeContinuationHandle*, 1> private_owners{&owner};
        const std::array<PlanningOwnerId, 1> private_owner_ids{PlanningOwnerId{.value = 0}};
        const std::array<Planner::OwnerPolicy, 1> owner_policies{
            Planner::OwnerPolicy{.owner         = PlanningOwnerId{.value = 0},
                                 .expected_uses = 4 * kPaceUnit},
        };
        const std::array<Planner::CheckpointPolicy, 1> checkpoint_policies{
            Planner::CheckpointPolicy{
                .owner                = PlanningOwnerId{.value = 0},
                .checkpoint           = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                                      .frontier = 16,
                                                      .ordinal  = 0},
                .rebuild_ns           = 1000,
                .baseline_recovery_ns = 0,
            },
        };
        Planner planner;
        return planner.plan(program, test_cost_model(),
                            Planner::Input{
                                .capture                 = &capture,
                                .private_owners          = private_owners,
                                .private_owner_ids       = private_owner_ids,
                                .shared_owners           = {},
                                .shared_owner_ids        = {},
                                .owner_policies          = owner_policies,
                                .checkpoint_policies     = checkpoint_policies,
                                .candidate_rebuild_ns    = candidate_rebuild_ns,
                                .candidate_expected_uses = 4 * kPaceUnit,
                                .candidate_recompute_ns  = candidate_rebuild_ns,
                            });
    };
    const auto worth = plan(2000);
    require(worth && worth->net_gain == 4 * 2000 - 4 * 1000 && worth->owner_outcomes.size() == 1 &&
                worth->owner_outcomes.front().disposition ==
                    ninferno::runtime::VictimDisposition::Evicted,
            "a private checkpoint worth more than its victim was not published over it");
    require(!plan(1000), "a private checkpoint worth exactly its victim's loss evicted it");
    require(!plan(500), "a private checkpoint worth less than its victim evicted it");
}

// A capture short of room takes the place of the cheapest of all the owners, however many there
// are. Once the options of forty conversations were more than the search would look at, and it kept
// nothing from then on. Where nobody can make room, the search ends with its work.
void test_a_capture_looks_at_every_owner() {
    using Planner = ninferno::runtime::CapturePublicationPlanner<FakeModelContract>;
    constexpr std::uint32_t kOwners = 80, kCheapest = 53;
    constexpr std::uint64_t kMs = 1'000'000;

    std::vector<FakeContinuationHandle> conversations;
    for (std::uint32_t id = 1; id <= kOwners; ++id) { conversations.emplace_back(id, 0U); }
    std::vector<const FakeContinuationHandle*> owners;
    std::vector<PlanningOwnerId> owner_ids;
    std::vector<Planner::OwnerPolicy> owner_policies;
    std::vector<Planner::CheckpointPolicy> checkpoint_policies;
    for (std::uint32_t index = 0; index < kOwners; ++index) {
        const PlanningOwnerId owner{.value = index};
        owners.push_back(&conversations[index]);
        owner_ids.push_back(owner);
        owner_policies.push_back({.owner = owner, .expected_uses = 4 * kPaceUnit});
        checkpoint_policies.push_back(
            {.owner      = owner,
             .checkpoint = {.kind = CheckpointKind::SessionEndpoint, .frontier = 16},
             .rebuild_ns = index == kCheapest ? 10 * kMs : (100 + index) * kMs});
    }
    const auto search = [&](std::size_t needed, Planner& planner) {
        FakeProgram program;
        program.required_pressure_actions             = needed;
        program.require_evictions                     = true;
        program.private_pressure_alternatives         = 0;
        program.pressure_target_immediate_ns_override = 0;
        program.pressure_checkpoint_recovery_ns       = 1000 * kMs;
        const FakeCaptureAssessment capture{.publishes_private   = true,
                                            .physically_feasible = false};
        return planner.plan(program, test_cost_model(),
                            {.capture                 = &capture,
                             .private_owners          = owners,
                             .private_owner_ids       = owner_ids,
                             .owner_policies          = owner_policies,
                             .checkpoint_policies     = checkpoint_policies,
                             .candidate_rebuild_ns    = 500 * kMs,
                             .candidate_expected_uses = 4 * kPaceUnit,
                             .candidate_recompute_ns  = 500 * kMs});
    };
    Planner planner;
    const auto found = search(1, planner);
    require(found && found->owner_outcomes.size() == 1 &&
                found->owner_outcomes.front().owner.value == kCheapest &&
                found->net_gain == 4 * 500 * kMs - 4 * 10 * kMs,
            "a capture did not take the place of the cheapest of eighty owners");
    require(planner.last_work() <= Planner::kDecisionWork,
            "the cheapest owner took more work than a decision has");
    require(!search(1000, planner), "a capture was planned where nobody can make room");
    require(planner.last_work() <= Planner::kDecisionWork,
            "a search without an end did not stop with its work");
}

// The lanes stand still while a capture copies: each that could run pays for it, and nobody does
// for what the private capture copies as well.
void test_a_capture_costs_the_lanes_that_wait_for_it() {
    using Planner               = ninferno::runtime::CapturePublicationPlanner<FakeModelContract>;
    constexpr std::uint64_t kMs = 1'000'000;

    const FakeContinuationHandle conversation(1U, 0U);
    const std::array owners{&conversation};
    const std::array owner_ids{PlanningOwnerId{.value = 0}};
    const std::array owner_policies{
        Planner::OwnerPolicy{.owner = owner_ids[0], .expected_uses = 4 * kPaceUnit}};
    const std::array checkpoint_policies{Planner::CheckpointPolicy{
        .owner      = owner_ids[0],
        .checkpoint = {.kind = CheckpointKind::SessionEndpoint, .frontier = 16},
        .rebuild_ns = 10 * kMs}};
    const FakeCaptureAssessment capture{.publishes_private = true, .physically_feasible = false};
    const auto net_gain = [&](std::uint32_t waiting, std::uint64_t baseline) {
        FakeProgram program;
        program.required_pressure_actions             = 1;
        program.require_evictions                     = true;
        program.private_pressure_alternatives         = 0;
        program.pressure_target_immediate_ns_override = 100 * kMs;
        program.pressure_checkpoint_recovery_ns       = 1000 * kMs;
        Planner planner;
        const auto found = planner.plan(program, test_cost_model(),
                                        {.capture                       = &capture,
                                         .private_owners                = owners,
                                         .private_owner_ids             = owner_ids,
                                         .owner_policies                = owner_policies,
                                         .checkpoint_policies           = checkpoint_policies,
                                         .candidate_rebuild_ns          = 500 * kMs,
                                         .candidate_expected_uses       = 4 * kPaceUnit,
                                         .candidate_recompute_ns        = 500 * kMs,
                                         .private_baseline_immediate_ns = baseline,
                                         .blocked_runnable_requests     = waiting});
        return found ? found->net_gain : 0U;
    };
    constexpr std::uint64_t kSaved = 4 * 500 * kMs - 4 * 10 * kMs;
    require(net_gain(0, 0) == kSaved - 100 * kMs && net_gain(3, 0) == kSaved - 400 * kMs,
            "a capture's copies cost one lane, however many wait for them");
    require(net_gain(30, 0) == 0, "a capture that costs the lanes more than it saves was made");
    require(net_gain(3, 100 * kMs) == kSaved && net_gain(3, 60 * kMs) == kSaved - 160 * kMs,
            "the copies that the private capture makes too were counted again");
}

void test_equal_lower_bound_does_not_short_circuit_tie_break() {
    using Planner = ninferno::runtime::MaterializationPlanner<FakeModelContract>;

    FakeProgram program;
    program.required_pressure_actions         = 1;
    program.pressure_action_immediate_ns      = 0;
    program.pressure_action_degradation_units = 0;

    FakeAdmissionCandidate incumbent;
    set_fake_machine_costs(incumbent.identity.machine_work, 1'000'000'000, 1'000'000'000);
    incumbent.identity.machine_work.candidate_transfers[2].copy_operations = 1;
    incumbent.identity.physical_status = ninferno::runtime::MaterializationPhysicalStatus::Feasible;
    incumbent.identity.source_mode       = PrivateSourceMode::ConsumeToActive;
    incumbent.identity.assessment_digest = 11;

    FakeAdmissionCandidate tied_pressure;
    set_fake_machine_costs(tied_pressure.identity.machine_work, 1'000'000'000, 1'000'000'000);
    tied_pressure.identity.physical_status =
        ninferno::runtime::MaterializationPhysicalStatus::Infeasible;
    tied_pressure.identity.source_mode       = PrivateSourceMode::ConsumeToActive;
    tied_pressure.identity.expandable        = true;
    tied_pressure.identity.assessment_digest = 22;

    std::array<Planner::CandidateInput, 2> candidates{
        Planner::CandidateInput{.candidate               = &incumbent,
                                .id                      = PlanningCandidateId{.value = 0},
                                .stable_ordinal          = 0,
                                .current_session_binding = false},
        Planner::CandidateInput{.candidate               = &tied_pressure,
                                .id                      = PlanningCandidateId{.value = 1},
                                .stable_ordinal          = 1,
                                .current_session_binding = true},
    };
    FakeContinuationHandle owner{7, 0};
    const std::array<const FakeContinuationHandle*, 1> private_owners{&owner};
    const std::array<PlanningOwnerId, 1> private_owner_ids{PlanningOwnerId{.value = 0}};
    const std::array<ninferno::runtime::MaterializationOwnerPolicy, 1> owner_policy{
        ninferno::runtime::MaterializationOwnerPolicy{.owner = PlanningOwnerId{.value = 0}},
    };
    const std::array<ninferno::runtime::MaterializationCheckpointPolicy, 1> checkpoint_policy{
        ninferno::runtime::MaterializationCheckpointPolicy{
            .owner      = PlanningOwnerId{.value = 0},
            .checkpoint = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                        .frontier = 16,
                                        .ordinal  = 0},
            .rebuild_ns = 100,
        },
    };

    Planner planner;
    const auto logical_goal = [](PlanningCandidateId, PrivateSourceMode,
                                 std::span<const ninferno::runtime::PressureOwnerOutcome>)
        -> std::optional<Planner::LogicalGoal> {
        return Planner::LogicalGoal{.publication_slot = 0};
    };
    const auto pressure_inputs = [&]() -> Planner::PressureInputs {
        return Planner::PressureInputs{
            .private_owners    = private_owners,
            .private_owner_ids = private_owner_ids,
            .shared_owners     = {},
            .shared_owner_ids  = {},
            .owner_policy      = owner_policy,
            .checkpoint_policy = checkpoint_policy,
        };
    };
    auto result = planner.plan(program, FakePreparedPrompt{}, test_cost_model(), candidates, 0,
                               pressure_inputs, logical_goal);

    require(result && result->candidate == PlanningCandidateId{.value = 1} &&
                program.pressure_planning_sessions == 1,
            "equal lower bound bypassed the pressure target that wins the stable tie-break");
}

void test_machine_cost_changes_selection_without_changing_physical_assessment() {
    using Planner = ninferno::runtime::MaterializationPlanner<FakeModelContract>;

    FakeProgram program;
    FakeAdmissionCandidate prefill_candidate;
    prefill_candidate.identity.machine_work.remaining_prefill_work.tokens = 10;
    prefill_candidate.identity.physical_status =
        ninferno::runtime::MaterializationPhysicalStatus::Feasible;
    prefill_candidate.identity.assessment_digest = 31;

    FakeAdmissionCandidate transfer_candidate;
    transfer_candidate.identity.machine_work.candidate_transfers[1] = {.payload_bytes   = 100,
                                                                       .copy_operations = 1};
    transfer_candidate.identity.machine_work.optimistic_candidate_transfers[1] = {
        .payload_bytes = 100, .copy_operations = 1};
    transfer_candidate.identity.physical_status =
        ninferno::runtime::MaterializationPhysicalStatus::Feasible;
    transfer_candidate.identity.assessment_digest = 32;

    const std::array<Planner::CandidateInput, 2> candidates{
        Planner::CandidateInput{.candidate      = &prefill_candidate,
                                .id             = PlanningCandidateId{.value = 0},
                                .stable_ordinal = 0},
        Planner::CandidateInput{.candidate      = &transfer_candidate,
                                .id             = PlanningCandidateId{.value = 1},
                                .stable_ordinal = 1},
    };
    const auto pressure_inputs = [] { return Planner::PressureInputs{}; };
    const auto logical_goal    = [](PlanningCandidateId, PrivateSourceMode,
                                 std::span<const ninferno::runtime::PressureOwnerOutcome>)
        -> std::optional<Planner::LogicalGoal> {
        return Planner::LogicalGoal{.publication_slot = 0};
    };

    auto prefill_expensive                 = test_cost_model();
    prefill_expensive.prefill.token_ns_q32 = 100U * ninferno::runtime::kContextCostQ32One;
    Planner first_planner;
    const auto first = first_planner.plan(program, FakePreparedPrompt{}, prefill_expensive,
                                          candidates, 0, pressure_inputs, logical_goal);

    auto transfer_expensive                 = test_cost_model();
    transfer_expensive.prefill.token_ns_q32 = ninferno::runtime::kContextCostQ32One;
    for (auto& direction : transfer_expensive.transfer) {
        direction.ns_per_byte_q32 = 100U * ninferno::runtime::kContextCostQ32One;
    }
    Planner second_planner;
    const auto second = second_planner.plan(program, FakePreparedPrompt{}, transfer_expensive,
                                            candidates, 0, pressure_inputs, logical_goal);

    require(first && first->candidate == PlanningCandidateId{.value = 1} && second &&
                second->candidate == PlanningCandidateId{.value = 0} &&
                prefill_candidate.identity.physical_status ==
                    ninferno::runtime::MaterializationPhysicalStatus::Feasible &&
                transfer_candidate.identity.physical_status ==
                    ninferno::runtime::MaterializationPhysicalStatus::Feasible,
            "machine cost policy changed physical assessment or failed to change selection");
}

// The deep-reuse pressure problem below, planned on a host whose assessments sleep
// `assessment_delay_us` (0: a fast host), reporting to `telemetry`.
struct DeepReusePlan {
    std::optional<PlanningCandidateId> candidate;
    std::vector<FakeTargetDecision> private_actions;
    ninferno::MaterializationDiagnostics diagnostics;
    std::uint64_t assessments = 0;
};

DeepReusePlan plan_deep_reuse(std::uint32_t assessment_delay_us               = 0,
                              ninferno::runtime::PlanningTelemetry* telemetry = nullptr) {
    using Planner = ninferno::runtime::MaterializationPlanner<FakeModelContract>;

    FakeProgram program;
    program.pressure_assessment_delay_us      = assessment_delay_us;
    program.required_pressure_actions         = 2;
    program.eviction_pressure_action_units    = 2;
    program.pressure_action_immediate_ns      = 1'000'000;
    program.pressure_action_degradation_units = 1;
    program.pressure_assessment_work          = 1'000;
    program.pressure_checkpoint_recovery_ns   = 8'000'000'000ULL;

    FakeAdmissionCandidate root;
    set_fake_machine_costs(root.identity.machine_work, 8'000'000'000ULL, 8'000'000'000ULL);
    root.identity.physical_status   = ninferno::runtime::MaterializationPhysicalStatus::Infeasible;
    root.identity.source_mode       = PrivateSourceMode::ConsumeToActive;
    root.identity.expandable        = true;
    root.identity.assessment_digest = 101;

    FakeAdmissionCandidate reuse;
    reuse.value.reusable_prompt_tokens = 55'048;
    reuse.private_source_id            = 1;
    set_fake_machine_costs(reuse.identity.machine_work, 100'000'000, 100'000'000);
    reuse.identity.machine_work.reused_prompt_tokens = 55'048;
    reuse.identity.physical_status   = ninferno::runtime::MaterializationPhysicalStatus::Infeasible;
    reuse.identity.source_mode       = PrivateSourceMode::ConsumeToActive;
    reuse.identity.expandable        = true;
    reuse.identity.assessment_digest = 202;

    std::array<Planner::CandidateInput, 2> candidates{
        Planner::CandidateInput{.candidate               = &root,
                                .id                      = PlanningCandidateId{.value = 0},
                                .stable_ordinal          = 0,
                                .current_session_binding = false},
        Planner::CandidateInput{.candidate               = &reuse,
                                .id                      = PlanningCandidateId{.value = 1},
                                .stable_ordinal          = 1,
                                .current_session_binding = true},
    };
    std::array<FakeContinuationHandle, 3> owner_handles{
        FakeContinuationHandle{1, 0},
        FakeContinuationHandle{2, 0},
        FakeContinuationHandle{3, 0},
    };
    const std::array<const FakeContinuationHandle*, 3> private_owners{
        &owner_handles[0], &owner_handles[1], &owner_handles[2]};
    const std::array<PlanningOwnerId, 3> private_owner_ids{
        PlanningOwnerId{.value = 0}, PlanningOwnerId{.value = 1}, PlanningOwnerId{.value = 2}};
    const std::array<ninferno::runtime::MaterializationOwnerPolicy, 3> owner_policy{
        ninferno::runtime::MaterializationOwnerPolicy{.owner = PlanningOwnerId{.value = 0},
                                                      .retention_class =
                                                          RetentionClass::LiveSession,
                                                      .expected_uses = 16 * kPaceUnit},
        ninferno::runtime::MaterializationOwnerPolicy{.owner = PlanningOwnerId{.value = 1},
                                                      .retention_class =
                                                          RetentionClass::LiveSession,
                                                      .expected_uses = 16 * kPaceUnit},
        ninferno::runtime::MaterializationOwnerPolicy{.owner = PlanningOwnerId{.value = 2},
                                                      .retention_class =
                                                          RetentionClass::LiveSession,
                                                      .expected_uses = 16 * kPaceUnit},
    };
    const std::array<ninferno::runtime::MaterializationCheckpointPolicy, 3> checkpoint_policy{
        ninferno::runtime::MaterializationCheckpointPolicy{
            .owner      = PlanningOwnerId{.value = 0},
            .checkpoint = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                        .frontier = 16,
                                        .ordinal  = 0},
            .rebuild_ns = 8'000'000'000ULL},
        ninferno::runtime::MaterializationCheckpointPolicy{
            .owner      = PlanningOwnerId{.value = 1},
            .checkpoint = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                        .frontier = 16,
                                        .ordinal  = 0},
            .rebuild_ns = 8'000'000'000ULL},
        ninferno::runtime::MaterializationCheckpointPolicy{
            .owner      = PlanningOwnerId{.value = 2},
            .checkpoint = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                        .frontier = 16,
                                        .ordinal  = 0},
            .rebuild_ns = 8'000'000'000ULL},
    };

    Planner planner;
    const auto pressure_inputs = [&]() -> Planner::PressureInputs {
        return Planner::PressureInputs{
            .private_owners    = private_owners,
            .private_owner_ids = private_owner_ids,
            .shared_owners     = {},
            .shared_owner_ids  = {},
            .owner_policy      = owner_policy,
            .checkpoint_policy = checkpoint_policy,
        };
    };
    const auto logical_goal = [](PlanningCandidateId, PrivateSourceMode,
                                 std::span<const ninferno::runtime::PressureOwnerOutcome>)
        -> std::optional<Planner::LogicalGoal> {
        return Planner::LogicalGoal{.publication_slot = 0};
    };
    auto result = planner.plan(program, FakePreparedPrompt{}, test_cost_model(), candidates, 0,
                               pressure_inputs, logical_goal, {}, telemetry);
    DeepReusePlan out;
    out.assessments = program.pressure_target_assessments;
    if (result && result->plan) {
        out.candidate       = result->candidate;
        out.private_actions = result->plan->private_actions;
        out.diagnostics     = result->diagnostics;
    }
    return out;
}

void test_candidate_search_prefers_deep_reuse_without_eviction() {
    const DeepReusePlan result = plan_deep_reuse();
    require(result.candidate == PlanningCandidateId{.value = 1},
            "shallow Root pressure path starved the cheaper reuse candidate");
    require(result.private_actions.size() == 2 &&
                std::none_of(
                    result.private_actions.begin(), result.private_actions.end(),
                    [](const FakeTargetDecision& action) { return action.evicts_continuation; }),
            "one-step eviction outranked the multi-step preserving reuse closure");
}

// The search counts work, never time: a host whose assessments take 20 ms each walks the same
// targets, stops for the same reason after the same work and grant, and makes the same plan.
void test_slow_host_plans_like_a_fast_one() {
    const DeepReusePlan fast = plan_deep_reuse(0);
    const DeepReusePlan slow = plan_deep_reuse(20'000);
    require(fast.candidate && fast.candidate == slow.candidate &&
                fast.private_actions == slow.private_actions &&
                fast.assessments == slow.assessments,
            "a slower host searched a different number of targets or chose another plan");
    const ninferno::MaterializationDiagnostics& f = fast.diagnostics;
    const ninferno::MaterializationDiagnostics& w = slow.diagnostics;
    require(f.stop_reason == w.stop_reason && f.search_work == w.search_work &&
                f.search_granted_units == w.search_granted_units &&
                f.search_units == w.search_units && f.planning_units == w.planning_units &&
                f.targets_evaluated == w.targets_evaluated &&
                f.predicted_total_ns == w.predicted_total_ns,
            "a slower host stopped its search elsewhere");
    // The planner leaves every wall-time field to its caller.
    require(f.planning_elapsed_ns == 0 && f.search_elapsed_ns == 0 && !f.first_improvement_ns &&
                w.planning_elapsed_ns == 0 && w.search_elapsed_ns == 0 && !w.first_improvement_ns,
            "the planner timed its own search");
}

// The planner reports the points of its search, in order, to write-only telemetry.
void test_planner_reports_search_points_in_order() {
    struct Recorder final : ninferno::runtime::PlanningTelemetry {
        std::string calls;

        void search_started() noexcept override { calls.push_back('s'); }

        void first_improvement() noexcept override { calls.push_back('i'); }

        void search_ended() noexcept override { calls.push_back('e'); }
    };

    Recorder recorder;
    const DeepReusePlan result = plan_deep_reuse(0, &recorder);
    require(result.candidate.has_value(), "deep-reuse problem found no plan");
    // Neither identity is feasible: the search starts, starts again once the root-maximal
    // incumbent is assessed, improves on that incumbent once (the reuse candidate), and ends.
    require(recorder.calls == "ssie", "the planner reported its search points out of order");
}

// The stopwatch turns the reported points into the three wall-time fields, here on a clock that
// advances one microsecond a read.
struct TickClock {
    using rep                       = std::int64_t;
    using period                    = std::micro;
    using duration                  = std::chrono::duration<rep, period>;
    using time_point                = std::chrono::time_point<TickClock>;
    static constexpr bool is_steady = true;
    static inline rep ticks         = 0;

    static time_point now() noexcept { return time_point(duration(++ticks)); }
};

void test_planning_stopwatch_fills_wall_time_fields() {
    TickClock::ticks = 0;
    ninferno::runtime::BasicPlanningStopwatch<TickClock> searched; // planning starts at 1
    searched.search_started();                                     // 2
    searched.first_improvement();                                  // 3
    searched.first_improvement();                                  // only the first counts
    searched.search_ended();                                       // 4
    ninferno::MaterializationDiagnostics diagnostics;
    searched.stamp(diagnostics); // 5
    require(diagnostics.planning_elapsed_ns == 4'000 && diagnostics.search_elapsed_ns == 2'000 &&
                diagnostics.first_improvement_ns == 1'000,
            "the stopwatch misplaced a reported point");

    TickClock::ticks = 0;
    ninferno::runtime::BasicPlanningStopwatch<TickClock> identity_only; // 1
    ninferno::MaterializationDiagnostics identity;
    identity_only.stamp(identity); // 2
    require(identity.planning_elapsed_ns == 1'000 && identity.search_elapsed_ns == 0 &&
                !identity.first_improvement_ns,
            "a plan without a search reported search time");
}

// The ResourceManager stamps every plan it adopts with its planning wall time, read on its
// PlanningClock (here the tick clock, so the stamp is non-zero whatever the host's speed).
void test_resource_manager_stamps_planning_time() {
    using TickManager = ninferno::runtime::ResourceManager<FakeModelContract, TickClock>;
    TickManager manager(1, 4, 0, true, 2, test_cost_model());
    FakeProgram program;
    TickClock::ticks = 0;
    auto inspection  = manager.inspect(program, FakePreparedPrompt{7}, make_base(7), 1);
    require(inspection.choice.has_value(), "request did not produce an admission choice");
    require(manager.reserve_materialization(program, std::move(*inspection.choice),
                                            FakePreparedPrompt{7}, {}) ==
                TickManager::MaterializationReserveResult::Reserved,
            "request materialization was not reserved");
    const auto outcome = [&]() -> TickManager::MaterializationOutcome {
        auto progress = manager.progress_context_transaction(program, {});
        if (!std::holds_alternative<ContextTransactionInProgress>(progress)) {
            return std::get<TickManager::MaterializationOutcome>(std::move(progress));
        }
        auto completed = manager.progress_context_transaction(program, {});
        return std::get<TickManager::MaterializationOutcome>(std::move(completed));
    }();
    require(outcome.status == ContextTransactionStatus::Published,
            "request materialization did not publish");
    // The stopwatch starts at tick 1 and stamps once the plan returns; nothing searched.
    require(outcome.diagnostics.planning_elapsed_ns >= 1'000 &&
                outcome.diagnostics.planning_elapsed_ns % 1'000 == 0 &&
                outcome.diagnostics.search_elapsed_ns == 0,
            "the adopted plan carries no planning wall time");
}

void test_feasible_identity_expands_when_pressure_can_remove_copy() {
    using Planner = ninferno::runtime::MaterializationPlanner<FakeModelContract>;

    FakeProgram program;
    program.pressure_action_immediate_ns          = 0;
    program.pressure_action_degradation_units     = 1;
    program.pressure_target_immediate_ns_override = 100'000'000;

    FakeAdmissionCandidate candidate;
    set_fake_machine_costs(candidate.identity.machine_work, 100'000'000, 1'000'000'000);
    candidate.identity.machine_work.candidate_transfers[2].copy_operations = 1;
    candidate.identity.pressure_may_change_machine_work                    = true;
    candidate.identity.physical_status = ninferno::runtime::MaterializationPhysicalStatus::Feasible;
    candidate.identity.source_mode       = PrivateSourceMode::ConsumeToActive;
    candidate.identity.assessment_digest = 17;

    const std::array<Planner::CandidateInput, 1> candidates{
        Planner::CandidateInput{.candidate               = &candidate,
                                .id                      = PlanningCandidateId{.value = 0},
                                .stable_ordinal          = 0,
                                .current_session_binding = false},
    };
    FakeContinuationHandle owner{9, 0};
    const std::array<const FakeContinuationHandle*, 1> private_owners{&owner};
    const std::array<PlanningOwnerId, 1> private_owner_ids{PlanningOwnerId{.value = 0}};
    const std::array<ninferno::runtime::MaterializationOwnerPolicy, 1> owner_policy{
        ninferno::runtime::MaterializationOwnerPolicy{.owner = PlanningOwnerId{.value = 0}},
    };
    const std::array<ninferno::runtime::MaterializationCheckpointPolicy, 1> checkpoint_policy{
        ninferno::runtime::MaterializationCheckpointPolicy{
            .owner      = PlanningOwnerId{.value = 0},
            .checkpoint = CheckpointRef{.kind     = CheckpointKind::SessionEndpoint,
                                        .frontier = 16,
                                        .ordinal  = 0},
            .rebuild_ns = 100,
        },
    };

    Planner planner;
    const auto pressure_inputs = [&]() -> Planner::PressureInputs {
        return Planner::PressureInputs{
            .private_owners    = private_owners,
            .private_owner_ids = private_owner_ids,
            .shared_owners     = {},
            .shared_owner_ids  = {},
            .owner_policy      = owner_policy,
            .checkpoint_policy = checkpoint_policy,
        };
    };
    const auto logical_goal = [](PlanningCandidateId, PrivateSourceMode,
                                 std::span<const ninferno::runtime::PressureOwnerOutcome>)
        -> std::optional<Planner::LogicalGoal> {
        return Planner::LogicalGoal{.publication_slot = 0};
    };
    auto result = planner.plan(program, FakePreparedPrompt{}, test_cost_model(), candidates, 0,
                               pressure_inputs, logical_goal);

    require(result && result->diagnostics.predicted_now_ns == 100'000'000 &&
                result->diagnostics.selected_degradation_units == 1 &&
                program.pressure_planning_sessions == 1 && !program.seal_attempts.empty() &&
                program.seal_attempts.back() == std::vector<std::uint64_t>{1009},
            "feasible identity suppressed a cheaper complete pressure target");
}

void test_dominating_identity_does_not_build_pressure_graph() {
    using Planner = ninferno::runtime::MaterializationPlanner<FakeModelContract>;

    FakeProgram program;
    FakeAdmissionCandidate candidate;
    set_fake_machine_costs(candidate.identity.machine_work, 100'000'000, 100'000'000);
    candidate.identity.physical_status = ninferno::runtime::MaterializationPhysicalStatus::Feasible;
    candidate.identity.source_mode       = PrivateSourceMode::ConsumeToActive;
    candidate.identity.assessment_digest = 23;
    const std::array<Planner::CandidateInput, 1> candidates{
        Planner::CandidateInput{.candidate               = &candidate,
                                .id                      = PlanningCandidateId{.value = 0},
                                .stable_ordinal          = 0,
                                .current_session_binding = false},
    };

    bool pressure_inputs_built = false;
    const auto pressure_inputs = [&]() -> Planner::PressureInputs {
        pressure_inputs_built = true;
        return {};
    };
    const auto logical_goal = [](PlanningCandidateId, PrivateSourceMode,
                                 std::span<const ninferno::runtime::PressureOwnerOutcome>)
        -> std::optional<Planner::LogicalGoal> {
        return Planner::LogicalGoal{.publication_slot = 0};
    };

    Planner planner;
    auto result = planner.plan(program, FakePreparedPrompt{}, test_cost_model(), candidates, 0,
                               pressure_inputs, logical_goal);
    require(result &&
                result->diagnostics.stop_reason ==
                    ninferno::MaterializationStopReason::NoPressure &&
                !pressure_inputs_built && program.pressure_planning_sessions == 0,
            "dominating identity eagerly constructed the pressure graph");
}

FakeFinishResult finish_active(FakeManager& manager, FakeProgram& program, ActiveRequest request,
                               std::uint32_t frontier = 16) {
    program.finish_frontier = frontier;
    manager.mark_terminal_pending(request.lane);
    return manager.finish(program, request.lane, request.sequence);
}

void test_root_lifecycle_and_prefix_reuse() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 7, make_base(7), 1);
    require(program.pressure_planning_sessions == 0,
            "no-pressure root admission created a pressure planning session");
    const FakeFinishResult finish = finish_active(manager, program, first);
    require(finish.status == ConsumeStatus::Consumed &&
                finish.disposition == FinishDisposition::Catalogued,
            "terminal continuation was not catalogued");
    require(manager.lane_state(first.lane) == ninferno::runtime::LogicalLaneState::Free,
            "terminal lane did not return to Free");

    auto reuse = manager.inspect(program, FakePreparedPrompt{7}, make_base(7), 2);
    require(reuse.readiness == Readiness::Ready && reuse.choice,
            "catalogued endpoint was not reusable");
    require(reuse.choice->summary().reusable_prompt_tokens == 16,
            "endpoint reuse frontier was not selected");
    program.abort_start = true;
    const auto status   = manager.reserve_materialization(program, std::move(*reuse.choice),
                                                          FakePreparedPrompt{7}, {});
    require(status == FakeManager::MaterializationReserveResult::Stale &&
                program.started_source_id == first.sequence.id,
            "selected endpoint did not reach the sealed Program plan");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
            "failed start did not roll back its logical source claim");
}

void test_state_transfer_statistics_use_payload_bytes() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    using ninferno::runtime::ContextResourceClass;
    using ninferno::runtime::ContextTransferDirection;
    program.transfer_observations = {
        {.resource   = ContextResourceClass::State,
         .direction  = ContextTransferDirection::DeviceToHost,
         .units      = 2,
         .work       = {.payload_bytes = 8192},
         .elapsed_ns = 1000},
        {.resource   = ContextResourceClass::State,
         .direction  = ContextTransferDirection::HostToDevice,
         .units      = 1,
         .work       = {.payload_bytes = 4096},
         .elapsed_ns = 2000},
        {.resource   = ContextResourceClass::State,
         .direction  = ContextTransferDirection::DeviceToDevice,
         .units      = 1,
         .work       = {.payload_bytes = 4096},
         .elapsed_ns = 3000},
    };
    const auto active = start_active(manager, program, 7, make_base(7), 1);
    RuntimeStats stats;
    manager.populate_runtime_stats(program, stats);
    require(stats.state_d2h_count == 1 && stats.state_h2d_count == 1 && stats.state_d2d_count == 1,
            "state transfer counts must count operations, not images or bytes");
    require(stats.state_d2h_bytes == 8192 && stats.state_h2d_bytes == 4096 &&
                stats.state_d2d_bytes == 4096,
            "state transfer byte counters reported image counts instead of payloads");
    (void)finish_active(manager, program, active);
}

void test_stale_revision_is_retryable() {
    FakeManager manager = make_manager();
    FakeProgram program;
    auto inspection = manager.inspect(program, FakePreparedPrompt{1}, make_base(1), 1);
    require(inspection.choice.has_value(), "root choice was not produced");
    const std::uint64_t start_calls = program.start_calls;
    program.invalidate_resources();
    const auto status = manager.reserve_materialization(program, std::move(*inspection.choice),
                                                        FakePreparedPrompt{1}, {});
    require(status == FakeManager::MaterializationReserveResult::Stale,
            "revision mismatch was not reported as retryable stale work");
    require(program.start_calls == start_calls,
            "known-stale plan was incorrectly passed into Program start");
    require(manager.lane_state(LaneId{0}) == ninferno::runtime::LogicalLaneState::Free,
            "known-stale plan changed logical lane state");
}

void test_materialization_abort_preserves_source() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    const ActiveRequest seed = start_active(manager, program, 5, make_base(5), 1);
    (void)finish_active(manager, program, seed);

    auto inspection = manager.inspect(program, FakePreparedPrompt{5}, make_base(5), 2);
    require(inspection.choice && inspection.choice->summary().reusable_prompt_tokens == 16,
            "abort test did not select its private source");
    program.abort_progress = true;
    require(manager.reserve_materialization(program, std::move(*inspection.choice),
                                            FakePreparedPrompt{5}, {}) ==
                FakeManager::MaterializationReserveResult::Reserved,
            "abort test could not reserve materialization");
    auto progress = manager.progress_context_transaction(program, {});
    auto outcome  = std::get<FakeManager::MaterializationOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Aborted && !outcome.activation,
            "cancelled materialization did not abort before publication");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
            "aborted Move did not restore its source visibility");

    program.abort_progress = false;
    program.abort_start    = true;
    auto retry             = manager.inspect(program, FakePreparedPrompt{5}, make_base(5), 3);
    require(retry.choice && retry.choice->summary().reusable_prompt_tokens == 16,
            "restored source was not reusable after abort");
    (void)manager.reserve_materialization(program, std::move(*retry.choice), FakePreparedPrompt{5},
                                          {});
    require(program.started_source_id == seed.sequence.id,
            "abort restored the wrong source capability");
}

void test_committed_victim_survives_transaction_abort() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 10, make_base(10), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 20, make_base(20), 2);
    (void)finish_active(manager, program, second);

    auto inspection = manager.inspect(program, FakePreparedPrompt{30}, make_base(30), 3);
    require(inspection.choice.has_value(), "full catalog did not produce an eviction closure");
    program.abort_progress = true;
    require(manager.reserve_materialization(program, std::move(*inspection.choice),
                                            FakePreparedPrompt{30}, {}) ==
                FakeManager::MaterializationReserveResult::Reserved,
            "evicting materialization was not reserved");
    auto progress = manager.progress_context_transaction(program, {});
    auto outcome  = std::get<FakeManager::MaterializationOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Aborted,
            "pressure transaction did not take the abort path");
    const std::uint32_t catalogued =
        (manager.catalog_state(0) == FakeManager::CatalogState::Catalogued ? 1U : 0U) +
        (manager.catalog_state(1) == FakeManager::CatalogState::Catalogued ? 1U : 0U);
    require(catalogued == 1,
            "committed victim eviction was incorrectly rolled back with request-local abort");
}

void test_uncommitted_pressure_acknowledgement_is_not_degradation() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    const ActiveRequest seed = start_active(manager, program, 40, make_base(40), 1);
    (void)finish_active(manager, program, seed);

    program.required_pressure_actions = 1;
    auto inspection = manager.inspect(program, FakePreparedPrompt{41}, make_base(41), 2);
    require(inspection.choice.has_value(),
            "pressure-abort test did not select a preserving pressure target");
    program.abort_progress = true;
    require(manager.reserve_materialization(program, std::move(*inspection.choice),
                                            FakePreparedPrompt{41}, {}) ==
                FakeManager::MaterializationReserveResult::Reserved,
            "pressure-abort test could not reserve materialization");
    require(program.started_action_ids.size() == 1 &&
                program.started_action_ids.front() == 1000U + seed.sequence.id,
            "pressure-abort test selected an eviction instead of preserving pressure");

    auto progress = manager.progress_context_transaction(program, {});
    auto outcome  = std::get<FakeManager::MaterializationOutcome>(std::move(progress));
    RuntimeStats stats;
    manager.populate_runtime_stats(program, stats);
    require(outcome.status == ContextTransactionStatus::Aborted &&
                manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
            "uncommitted pressure acknowledgement changed owner availability");
    require(stats.pressure_private_owners_degraded == 0 &&
                stats.pressure_private_owners_evicted == 0 &&
                stats.pressure_checkpoints_dropped == 0,
            "uncommitted pressure acknowledgement was counted as a degradation");
    require(stats.pressure_searches == 1,
            "accepted pressure plan was hidden when its request later aborted");
}

void test_aborted_source_selection_does_not_create_hit_history() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 61, make_base(61), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 62, make_base(62), 2);
    (void)finish_active(manager, program, second);

    auto reuse = manager.inspect(program, FakePreparedPrompt{61}, make_base(61), 3);
    require(reuse.choice && reuse.choice->summary().reusable_prompt_tokens == 16,
            "cancelled-hit test did not select its exact source");
    program.abort_progress = true;
    require(manager.reserve_materialization(program, std::move(*reuse.choice),
                                            FakePreparedPrompt{61}, {}) ==
                FakeManager::MaterializationReserveResult::Reserved,
            "cancelled-hit test could not reserve exact reuse");
    auto progress = manager.progress_context_transaction(program, {});
    auto outcome  = std::get<FakeManager::MaterializationOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Aborted,
            "cancelled-hit test unexpectedly published its request");

    program.abort_progress            = false;
    program.required_pressure_actions = 1;
    program.require_evictions         = true;
    auto pressure = manager.inspect(program, FakePreparedPrompt{63}, make_base(63), 4);
    require(pressure.choice.has_value(), "cancelled-hit test could not plan pressure");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*pressure.choice),
                                          FakePreparedPrompt{63}, {});
    require(program.started_action_ids.size() == 1 &&
                program.started_action_ids.front() == 2000U + first.sequence.id,
            "aborted source selection incorrectly biased later retention policy");
}

void test_retained_source_is_protected_until_terminal() {
    FakeManager manager = make_manager(2, 3);
    FakeProgram program;
    const FakeCacheSessionKey first_session{1};
    const FakeCacheSessionKey second_session{2};
    const ActiveRequest seed = start_active(
        manager, program, 9, make_base(9, first_session, RetentionClass::LiveSession), 1);
    (void)finish_active(manager, program, seed);

    const ActiveRequest fork = start_active(
        manager, program, 9, make_base(9, second_session, RetentionClass::LiveSession), 2);
    require(program.started_source_mode == PrivateSourceMode::Retain,
            "different-session source was destructively moved");

    program.required_pressure_actions = 1;
    auto blocked = manager.inspect(program, FakePreparedPrompt{77}, make_base(77), 3);
    require(blocked.readiness == Readiness::TemporarilyBlocked && !blocked.choice,
            "active retained source was exposed as a pressure victim");

    (void)manager.abort(program, fork.lane, fork.sequence);
    program.abort_start = true;
    auto available      = manager.inspect(program, FakePreparedPrompt{77}, make_base(77), 4);
    require(available.choice.has_value(),
            "terminal release did not return retained source to pressure policy");
    (void)manager.reserve_materialization(program, std::move(*available.choice),
                                          FakePreparedPrompt{77}, {});
    require(!program.started_action_ids.empty(),
            "released source did not participate in the sealed pressure plan");
}

// A request leaves its lane for want of KV: its conversation is published under its session, and
// again when it has resumed from another one and ends. The second is the session's then.
void test_a_resumed_request_publishes_its_session_again() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    const auto base = [](std::uint32_t digest) {
        return make_base(digest, FakeCacheSessionKey{1}, RetentionClass::LiveSession);
    };
    (void)finish_active(manager, program, start_active(manager, program, 9, base(9), 1));
    (void)finish_active(manager, program, start_active(manager, program, 77, base(77), 1));
    (void)finish_active(manager, program, start_active(manager, program, 77, base(77), 2));
    require(program.started_source_mode == PrivateSourceMode::ConsumeToActive,
            "the session does not go on from what its resumed request left");
}

// A router's keep (#338): the kept sessions together hold at most the kept-token budget at their
// endpoints, the oldest kept falling to the private weight first; a release falls one, its session
// still bound; a stored Response's LiveSession (not kept) is outside the budget.
void test_kept_sessions_budget_and_release() {
    FakeManager manager = make_manager(1, 6);
    FakeProgram program;
    manager.set_kept_tokens(40);
    const auto kept_base = [](std::uint32_t digest, std::uint32_t session) {
        FakeRequestBasePlan base =
            make_base(digest, FakeCacheSessionKey{session}, RetentionClass::LiveSession);
        base.cache.kept = true;
        return base;
    };
    const auto kept_slots = [&] {
        std::vector<std::uint32_t> out;
        for (std::uint32_t slot = 0; slot < 6; ++slot) {
            if (manager.catalog_kept(slot)) { out.push_back(slot); }
        }
        return out;
    };
    const auto live_slots = [&] {
        std::uint32_t out = 0;
        for (std::uint32_t slot = 0; slot < 6; ++slot) {
            out += manager.catalog_state(slot) == FakeManager::CatalogState::Catalogued &&
                   manager.catalog_retention(slot) == RetentionClass::LiveSession;
        }
        return out;
    };
    const ActiveRequest stored =
        start_active(manager, program, 9, make_base(9, FakeCacheSessionKey{9}, RetentionClass::LiveSession), 1);
    (void)finish_active(manager, program, stored, 30);
    const ActiveRequest first = start_active(manager, program, 1, kept_base(1, 1), 2);
    (void)finish_active(manager, program, first, 16);
    const auto first_slot = kept_slots();
    const ActiveRequest second = start_active(manager, program, 2, kept_base(2, 2), 3);
    (void)finish_active(manager, program, second, 16);
    require(kept_slots().size() == 2 && live_slots() == 3,
            "two kept sessions within the budget (32 of 40 tokens) lost their weight");
    const ActiveRequest third = start_active(manager, program, 3, kept_base(3, 3), 4);
    (void)finish_active(manager, program, third, 16);
    const auto after = kept_slots();
    require(after.size() == 2 && first_slot.size() == 1 &&
                std::find(after.begin(), after.end(), first_slot.front()) == after.end() &&
                manager.catalog_retention(first_slot.front()) == RetentionClass::RecentPrivate,
            "past the budget the oldest kept session did not fall to the private weight");
    require(live_slots() == 3, "the budget touched a LiveSession that was not kept");
    using ninferno::KeptSessionRelease;
    require(manager.release_kept_session(FakeCacheSessionKey{2}) == KeptSessionRelease::Released &&
                kept_slots().size() == 1,
            "a released keep did not fall");
    require(manager.release_kept_session(FakeCacheSessionKey{2}) == KeptSessionRelease::None &&
                manager.release_kept_session(FakeCacheSessionKey{9}) == KeptSessionRelease::None &&
                manager.release_kept_session(FakeCacheSessionKey{77}) == KeptSessionRelease::None,
            "a release fell an entry that was not kept");
    // A turn of a kept session still running: the release is to be asked again after it, and the
    // entry it publishes is kept.
    const ActiveRequest running = start_active(manager, program, 3, kept_base(3, 3), 5);
    require(manager.release_kept_session(FakeCacheSessionKey{3}) == KeptSessionRelease::InFlight,
            "a release during the session's running turn did not say so");
    (void)finish_active(manager, program, running, 20);
    require(manager.release_kept_session(FakeCacheSessionKey{3}) == KeptSessionRelease::Released,
            "the running turn's published entry was not kept");
    // A kept request that does not advance the session index publishes nothing kept.
    FakeRequestBasePlan unindexed = kept_base(4, 4);
    unindexed.cache.update_session_index = false;
    const ActiveRequest quiet = start_active(manager, program, 4, unindexed, 6);
    (void)finish_active(manager, program, quiet, 8);
    require(manager.release_kept_session(FakeCacheSessionKey{4}) == KeptSessionRelease::None,
            "an entry the session index does not name was kept");
    // The session stays bound: its next turn still reuses the endpoint.
    auto next = manager.inspect(program, FakePreparedPrompt{2}, kept_base(2, 2), 7);
    require(next.choice && next.choice->summary().reusable_prompt_tokens == 16,
            "a released session lost its binding");
    manager.set_kept_tokens(0);
    require(kept_slots().empty(), "a zero budget left a session kept");
}

void test_session_publication_order_controls_tied_source() {
    FakeManager manager = make_manager(2, 3);
    FakeProgram program;
    const FakeCacheSessionKey session{42};
    const FakeRequestBasePlan base = make_base(42, session, RetentionClass::LiveSession, true);

    const ActiveRequest older = start_active(manager, program, 42, base, 10);
    const ActiveRequest newer = start_active(manager, program, 42, base, 20);
    (void)finish_active(manager, program, newer, 16);
    (void)finish_active(manager, program, older, 16);

    auto next = manager.inspect(program, FakePreparedPrompt{42}, base, 30);
    require(next.choice && next.choice->summary().reusable_prompt_tokens == 16,
            "same-session endpoint candidates were not reusable");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*next.choice), FakePreparedPrompt{42},
                                          {});
    require(program.started_source_id == newer.sequence.id,
            "older out-of-order finish displaced the current session binding on a tied cost");

    program.abort_start             = false;
    const ActiveRequest replacement = start_active(
        manager, program, 99, make_base(99, session, RetentionClass::LiveSession, true), 40);
    (void)finish_active(manager, program, replacement, 16);
    require(program.released_continuations.empty(),
            "session publication synchronously released an old physical continuation");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued &&
                manager.catalog_state(1) == FakeManager::CatalogState::Catalogued &&
                manager.catalog_state(2) == FakeManager::CatalogState::Catalogued,
            "session replacement did not retain its old binding as anonymous cache");
}

// The uses expected of a conversation: the window over its pause, or over its silence once that is
// longer.
// The pace of a conversation whose turns were these requests.
ninferno::runtime::ConversationPace pace_of(std::initializer_list<std::uint64_t> requests) {
    ninferno::runtime::ConversationPace pace;
    pace.first = pace.latest = *requests.begin();
    for (const std::uint64_t request : requests) {
        if (request == pace.first) { continue; }
        ++pace.returns;
        if (request != pace.latest + 1U) { ++pace.waited; }
        pace.latest = request;
    }
    return pace;
}

void test_expected_uses_follow_the_pace() {
    using ninferno::runtime::ConversationPace;
    using ninferno::runtime::expected_turns;
    using ninferno::runtime::expected_uses;
    using ninferno::runtime::UsualPace;
    const auto uses = [](RetentionClass retention, const ConversationPace& pace, std::uint64_t next,
                         const UsualPace& usual = {}) {
        return static_cast<double>(expected_uses(retention, pace, next, usual)) / kPaceUnit;
    };
    const ConversationPace fresh{.first = 5, .latest = 5};
    require(uses(RetentionClass::LiveSession, fresh, 6) == 4.0 &&
                uses(RetentionClass::RecentPrivate, fresh, 6) == 1.0 &&
                expected_uses(RetentionClass::Disposable, fresh, 6, {}) == 1 &&
                uses(RetentionClass::SharedStable, fresh, 6) == 0.0,
            "a conversation of one turn does not begin with the usual pause of its class");
    require(uses(RetentionClass::LiveSession, fresh, 13) == 4.0 &&
                uses(RetentionClass::LiveSession, fresh, 21) == 2.0 &&
                uses(RetentionClass::LiveSession, fresh, 69) == 0.5,
            "a conversation loses before it is late, or keeps its uses after");
    // Turns 10, 12, 16 and 26, and a pause of 8 to begin with: 24 requests over 4 pauses.
    const ConversationPace paced = pace_of({10, 12, 16, 26});
    require(std::abs(uses(RetentionClass::LiveSession, paced, 27) - 32.0 / 6.0) < 1e-4 &&
                std::abs(uses(RetentionClass::LiveSession, paced, 32) - 32.0 / 6.0) < 1e-4 &&
                uses(RetentionClass::LiveSession, paced, 42) == 2.0,
            "a conversation is not late by its own pause");
    require(expected_uses(RetentionClass::Disposable, paced, 27, {}) == 1,
            "a disposable conversation is expected back because it came back before");
    // Six conversations in a circle are never late, whichever of them spoke last.
    for (std::uint64_t turn = 0; turn < 6; ++turn) {
        const ConversationPace round{
            .first = turn, .latest = 600 + turn, .returns = 100, .waited = 100};
        require(std::abs(uses(RetentionClass::LiveSession, round, 606) - 32.0 * 101 / 608) < 1e-3,
                "a conversation counts less because its turn is the next");
    }
    // Ten questions in a row, and then others speak: no state of it had to wait yet, but one will
    // if it comes back. Two of these turns came after others.
    const ConversationPace row = pace_of({1, 2, 3, 4, 5, 6, 7, 8, 9, 10}),
                           two = pace_of({1, 2, 3, 6, 7, 10, 11, 12, 13, 14});
    require(expected_turns(RetentionClass::LiveSession, row, 14, {}) == 8 * kPaceUnit &&
                std::abs(uses(RetentionClass::LiveSession, row, 14) - 0.8) < 1e-4 &&
                expected_turns(RetentionClass::LiveSession, two, 20, {}) == 32 * kPaceUnit / 6 &&
                std::abs(uses(RetentionClass::LiveSession, two, 20) - 1.6) < 1e-4,
            "a turn that follows at once counted as one that needs a state to wait");
    // Where hardly a turn waits, one that never has is hardly expected to.
    UsualPace alone;
    for (int i = 0; i < 9; ++i) { alone.observe(1); }
    require(std::abs(uses(RetentionClass::LiveSession, fresh, 25, alone) - 1.6 / 10) < 1e-3 &&
                std::abs(uses(RetentionClass::LiveSession, row, 14, alone) - 0.08) < 1e-3 &&
                std::abs(uses(RetentionClass::LiveSession, two, 20, alone) - 32.0 / 6 * 0.21) <
                    1e-3,
            "a turn waits as often as on another server");
    ConversationPace counted{.first = 1, .latest = 1};
    for (const std::uint64_t request : {2, 3, 6, 7, 10, 11, 12, 13, 14}) {
        counted = ninferno::runtime::next_turn(counted, request);
    }
    require(counted == two, "the turns of a conversation are counted differently");
    UsualPace usual;
    usual.observe(24);
    usual.observe(4);
    require(usual.pause.value() == 12 * kPaceUnit,
            "the usual pause is not the mean of 8, 24 and 4");
    for (int i = 0; i < 13; ++i) { usual.observe(12); }
    usual.observe(28);
    require(usual.pause.value() == 13 * kPaceUnit, "the usual pause did not grow by a sixteenth");
    for (int i = 0; i < 200; ++i) { usual.observe(3); }
    require(std::abs(static_cast<double>(usual.pause.value()) / kPaceUnit - 3.0) < 0.01 &&
                usual.waited.value() == kPaceUnit,
            "the usual pause does not forget where it began");
    require(std::abs(uses(RetentionClass::LiveSession, {.first = 0, .latest = 0}, 1000, usual) -
                     32.0 / 1000.0) < 1e-4,
            "a long silence counts by another law");
}

// A conversation counts by how many of those with as many turns have come back: one that has just
// begun and one that may be over.
void test_a_conversation_counts_by_those_that_return() {
    using ninferno::runtime::expected_turns;
    using ninferno::runtime::UsualPace;
    const auto turns = [](const UsualPace& usual, const ninferno::runtime::ConversationPace& pace,
                          RetentionClass retention = RetentionClass::RecentPrivate) {
        return static_cast<double>(expected_turns(retention, pace, pace.latest + 1U, usual)) /
               kPaceUnit;
    };
    // Its pauses are the usual 8 requests: without doubt four turns in the next 32.
    const std::array<ninferno::runtime::ConversationPace, 5> after{
        pace_of({5}), pace_of({5, 13}), pace_of({5, 13, 21}), pace_of({5, 13, 21, 29}),
        pace_of({5, 13, 21, 29, 37})};
    for (const auto& pace : after) {
        const double doubt = pace.returns == 0 ? 0.25 : 1.0;
        require(turns({}, pace) == 4.0 * doubt &&
                    turns({}, pace, RetentionClass::LiveSession) == 4.0,
                "a server that has seen nothing doubts more than a request without a session");
    }
    const auto served = [](std::uint32_t conversations, std::uint32_t turns) {
        UsualPace usual;
        for (std::uint32_t i = 0; i < conversations; ++i) {
            for (std::uint32_t turn = 0; turn < turns; ++turn) { usual.nameless.observe(turn); }
        }
        return usual;
    };
    const UsualPace single = served(200, 1), dialogues = served(200, 2), long_ones = served(20, 40);
    require(turns(single, after[0]) < 0.12 && turns(single, after[0]) > 0.0,
            "where nobody comes back a new request counts as a conversation, or not at all");
    require(turns(dialogues, after[0]) > 3.7 && turns(dialogues, after[1]) < 0.5 &&
                turns(dialogues, after[2]) == 4.0,
            "where all have two turns, one that had both is waited for");
    for (const auto& pace : after) {
        require(turns(long_ones, pace) > (pace.returns == 0 ? 3.4 : 3.7),
                "a conversation of many turns is doubted at one of them");
    }
    UsualPace mixed;
    for (std::uint32_t i = 0; i < 200; ++i) {
        mixed.nameless.observe(0);
        if (i % 2 == 0) { mixed.nameless.observe(1); }
    }
    require(std::abs(turns(mixed, after[0]) - 2.0) < 0.2 &&
                turns(mixed, after[0], RetentionClass::LiveSession) == 4.0,
            "half of the conversations came back, and a new one does not count for half");
    UsualPace changed = served(1000, 2);
    for (std::uint32_t i = 0; i < 100; ++i) { changed.nameless.observe(0); }
    require(turns(changed, after[0]) < 1.0,
            "a hundred requests that never came back do not weigh up what was long ago");
}

// Which of its points the next turn of a conversation goes on from.
void test_turn_points_are_shares_of_the_turns() {
    ninferno::runtime::TurnPoints points;
    require(points.answer_end.value() == kPaceUnit / 2 && points.edits(0) == kPaceUnit &&
                points.edits(1) == kPaceUnit / 16 && points.edits(2) == kPaceUnit / 256,
            "a server that has seen no turn expects something else of one");
    // A template that leaves the reasoning out shows at the first turns.
    for (int i = 0; i < 6; ++i) { points.answer_end.observe(false); }
    require(points.answer_end.value() == kPaceUnit / 8, "six turns told less than six turns");
    for (int i = 0; i < 1000; ++i) { points.edit.observe(i % 4 == 0); }
    require(std::abs(static_cast<double>(points.edit.value()) / kPaceUnit - 0.25) < 0.03,
            "the share of edits is not the one of the last turns");
    for (int i = 0; i < 200; ++i) { points.edit.observe(false); }
    require(points.edits(1) < kPaceUnit / 32, "the turns of long ago still count");
}

// A session of many turns falls silent while two others go on. All cost the same to rebuild, and
// it has the more hits: it still gives way, not the one that has only begun.
void test_silent_conversation_gives_way_to_a_live_one() {
    FakeManager manager = make_manager(1, 4);
    FakeProgram program;
    std::uint64_t request = 0;
    const auto turn       = [&](std::uint32_t session) {
        const ActiveRequest active = start_active(
            manager, program, session,
            make_base(session, FakeCacheSessionKey{session}, RetentionClass::LiveSession),
            ++request);
        (void)finish_active(manager, program, active);
        return active.sequence.id;
    };
    std::uint32_t silent = 0;
    for (int round = 0; round < 8; ++round) {
        silent = turn(1);
        (void)turn(2);
    }
    for (int round = 0; round < 12; ++round) { (void)turn(2); }
    (void)turn(3);
    (void)turn(2);
    (void)turn(3);

    // What the manager has counted: turns 1, 3 to 15 of the first, 2, 4 to 16, 17 to 28 and 30 of
    // the second, 29 and 31 of the third; and in the usual pause every one of their pauses.
    ninferno::runtime::UsualPace usual;
    for (int pause = 0; pause < 14; ++pause) { usual.observe(2); }
    for (int pause = 0; pause < 12; ++pause) { usual.observe(1); }
    for (int pause = 0; pause < 2; ++pause) { usual.observe(2); }
    std::vector<std::uint32_t> expected, counted;
    const std::vector<ninferno::runtime::ConversationPace> paces{
        pace_of({1, 3, 5, 7, 9, 11, 13, 15}),
        pace_of({2, 4, 6, 8, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 30}),
        pace_of({29, 31})};
    for (const auto& pace : paces) {
        for (std::uint32_t turn = 0; turn <= pace.returns; ++turn) { usual.sessions.observe(turn); }
    }
    for (const auto& pace : paces) {
        expected.push_back(
            ninferno::runtime::expected_uses(RetentionClass::LiveSession, pace, 32, usual));
    }
    for (std::uint32_t slot = 0; slot < 4; ++slot) {
        if (manager.catalog_state(slot) == FakeManager::CatalogState::Catalogued) {
            counted.push_back(manager.catalog_expected_uses(slot));
        }
    }
    std::sort(expected.begin(), expected.end());
    std::sort(counted.begin(), counted.end());
    require(counted == expected, "the manager lost count of the turns of a conversation");

    program.required_pressure_actions       = 1;
    program.require_evictions               = true;
    program.pressure_checkpoint_recovery_ns = 1600; // sixteen tokens computed again
    auto inspection = manager.inspect(program, FakePreparedPrompt{4}, make_base(4), ++request);
    require(inspection.choice.has_value(), "pressure between three sessions found no plan");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{4}, {});
    require(program.started_action_ids.size() == 1 &&
                program.started_action_ids.front() == 2000U + silent,
            "a session that fell silent kept its place before one that had just begun");
}

// A session a router keeps counts in full however long it is silent, until it is released. The
// branch a session has left counts as one that never came back.
void test_kept_and_replaced_sessions_have_their_own_pace() {
    using ninferno::runtime::ConversationPace;
    using ninferno::runtime::expected_uses;
    FakeManager manager = make_manager(1, 4);
    FakeProgram program;
    manager.set_kept_tokens(1000);
    ninferno::runtime::UsualPace usual;
    std::uint64_t request = 0;
    const auto turn       = [&](std::uint32_t content, std::uint32_t session, bool kept) {
        FakeRequestBasePlan base =
            make_base(content, FakeCacheSessionKey{session}, RetentionClass::LiveSession);
        base.cache.kept            = kept;
        const ActiveRequest active = start_active(manager, program, content, base, ++request);
        (void)finish_active(manager, program, active);
    };
    const auto uses_of = [&](RetentionClass retention, bool kept) -> std::optional<std::uint32_t> {
        for (std::uint32_t slot = 0; slot < 4; ++slot) {
            if (manager.catalog_state(slot) == FakeManager::CatalogState::Catalogued &&
                manager.catalog_retention(slot) == retention &&
                manager.catalog_kept(slot) == kept) {
                return manager.catalog_expected_uses(slot);
            }
        }
        return std::nullopt;
    };
    turn(1, 1, true);
    usual.sessions.observe(0);
    for (std::uint32_t i = 0; i < 40; ++i) {
        turn(2, 2, false);
        usual.sessions.observe(i);
        if (i != 0) { usual.observe(1); }
    }
    const ConversationPace silent = pace_of({1});
    require(uses_of(RetentionClass::LiveSession, true) ==
                expected_uses(RetentionClass::LiveSession, silent, 2, usual),
            "a kept session lost its value in silence");
    require(manager.release_kept_session(FakeCacheSessionKey{1}) ==
                    ninferno::KeptSessionRelease::Released &&
                uses_of(RetentionClass::RecentPrivate, false) ==
                    expected_uses(RetentionClass::RecentPrivate, silent, 42, usual),
            "a released session is not as late as any other");

    // The other session starts over: what it has come to so far is a branch it left, and the
    // session goes on at its own pace.
    turn(3, 2, false);
    usual.sessions.observe(40);
    usual.observe(1);
    std::vector<std::uint32_t> counted,
        expected{expected_uses(RetentionClass::RecentPrivate, silent, 43, usual),
                 expected_uses(RetentionClass::RecentPrivate, pace_of({41}), 43, usual),
                 expected_uses(RetentionClass::LiveSession,
                               {.first = 2, .latest = 42, .returns = 40}, 43, usual)};
    for (std::uint32_t slot = 0; slot < 4; ++slot) {
        if (manager.catalog_state(slot) == FakeManager::CatalogState::Catalogued) {
            counted.push_back(manager.catalog_expected_uses(slot));
        }
    }
    std::sort(counted.begin(), counted.end());
    std::sort(expected.begin(), expected.end());
    require(counted == expected, "the branch a session left still counts by the session's pace");
}

// A client without session keys, and a template that writes an answer another way than it was
// generated: no checkpoint tells whose next turn a request is. The question before does.
void test_conversation_is_known_by_its_questions() {
    using ninferno::runtime::ConversationPace;
    using ninferno::runtime::expected_uses;
    FakeManager manager = make_manager(1, 6);
    FakeProgram program;
    std::uint64_t request = 0;
    // A turn of `content` whose question ends at `question`, and whose earlier questions, by where
    // they end, are of the contents they were asked in.
    const auto turn = [&](std::uint32_t content, std::uint32_t question,
                          std::map<std::uint32_t, std::uint32_t> earlier) {
        FakeRequestBasePlan base   = make_base(content);
        base.question              = question;
        base.shared_digests        = std::move(earlier);
        const ActiveRequest active = start_active(manager, program, content, base, ++request);
        (void)finish_active(manager, program, active, question + 5U);
    };
    const auto uses_of = [&](RetentionClass retention) {
        std::vector<std::uint32_t> uses;
        for (std::uint32_t slot = 0; slot < 6; ++slot) {
            if (manager.catalog_state(slot) == FakeManager::CatalogState::Catalogued &&
                manager.catalog_retention(slot) == retention) {
                uses.push_back(manager.catalog_expected_uses(slot));
            }
        }
        std::sort(uses.begin(), uses.end());
        return uses;
    };
    const auto counted = [&](std::initializer_list<ConversationPace> conversations,
                             std::initializer_list<std::uint64_t> pauses) {
        ninferno::runtime::UsualPace usual;
        for (const std::uint64_t pause : pauses) { usual.observe(pause); }
        for (const ConversationPace& pace : conversations) {
            for (std::uint32_t turn = 0; turn <= pace.returns; ++turn) {
                usual.nameless.observe(turn);
            }
        }
        std::vector<std::uint32_t> uses;
        for (const ConversationPace& pace : conversations) {
            uses.push_back(expected_uses(RetentionClass::RecentPrivate, pace, request + 1U, usual));
        }
        std::sort(uses.begin(), uses.end());
        return uses;
    };
    turn(1, 10, {});
    turn(9, 12, {}); // somebody else
    turn(2, 20, {{10, 1}});
    require(uses_of(RetentionClass::RecentPrivate) ==
                    counted({pace_of({1, 3}), pace_of({2})}, {2}) &&
                uses_of(RetentionClass::Disposable).size() == 1,
            "a next turn was not known by the question before it");
    // The third question, then the same place in other words: known by the second question.
    turn(3, 30, {{10, 1}, {20, 2}});
    turn(4, 28, {{10, 1}, {20, 2}});
    require(uses_of(RetentionClass::RecentPrivate) ==
                    counted({pace_of({1, 3, 4, 5}), pace_of({2})}, {2, 1, 1}) &&
                uses_of(RetentionClass::Disposable).size() == 3,
            "an edited question was not known by the one before it");
    turn(5, 10, {});
    require(uses_of(RetentionClass::RecentPrivate) ==
                counted({pace_of({1, 3, 4, 5}), pace_of({2}), pace_of({6})}, {2, 1, 1}),
            "a new conversation was taken for the next turn of another");
}

// Its pace is not lost with its states: taken for a new conversation at every turn, it never got a
// place for one.
void test_conversation_without_a_state_keeps_its_pace() {
    using ninferno::runtime::expected_uses;
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    FakeRequestBasePlan first = make_base(1), second = make_base(2);
    first.question        = 10;
    second.question       = 20;
    second.shared_digests = {{10, 1}};
    (void)finish_active(manager, program, start_active(manager, program, 1, first, 1), 15);
    program.required_pressure_actions = 1;
    program.require_evictions         = true;
    const ActiveRequest other         = start_active(manager, program, 9, make_base(9), 2);
    program.required_pressure_actions = 0;
    (void)finish_active(manager, program, other);
    require(manager.catalog_state(0) != FakeManager::CatalogState::Catalogued ||
                manager.catalog_state(1) != FakeManager::CatalogState::Catalogued,
            "the first conversation kept its state");
    (void)finish_active(manager, program, start_active(manager, program, 2, second, 3), 25);
    ninferno::runtime::UsualPace usual;
    usual.observe(2);
    for (const std::uint32_t turn : {0U, 0U, 1U}) { usual.nameless.observe(turn); }
    std::vector<std::uint32_t> counted,
        expected{expected_uses(RetentionClass::RecentPrivate, pace_of({1, 3}), 4, usual),
                 expected_uses(RetentionClass::RecentPrivate, pace_of({2}), 4, usual)};
    for (std::uint32_t slot = 0; slot < 2; ++slot) {
        counted.push_back(manager.catalog_expected_uses(slot));
    }
    std::sort(counted.begin(), counted.end());
    std::sort(expected.begin(), expected.end());
    require(counted == expected, "a conversation without a state was taken for a new one");
}

// A request that goes on from another session's checkpoint is not that session's next turn.
void test_a_shared_history_is_not_a_shared_pace() {
    using ninferno::runtime::expected_uses;
    FakeManager manager = make_manager(1, 4);
    FakeProgram program;
    std::uint64_t request = 0;
    const auto turn       = [&](std::uint32_t session) {
        FakeRequestBasePlan base =
            make_base(7, FakeCacheSessionKey{session}, RetentionClass::LiveSession);
        base.question = 12;
        (void)finish_active(manager, program, start_active(manager, program, 7, base, ++request));
    };
    for (int i = 0; i < 5; ++i) { turn(1); }
    turn(2);
    ninferno::runtime::UsualPace usual;
    for (int i = 0; i < 4; ++i) { usual.observe(1); }
    for (const std::uint32_t turn : {0U, 1U, 2U, 3U, 4U, 0U}) { usual.sessions.observe(turn); }
    std::vector<std::uint32_t> counted,
        expected{expected_uses(RetentionClass::LiveSession, pace_of({1, 2, 3, 4, 5}), 7, usual),
                 expected_uses(RetentionClass::LiveSession, pace_of({6}), 7, usual)};
    for (std::uint32_t slot = 0; slot < 4; ++slot) {
        if (manager.catalog_state(slot) == FakeManager::CatalogState::Catalogued) {
            counted.push_back(manager.catalog_expected_uses(slot));
        }
    }
    std::sort(counted.begin(), counted.end());
    std::sort(expected.begin(), expected.end());
    require(counted == expected, "a session took over the pace of the one it began from");
}

// Where the turns of a server begin is told by their text, whatever state they go on from.
void test_turns_tell_where_they_begin() {
    FakeManager manager = make_manager(1, 6);
    FakeProgram program;
    std::uint64_t request = 0;
    const auto turn       = [&](std::uint32_t content, std::uint32_t question,
                          std::map<std::uint32_t, std::uint32_t> earlier) {
        FakeRequestBasePlan base =
            make_base(content, FakeCacheSessionKey{1}, RetentionClass::LiveSession);
        base.question       = question;
        base.shared_digests = std::move(earlier);
        (void)finish_active(manager, program,
                                  start_active(manager, program, content, base, ++request), question + 5);
    };
    const auto told = [&](std::uint64_t handed_back, std::uint64_t answers, std::uint64_t edits,
                          std::uint64_t turns) {
        return manager.turn_points().answer_end.value() == handed_back * kPaceUnit / answers &&
               manager.turn_points().edit.value() == edits * kPaceUnit / turns;
    };
    turn(1, 10, {});
    require(told(1, 2, 1, 16), "the first request of a conversation told of a turn");
    turn(2, 20, {{10, 1}, {15, 1}});
    require(told(2, 3, 1, 17), "an answer handed back as it was generated was not seen");
    turn(3, 30, {{10, 1}, {15, 1}, {20, 2}});
    require(told(2, 4, 1, 18), "an answer written another way was not seen");
    turn(4, 32, {{10, 1}, {15, 1}, {20, 2}});
    require(told(2, 4, 2, 19), "a question asked in other words was not seen, or told of answers");
    turn(5, 10, {});
    require(told(2, 4, 2, 19), "a new chat of the same session told of a turn");
}

// A session starts over while memory is short: what it leaves goes first, however lively it was.
void test_the_branch_a_session_leaves_goes_first() {
    FakeManager manager = make_manager(1, 5);
    FakeProgram program;
    std::uint64_t request = 0;
    std::uint32_t left    = 0;
    for (const std::uint32_t session : {1U, 2U, 1U, 3U, 1U, 2U, 1U, 3U, 1U, 2U, 1U}) {
        const ActiveRequest active = start_active(
            manager, program, session,
            make_base(session, FakeCacheSessionKey{session}, RetentionClass::LiveSession),
            ++request);
        (void)finish_active(manager, program, active);
        left = active.sequence.id;
    }
    program.required_pressure_actions       = 1;
    program.require_evictions               = true;
    program.pressure_checkpoint_recovery_ns = 1600;
    auto inspection                         = manager.inspect(
        program, FakePreparedPrompt{4},
        make_base(4, FakeCacheSessionKey{1}, RetentionClass::LiveSession), ++request);
    require(inspection.choice.has_value(), "a session that starts over found no plan");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{4}, {});
    require(program.started_action_ids == std::vector<std::uint64_t>{2000U + left},
            "a chat that goes on gave way to one its session has left");
}

// A capture without room is worth all the turns expected of its conversation: also those that
// follow at once, for which no idle state has to wait.
void test_a_capture_counts_by_all_the_turns() {
    FakeManager manager = make_manager(1, 4);
    FakeProgram program;
    std::uint64_t request = 0;
    const auto begin      = [&](std::uint32_t session) {
        return start_active(
            manager, program, session,
            make_base(session, FakeCacheSessionKey{session}, RetentionClass::LiveSession),
            ++request);
    };
    const ActiveRequest idle = begin(2);
    (void)finish_active(manager, program, idle, 200);
    for (int i = 0; i < 5; ++i) { (void)finish_active(manager, program, begin(1), 200); }
    const ActiveRequest running                   = begin(1);
    program.required_pressure_actions             = 1;
    program.require_evictions                     = true;
    program.pressure_checkpoint_recovery_ns       = 20000;
    program.pressure_target_immediate_ns_override = 0;
    program.capture_assessment                    = {
                           .shortlist_key          = {.digest = 1, .frontier = 64},
                           .protected_rebuild_work = {.tokens = 64},
                           .publishes_private      = true,
                           .physically_feasible    = false,
    };
    require(manager.reserve_active_capture(program, running.lane, FakeCaptureOffer{.id = 1}, 0, 0,
                                           {}) ==
                    FakeManager::ActiveCaptureReserveResult::Reserved &&
                program.started_action_ids == std::vector<std::uint64_t>{2000U + idle.sequence.id},
            "a person who asks at once goes on without a state, for one who has fallen silent");
}

// Two people take turns, and there is a place for the state of one. The one who speaks is a turn
// ahead, as the other will be after the next turn: the other's state stays, if that turn adds what
// the last one did.
void test_an_idle_conversation_counts_its_next_turn() {
    const auto gives_way = [](std::uint32_t last_turn) {
        FakeManager manager = make_manager(1, 4);
        FakeProgram program;
        std::uint64_t request = 0;
        const auto begin      = [&](std::uint32_t session, std::uint32_t question) {
            FakeRequestBasePlan base =
                make_base(session, FakeCacheSessionKey{session}, RetentionClass::LiveSession);
            base.question = question;
            return start_active(manager, program, session, base, ++request);
        };
        for (int turn = 0; turn < 8; ++turn) {
            for (const std::uint32_t session : {1U, 2U}) {
                (void)finish_active(manager, program, begin(session, 1000 - last_turn), 1000);
            }
        }
        (void)finish_active(manager, program, begin(1, 1000), 1000);
        const ActiveRequest running                   = begin(2, 1200);
        program.required_pressure_actions             = 1;
        program.require_evictions                     = true;
        program.pressure_checkpoint_recovery_ns       = 100000;
        program.pressure_target_immediate_ns_override = 0;
        program.capture_assessment                    = {
                               .shortlist_key          = {.digest = 2, .frontier = 1200},
                               .protected_rebuild_work = {.tokens = 1200},
                               .publishes_private      = true,
                               .physically_feasible    = false,
        };
        return manager.reserve_active_capture(program, running.lane, FakeCaptureOffer{.id = 1}, 0,
                                              0, {}) ==
               FakeManager::ActiveCaptureReserveResult::Reserved;
    };
    require(!gives_way(400), "the state of the one whose turn is next gave way to a newer one");
    require(gives_way(50), "a turn to come of 50 tokens kept 1,000 before 1,200");
}

// What a system prompt is worth: one use for each conversation begun with it lately, and the next
// turns of those that are idle, as many as are expected. Not more for a conversation of many turns,
// and nothing for the one that runs.
void test_a_beginning_counts_by_the_conversations_behind_it() {
    using ninferno::runtime::expected_uses;
    FakeManager manager = make_manager(1, 8);
    FakeProgram program;
    const FakeShortlistKey system{.digest = 50, .frontier = 8};
    std::uint64_t request = 0;
    ninferno::runtime::UsualPace usual;
    // A turn of the session, or of a client without one. The prompt marks its end too.
    const auto base = [&](std::uint32_t content, std::uint32_t session, std::uint32_t question,
                          std::map<std::uint32_t, std::uint32_t> earlier) {
        FakeRequestBasePlan out = session != 0 ? make_base(content, FakeCacheSessionKey{session},
                                                           RetentionClass::LiveSession)
                                               : make_base(content);
        out.question            = question;
        out.shared_digests      = std::move(earlier);
        out.shared_digests.emplace(8, 50);
        for (const std::uint32_t frontier : {8U, question}) {
            out.cache.opportunities.push_back(
                {.evidence = ninferno::SharedCandidateEvidence::DefaultAutomatic,
                 .frontier = frontier});
        }
        return out;
    };
    const auto turn = [&](std::uint32_t content, const FakeRequestBasePlan& plan) {
        (void)finish_active(manager, program,
                            start_active(manager, program, content, plan, ++request), 40);
    };
    const auto next_turns = [&](RetentionClass retention,
                                std::initializer_list<std::uint64_t> requests) {
        return expected_uses(retention, pace_of(requests), request + 1U, usual);
    };
    // Of fewer than eight requests each counts as one of eight, over the next 32.
    constexpr std::uint32_t kBegun = 4 * kPaceUnit;
    turn(1, base(1, 1, 12, {}));
    usual.sessions.observe(0);
    require(manager.prefix_expected_uses(system) ==
                    kBegun + next_turns(RetentionClass::LiveSession, {1}) &&
                manager.prefix_expected_uses({.digest = 1, .frontier = 12}) == 0,
            "a system prompt is not what another conversation begins with, or a question is");
    turn(2, base(2, 1, 20, {{12, 1}}));
    usual.sessions.observe(1);
    usual.observe(1);
    require(manager.prefix_expected_uses(system) ==
                kBegun + next_turns(RetentionClass::LiveSession, {1, 2}),
            "the second turn of a conversation counted as another conversation");
    turn(3, base(3, 1, 11, {})); // the session starts over
    usual.sessions.observe(2);
    usual.observe(1);
    require(manager.prefix_expected_uses(system) ==
                2 * kBegun + next_turns(RetentionClass::LiveSession, {1, 2, 3}),
            "a new chat of the same session did not count as a conversation");
    turn(4, base(4, 0, 13, {}));
    usual.nameless.observe(0);
    require(manager.prefix_expected_uses(system) ==
                3 * kBegun + next_turns(RetentionClass::LiveSession, {1, 2, 3}) +
                    next_turns(RetentionClass::RecentPrivate, {4}),
            "the next turns of two idle conversations are not those expected of them");
    const ActiveRequest running =
        start_active(manager, program, 5, base(5, 1, 30, {{11, 3}}), ++request);
    usual.observe(2);
    require(manager.prefix_expected_uses(system) ==
                3 * kBegun + next_turns(RetentionClass::RecentPrivate, {4}),
            "a request that runs counted as one to come");
    (void)finish_active(manager, program, running, 40);
    // Another session asks word for word what the first one did: now that is a beginning too.
    const FakeShortlistKey question{.digest = 5, .frontier = 30};
    require(manager.prefix_expected_uses(question) == 0,
            "a question is what another one begins with");
    turn(5, base(5, 2, 30, {}));
    require(manager.prefix_expected_uses(question) >= kPaceUnit,
            "a question that two conversations asked is no beginning");
}

// A beginning counts for the share of the requests seen that it was, over the next 32: one of the
// first eight for four, one of sixteen for two, one of a full window for one.
void test_a_beginning_counts_as_a_share_of_the_requests_seen() {
    using ninferno::runtime::expected_uses;
    FakeManager manager = make_manager(1, 8);
    FakeProgram program;
    const FakeShortlistKey system{.digest = 50, .frontier = 8};
    ninferno::runtime::UsualPace usual;
    for (std::uint32_t request = 1; request <= 32; ++request) {
        FakeRequestBasePlan base = make_base(request);
        base.question            = 12;
        if (request == 1) {
            base.shared_digests.emplace(8, 50);
            base.cache.opportunities.push_back(
                {.evidence = ninferno::SharedCandidateEvidence::DefaultAutomatic, .frontier = 8});
        }
        (void)finish_active(manager, program,
                            start_active(manager, program, request, base, request), 40);
        usual.nameless.observe(0);
        const std::uint32_t share = request <= 8 ? 4 * kPaceUnit : 32 * kPaceUnit / request;
        require(manager.prefix_expected_uses(system) ==
                    share + expected_uses(RetentionClass::RecentPrivate, pace_of({1}),
                                          request + 1U, usual),
                "a beginning did not count as its share of the requests seen");
    }
}

// A capture that finds no room takes the place of an anchor of its own conversation, where the
// turns to come save more by it than edits lose by the anchor: of the oldest, which an edit seldom
// goes back to, unless that one is somebody else's too and frees nothing.
void test_a_capture_takes_the_place_of_an_own_anchor() {
    const auto replaced = [](std::uint32_t frontier, std::vector<std::uint32_t> free,
                             bool past_their_limit) {
        const auto anchor = [](std::uint32_t at, std::uint32_t ordinal) {
            return FakeOwnAnchor{
                .ref = {.kind = CheckpointKind::LongAnchor, .frontier = at, .ordinal = ordinal},
                .rebuild_work = {.tokens = at},
            };
        };
        FakeManager manager = make_manager(1, 2);
        FakeProgram program;
        program.anchors_that_free            = std::move(free);
        auto& capture                        = program.capture_assessment;
        capture.shortlist_key                = {.digest = 7, .frontier = frontier};
        capture.protected_rebuild_work       = {.tokens = frontier};
        capture.own_anchors                  = {anchor(100, 2), anchor(500, 1)};
        capture.private_replacement_required = past_their_limit;
        capture.publishes_private            = true;
        capture.physically_feasible          = false;
        const ActiveRequest active           = start_active(manager, program, 7, make_base(7), 1);
        program.required_pressure_actions    = 1; // and nobody else to take room from
        const auto result                    = manager.reserve_active_capture(program, active.lane,
                                                                              FakeCaptureOffer{.id = 1}, 0, 0, {});
        return result == FakeManager::ActiveCaptureReserveResult::Reserved &&
                       program.reserved_replacement
                   ? program.reserved_replacement->frontier
                   : 0U;
    };
    require(replaced(560, {100, 500}, false) == 100, "not the oldest anchor gave up its place");
    require(replaced(560, {500}, false) == 500,
            "a conversation goes on without the state its next turn needs, for an older one");
    require(replaced(502, {500}, false) == 0,
            "an anchor gave up its place for two tokens of the next turn");
    require(replaced(560, {}, false) == 0, "an anchor that frees nothing gave up its place");
    require(replaced(502, {100, 500}, true) == 100,
            "of more anchors than there may be, not the oldest went");
}

// An edited question goes on from the anchor before it. The branch it leaves stays while there is
// room for both. Without room the request takes the conversation over, but only its own.
void test_a_request_takes_only_its_conversation_over() {
    for (const auto& [room, own, left] :
         {std::tuple{true, true, 2}, std::tuple{true, false, 2}, std::tuple{false, true, 1},
          std::tuple{false, false, 2}}) {
        FakeManager manager = make_manager(1, 4);
        FakeProgram program;
        program.finish_anchor = 10;
        (void)finish_active(
            manager, program,
            start_active(manager, program, 7,
                         make_base(7, FakeCacheSessionKey{1}, RetentionClass::LiveSession), 1));
        FakeRequestBasePlan edit =
            make_base(8, FakeCacheSessionKey{own ? 1U : 2U}, RetentionClass::LiveSession);
        edit.shared_digests          = {{10, 7}};
        program.retained_source_fits = room;
        (void)finish_active(manager, program, start_active(manager, program, 7, edit, 2));
        int catalogued = 0;
        for (std::uint32_t slot = 0; slot < 4; ++slot) {
            catalogued += manager.catalog_state(slot) == FakeManager::CatalogState::Catalogued;
        }
        require(catalogued == left,
                own ? room ? "a conversation lost the branch it left with room "
                             "for both"
                           : "a conversation kept a branch there is no room for"
                    : "a request took over the conversation of another session");
    }
}

// The request that left a checkpoint has not asked for it again. A one-time request, just answered,
// gives way before a session that may still come back, however late it is.
void test_request_does_not_ask_for_its_own_checkpoint() {
    FakeManager manager = make_manager(1, 4);
    FakeProgram program;
    std::uint64_t request = 0;
    const auto turn       = [&](std::uint32_t content, std::optional<FakeCacheSessionKey> session,
                          RetentionClass retention) {
        // The end of its prompt is a place it could start from, and where its answer ends here.
        FakeRequestBasePlan base = make_base(content, session, retention);
        base.question            = 16;
        base.cache.opportunities.push_back(FakeContextCache::Opportunity{
                  .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
                  .evidence = ninferno::SharedCandidateEvidence::DefaultAutomatic,
                  .frontier = 16,
        });
        const ActiveRequest active = start_active(manager, program, content, base, ++request);
        (void)finish_active(manager, program, active, 16);
        return active.sequence.id;
    };
    (void)turn(1, FakeCacheSessionKey{1}, RetentionClass::LiveSession);
    for (int i = 0; i < 64; ++i) {
        (void)turn(2, FakeCacheSessionKey{2}, RetentionClass::LiveSession);
    }
    const std::uint32_t once = turn(3, std::nullopt, RetentionClass::Disposable);

    program.required_pressure_actions       = 1;
    program.require_evictions               = true;
    program.pressure_checkpoint_recovery_ns = 1600; // sixteen tokens computed again
    auto inspection = manager.inspect(program, FakePreparedPrompt{4}, make_base(4), ++request);
    require(inspection.choice.has_value(), "pressure beside a one-time request found no plan");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{4}, {});
    require(program.started_action_ids.size() == 1 &&
                program.started_action_ids.front() == 2000U + once,
            "a one-time request counted as asked for by itself");
}

void test_canonical_pressure_starts_with_disposable_owner() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    const ActiveRequest disposable = start_active(
        manager, program, 1, make_base(1, std::nullopt, RetentionClass::Disposable), 1);
    (void)finish_active(manager, program, disposable);
    const ActiveRequest live = start_active(
        manager, program, 2, make_base(2, FakeCacheSessionKey{2}, RetentionClass::LiveSession), 2);
    (void)finish_active(manager, program, live);

    program.required_pressure_actions = 1;
    auto inspection = manager.inspect(program, FakePreparedPrompt{3}, make_base(3), 3);
    require(inspection.choice.has_value(), "canonical pressure did not find a feasible prefix");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{3}, {});
    require(program.started_action_ids.size() == 1 &&
                program.started_action_ids.front() == 1000U + disposable.sequence.id,
            "canonical pressure did not degrade Disposable before LiveSession");
}

void test_pressure_tries_every_preserving_alternative_before_eviction() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    const ActiveRequest seed = start_active(manager, program, 15, make_base(15), 1);
    (void)finish_active(manager, program, seed);

    program.required_pressure_actions     = 1;
    program.private_pressure_alternatives = 2;
    program.required_action_id            = 11000U + seed.sequence.id;
    auto inspection = manager.inspect(program, FakePreparedPrompt{25}, make_base(25), 2);
    require(inspection.choice.has_value(), "second preserving pressure alternative was skipped");

    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{25}, {});
    require(program.started_action_ids.size() == 1 &&
                program.started_action_ids.front() == *program.required_action_id,
            "pressure escalated before trying the feasible preserving alternative");
}

void test_cumulative_owner_target_closes_pressure_without_eviction() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    program.finish_with_rewrite = true;
    const ActiveRequest seed    = start_active(manager, program, 31, make_base(31), 1);
    (void)finish_active(manager, program, seed);

    program.required_pressure_actions         = 1;
    program.include_cumulative_private_target = true;
    program.required_action_id                = 5000U + seed.sequence.id;
    auto inspection = manager.inspect(program, FakePreparedPrompt{32}, make_base(32), 2);
    require(inspection.choice.has_value(),
            "cumulative checkpoint-drop and spill owner target was unreachable");

    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{32}, {});
    require(program.started_action_ids.size() == 1 &&
                program.started_action_ids.front() == *program.required_action_id,
            "planner replaced a feasible cumulative owner target with eviction");
}

void test_two_owners_jointly_close_pressure() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 41, make_base(41), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 42, make_base(42), 2);
    (void)finish_active(manager, program, second);

    program.required_pressure_actions = 2;
    auto inspection = manager.inspect(program, FakePreparedPrompt{43}, make_base(43), 3);
    require(inspection.choice.has_value(), "joint two-owner pressure target was unreachable");

    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{43}, {});
    std::sort(program.started_action_ids.begin(), program.started_action_ids.end());
    const std::vector<std::uint64_t> expected{
        1000U + first.sequence.id,
        1000U + second.sequence.id,
    };
    require(program.started_action_ids == expected,
            "planner did not combine preserving targets from two owners");
}

void test_materialization_result_is_validated_before_any_adoption() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 141, make_base(141), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 142, make_base(142), 2);
    (void)finish_active(manager, program, second);

    program.required_pressure_actions   = 2;
    program.malform_last_private_victim = true;
    auto inspection = manager.inspect(program, FakePreparedPrompt{143}, make_base(143), 3);
    require(inspection.choice.has_value(), "malformed-result fixture found no pressure plan");
    require(manager.reserve_materialization(program, std::move(*inspection.choice),
                                            FakePreparedPrompt{143}, {}) ==
                FakeManager::MaterializationReserveResult::Reserved,
            "malformed-result fixture could not reserve materialization");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Claimed &&
                manager.catalog_state(1) == FakeManager::CatalogState::Claimed,
            "malformed-result fixture did not claim both owners");

    bool rejected = false;
    try {
        (void)manager.progress_context_transaction(program, {});
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "malformed materialization result was accepted");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Claimed &&
                manager.catalog_state(1) == FakeManager::CatalogState::Claimed,
            "malformed materialization result partially adopted an earlier victim");
}

void test_materialization_result_binds_exact_checkpoint_identity() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    program.finish_with_rewrite = true;
    const ActiveRequest seed    = start_active(manager, program, 145, make_base(145), 1);
    (void)finish_active(manager, program, seed);

    program.required_pressure_actions           = 1;
    program.include_cumulative_private_target   = true;
    program.required_action_id                  = 5000U + seed.sequence.id;
    program.malform_private_checkpoint_identity = true;
    auto inspection = manager.inspect(program, FakePreparedPrompt{146}, make_base(146), 2);
    require(inspection.choice.has_value(), "checkpoint-identity fixture found no pressure plan");
    require(manager.reserve_materialization(program, std::move(*inspection.choice),
                                            FakePreparedPrompt{146}, {}) ==
                FakeManager::MaterializationReserveResult::Reserved,
            "checkpoint-identity fixture could not reserve materialization");

    bool rejected = false;
    try {
        (void)manager.progress_context_transaction(program, {});
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "same-count checkpoint substitution was accepted");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Claimed,
            "checkpoint substitution partially mutated its logical owner");
}

void test_materialization_result_is_adopted_by_owner_identity() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 151, make_base(151), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 152, make_base(152), 2);
    (void)finish_active(manager, program, second);

    program.required_pressure_actions = 2;
    program.reverse_pressure_results  = true;
    const ActiveRequest published     = start_active(manager, program, 153, make_base(153), 3);
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued &&
                manager.catalog_state(1) == FakeManager::CatalogState::Catalogued,
            "reordered materialization results changed victim availability");
    (void)finish_active(manager, program, published);

    program.required_pressure_actions = 0;
    {
        auto reuse = manager.inspect(program, FakePreparedPrompt{151}, make_base(151), 4);
        require(reuse.choice && reuse.choice->summary().reusable_prompt_tokens == 16,
                "reordered materialization result attached the first summary to another owner");
    }
    {
        auto reuse = manager.inspect(program, FakePreparedPrompt{152}, make_base(152), 5);
        require(reuse.choice && reuse.choice->summary().reusable_prompt_tokens == 16,
                "reordered materialization result attached the second summary to another owner");
    }
}

void test_guided_pressure_reaches_deep_retention_before_maximal_fallback() {
    constexpr std::size_t owner_count = 7;
    FakeManager manager               = make_manager(1, owner_count + 1U);
    FakeProgram program;
    std::array<std::uint32_t, owner_count> owner_ids{};
    for (std::size_t index = 0; index < owner_count; ++index) {
        const std::uint32_t content = static_cast<std::uint32_t>(70U + index);
        const ActiveRequest active =
            start_active(manager, program, content, make_base(content), index + 1U);
        owner_ids[index] = active.sequence.id;
        (void)finish_active(manager, program, active);
    }

    program.required_pressure_actions     = 3;
    program.private_pressure_alternatives = 4;
    program.pressure_assessment_work      = 2'000;
    auto inspection = manager.inspect(program, FakePreparedPrompt{90}, make_base(90), 20);
    require(inspection.choice.has_value(), "guided pressure search found no admission plan");

    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{90}, {});
    require(program.started_action_ids.size() == program.required_pressure_actions,
            "guided pressure search selected maximal release instead of a retention closure");
    for (const std::uint32_t owner_id : owner_ids) {
        require(std::find(program.started_action_ids.begin(), program.started_action_ids.end(),
                          2000U + owner_id) == program.started_action_ids.end(),
                "guided pressure search evicted a parked owner");
    }
    require(program.pressure_target_assessments <= 8,
            "guided pressure search returned to eager breadth-first assessment");
}

void test_combined_target_reprices_cancelled_pressure_copy() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 51, make_base(51), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 52, make_base(52), 2);
    (void)finish_active(manager, program, second);

    program.required_pressure_actions             = 2;
    program.combined_target_cancels_pressure_copy = true;
    auto inspection = manager.inspect(program, FakePreparedPrompt{53}, make_base(53), 3);
    require(inspection.choice.has_value(),
            "non-monotonic complete target cost made the feasible combination unreachable");

    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{53}, {});
    std::sort(program.started_action_ids.begin(), program.started_action_ids.end());
    const std::vector<std::uint64_t> expected{
        1000U + first.sequence.id,
        1000U + second.sequence.id,
    };
    require(program.started_action_ids == expected,
            "planner accumulated parent transfer cost instead of repricing the complete target");
}

void test_in_progress_adoption_and_private_capture() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    program.progress_in_progress_once = true;
    const ActiveRequest active        = start_active(manager, program, 12, make_base(12), 1);

    program.capture_assessment = FakeCaptureAssessment{
        .shortlist_key     = FakeShortlistKey{.digest = 12, .frontier = 24},
        .publishes_private = true,
    };
    program.capture_summary.endpoint = endpoint(12, 24);
    program.capture_summary.long_anchors.push_back(long_anchor(12, 16, 1));
    const auto reserved = manager.reserve_active_capture(program, active.lane,
                                                         FakeCaptureOffer{.id = 1}, true, 3, {});
    require(reserved == FakeManager::ActiveCaptureReserveResult::Reserved,
            "private capture was not reserved");
    require(program.inspected_capture_waiting == 3 && program.reserved_capture_waiting == 3,
            "capture placement did not see the requests waiting for admission");
    auto progress = manager.progress_context_transaction(program, {});
    auto outcome  = std::get<FakeManager::ActiveCaptureOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Published &&
                !manager.context_transaction_kind(),
            "private capture was not adopted to a stable logical state");
    require(manager.lane_state(active.lane) == ninferno::runtime::LogicalLaneState::Active,
            "private capture disturbed active lane ownership");
    (void)finish_active(manager, program, active, 24);
}

void test_projected_nested_shared_candidates_use_marginal_value() {
    FakeManager manager = make_manager(1, 2, 2);
    FakeProgram program;
    FakeRequestBasePlan base = make_base(61);
    base.cache.opportunities = {
        FakeContextCache::Opportunity{
            .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence = ninferno::SharedCandidateEvidence::EngineStructural,
            .frontier = 32,
        },
        FakeContextCache::Opportunity{
            .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence = ninferno::SharedCandidateEvidence::EngineStructural,
            .frontier = 64,
        },
    };
    const ActiveRequest active = start_active(manager, program, 61, base, 1);
    require(program.selected_shared_capture_frontiers == std::vector<std::uint32_t>{64},
            "nested shared candidates were selected independently instead of by marginal value");
    (void)finish_active(manager, program, active);
}

// OpenAI's automatic boundaries: the leading system run and the prompt's end. The head below the
// end is the sibling sessions' value, which this request's demand cannot show: in vacant slots
// both are captured (#316).
void test_default_automatic_system_head_is_captured_beside_the_end() {
    FakeManager manager = make_manager(1, 2, 2);
    FakeProgram program;
    FakeRequestBasePlan base = make_base(62);
    base.cache.opportunities = {
        FakeContextCache::Opportunity{
            .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence = ninferno::SharedCandidateEvidence::DefaultAutomatic,
            .frontier = 32,
        },
        FakeContextCache::Opportunity{
            .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence = ninferno::SharedCandidateEvidence::DefaultAutomatic,
            .frontier = 64,
        },
    };
    const ActiveRequest active = start_active(manager, program, 62, base, 1);
    require(program.selected_shared_capture_frontiers == std::vector<std::uint32_t>{32, 64},
            "the default-automatic system head was not captured beside the prompt's end");
    (void)finish_active(manager, program, active);
}

namespace {

FakeRequestBasePlan shared_base(std::uint32_t key, ninferno::SharedCandidateEvidence evidence,
                                std::uint32_t frontier = 64) {
    FakeRequestBasePlan base = make_base(key);
    base.cache.opportunities.push_back(FakeContextCache::Opportunity{
        .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = evidence,
        .frontier = frontier,
    });
    return base;
}

// Publishes the running request's shared capture at the frontier through the manager.
void publish_shared_capture(FakeManager& manager, FakeProgram& program,
                            const ActiveRequest& active, std::uint32_t key,
                            ninferno::SharedCandidateEvidence evidence, std::uint32_t offer_id,
                            std::uint32_t frontier = 64) {
    program.capture_assessment = FakeCaptureAssessment{
        .shortlist_key          = FakeShortlistKey{.digest = key, .frontier = frontier},
        .shared_evidence        = evidence,
        .protected_rebuild_work = PrefillWork{.tokens = frontier},
        .publishes_shared       = true,
        .physically_feasible    = true,
    };
    require(manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = offer_id},
                                           0, 0,
                                           {}) == FakeManager::ActiveCaptureReserveResult::Reserved,
            "shared capture was not reserved");
    auto progress = manager.progress_context_transaction(program, {});
    require(std::get<FakeManager::ActiveCaptureOutcome>(std::move(progress)).status ==
                ContextTransactionStatus::Published,
            "shared capture was not published");
}

} // namespace

// A turn can always go on from the system prompt while that is there: a capture five tokens past it
// saves five, not the whole way.
void test_a_capture_saves_the_way_from_the_shared_beginning() {
    constexpr auto kExplicit = ninferno::SharedCandidateEvidence::ExplicitBoundary;
    FakeManager manager      = make_manager(1, 4, 1);
    FakeProgram program;
    const ActiveRequest seed =
        start_active(manager, program, 91, shared_base(91, kExplicit, 40), 1);
    publish_shared_capture(manager, program, seed, 91, kExplicit, 31, 40);
    (void)finish_active(manager, program, seed, 40);
    (void)finish_active(manager, program, start_active(manager, program, 95, make_base(95), 2), 40);
    FakeRequestBasePlan base                      = shared_base(92, kExplicit, 40);
    base.question                                 = 60;
    base.shared_digests                           = {{40, 91}};
    const ActiveRequest running                   = start_active(manager, program, 92, base, 3);
    program.required_pressure_actions             = 1;
    program.require_evictions                     = true;
    program.pressure_checkpoint_recovery_ns       = 4000;
    program.pressure_target_immediate_ns_override = 0;
    program.capture_assessment                    = {
                           .shortlist_key          = {.digest = 92, .frontier = 45},
                           .protected_rebuild_work = {.tokens = 45},
                           .publishes_private      = true,
                           .physically_feasible    = false,
    };
    require(manager.reserve_active_capture(program, running.lane, FakeCaptureOffer{.id = 2}, 0, 0,
                                           {}) == FakeManager::ActiveCaptureReserveResult::Skipped,
            "a state five tokens past a system prompt pushed out another conversation");
}

// The end of a prompt is published where there is room: the request itself is one that asked for
// it, although behind its question only its own conversation goes on.
void test_a_prompt_end_is_published_in_spare_room() {
    constexpr auto kAutomatic = ninferno::SharedCandidateEvidence::DefaultAutomatic;
    FakeManager manager       = make_manager(1, 3, 1);
    FakeProgram program;
    FakeRequestBasePlan base   = shared_base(101, kAutomatic);
    base.question              = 64;
    const ActiveRequest active = start_active(manager, program, 101, base, 1);
    publish_shared_capture(manager, program, active, 101, kAutomatic, 41);
    (void)finish_active(manager, program, active);
}

// A conversation's prompt ends are engine candidates too, and they fill the shared slots one turn
// at a time. The next first-seen engine candidate (a new system prompt) takes over a slot nothing
// has vouched for instead of finding none vacant (#462).
void test_engine_candidate_takes_over_unproven_shared_slot() {
    constexpr auto kAutomatic = ninferno::SharedCandidateEvidence::DefaultAutomatic;
    FakeManager manager       = make_manager(1, 3, 1);
    FakeProgram program;

    const ActiveRequest first = start_active(manager, program, 101, shared_base(101, kAutomatic), 1);
    require(program.selected_shared_capture_frontiers == std::vector<std::uint32_t>{64},
            "the first engine candidate did not take the vacant shared slot");
    publish_shared_capture(manager, program, first, 101, kAutomatic, 41);
    (void)finish_active(manager, program, first);

    // The capture planner takes the slot only when that costs nothing the demand window still
    // wants (a tie keeps the incumbent): let the first prefix's demand age out of the window.
    for (std::uint32_t index = 0; index < 33; ++index) {
        const ActiveRequest filler =
            start_active(manager, program, 300 + index, make_base(300 + index), 10 + index);
        (void)finish_active(manager, program, filler);
    }

    const ActiveRequest second =
        start_active(manager, program, 102, shared_base(102, kAutomatic), 100);
    require(program.selected_shared_capture_frontiers == std::vector<std::uint32_t>{64},
            "a new engine candidate found no shared slot after the slots were all taken");
    // The only slot held the first prefix, so a published capture took it over (the Program's
    // replacement path); the new owner is held by the capturing request.
    publish_shared_capture(manager, program, second, 102, kAutomatic, 42);
    RuntimeStats stats;
    manager.populate_runtime_stats(program, stats);
    require(stats.shared_active_references == 1,
            "the taken-over shared slot was not published to the capturing request");
    (void)finish_active(manager, program, second);
}

// The incumbent's demand still in the window: selection prices the unproven entry it displaces
// as capture does, so an equal candidate is a tie and is not selected (no split paid for a
// capture that would be refused), while a longer one is worth the slot (#462).
void test_engine_candidate_prices_the_unproven_slot_it_displaces() {
    constexpr auto kAutomatic = ninferno::SharedCandidateEvidence::DefaultAutomatic;
    {
        FakeManager manager = make_manager(1, 3, 1);
        FakeProgram program;
        const ActiveRequest first =
            start_active(manager, program, 131, shared_base(131, kAutomatic), 1);
        publish_shared_capture(manager, program, first, 131, kAutomatic, 71);
        (void)finish_active(manager, program, first);
        const ActiveRequest second =
            start_active(manager, program, 132, shared_base(132, kAutomatic), 2);
        require(program.selected_shared_capture_frontiers.empty(),
                "an equal engine candidate was selected over an unproven slot still in demand");
        (void)finish_active(manager, program, second);
    }
    {
        FakeManager manager = make_manager(1, 3, 1);
        FakeProgram program;
        const ActiveRequest first =
            start_active(manager, program, 141, shared_base(141, kAutomatic, 16), 1);
        publish_shared_capture(manager, program, first, 141, kAutomatic, 81, 16);
        (void)finish_active(manager, program, first);
        const ActiveRequest second =
            start_active(manager, program, 142, shared_base(142, kAutomatic), 2);
        require(program.selected_shared_capture_frontiers == std::vector<std::uint32_t>{64},
                "a longer engine candidate was not selected over a short unproven slot");
        publish_shared_capture(manager, program, second, 142, kAutomatic, 82);
        RuntimeStats stats;
        manager.populate_runtime_stats(program, stats);
        require(stats.shared_active_references == 1,
                "the longer engine candidate did not take over the short unproven slot");
        (void)finish_active(manager, program, second);
    }
}

// A declared boundary's slot is credited: an engine candidate does not take it over.
void test_engine_candidate_keeps_credited_shared_slot() {
    constexpr auto kExplicit  = ninferno::SharedCandidateEvidence::ExplicitBoundary;
    constexpr auto kAutomatic = ninferno::SharedCandidateEvidence::DefaultAutomatic;
    FakeManager manager       = make_manager(1, 3, 1);
    FakeProgram program;

    const ActiveRequest first = start_active(manager, program, 111, shared_base(111, kExplicit), 1);
    publish_shared_capture(manager, program, first, 111, kExplicit, 51);
    (void)finish_active(manager, program, first);

    const ActiveRequest second =
        start_active(manager, program, 112, shared_base(112, kAutomatic), 2);
    require(program.selected_shared_capture_frontiers.empty(),
            "an engine candidate was selected over a credited shared slot");
    (void)finish_active(manager, program, second);
}

// A slot that served a request has paid back: an engine candidate does not take it over either.
void test_engine_candidate_keeps_shared_slot_that_was_reused() {
    constexpr auto kAutomatic = ninferno::SharedCandidateEvidence::DefaultAutomatic;
    FakeManager manager       = make_manager(1, 3, 1);
    FakeProgram program;

    const ActiveRequest first = start_active(manager, program, 121, shared_base(121, kAutomatic), 1);
    publish_shared_capture(manager, program, first, 121, kAutomatic, 61);
    (void)finish_active(manager, program, first);

    const ActiveRequest reuse = start_active(manager, program, 121, make_base(121), 2);
    (void)finish_active(manager, program, reuse);

    const ActiveRequest other = start_active(manager, program, 122, shared_base(122, kAutomatic), 3);
    require(program.selected_shared_capture_frontiers.empty(),
            "an engine candidate was selected over a shared slot that had served a request");
    (void)finish_active(manager, program, other);
}

void test_observed_shared_candidate_requires_independent_domains() {
    const auto observed_base = [](std::optional<FakeCacheSessionKey> session) {
        FakeRequestBasePlan base = make_base(71, session);
        base.cache.opportunities.push_back(FakeContextCache::Opportunity{
            .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence = ninferno::SharedCandidateEvidence::EngineObserved,
            .frontier = 64,
        });
        return base;
    };

    {
        FakeManager manager = make_manager(1, 3, 1);
        FakeProgram program;
        const ActiveRequest first = start_active(manager, program, 71, observed_base({}), 1);
        require(program.selected_shared_capture_frontiers.empty(),
                "first stateless observation was treated as independent reuse");
        (void)finish_active(manager, program, first);
        const ActiveRequest second = start_active(manager, program, 71, observed_base({}), 2);
        require(program.selected_shared_capture_frontiers == std::vector<std::uint32_t>{64},
                "two stateless observations did not establish independent reuse demand");
        (void)finish_active(manager, program, second);
    }
    {
        FakeManager manager = make_manager(1, 3, 1);
        FakeProgram program;
        const FakeCacheSessionKey session{.value = 9};
        const ActiveRequest first = start_active(manager, program, 71, observed_base(session), 1);
        (void)finish_active(manager, program, first);
        const ActiveRequest second = start_active(manager, program, 71, observed_base(session), 2);
        require(program.selected_shared_capture_frontiers.empty(),
                "same-session replay was misclassified as shared fanout demand");
        (void)finish_active(manager, program, second);
    }
}

void test_repeated_private_reuse_selects_zero_prefill_shared_promotion() {
    const auto observed_base = [] {
        FakeRequestBasePlan base = make_base(81);
        base.cache.opportunities.push_back(FakeContextCache::Opportunity{
            .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence = ninferno::SharedCandidateEvidence::EngineObserved,
            .frontier = 16,
        });
        return base;
    };

    FakeManager manager = make_manager(1, 3, 1);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 81, observed_base(), 1);
    require(program.selected_shared_capture_frontiers.empty(),
            "first observation selected an unsupported shared promotion");
    (void)finish_active(manager, program, first, 16);

    const ActiveRequest second = start_active(manager, program, 81, observed_base(), 2);
    require(program.selected_shared_capture_frontiers == std::vector<std::uint32_t>{16},
            "repeated private base was not selected for zero-prefill shared promotion");
    (void)finish_active(manager, program, second, 16);
}

namespace {

// Thirty shared prefixes in as many places, the last (content 130) worth a quarter of any other,
// and a request with a new one (90): what a capture of it finds.
struct ManyPrefixes {
    static constexpr auto kExplicit         = ninferno::SharedCandidateEvidence::ExplicitBoundary;
    static constexpr std::uint32_t kSources = 30, kLeast = 100 + kSources;
    FakeManager manager = make_manager(1, 4, kSources, true, 1000);
    FakeProgram program;
    ActiveRequest active;

    ManyPrefixes() {
        for (std::uint32_t source = 1; source <= kSources; ++source) {
            const std::uint32_t key = 100 + source, frontier = key == kLeast ? 4 : 16;
            const ActiveRequest seed =
                start_active(manager, program, key, shared_base(key, kExplicit, frontier), source);
            publish_shared_capture(manager, program, seed, key, kExplicit, key, frontier);
            (void)finish_active(manager, program, seed);
        }
        active = start_active(manager, program, 90, shared_base(90, kExplicit), kSources + 1U);
        program.pressure_target_immediate_ns_override = 0;
        program.retained_pressure_action_units        = 0;
        program.pressure_checkpoint_recovery_ns       = 1'000'000'000;
        program.crowded_pressure_actions              = kSources - 5U;
        program.capture_assessment                    = FakeCaptureAssessment{
                               .shortlist_key          = FakeShortlistKey{.digest = 90, .frontier = 64},
                               .shared_evidence        = kExplicit,
                               .protected_rebuild_work = PrefillWork{.tokens = 64},
                               .publishes_private      = true,
                               .publishes_shared       = true,
                               .physically_feasible    = false,
        };
    }

    [[nodiscard]] bool capture() {
        return manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 90}, 0,
                                              0, {}) ==
               FakeManager::ActiveCaptureReserveResult::Reserved;
    }
};

} // namespace

// A capture decision with three replacement scenarios and a private fallback, none of which can
// find a feasible target, ends with the work of one decision over all of them (kDecisionWork: as
// much as a busy admission boundary, about 10 ms on the slowest host).
// A full catalog of shared prefixes gives up the one worth least: the last of thirty here, a
// quarter as long as the others. One decision has work for a dozen of them; in the order of their
// places it never got there, and a longer one went.
void test_the_prefix_worth_least_of_many_is_replaced() {
    ManyPrefixes cache;
    require(cache.capture(), "a new prefix found no place among thirty");
    require(cache.program.replaced_prefix == ManyPrefixes::kLeast,
            "it took the place of one worth more than another");
}

// One decision's work over thirty places: half of it to the first, half of the rest to the next,
// and half of all kept for the private part.
void test_a_place_of_many_takes_half_of_the_work_left() {
    ManyPrefixes short_of_room;
    short_of_room.program.required_pressure_actions = 1; // an owner beside the place
    require(short_of_room.capture() &&
                short_of_room.program.replaced_prefix == ManyPrefixes::kLeast,
            "where the place alone is no room, thirty of them left none enough work to find it");

    ManyPrefixes next;
    next.program.required_pressure_actions = 1;
    next.program.crowded_replacements      = {ManyPrefixes::kLeast};
    require(next.capture() && next.program.replaced_prefix != 0 &&
                next.program.replaced_prefix != ManyPrefixes::kLeast,
            "a place without room took the work of all the others");

    ManyPrefixes none;
    none.program.required_pressure_actions = 1;
    for (std::uint32_t key = 101; key <= ManyPrefixes::kLeast; ++key) {
        none.program.crowded_replacements.insert(key);
    }
    require(none.capture() && none.program.replaced_prefix == 0,
            "places without room took the work of the private part");
}

void test_capture_decision_targets_are_bounded_over_scenarios() {
    using Planner       = ninferno::runtime::CapturePublicationPlanner<FakeModelContract>;
    FakeManager manager = make_manager(1, 4, 3);
    FakeProgram program;
    for (std::uint32_t source = 0; source < 3; ++source) {
        const std::uint32_t key  = 111 + source;
        FakeRequestBasePlan base = make_base(key);
        base.cache.opportunities.push_back(FakeContextCache::Opportunity{
            .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
            .evidence = ninferno::SharedCandidateEvidence::ExplicitBoundary,
            .frontier = 16, // the fake's finish frontier: the owners' checkpoint
        });
        const ActiveRequest seed   = start_active(manager, program, key, base, 1U + source);
        program.capture_assessment = FakeCaptureAssessment{
            .shortlist_key          = FakeShortlistKey{.digest = key, .frontier = 16},
            .shared_evidence        = ninferno::SharedCandidateEvidence::ExplicitBoundary,
            .protected_rebuild_work = PrefillWork{.tokens = 64},
            .publishes_shared       = true,
            .physically_feasible    = true,
        };
        require(manager.reserve_active_capture(program, seed.lane,
                                               FakeCaptureOffer{.id = 200U + source}, 0, 0, {}) ==
                    FakeManager::ActiveCaptureReserveResult::Reserved,
                "bounded-decision fixture could not publish a shared source");
        auto progress = manager.progress_context_transaction(program, {});
        require(std::get<FakeManager::ActiveCaptureOutcome>(std::move(progress)).status ==
                    ContextTransactionStatus::Published,
                "bounded-decision fixture did not publish a shared source");
        (void)finish_active(manager, program, seed);
    }

    FakeRequestBasePlan base = make_base(120);
    base.cache.opportunities.push_back(FakeContextCache::Opportunity{
        .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .frontier = 64,
    });
    const ActiveRequest active                = start_active(manager, program, 120, base, 10);
    program.required_pressure_actions         = 1000; // no target is ever selectable
    program.capture_assessment                = FakeCaptureAssessment{
                       .shortlist_key          = FakeShortlistKey{.digest = 120, .frontier = 64},
                       .shared_evidence        = ninferno::SharedCandidateEvidence::ExplicitBoundary,
                       .protected_rebuild_work = PrefillWork{.tokens = 64},
                       .publishes_private      = true,
                       .publishes_shared       = true,
                       .physically_feasible    = false,
    };
    const std::uint64_t assessed_before = program.pressure_target_assessments;
    program.capture_inspections         = 0;
    (void)manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 220}, 0, 0,
                                         {});
    const std::uint64_t assessed = program.pressure_target_assessments - assessed_before;
    require(program.capture_inspections >= 3,
            "the bounded-decision fixture did not offer three replacement scenarios");
    require(assessed > 0 &&
                assessed * ninferno::runtime::PlanningWork::kAssessment <= Planner::kDecisionWork,
            "a capture decision assessed more over its scenarios than it has work for");
    require(manager.last_capture_targets() == assessed,
            "the capture decision's target count is not what it assessed");
    program.required_pressure_actions = 0;
    (void)finish_active(manager, program, active);
}

namespace {

// A catalogued shared prefix (explicit boundary 91) and the private continuation its seed request
// left. Both owners are idle on return.
void seed_idle_shared_and_private(FakeManager& manager, FakeProgram& program) {
    constexpr auto kExplicit = ninferno::SharedCandidateEvidence::ExplicitBoundary;
    const ActiveRequest seed = start_active(manager, program, 91, shared_base(91, kExplicit), 1);
    publish_shared_capture(manager, program, seed, 91, kExplicit, 31);
    (void)finish_active(manager, program, seed);
}

} // namespace

// The KV lease releases idle private continuations first, then a catalog-only shared prefix, and
// counts both as admission's pressure plan does (#495).
void test_lease_reclaim_releases_idle_shared_prefix_after_private() {
    { // One page short: the private continuation covers it; the shared prefix stays.
        FakeManager manager = make_manager(1, 3, 1);
        FakeProgram program;
        seed_idle_shared_and_private(manager, program);
        require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{1, 0},
                                                    FakeDeviceKVPages{1, 0}) == 1 &&
                    program.released_continuations.size() == 1 &&
                    program.released_shared_prefixes.empty(),
                "a lease short by one page did not stop at the private continuation");
    }
    { // Two pages short: private first, then the catalog-only shared prefix.
        FakeManager manager = make_manager(1, 3, 1);
        FakeProgram program;
        seed_idle_shared_and_private(manager, program);
        RuntimeStats before;
        manager.populate_runtime_stats(program, before);
        require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{2, 0},
                                                    FakeDeviceKVPages{2, 0}) == 2 &&
                    program.released_continuations.size() == 1 &&
                    program.released_shared_prefixes.size() == 1,
                "a lease short by two pages did not release the idle shared prefix after the "
                "private continuation");
        RuntimeStats after;
        manager.populate_runtime_stats(program, after);
        require(
            after.pressure_private_owners_evicted == before.pressure_private_owners_evicted + 1 &&
                after.pressure_shared_owners_evicted == before.pressure_shared_owners_evicted + 1,
            "lease reclaim did not count the evicted private and shared owners");
        // Nothing evictable is left.
        require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{1, 0},
                                                    FakeDeviceKVPages{1, 0}) == 0,
                "lease reclaim released an owner after the catalog was empty");
    }
    { // A shared prefix a retained private entry aliases frees no pages: it is not released.
        FakeManager manager = make_manager(1, 3, 1);
        FakeProgram program;
        seed_idle_shared_and_private(manager, program);
        program.shared_pages[1] = {};
        require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{2, 0},
                                                    FakeDeviceKVPages{2, 0}) == 1 &&
                    program.released_shared_prefixes.empty(),
                "lease reclaim released a shared prefix that frees no pages");
    }
}

// A shared prefix a running request holds is not released for a lease.
void test_lease_reclaim_keeps_shared_prefix_with_active_edge() {
    FakeManager manager = make_manager(2, 3, 1);
    FakeProgram program;
    seed_idle_shared_and_private(manager, program);
    program.report_shared_source_summary = true;
    const ActiveRequest holder           = start_active(manager, program, 91, make_base(91), 2);
    RuntimeStats stats;
    manager.populate_runtime_stats(program, stats);
    require(stats.shared_active_references == 1,
            "the running request did not hold the shared prefix");
    (void)manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{8, 8},
                                              FakeDeviceKVPages{8, 8});
    require(program.released_shared_prefixes.empty(),
            "lease reclaim released a shared prefix with an active edge");
    (void)finish_active(manager, program, holder);
}

// Owners that free nothing alone go one at a time, idle ones first, then the one a running request
// started from, then a checkpoint of the running requests; a page of KV asks for none of those.
void test_lease_owners_give_way_together() {
    FakeManager manager = make_manager(2, 3, 1);
    FakeProgram program;
    seed_idle_shared_and_private(manager, program);
    program.report_shared_source_summary = true;
    const ActiveRequest holder           = start_active(manager, program, 91, make_base(91), 2);
    program.running_checkpoints          = 1;
    const FakeDeviceKVPages ring{.ring = 1}, main{.main = 1};
    const auto references = [&] {
        RuntimeStats stats;
        manager.populate_runtime_stats(program, stats);
        return stats.shared_active_references;
    };
    require(references() == 1, "the running request did not hold the shared prefix");
    require(manager.give_way_for_lease(program, holder.sequence, ring) &&
                program.released_continuations.size() == 1 &&
                program.released_shared_prefixes.empty() && program.forgotten_sources == 0,
            "the idle conversation did not go first");
    require(manager.give_way_for_lease(program, holder.sequence, ring) &&
                program.released_shared_prefixes.size() == 1 && program.forgotten_sources == 1 &&
                references() == 0 && program.running_checkpoints == 1,
            "the prefix in use did not go next, or its holder still counts it");
    require(!manager.give_way_for_lease(program, holder.sequence, main) &&
                manager.give_way_for_lease(program, holder.sequence, ring) &&
                program.running_checkpoints == 0 &&
                !manager.give_way_for_lease(program, holder.sequence, ring),
            "a checkpoint of the running requests did not go last");
    (void)finish_active(manager, program, holder);
}

// The shared tier answers to the minimum a lease needs, not to the optional rest of its window.
void test_lease_reclaim_shared_tier_only_for_minimum() {
    FakeManager manager = make_manager(1, 3, 1);
    FakeProgram program;
    seed_idle_shared_and_private(manager, program);
    // Full is two pages short, the minimum none: the private entry goes, the shared prefix stays.
    require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{2, 0},
                                                FakeDeviceKVPages{0, 0}) == 1 &&
                program.released_continuations.size() == 1 &&
                program.released_shared_prefixes.empty(),
            "the shared tier ran for pages only the optional window wanted");
    // The minimum short as well: now the shared prefix goes.
    require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{2, 0},
                                                FakeDeviceKVPages{1, 0}) == 1 &&
                program.released_shared_prefixes.size() == 1,
            "the shared tier did not run for the minimum");
}

// Shared prefixes go in the order of shared_eviction_key: cheapest to rebuild, then fewest hits,
// then no credit; only owners that free pages of the short pool are considered.
void test_lease_reclaim_shared_order_and_backend_pool() {
    constexpr auto kExplicit  = ninferno::SharedCandidateEvidence::ExplicitBoundary;
    constexpr auto kAutomatic = ninferno::SharedCandidateEvidence::DefaultAutomatic;
    const auto publish        = [](FakeManager& manager, FakeProgram& program, std::uint32_t key,
                            ninferno::SharedCandidateEvidence evidence, std::uint32_t frontier,
                            std::uint64_t order) {
        const ActiveRequest request =
            start_active(manager, program, key, shared_base(key, evidence, frontier), order);
        publish_shared_capture(manager, program, request, key, evidence, key, frontier);
        (void)finish_active(manager, program, request);
    };
    {
        FakeManager manager = make_manager(1, 6, 3);
        FakeProgram program;
        publish(manager, program, 201, kExplicit, 64, 1);  // shared id 1: credited, long
        publish(manager, program, 202, kAutomatic, 16, 2); // id 2: short rebuild
        publish(manager, program, 203, kAutomatic, 64, 3); // id 3: long rebuild
        const ActiveRequest reuse = start_active(manager, program, 203, make_base(203), 4);
        (void)finish_active(manager, program, reuse); // one selected hit on id 3
        program.retained_main_pages = 0;              // private entries free nothing
        for (std::uint32_t id = 1; id <= 3; ++id) {
            program.shared_pages[id] = FakeDeviceKVPages{.main = 1};
        }
        require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{3, 0},
                                                    FakeDeviceKVPages{3, 0}) == 3 &&
                    program.released_shared_prefixes == std::vector<std::uint32_t>({2, 1, 3}),
                "shared prefixes were not released cheapest rebuild first, then fewest hits");
    }
    { // The short pool is the backend one: only a prefix that holds backend pages is released.
        FakeManager manager = make_manager(1, 6, 2);
        FakeProgram program;
        publish(manager, program, 211, kAutomatic, 64, 1);
        publish(manager, program, 212, kAutomatic, 64, 2);
        program.retained_main_pages = 0;
        program.shared_pages[1]     = FakeDeviceKVPages{.main = 1};
        program.shared_pages[2]     = FakeDeviceKVPages{.backend = 1};
        require(manager.reclaim_device_kv_for_lease(program, FakeDeviceKVPages{0, 1},
                                                    FakeDeviceKVPages{0, 1}) == 1 &&
                    program.released_shared_prefixes == std::vector<std::uint32_t>({2}),
                "a backend-short lease did not release the prefix that holds backend pages");
    }
}

// A request that goes on from a system prompt does not need it any more once it has computed a
// state of its own. A conversation's first turn holds it to the end, since another conversation has
// just asked for it; a later turn comes from there because its own states were lost, and lets it go
// for the one that its next turn needs.
void test_only_a_first_turn_holds_its_beginning() {
    FakeManager manager = make_manager(1, 4, 1);
    FakeProgram program;
    seed_idle_shared_and_private(manager, program);
    program.report_shared_source_summary = true;
    program.capture_assessment           = {.shortlist_key = {.digest = 91, .frontier = 80}};
    const auto held                      = [&] {
        RuntimeStats stats;
        manager.populate_runtime_stats(program, stats);
        return stats.shared_active_references;
    };
    std::uint64_t request = 1;
    for (const bool first : {true, false}) {
        program.reported_shared_active_references = 0;
        const ActiveRequest active                = start_active(
            manager, program, 91,
            make_base(91, FakeCacheSessionKey{7}, RetentionClass::LiveSession), ++request);
        require(held() == 1, "the request did not go on from the system prompt");
        (void)manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 32}, 0, 0,
                                             {});
        require(held() == (first ? 1U : 0U) && program.released_sources == (first ? 0U : 1U),
                first ? "a new conversation let its beginning go"
                      : "a later turn held the system prompt to its end");
        (void)finish_active(manager, program, active);
    }
}

void test_shared_fanout_keeps_owner_edges_live_across_summary_refresh() {
    FakeManager manager = make_manager(2, 3, 1);
    FakeProgram program;

    FakeRequestBasePlan seed_base = make_base(91);
    seed_base.cache.opportunities.push_back(FakeContextCache::Opportunity{
        .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .frontier = 64,
    });
    const ActiveRequest seed   = start_active(manager, program, 91, seed_base, 1);
    program.capture_assessment = FakeCaptureAssessment{
        .shortlist_key          = FakeShortlistKey{.digest = 91, .frontier = 64},
        .shared_evidence        = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .protected_rebuild_work = PrefillWork{.tokens = 64},
        .publishes_shared       = true,
        .physically_feasible    = true,
    };
    require(manager.reserve_active_capture(program, seed.lane, FakeCaptureOffer{.id = 31}, 0, 0,
                                           {}) == FakeManager::ActiveCaptureReserveResult::Reserved,
            "shared-fanout fixture could not publish its source");
    auto capture_progress = manager.progress_context_transaction(program, {});
    const auto capture = std::get<FakeManager::ActiveCaptureOutcome>(std::move(capture_progress));
    require(capture.status == ContextTransactionStatus::Published,
            "shared-fanout fixture did not publish its source");
    (void)finish_active(manager, program, seed);

    program.report_shared_source_summary      = true;
    program.reported_shared_active_references = 0;
    const ActiveRequest first  = start_active(manager, program, 91, make_base(91), 2);
    const ActiveRequest second = start_active(manager, program, 91, make_base(91), 3);

    RuntimeStats stats;
    manager.populate_runtime_stats(program, stats);
    require(stats.shared_active_references == 2,
            "two shared branches did not retain two logical owner edges");
    (void)finish_active(manager, program, first);
    manager.populate_runtime_stats(program, stats);
    require(stats.shared_active_references == 1,
            "first shared branch release invalidated the surviving owner edge");
    (void)finish_active(manager, program, second);
    manager.populate_runtime_stats(program, stats);
    require(stats.shared_active_references == 0,
            "shared fanout did not release both logical owner edges");
}

// A full cache takes the system prompt of a running request in when another request waits that
// begins with it, and not for one that begins otherwise: that would read all of it again.
void test_a_waiting_request_gets_the_beginning_it_shares() {
    constexpr std::uint64_t kScale = 100'000;
    const FakeShortlistKey system{.digest = 70, .frontier = 64};
    const auto reserved = [&](std::optional<std::uint32_t> waiting_digest) {
        FakeManager manager = make_manager(1, 4, 2, true, kScale);
        FakeProgram program;
        for (const std::uint32_t id : {71U, 72U}) {
            const ActiveRequest idle = start_active(manager, program, id, make_base(id), id);
            (void)finish_active(manager, program, idle);
        }
        const ActiveRequest active        = start_active(manager, program, 73, make_base(73), 73);
        program.required_pressure_actions = 1;
        program.pressure_action_immediate_ns          = 0;
        program.pressure_checkpoint_recovery_ns       = 1600 * kScale;
        program.private_pressure_alternatives         = 0;
        program.require_evictions                     = true;
        program.pressure_target_immediate_ns_override = 0;
        program.capture_assessment                    = FakeCaptureAssessment{
                               .shortlist_key          = system,
                               .shared_evidence        = ninferno::SharedCandidateEvidence::DefaultAutomatic,
                               .protected_rebuild_work = PrefillWork{.tokens = 64},
                               .publishes_shared       = true,
                               .physically_feasible    = false,
        };
        std::vector<FakeRequestBasePlan> plans;
        if (waiting_digest) {
            plans.push_back(make_base(74));
            plans.back().shared_digests[system.frontier] = *waiting_digest;
        }
        std::vector<const FakeRequestBasePlan*> waiting;
        for (const FakeRequestBasePlan& plan : plans) { waiting.push_back(&plan); }
        return manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 70}, 0,
                                              0, {}, waiting) ==
               FakeManager::ActiveCaptureReserveResult::Reserved;
    };
    require(!reserved(std::nullopt), "a system prompt nobody has asked for moved an owner");
    require(!reserved(99), "a request that begins otherwise was taken for one that waits for it");
    require(reserved(70), "the request that waits reads the shared system prompt again");
}

void test_full_cache_private_capture_evicts_lower_value_owner() {
    constexpr std::uint64_t kScale = 100'000;
    FakeManager manager            = make_manager(1, 4, 0, true, kScale);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 51, make_base(51), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 52, make_base(52), 2);
    (void)finish_active(manager, program, second);

    // The cache is full: the checkpoint of the running request does not fit as it is. Its
    // saving (64 tokens, 640 ms) is larger than an evicted owner's (16 tokens rebuilt from
    // scratch, 160 ms) at the same retention weight, so it takes a slot.
    const ActiveRequest active              = start_active(manager, program, 53, make_base(53), 3);
    program.required_pressure_actions       = 1;
    program.pressure_action_immediate_ns    = 0;
    program.pressure_checkpoint_recovery_ns       = 1600 * kScale;
    program.private_pressure_alternatives         = 0;
    program.require_evictions               = true;
    program.pressure_target_immediate_ns_override = 0;
    program.capture_assessment           = FakeCaptureAssessment{
                  .shortlist_key          = FakeShortlistKey{.digest = 53, .frontier = 64},
                  .protected_rebuild_work = PrefillWork{.tokens = 64},
                  .publishes_private      = true,
                  .physically_feasible    = false,
    };
    program.capture_summary.endpoint = endpoint(53, 64);
    const auto reserved =
        manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 57}, 0, 2, {});
    require(reserved == FakeManager::ActiveCaptureReserveResult::Reserved &&
                program.skipped_captures == 0 && program.started_action_ids.size() == 1,
            "a full cache skipped a private checkpoint worth more than an inactive owner");
    require(program.inspected_capture_waiting == 2 && program.pressured_capture_waiting == 2,
            "pressured capture placement did not see the requests waiting for admission");
    auto progress      = manager.progress_context_transaction(program, {});
    const auto outcome = std::get<FakeManager::ActiveCaptureOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Published &&
                !manager.context_transaction_kind(),
            "private capture under pressure was not adopted");
    program.required_pressure_actions = 0;
    (void)finish_active(manager, program, active, 64);

    // A checkpoint worth less than the owner it would displace is skipped.
    FakeManager small_manager = make_manager(1, 4, 0, true, kScale);
    FakeProgram small;
    const ActiveRequest owner = start_active(small_manager, small, 61, make_base(61), 1);
    (void)finish_active(small_manager, small, owner, 64);
    const ActiveRequest small_active      = start_active(small_manager, small, 62, make_base(62), 2);
    small.required_pressure_actions       = 1;
    small.pressure_action_immediate_ns    = 0;
    small.pressure_checkpoint_recovery_ns = 6400 * kScale;
    small.private_pressure_alternatives   = 0;
    small.require_evictions               = true;
    small.pressure_target_immediate_ns_override = 0;
    small.capture_assessment           = FakeCaptureAssessment{
                  .shortlist_key          = FakeShortlistKey{.digest = 62, .frontier = 8},
                  .protected_rebuild_work = PrefillWork{.tokens = 8},
                  .publishes_private      = true,
                  .physically_feasible    = false,
    };
    require(small_manager.reserve_active_capture(small, small_active.lane,
                                                 FakeCaptureOffer{.id = 63}, 0, 0, {}) ==
                    FakeManager::ActiveCaptureReserveResult::Skipped &&
                small.skipped_captures == 1 &&
                small_manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
            "a private checkpoint worth less than an inactive owner displaced it");
    small.required_pressure_actions = 0;
    (void)finish_active(small_manager, small, small_active);
}

void test_shared_capture_combines_two_pressure_owners() {
    FakeManager manager = make_manager(1, 4, 1);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 41, make_base(41), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 42, make_base(42), 2);
    (void)finish_active(manager, program, second);

    FakeRequestBasePlan shared_request = make_base(43);
    shared_request.cache.opportunities.push_back(FakeContextCache::Opportunity{
        .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .frontier = 64,
    });
    const ActiveRequest active           = start_active(manager, program, 43, shared_request, 3);
    program.required_pressure_actions    = 2;
    program.pressure_action_immediate_ns = 0;
    program.capture_assessment           = FakeCaptureAssessment{
                  .shortlist_key          = FakeShortlistKey{.digest = 43, .frontier = 64},
                  .shared_evidence        = ninferno::SharedCandidateEvidence::ExplicitBoundary,
                  .protected_rebuild_work = PrefillWork{.tokens = 64},
                  .publishes_shared       = true,
                  .physically_feasible    = false,
    };

    const auto reserved =
        manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 7}, 0, 0, {});
    require(reserved == FakeManager::ActiveCaptureReserveResult::Reserved,
            "shared capture did not reserve a multi-owner pressure target");
    auto progress      = manager.progress_context_transaction(program, {});
    const auto outcome = std::get<FakeManager::ActiveCaptureOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Published &&
                program.started_action_ids.size() == 2,
            "shared capture did not publish the selected two-owner target");
    RuntimeStats stats;
    manager.populate_runtime_stats(program, stats);
    require(stats.shared_active_references == 1,
            "shared capture publication did not retain the active owner reference");
    program.required_pressure_actions = 0;
    (void)finish_active(manager, program, active);
}

void test_aborted_shared_capture_start_rolls_back_logical_claims() {
    FakeManager manager = make_manager(1, 4, 1);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 141, make_base(141), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 142, make_base(142), 2);
    (void)finish_active(manager, program, second);

    FakeRequestBasePlan request = make_base(143);
    request.cache.opportunities.push_back(FakeContextCache::Opportunity{
        .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .frontier = 64,
    });
    const ActiveRequest active           = start_active(manager, program, 143, request, 3);
    program.required_pressure_actions    = 2;
    program.pressure_action_immediate_ns = 0;
    program.capture_assessment           = FakeCaptureAssessment{
                  .shortlist_key          = FakeShortlistKey{.digest = 143, .frontier = 64},
                  .shared_evidence        = ninferno::SharedCandidateEvidence::ExplicitBoundary,
                  .protected_rebuild_work = PrefillWork{.tokens = 64},
                  .publishes_shared       = true,
                  .physically_feasible    = false,
    };
    program.abort_capture_start = true;

    const auto reserved =
        manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 13}, 0, 0, {});
    require(reserved == FakeManager::ActiveCaptureReserveResult::Skipped &&
                !manager.context_transaction_kind() && !program.has_context_transaction(),
            "aborted shared capture start retained transaction ownership");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued &&
                manager.catalog_state(1) == FakeManager::CatalogState::Catalogued,
            "aborted shared capture start leaked logical victim claims");

    program.abort_capture_start = false;
    const auto retried =
        manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 14}, 0, 0, {});
    require(retried == FakeManager::ActiveCaptureReserveResult::Reserved,
            "aborted shared capture start leaked the shared publication slot");
    auto progress      = manager.progress_context_transaction(program, {});
    const auto outcome = std::get<FakeManager::ActiveCaptureOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Published,
            "shared capture retry did not publish after rollback");

    program.required_pressure_actions = 0;
    (void)finish_active(manager, program, active);
}

void test_capture_result_is_validated_before_any_adoption() {
    FakeManager manager = make_manager(1, 4, 1);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 241, make_base(241), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 242, make_base(242), 2);
    (void)finish_active(manager, program, second);

    FakeRequestBasePlan request = make_base(243);
    request.cache.opportunities.push_back(FakeContextCache::Opportunity{
        .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .frontier = 64,
    });
    const ActiveRequest active           = start_active(manager, program, 243, request, 3);
    program.required_pressure_actions    = 2;
    program.pressure_action_immediate_ns = 0;
    program.capture_assessment           = FakeCaptureAssessment{
                  .shortlist_key          = FakeShortlistKey{.digest = 243, .frontier = 64},
                  .shared_evidence        = ninferno::SharedCandidateEvidence::ExplicitBoundary,
                  .protected_rebuild_work = PrefillWork{.tokens = 64},
                  .publishes_shared       = true,
                  .physically_feasible    = false,
    };
    program.malform_last_capture_private_victim = true;

    require(manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 17}, 0, 0,
                                           {}) == FakeManager::ActiveCaptureReserveResult::Reserved,
            "malformed capture fixture could not reserve pressure");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Claimed &&
                manager.catalog_state(1) == FakeManager::CatalogState::Claimed,
            "malformed capture fixture did not claim both owners");

    bool rejected = false;
    try {
        (void)manager.progress_context_transaction(program, {});
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected, "malformed capture result was accepted");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Claimed &&
                manager.catalog_state(1) == FakeManager::CatalogState::Claimed,
            "malformed capture result partially adopted an earlier victim");
}

void test_capture_result_is_adopted_by_owner_identity() {
    FakeManager manager = make_manager(1, 4, 1);
    FakeProgram program;
    const ActiveRequest first = start_active(manager, program, 251, make_base(251), 1);
    (void)finish_active(manager, program, first);
    const ActiveRequest second = start_active(manager, program, 252, make_base(252), 2);
    (void)finish_active(manager, program, second);

    FakeRequestBasePlan request = make_base(253);
    request.cache.opportunities.push_back(FakeContextCache::Opportunity{
        .kind     = ninferno::PromptCacheMarkerKind::SharedStablePrefix,
        .evidence = ninferno::SharedCandidateEvidence::ExplicitBoundary,
        .frontier = 64,
    });
    const ActiveRequest active           = start_active(manager, program, 253, request, 3);
    program.required_pressure_actions    = 2;
    program.pressure_action_immediate_ns = 0;
    program.reverse_pressure_results     = true;
    program.capture_assessment           = FakeCaptureAssessment{
                  .shortlist_key          = FakeShortlistKey{.digest = 253, .frontier = 64},
                  .shared_evidence        = ninferno::SharedCandidateEvidence::ExplicitBoundary,
                  .protected_rebuild_work = PrefillWork{.tokens = 64},
                  .publishes_shared       = true,
                  .physically_feasible    = false,
    };

    require(manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 27}, 0, 0,
                                           {}) == FakeManager::ActiveCaptureReserveResult::Reserved,
            "reordered capture fixture could not reserve pressure");
    auto progress      = manager.progress_context_transaction(program, {});
    const auto outcome = std::get<FakeManager::ActiveCaptureOutcome>(std::move(progress));
    require(outcome.status == ContextTransactionStatus::Published &&
                manager.catalog_state(0) == FakeManager::CatalogState::Catalogued &&
                manager.catalog_state(1) == FakeManager::CatalogState::Catalogued,
            "reordered capture results changed victim availability");
    program.required_pressure_actions = 0;
    (void)finish_active(manager, program, active);

    {
        auto reuse = manager.inspect(program, FakePreparedPrompt{251}, make_base(251), 4);
        require(reuse.choice && reuse.choice->summary().reusable_prompt_tokens == 16,
                "reordered capture result attached the first summary to another owner");
    }
    {
        auto reuse = manager.inspect(program, FakePreparedPrompt{252}, make_base(252), 5);
        require(reuse.choice && reuse.choice->summary().reusable_prompt_tokens == 16,
                "reordered capture result attached the second summary to another owner");
    }
}

void test_terminal_fallback_releases_failed_retention() {
    FakeManager manager = make_manager(1, 1);
    FakeProgram program;
    const ActiveRequest active = start_active(manager, program, 4, make_base(4), 1);
    manager.mark_terminal_pending(active.lane);
    program.finish_fail_next      = true;
    const FakeFinishResult result = manager.finish(program, active.lane, active.sequence);
    require(result.status == ConsumeStatus::Consumed &&
                result.disposition == FinishDisposition::Released,
            "failed retention did not converge to a released terminal result");
    require(result.timings.value == 7 && result.speculative.value == 9,
            "terminal fallback lost abort accounting");
    require(program.abort_calls == 1 &&
                manager.lane_state(active.lane) == ninferno::runtime::LogicalLaneState::Free &&
                manager.catalog_state(0) == FakeManager::CatalogState::Vacant,
            "terminal fallback did not free every logical owner");
}

// A request cancelled at a decode boundary is catalogued as a finished one is, so the
// conversation it consumed stays reusable; a sequence the Program cannot publish is discarded.
void test_cancelled_finish_catalogues_active_lane() {
    {
        FakeManager manager = make_manager(1, 1);
        FakeProgram program;
        const ActiveRequest active = start_active(manager, program, 4, make_base(4), 1);
        program.finish_frontier    = 16;
        const FakeFinishResult result =
            manager.finish(program, active.lane, active.sequence, /*cancelled=*/true);
        require(result.status == ConsumeStatus::Consumed &&
                    result.disposition == FinishDisposition::Catalogued &&
                    program.finish_cancelled_calls == 1 && program.abort_calls == 0,
                "a cancelled active lane was not catalogued");
        require(manager.lane_state(active.lane) == ninferno::runtime::LogicalLaneState::Free &&
                    manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
                "a catalogued cancellation left a logical owner");
        auto reuse = manager.inspect(program, FakePreparedPrompt{4}, make_base(4), 2);
        require(reuse.choice && reuse.choice->summary().reusable_prompt_tokens == 16,
                "the cancelled conversation is not reusable");
    }
    {
        FakeManager manager = make_manager(1, 1);
        FakeProgram program;
        const ActiveRequest active = start_active(manager, program, 5, make_base(5), 1);
        program.finish_fail_next   = true;
        const FakeFinishResult result =
            manager.finish(program, active.lane, active.sequence, /*cancelled=*/true);
        require(result.status == ConsumeStatus::Consumed &&
                    result.disposition == FinishDisposition::Released &&
                    program.abort_calls == 1 &&
                    manager.lane_state(active.lane) == ninferno::runtime::LogicalLaneState::Free &&
                    manager.catalog_state(0) == FakeManager::CatalogState::Vacant,
                "a cancellation the Program refused was not discarded");
    }
}

void test_terminal_settlement_waits_for_open_resource_transaction() {
    FakeManager manager = make_manager(2, 3);
    FakeProgram program;
    const ActiveRequest active = start_active(manager, program, 31, make_base(31), 1);

    auto inspection = manager.inspect(program, FakePreparedPrompt{32}, make_base(32), 2);
    require(inspection.choice.has_value(), "concurrent materialization choice was not produced");
    require(manager.reserve_materialization(program, std::move(*inspection.choice),
                                            FakePreparedPrompt{32}, {}) ==
                FakeManager::MaterializationReserveResult::Reserved,
            "concurrent materialization was not reserved");

    const auto capture = manager.reserve_active_capture(program, active.lane,
                                                        FakeCaptureOffer{.id = 9}, true, 0, {});
    require(capture == FakeManager::ActiveCaptureReserveResult::Skipped &&
                program.skipped_captures == 1 &&
                manager.context_transaction_kind() ==
                    ninferno::runtime::ContextTransactionKind::Materialization,
            "optional capture was not skipped behind the open materialization");

    manager.mark_terminal_pending(active.lane);
    bool rejected = false;
    try {
        (void)manager.finish(program, active.lane, active.sequence);
    } catch (const std::logic_error&) { rejected = true; }
    require(rejected && manager.lane_state(active.lane) ==
                            ninferno::runtime::LogicalLaneState::TerminalPending,
            "terminal settlement changed topology during an open resource transaction");
}

// An exact-hit request holds an open StateImage Fork from its Begin round until its first decode
// commit; the Program refuses to seal a materialization or reserve a capture against it. Planning
// must wait (admission) or yield (optional capture) instead of reaching the Program's refusal.
void test_open_state_fork_blocks_planning() {
    FakeManager manager = make_manager(2, 3);
    FakeProgram program;
    const ActiveRequest active = start_active(manager, program, 41, make_base(41), 1);

    program.unsettled_state_fork = true;
    auto blocked = manager.inspect(program, FakePreparedPrompt{42}, make_base(42), 2);
    require(blocked.readiness == Readiness::TemporarilyBlocked && !blocked.choice,
            "admission planned against an open StateImage Fork");

    program.capture_assessment = FakeCaptureAssessment{
        .shortlist_key     = FakeShortlistKey{.digest = 41, .frontier = 24},
        .publishes_private = true,
    };
    const std::uint64_t skipped = program.skipped_captures;
    const auto capture =
        manager.reserve_active_capture(program, active.lane, FakeCaptureOffer{.id = 43}, 0, 0, {});
    require(capture == FakeManager::ActiveCaptureReserveResult::Skipped &&
                program.skipped_captures == skipped + 1 && !manager.context_transaction_kind(),
            "capture was reserved against an open StateImage Fork");

    program.unsettled_state_fork = false;
    auto ready = manager.inspect(program, FakePreparedPrompt{42}, make_base(42), 2);
    require(ready.readiness == Readiness::Ready && ready.choice,
            "admission did not resume after the StateImage Fork settled");
}

void test_commit_and_discard_terminal_states() {
    FakeManager manager = make_manager(2, 2);
    FakeProgram program;
    const ActiveRequest first  = start_active(manager, program, 1, make_base(1), 1);
    const ActiveRequest second = start_active(manager, program, 2, make_base(2), 2);
    const std::array<LaneId, 2> lanes{first.lane, second.lane};
    FakeCommitResult commit;
    commit.row_count           = 2;
    commit.rows[0].disposition = CommitDisposition::Active;
    commit.rows[1].disposition = CommitDisposition::Finishable;
    manager.apply_commit(lanes, commit);
    require(manager.lane_state(first.lane) == ninferno::runtime::LogicalLaneState::Active &&
                manager.lane_state(second.lane) ==
                    ninferno::runtime::LogicalLaneState::TerminalPending,
            "row-aligned commit did not establish terminal pending state");
    (void)manager.finish(program, second.lane, second.sequence);

    FakeDiscardResult discard{.status = ConsumeStatus::Consumed, .row_count = 1};
    const std::array<LaneId, 1> remaining{first.lane};
    manager.apply_discard(remaining, discard);
    require(manager.lane_state(first.lane) == ninferno::runtime::LogicalLaneState::Free,
            "discard did not release cancelled active membership");
}

void test_backfill_proof_and_stats_follow_program_revision() {
    FakeManager manager = make_manager();
    FakeProgram program;
    auto inspection = manager.inspect(program, FakePreparedPrompt{8}, make_base(8), 1);
    require(inspection.choice.has_value(), "backfill test did not produce a candidate plan");
    const std::array<FakeSequenceHandle, 0> borrowers{};
    auto proof =
        manager.prove_persistent_backfill(program, make_base(99), *inspection.choice, borrowers);
    require(proof && proof->resource_revision() == program.resource_revision(),
            "Program did not seal a current-revision persistent proof");
    program.invalidate_resources();
    proof =
        manager.prove_persistent_backfill(program, make_base(99), *inspection.choice, borrowers);
    require(!proof, "resource revision change did not invalidate persistent proof");

    program.usage = FakePhysicalUsage{
        .device_state_slots      = 3,
        .host_state_slots        = 2,
        .device_main_kv_pages    = 11,
        .device_backend_kv_pages = 5,
        .host_kv_bytes           = 4096,
    };
    RuntimeStats stats;
    manager.populate_runtime_stats(program, stats);
    require(stats.device_state_occupied_slots == 3 && stats.host_state_occupied_slots == 2 &&
                stats.device_main_kv_occupied_pages == 11 &&
                stats.device_backend_kv_occupied_pages == 5 && stats.host_kv_occupied_bytes == 4096,
            "runtime physical gauges did not come directly from Program");
}

void test_shortlist_collision_requires_program_exact_verification() {
    FakeManager manager = make_manager(1, 2);
    FakeProgram program;
    const ActiveRequest seed = start_active(manager, program, 55, make_base(123), 1);
    (void)finish_active(manager, program, seed);

    auto collision = manager.inspect(program, FakePreparedPrompt{99}, make_base(55), 2);
    require(collision.choice && collision.choice->summary().reusable_prompt_tokens == 0,
            "shortlist collision bypassed Program exact identity verification");
}

// An attention-only Program offers a catalogued endpoint to a prompt which diverges below it
// (#485): the digest of the endpoint's frontier does not match, the Program finds the frontier.
void test_truncated_endpoint_is_offered_when_the_program_supports_it() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    program.supports_truncated = true;
    program.truncated_frontier = 8;
    const FakeCacheSessionKey session{1};
    const ActiveRequest seed = start_active(manager, program, 7, make_base(7, session), 1);
    (void)finish_active(manager, program, seed);

    // The request's digest at the endpoint frontier (16) differs: no exact candidate.
    auto inspection = manager.inspect(program, FakePreparedPrompt{7}, make_base(9, session), 2);
    require(inspection.readiness == Readiness::Ready && inspection.choice &&
                inspection.choice->summary().prefix_reuse_path ==
                    PrefixReusePath::PrivateTruncatedEndpoint &&
                inspection.choice->summary().reusable_prompt_tokens == 8,
            "the endpoint was not offered truncated to the Program's frontier");
    require(program.truncated_inspections == 1, "the endpoint was not inspected once");

    // The same session names the same conversation: it consumes its endpoint like a second turn.
    program.abort_start = true;
    const auto status   = manager.reserve_materialization(program, std::move(*inspection.choice),
                                                          FakePreparedPrompt{7}, {});
    require(status == FakeManager::MaterializationReserveResult::Stale &&
                program.started_source_id == seed.sequence.id &&
                program.started_source_mode == PrivateSourceMode::ConsumeToActive,
            "a same-session truncated reuse did not consume its endpoint");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
            "a failed start did not roll back the truncated source claim");
}

void test_truncated_endpoint_is_retained_for_another_session() {
    FakeManager manager = make_manager(2, 3);
    FakeProgram program;
    program.supports_truncated = true;
    program.truncated_frontier = 8;
    const ActiveRequest seed   = start_active(
        manager, program, 7, make_base(7, FakeCacheSessionKey{1}, RetentionClass::LiveSession), 1);
    (void)finish_active(manager, program, seed);

    // Another session forks pages [0, f) and never touches the source.
    const ActiveRequest fork = start_active(
        manager, program, 7, make_base(9, FakeCacheSessionKey{2}, RetentionClass::LiveSession), 2);
    require(program.started_source_mode == PrivateSourceMode::Retain &&
                program.started_source_id == seed.sequence.id,
            "a truncated reuse by another session did not retain its source");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
            "a retained truncated source left the catalog");
    (void)finish_active(manager, program, fork, 16);
}

void test_truncated_endpoint_needs_the_program_to_support_it() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program; // a stateful model: checkpoint-only
    program.truncated_frontier = 8;
    const ActiveRequest seed   = start_active(manager, program, 7, make_base(7), 1);
    (void)finish_active(manager, program, seed);
    auto inspection = manager.inspect(program, FakePreparedPrompt{7}, make_base(9), 2);
    require(inspection.choice && inspection.choice->summary().reusable_prompt_tokens == 0 &&
                inspection.choice->summary().prefix_reuse_path == PrefixReusePath::Root &&
                program.truncated_inspections == 0,
            "a program without truncated reuse was asked for a truncated candidate");
}

void test_truncated_endpoint_refused_by_the_program_leaves_the_root() {
    FakeManager manager = make_manager(1, 3);
    FakeProgram program;
    program.supports_truncated = true;
    program.truncated_bound    = 8; // the screen passes; the full check finds no frontier
    const ActiveRequest seed   = start_active(manager, program, 7, make_base(7), 1);
    (void)finish_active(manager, program, seed);
    auto inspection = manager.inspect(program, FakePreparedPrompt{7}, make_base(9), 2);
    require(inspection.choice && inspection.choice->summary().reusable_prompt_tokens == 0 &&
                program.truncated_inspections == 1,
            "a refused truncated candidate changed the selection");
}

// A sessionless source, or one of another session, is never consumed on a guess: a common system
// prompt is no conversation. A request without a session retains a sessionless endpoint too.
void test_truncated_endpoint_is_never_consumed_across_sessions() {
    FakeManager manager = make_manager(2, 4);
    FakeProgram program;
    program.supports_truncated    = true;
    program.truncated_frontier    = 8;
    const ActiveRequest anonymous = start_active(manager, program, 7, make_base(7), 1);
    (void)finish_active(manager, program, anonymous);
    const RetentionClass before = manager.catalog_retention(0);
    const ActiveRequest fork    = start_active(manager, program, 7, make_base(9), 2);
    require(program.started_source_mode == PrivateSourceMode::Retain &&
                program.started_source_id == anonymous.sequence.id,
            "a sessionless request consumed a sessionless endpoint");
    require(manager.catalog_state(0) == FakeManager::CatalogState::Catalogued,
            "the retained sessionless source left the catalog");
    require(manager.catalog_retention(0) == before,
            "a truncated fork demoted the source it shares a prefix with");
    (void)finish_active(manager, program, fork, 16);

    // A session names the endpoint of its own conversation only when the index is advanced.
    FakeManager second = make_manager(2, 4);
    FakeProgram other;
    other.supports_truncated = true;
    other.truncated_frontier = 8;
    const FakeCacheSessionKey session{5};
    const ActiveRequest owned = start_active(second, other, 7, make_base(7, session), 1);
    (void)finish_active(second, other, owned);
    FakeRequestBasePlan quiet        = make_base(9, session);
    quiet.cache.update_session_index = false;
    const ActiveRequest quiet_fork   = start_active(second, other, 7, quiet, 2);
    require(other.started_source_mode == PrivateSourceMode::Retain,
            "a request that does not advance the session index consumed its endpoint");
    (void)finish_active(second, other, quiet_fork, 16);
}

// Many endpoints share a prefix with the request (a common system prompt): the screen is cheap and
// only the best two are inspected in full, the request's own session first.
void test_many_truncated_endpoints_are_screened_before_inspection() {
    constexpr std::uint32_t kEndpoints = 6;
    FakeManager manager                = make_manager(1, kEndpoints + 1);
    FakeProgram program;
    program.supports_truncated = true;
    program.truncated_frontier = 8;
    std::uint32_t own_id       = 0;
    std::vector<std::uint32_t> ids;
    for (std::uint32_t index = 0; index < kEndpoints; ++index) {
        const ActiveRequest seed = start_active(
            manager, program, 7, make_base(7, FakeCacheSessionKey{index + 1}), index + 1);
        if (index + 1 == 4) { own_id = seed.sequence.id; }
        ids.push_back(seed.sequence.id);
        (void)finish_active(manager, program, seed);
    }
    // The later the endpoint, the longer its screened prefix, but the request's own session (the
    // fourth) comes first whatever the others reach.
    for (std::uint32_t index = 0; index < kEndpoints; ++index) {
        program.truncated_bound_by_source[ids[index]] = 8 + index;
    }
    program.truncated_inspections = 0;
    program.inspected_private_sources.clear();
    auto inspection =
        manager.inspect(program, FakePreparedPrompt{7}, make_base(9, FakeCacheSessionKey{4}), 100);
    require(inspection.choice && inspection.choice->summary().reusable_prompt_tokens == 8,
            "a request among many endpoints reused nothing");
    require(program.truncated_inspections == 2,
            "more than the best two truncated endpoints were inspected in full");
    require(program.inspected_private_sources.size() == 2 &&
                program.inspected_private_sources[0] == own_id &&
                program.inspected_private_sources[1] == ids[kEndpoints - 1],
            "the own session, then the longest foreign prefix, were not inspected first");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*inspection.choice),
                                          FakePreparedPrompt{7}, {});
    require(program.started_source_id == own_id &&
                program.started_source_mode == PrivateSourceMode::ConsumeToActive,
            "the request's own session was not the source it consumed");

    // A bound below what an exact candidate reuses is still inspected (the exact hit may be
    // costlier to restore); the planner prices both and the longer reuse wins here.
    FakeManager exact = make_manager(1, 3);
    FakeProgram exact_program;
    exact_program.supports_truncated = true;
    exact_program.truncated_frontier = 8;
    const ActiveRequest first        = start_active(exact, exact_program, 7, make_base(7), 1);
    (void)finish_active(exact, exact_program, first);
    const ActiveRequest second = start_active(exact, exact_program, 8, make_base(8), 2);
    (void)finish_active(exact, exact_program, second);
    exact_program.truncated_inspections = 0;
    auto matched = exact.inspect(exact_program, FakePreparedPrompt{8}, make_base(8), 3);
    require(matched.choice && matched.choice->summary().reusable_prompt_tokens == 16 &&
                exact_program.truncated_inspections == 1,
            "a truncated candidate was dropped by token count before the planner priced it");
}

// Enumerates raw owner choices independently of the search frontier/generator and portfolio fold.
// Each owner can keep its cache, spill it (one relief unit), or drop it (two relief units).
void test_complete_search_against_small_exhaustive_oracle() {
    using Planner              = ninferno::runtime::MaterializationPlanner<FakeModelContract>;
    constexpr std::uint64_t ms = 1'000'000;
    const std::array<std::uint64_t, 3> rebuild{600 * ms, 200 * ms, 100 * ms};
    const std::array<std::uint64_t, 3> spill{40 * ms, 200 * ms, 10 * ms};
    const std::array<std::uint64_t, 3> drop{ms, 2 * ms, 3 * ms};
    for (unsigned rotation = 0; rotation < 3; ++rotation) {
        for (unsigned required = 0; required <= 3; ++required) {
            for (bool full_catalog : {false, true}) {
                FakeProgram program;
                program.required_pressure_actions       = required;
                program.eviction_pressure_action_units  = 2;
                program.pressure_checkpoint_recovery_ns = 1'000 * ms;
                std::array<FakeContinuationHandle, 3> handles;
                std::array<const FakeContinuationHandle*, 3> owners;
                std::array<PlanningOwnerId, 3> ids;
                std::array<ninferno::runtime::MaterializationOwnerPolicy, 3> policies;
                std::array<ninferno::runtime::MaterializationCheckpointPolicy, 3> checkpoints;
                const std::array<unsigned, 3> uses{1, 4, 16};
                for (unsigned i = 0; i < 3; ++i) {
                    handles[i]     = FakeContinuationHandle{i + 1, 0};
                    owners[i]      = &handles[i];
                    ids[i]         = {.value = i};
                    policies[i]    = {.owner         = ids[i],
                                      .expected_uses = uses[(i + rotation) % 3] * kPaceUnit};
                    checkpoints[i] = {.owner       = ids[i],
                                      .checkpoint  = {.kind     = CheckpointKind::SessionEndpoint,
                                                      .frontier = 16,
                                                      .ordinal  = 0},
                                      .demand_mask = 1,
                                      .rebuild_ns  = rebuild[i]};
                    program.owner_decisions.push_back({i + 1,
                                                       {{.id = 1000 + i, .immediate_ns = spill[i]},
                                                        {.id                  = 2000 + i,
                                                         .immediate_ns        = drop[i],
                                                         .degradation_units   = 4,
                                                         .dropped_checkpoints = 1,
                                                         .evicts_continuation = true}}});
                }
                FakeAdmissionCandidate root, reuse;
                set_fake_machine_costs(root.identity.machine_work, 800 * ms, 800 * ms);
                set_fake_machine_costs(reuse.identity.machine_work, 100 * ms, 100 * ms);
                reuse.private_source_id                          = 1;
                reuse.value.reusable_prompt_tokens               = 48;
                reuse.identity.machine_work.reused_prompt_tokens = 48;
                for (auto* candidate : {&root, &reuse}) {
                    candidate->identity.physical_status =
                        required == 0
                            ? ninferno::runtime::MaterializationPhysicalStatus::Feasible
                            : ninferno::runtime::MaterializationPhysicalStatus::Infeasible;
                    candidate->identity.expandable = required != 0;
                }
                const std::array candidates{
                    Planner::CandidateInput{.candidate = &root, .id = {.value = 0}},
                    Planner::CandidateInput{
                        .candidate = &reuse, .id = {.value = 1}, .stable_ordinal = 1}};
                const auto inputs = [&]() -> Planner::PressureInputs {
                    return {.private_owners    = owners,
                            .private_owner_ids = ids,
                            .owner_policy      = policies,
                            .checkpoint_policy = checkpoints};
                };
                const auto goal =
                    [&](PlanningCandidateId candidate, PrivateSourceMode,
                        std::span<const ninferno::runtime::PressureOwnerOutcome> outcomes)
                    -> std::optional<Planner::LogicalGoal> {
                    if (candidate.value == 1 || !full_catalog ||
                        std::any_of(outcomes.begin(), outcomes.end(), [](auto outcome) {
                            return outcome.disposition == VictimDisposition::Evicted;
                        })) {
                        return Planner::LogicalGoal{.publication_slot = 0};
                    }
                    return std::nullopt;
                };
                std::uint64_t oracle = UINT64_MAX;
                for (unsigned source = 0; source < 2; ++source) {
                    for (unsigned raw = 0; raw < 27; ++raw) {
                        unsigned digits = raw, relief = 0;
                        bool frees_slot = false, protects_source = true;
                        std::uint64_t cost                    = (source ? 100 : 800) * ms;
                        std::uint64_t remaining_public_saving = 0;
                        for (unsigned owner = 0; owner < 3; ++owner) {
                            unsigned choice = digits % 3;
                            digits /= 3;
                            if (source == 1 && owner == 0 && choice != 0) {
                                protects_source = false;
                            }
                            relief += choice;
                            if (choice == 2) {
                                frees_slot = true;
                                cost += drop[owner] + rebuild[owner] * uses[(owner + rotation) % 3];
                            } else {
                                remaining_public_saving =
                                    std::max(remaining_public_saving, rebuild[owner]);
                                if (choice == 1) { cost += spill[owner]; }
                            }
                        }
                        if (!protects_source || relief < required ||
                            (full_catalog && source == 0 && !frees_slot)) {
                            continue;
                        }
                        cost += rebuild[0] - remaining_public_saving;
                        oracle = std::min(oracle, cost);
                    }
                }
                Planner planner;
                auto allowance  = ninferno::runtime::PlanningAllowance::boundary(0);
                allowance.limit = ninferno::runtime::PlanningWork::kInitialGrant;
                auto result     = planner.plan(program, FakePreparedPrompt{}, test_cost_model(),
                                               candidates, 0, inputs, goal, allowance);
                require(result && result->plan,
                        "exhaustive-oracle problem lost its feasible fallback");
                if (result->diagnostics.predicted_total_ns != oracle) {
                    std::cerr << "oracle rotation=" << rotation << " relief=" << required
                              << " full=" << full_catalog << " expected=" << oracle
                              << " selected=" << result->diagnostics.predicted_total_ns << '\n';
                }
                require(result->diagnostics.predicted_total_ns == oracle,
                        "complete search missed the independent small-problem optimum");
                require(
                    std::none_of(result->plan->private_owner_ids.begin(),
                                 result->plan->private_owner_ids.end(),
                                 [&](auto id) { return result->candidate.value == 1 && id == 1; }),
                    "construction included the selected source as a victim");
            }
        }
    }
}

void test_publication_only_pressure_constructs_adoptable_target() {
    constexpr unsigned owners = 7;
    FakeManager manager       = make_manager(1, owners);
    FakeProgram program;
    for (unsigned i = 0; i < owners; ++i) {
        const auto active = start_active(manager, program, 500 + i, make_base(500 + i), i + 1);
        (void)finish_active(manager, program, active);
    }
    require(program.required_pressure_actions == 0, "publication fixture has physical pressure");
    auto allowance  = ninferno::runtime::PlanningAllowance::boundary(0);
    allowance.limit = ninferno::runtime::PlanningWork::kInitialGrant;
    auto result = manager.inspect(program, FakePreparedPrompt{600}, make_base(600), 20, allowance);
    require(result.choice.has_value(),
            "publication-only pressure did not produce an adoptable target");
    program.abort_start = true;
    (void)manager.reserve_materialization(program, std::move(*result.choice),
                                          FakePreparedPrompt{600}, {});
    require(program.started_action_ids.size() == 1 && program.started_action_ids.front() >= 2000,
            "publication-only closure did not release exactly one private slot");
}


} // namespace

int main() {
    run_test("state transfer payload statistics", test_state_transfer_statistics_use_payload_bytes);
    run_test("kept sessions: budget and release", test_kept_sessions_budget_and_release);
    run_test("independent complete-target oracle",
             test_complete_search_against_small_exhaustive_oracle);
    run_test("publication-only construction",
             test_publication_only_pressure_constructs_adoptable_target);
    run_test("private checkpoint identity loss",
             test_private_portfolio_loss_keeps_checkpoint_identity_fixed);
    run_test("portfolio demand and owner aggregation", test_portfolio_demand_and_owner_aggregation);
    run_test("portfolio loss of a change is that of the whole fold",
             test_portfolio_loss_of_a_change_is_that_of_the_whole_fold);
    run_test("shared capture private transition loss",
             test_shared_capture_subtracts_private_transition_loss);
    run_test("private capture priced by the shared rule",
             test_private_capture_is_priced_by_the_shared_rule);
    run_test("a waiting request gets the beginning it shares",
             test_a_waiting_request_gets_the_beginning_it_shares);
    run_test("full cache private capture evicts a lower-value owner",
             test_full_cache_private_capture_evicts_lower_value_owner);
    run_test("capture looks at every owner", test_a_capture_looks_at_every_owner);
    run_test("capture costs the lanes that wait", test_a_capture_costs_the_lanes_that_wait_for_it);
    run_test("cheapest prefix of many", test_the_prefix_worth_least_of_many_is_replaced);
    run_test("work left to a place of many", test_a_place_of_many_takes_half_of_the_work_left);
    run_test("capture decision targets bounded over scenarios",
             test_capture_decision_targets_are_bounded_over_scenarios);
    run_test("equal lower-bound tie-break",
             test_equal_lower_bound_does_not_short_circuit_tie_break);
    run_test("machine cost is selection-only",
             test_machine_cost_changes_selection_without_changing_physical_assessment);
    run_test("candidate-stratified reuse closure",
             test_candidate_search_prefers_deep_reuse_without_eviction);
    run_test("feasible identity pressure improvement",
             test_feasible_identity_expands_when_pressure_can_remove_copy);
    run_test("dominating identity fast path",
             test_dominating_identity_does_not_build_pressure_graph);
    run_test("root lifecycle and prefix reuse", test_root_lifecycle_and_prefix_reuse);
    run_test("truncated endpoint offered",
             test_truncated_endpoint_is_offered_when_the_program_supports_it);
    run_test("truncated endpoint retained",
             test_truncated_endpoint_is_retained_for_another_session);
    run_test("truncated endpoint needs support",
             test_truncated_endpoint_needs_the_program_to_support_it);
    run_test("truncated endpoint across sessions",
             test_truncated_endpoint_is_never_consumed_across_sessions);
    run_test("many truncated endpoints",
             test_many_truncated_endpoints_are_screened_before_inspection);
    run_test("truncated endpoint refused",
             test_truncated_endpoint_refused_by_the_program_leaves_the_root);
    run_test("stale revision is retryable", test_stale_revision_is_retryable);
    run_test("materialization abort preserves source", test_materialization_abort_preserves_source);
    run_test("committed victim survives abort", test_committed_victim_survives_transaction_abort);
    run_test("uncommitted pressure acknowledgement",
             test_uncommitted_pressure_acknowledgement_is_not_degradation);
    run_test("aborted source is not a hit",
             test_aborted_source_selection_does_not_create_hit_history);
    run_test("retained source protection", test_retained_source_is_protected_until_terminal);
    run_test("a resumed request publishes its session again",
             test_a_resumed_request_publishes_its_session_again);
    run_test("session publication order", test_session_publication_order_controls_tied_source);
    run_test("expected uses", test_expected_uses_follow_the_pace);
    run_test("new conversations", test_a_conversation_counts_by_those_that_return);
    run_test("turn points", test_turn_points_are_shares_of_the_turns);
    run_test("silent conversation", test_silent_conversation_gives_way_to_a_live_one);
    run_test("kept and replaced sessions", test_kept_and_replaced_sessions_have_their_own_pace);
    run_test("conversation by its questions", test_conversation_is_known_by_its_questions);
    run_test("conversation without a state", test_conversation_without_a_state_keeps_its_pace);
    run_test("held beginning", test_only_a_first_turn_holds_its_beginning);
    run_test("shared history", test_a_shared_history_is_not_a_shared_pace);
    run_test("where turns begin", test_turns_tell_where_they_begin);
    run_test("a session starts over", test_the_branch_a_session_leaves_goes_first);
    run_test("turns of a capture", test_a_capture_counts_by_all_the_turns);
    run_test("next turn of an idle one", test_an_idle_conversation_counts_its_next_turn);
    run_test("way of a capture", test_a_capture_saves_the_way_from_the_shared_beginning);
    run_test("prompt end", test_a_prompt_end_is_published_in_spare_room);
    run_test("beginnings", test_a_beginning_counts_by_the_conversations_behind_it);
    run_test("share of the requests seen",
             test_a_beginning_counts_as_a_share_of_the_requests_seen);
    run_test("own anchors", test_a_capture_takes_the_place_of_an_own_anchor);
    run_test("take-over", test_a_request_takes_only_its_conversation_over);
    run_test("own checkpoint", test_request_does_not_ask_for_its_own_checkpoint);
    run_test("canonical pressure", test_canonical_pressure_starts_with_disposable_owner);
    run_test("all preserving pressure alternatives",
             test_pressure_tries_every_preserving_alternative_before_eviction);
    run_test("cumulative owner target",
             test_cumulative_owner_target_closes_pressure_without_eviction);
    run_test("joint two-owner pressure", test_two_owners_jointly_close_pressure);
    run_test("validate complete materialization result before adoption",
             test_materialization_result_is_validated_before_any_adoption);
    run_test("materialization result checkpoint identity",
             test_materialization_result_binds_exact_checkpoint_identity);
    run_test("materialization result owner identity",
             test_materialization_result_is_adopted_by_owner_identity);
    run_test("guided deep retention",
             test_guided_pressure_reaches_deep_retention_before_maximal_fallback);
    run_test("slow host plans like a fast one", test_slow_host_plans_like_a_fast_one);
    run_test("planner reports search points in order", test_planner_reports_search_points_in_order);
    run_test("planning stopwatch fills wall-time fields",
             test_planning_stopwatch_fills_wall_time_fields);
    run_test("resource manager stamps planning time", test_resource_manager_stamps_planning_time);
    run_test("combined target exact repricing",
             test_combined_target_reprices_cancelled_pressure_copy);
    run_test("in-progress and capture", test_in_progress_adoption_and_private_capture);
    run_test("projected shared marginal value",
             test_projected_nested_shared_candidates_use_marginal_value);
    run_test("default-automatic system head beside the end",
             test_default_automatic_system_head_is_captured_beside_the_end);
    run_test("engine candidate takes an unproven shared slot",
             test_engine_candidate_takes_over_unproven_shared_slot);
    run_test("engine candidate prices the unproven slot it displaces",
             test_engine_candidate_prices_the_unproven_slot_it_displaces);
    run_test("engine candidate keeps a credited shared slot",
             test_engine_candidate_keeps_credited_shared_slot);
    run_test("engine candidate keeps a reused shared slot",
             test_engine_candidate_keeps_shared_slot_that_was_reused);
    run_test("lease reclaim releases idle shared prefix after private",
             test_lease_reclaim_releases_idle_shared_prefix_after_private);
    run_test("lease reclaim keeps shared prefix with active edge",
             test_lease_reclaim_keeps_shared_prefix_with_active_edge);
    run_test("lease reclaim shared tier only for the minimum",
             test_lease_reclaim_shared_tier_only_for_minimum);
    run_test("owners of lease pages give way together", test_lease_owners_give_way_together);
    run_test("lease reclaim shared order and backend pool",
             test_lease_reclaim_shared_order_and_backend_pool);
    run_test("observed shared independent domains",
             test_observed_shared_candidate_requires_independent_domains);
    run_test("zero-prefill private promotion",
             test_repeated_private_reuse_selects_zero_prefill_shared_promotion);
    run_test("shared fanout owner edges",
             test_shared_fanout_keeps_owner_edges_live_across_summary_refresh);
    run_test("shared capture multi-owner pressure",
             test_shared_capture_combines_two_pressure_owners);
    run_test("aborted shared capture logical rollback",
             test_aborted_shared_capture_start_rolls_back_logical_claims);
    run_test("validate complete capture result before adoption",
             test_capture_result_is_validated_before_any_adoption);
    run_test("capture result owner identity", test_capture_result_is_adopted_by_owner_identity);
    run_test("terminal fallback", test_terminal_fallback_releases_failed_retention);
    run_test("cancelled finish", test_cancelled_finish_catalogues_active_lane);
    run_test("terminal waits for resource transaction",
             test_terminal_settlement_waits_for_open_resource_transaction);
    run_test("open StateImage Fork blocks planning", test_open_state_fork_blocks_planning);
    run_test("commit and discard", test_commit_and_discard_terminal_states);
    run_test("backfill proof and stats", test_backfill_proof_and_stats_follow_program_revision);
    run_test("shortlist exact verification",
             test_shortlist_collision_requires_program_exact_verification);
    if (failures != 0) { return 1; }
    std::cout << "ok\n";
    return 0;
}
