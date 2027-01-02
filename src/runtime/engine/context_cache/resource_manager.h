#pragma once

#include "ninferno/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/context_cache/conversation_pace.h"
#include "runtime/engine/context_cache/materialization_planner.h"
#include "runtime/engine/context_cache/capture_planner.h"
#include "runtime/engine/context_cache/planning_stopwatch.h"
#include "core/fnv.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace ninferno::runtime {

inline constexpr std::uint32_t kInvalidCatalogSlot = std::numeric_limits<std::uint32_t>::max();

enum class LogicalLaneState : std::uint8_t {
    Free,
    Materializing,
    Active,
    TerminalPending,
};

struct RetentionObservation {
    RetentionClass retention_class   = RetentionClass::RecentPrivate;
    std::uint64_t selected_hit_count = 0;
    std::uint64_t last_hit_epoch     = 0;
};

struct PolicyObservationKey {
    bool shared            = false;
    std::uint32_t slot     = kInvalidCatalogSlot;
    std::uint64_t owner_id = 0;
    std::uint64_t revision = 0;
    CheckpointRef checkpoint;

    [[nodiscard]] friend constexpr bool operator==(const PolicyObservationKey&,
                                                   const PolicyObservationKey&) noexcept = default;
};

struct CheckpointObservation {
    CheckpointRef checkpoint;
    RetentionObservation observation;
};

// ResourceManager owns logical policy only.  Every physical feasibility decision and mutation is
// represented by an opaque ModelContract::ResourcePlan sealed against Program::resource_revision().
// PlanningClock times plans for their diagnostics only (planning_stopwatch.h); no decision reads
// it.
template <class ModelContract, class PlanningClock = DefaultPlanningClock>
class ResourceManager {
public:
    using Program                 = typename ModelContract::Program;
    using PreparedPrompt          = typename ModelContract::PreparedPrompt;
    using RequestBasePlan         = typename ModelContract::RequestBasePlan;
    using AdmissionCandidate      = typename ModelContract::AdmissionCandidate;
    using ResourcePlan            = typename ModelContract::ResourcePlan;
    using PersistentBackfillProof = typename ModelContract::PersistentBackfillProof;
    using SequenceHandle          = typename ModelContract::SequenceHandle;
    using ContinuationHandle      = typename ModelContract::ContinuationHandle;
    using SharedPrefixHandle      = typename ModelContract::SharedPrefixHandle;
    using CaptureOffer            = typename ModelContract::CaptureOffer;
    using ContinuationSummary     = typename ModelContract::ContinuationSummary;
    using SharedPrefixSummary     = typename ModelContract::SharedPrefixSummary;
    using PrefixShortlistKey =
        std::remove_cvref_t<decltype(std::declval<SharedPrefixSummary>().checkpoint.shortlist_key)>;
    using CaptureAssessment                 = typename ModelContract::CaptureAssessment;
    using ProgramActiveCaptureResult        = typename ModelContract::ActiveCaptureResult;
    using CacheSessionKey                   = typename ModelContract::CacheSessionKey;
    using ProgramContextTransactionProgress = typename ModelContract::ContextTransactionProgress;
    using ProgramMaterializationResult      = typename ModelContract::MaterializationResult;
    using StartResult                       = typename ModelContract::StartResult;
    using FinishResult                      = typename ModelContract::FinishResult;
    using AbortResult                       = typename ModelContract::AbortResult;
    using Planner                           = MaterializationPlanner<ModelContract>;
    using CapturePlanner                    = CapturePublicationPlanner<ModelContract>;

private:
    // A transaction capability is a point-in-time structural snapshot. An active edge is a
    // durable logical lease on the owner and deliberately does not freeze that snapshot's
    // generation: another reader may change replica residency while the same owner remains live.
    struct ActiveOwnerEdge {
        LogicalOwnerKey owner;
        std::uint32_t slot = kInvalidCatalogSlot;

        [[nodiscard]] friend constexpr bool operator==(ActiveOwnerEdge,
                                                       ActiveOwnerEdge) noexcept = default;
    };

    struct OwnerClaim {
        PlanningOwnerId planning_id;
        CatalogCapability capability;
        VictimDisposition disposition = VictimDisposition::Retained;
        std::vector<CheckpointRef> dropped_checkpoints;
    };

    struct PlanningOwnerRecord {
        PlanningOwnerId id;
        CatalogCapability capability;
    };

public:
    struct ReuseDomainId {
        std::uint64_t low  = 0;
        std::uint64_t high = 0;

        [[nodiscard]] friend constexpr bool operator==(ReuseDomainId,
                                                       ReuseDomainId) noexcept = default;
    };

    struct PrefixDemandRecord {
        ReuseDomainId domain;
        bool session              = false; // the domain is a session's
        RetentionClass retention  = RetentionClass::RecentPrivate;
        std::uint64_t publication = 0; // the continuation id it was admitted under
        ConversationPace pace;         // of its conversation, this turn the latest
        bool begins = true;            // a conversation, rather than go on with one
        std::optional<PrefixShortlistKey> question_end; // RequestBasePlan::question_end
        // The question of its conversation before that one. This one may be asked in other words so
        // often that the window no longer holds the request that asked it.
        std::optional<PrefixShortlistKey> question_before;
        std::optional<PrefixShortlistKey> answer_end;   // once it is finished
        std::vector<PrefixShortlistKey> candidate_keys;
        std::vector<PrefixShortlistKey> exact_resident_keys;
        std::optional<PrefixShortlistKey> selected_source_key;
    };

    enum class CatalogState : std::uint8_t {
        Vacant,
        Catalogued,
        Claimed,
        ReservedForActive,
    };

    enum class SharedCatalogState : std::uint8_t {
        Vacant,
        Catalogued,
        Claimed,
        ReservedCapture,
    };

    // The conversation that a request is the next turn of.
    struct EarlierTurns {
        ConversationPace pace;                  // up to its last turn
        bool asked = false;                     // the request begins with a question of it
        std::optional<PrefixShortlistKey> question_before; // that question, the last one before its
        std::optional<CatalogCapability> entry; // the idle entry that holds what is left of it
        std::optional<bool> edit;               // tell_where_it_begins
        std::optional<bool> answered;           // the same
        std::optional<bool> back;               // the same
    };

    class Choice {
    public:
        Choice(Choice&&) noexcept        = default;
        Choice& operator=(Choice&&)      = delete;
        Choice(const Choice&)            = delete;
        Choice& operator=(const Choice&) = delete;

        [[nodiscard]] const RequestPlanSummary& summary() const noexcept {
            return plan_->summary();
        }

        [[nodiscard]] LaneId destination() const noexcept { return destination_; }

        [[nodiscard]] bool needs_transfer() const noexcept { return plan_->needs_transfer(); }

        [[nodiscard]] ProgramResourceRevision resource_revision() const noexcept {
            return plan_->resource_revision();
        }

    private:
        Choice(LaneId destination, ResourcePlan&& plan, std::uint32_t catalog_capacity,
               std::optional<CacheSessionKey> session, RetentionClass retention,
               bool update_session_index, std::uint64_t publication_order)
            : destination_(destination), plan_(std::move(plan)), session_(std::move(session)),
              retention_(retention), update_session_index_(update_session_index),
              publication_order_(publication_order) {
            private_claims_.reserve(catalog_capacity);
            shared_claims_.reserve(catalog_capacity);
        }

        LaneId destination_{};
        std::optional<ResourcePlan> plan_;
        PrivateSourceMode source_mode_ = PrivateSourceMode::ConsumeToActive;
        std::optional<CatalogCapability> private_source_;
        std::optional<CatalogCapability> shared_source_;
        std::optional<EarlierTurns> earlier_;
        std::uint32_t publication_slot_ = kInvalidCatalogSlot;
        std::vector<OwnerClaim> private_claims_;
        std::vector<OwnerClaim> shared_claims_;
        std::optional<PolicyObservationKey> selected_observation_;
        std::optional<CacheSessionKey> session_;
        RetentionClass retention_        = RetentionClass::RecentPrivate;
        bool kept_                       = false;
        bool update_session_index_       = true;
        std::uint64_t publication_order_ = 0;
        MaterializationDiagnostics diagnostics_;
        PrefixDemandRecord demand_;

        friend class ResourceManager;
    };

    class PublishedActivation {
    public:
        PublishedActivation(PublishedActivation&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), result_(std::move(other.result_)),
              destination_(other.destination_) {}

        PublishedActivation& operator=(PublishedActivation&&)      = delete;
        PublishedActivation(const PublishedActivation&)            = delete;
        PublishedActivation& operator=(const PublishedActivation&) = delete;

        [[nodiscard]] const SequenceHandle& sequence() const {
            if (!result_) { throw std::logic_error("published activation is empty"); }
            return result_->sequence;
        }

    private:
        PublishedActivation(ResourceManager& owner, StartResult&& result, LaneId destination)
            : owner_(&owner), result_(std::move(result)), destination_(destination) {}

        ResourceManager* owner_ = nullptr;
        std::optional<StartResult> result_;
        LaneId destination_{};

        friend class ResourceManager;
    };

    struct MaterializationOutcome {
        ContextTransactionStatus status = ContextTransactionStatus::Aborted;
        std::optional<PublishedActivation> activation;
        MaterializationDiagnostics diagnostics;
    };

    enum class MaterializationReserveResult : std::uint8_t {
        Reserved,
        Stale,
        Aborted,
    };

    enum class ActiveCaptureReserveResult : std::uint8_t {
        Reserved,
        Skipped,
    };

    struct ActiveCaptureOutcome {
        ContextTransactionStatus status = ContextTransactionStatus::Aborted;
    };

    using ContextTransactionOutcome =
        std::variant<ContextTransactionInProgress, MaterializationOutcome, ActiveCaptureOutcome>;

    struct Inspection {
        Readiness readiness = Readiness::TemporarilyBlocked;
        std::optional<Choice> choice;
    };

    ResourceManager(std::uint32_t lane_count, std::uint32_t private_catalog_capacity,
                    std::uint32_t shared_catalog_capacity, bool cache_enabled,
                    std::uint32_t max_long_anchors, ContextMachineCostModel cost_model)
        : lane_count_(lane_count), catalog_count_(private_catalog_capacity),
          shared_catalog_count_(shared_catalog_capacity), cache_enabled_(cache_enabled),
          catalog_(private_catalog_capacity), shared_catalog_(shared_catalog_capacity),
          session_index_(private_catalog_capacity),
          prefix_index_(checked_prefix_index_capacity(private_catalog_capacity,
                                                      shared_catalog_capacity, max_long_anchors)),
          max_long_anchors_(max_long_anchors), cost_model_(std::move(cost_model)) {
        if (lane_count == 0 || lane_count > kMaximumConcurrency ||
            private_catalog_capacity < lane_count) {
            throw std::invalid_argument("logical resource-manager bounds are invalid");
        }
        const std::size_t observation_capacity = 3U + max_long_anchors_;
        observation_scratch_.reserve(observation_capacity);
        demand_window_.reserve(kDemandWindowCapacity);
        for (CatalogEntry& entry : catalog_) {
            entry.summary.long_anchors.reserve(max_long_anchors_);
            entry.observations.reserve(observation_capacity);
        }
        for (std::uint32_t lane = 0; lane < lane_count_; ++lane) {
            active_[lane].shared_sources.reserve(shared_catalog_capacity);
        }
    }

    // The machine cost model planning prices with (context_cost.h); the Engine prices prefill and
    // decode against each other with it too (interleave_cost.h).
    [[nodiscard]] const ContextMachineCostModel& cost_model() const noexcept { return cost_model_; }

    // A state's copy between the device and the host, by the slower way: the cost model's price or,
    // where that is more, what those made so far took. The model's bus may be faster than this
    // board's.
    [[nodiscard]] std::uint64_t state_copy_ns(TransferWork state) const noexcept {
        const auto took = [](double seconds, std::uint64_t count) {
            return count == 0
                       ? std::uint64_t{0}
                       : static_cast<std::uint64_t>(seconds * 1.0e9 / static_cast<double>(count));
        };
        return std::max({cost_model_.transfer_ns(ContextTransferDirection::HostToDevice, state),
                         cost_model_.transfer_ns(ContextTransferDirection::DeviceToHost, state),
                         took(context_stats_.state_h2d_seconds, context_stats_.state_h2d_count),
                         took(context_stats_.state_d2h_seconds, context_stats_.state_d2h_count)});
    }

    [[nodiscard]] Inspection inspect(Program& program, const PreparedPrompt& prompt,
                                     const RequestBasePlan& base, std::uint64_t publication_order,
                                     PlanningAllowance allowance = {}) {
        if (!std::holds_alternative<std::monostate>(transaction_) ||
            program.has_context_transaction() || program.has_unsettled_state_fork()) {
            return {.readiness = Readiness::TemporarilyBlocked};
        }
        if (publication_order == 0) {
            throw std::invalid_argument("request publication order is zero");
        }
        if (!program.isolated_request_feasible(base)) {
            return {.readiness = Readiness::PermanentlyInfeasible};
        }
        std::optional<LaneId> destination;
        for (std::uint32_t lane = 0; lane < lane_count_; ++lane) {
            if (lanes_[lane] == LogicalLaneState::Free) {
                destination = LaneId{lane};
                break;
            }
        }
        if (!destination) { return {.readiness = Readiness::TemporarilyBlocked}; }

        // Wall time for the plan's diagnostics only: the planner itself reads no clock.
        BasicPlanningStopwatch<PlanningClock> stopwatch;
        rebuild_prefix_index();
        PrefixDemandRecord provisional_demand;
        provisional_demand.domain =
            reuse_domain(base.context_cache().session_key, publication_order);
        provisional_demand.session      = base.context_cache().session_key.has_value();
        provisional_demand.retention    = base.context_cache().retention;
        provisional_demand.question_end = base.prefix_shortlist_key(base.question_end());
        provisional_demand.candidate_keys.reserve(base.context_cache().opportunities.size());
        provisional_demand.exact_resident_keys.reserve(prefix_index_.size());
        if (cache_enabled_) {
            for (const auto& opportunity : base.context_cache().opportunities) {
                if (opportunity.kind != PromptCacheMarkerKind::SharedStablePrefix) { continue; }
                const std::optional<PrefixShortlistKey> key =
                    base.prefix_shortlist_key(opportunity.frontier);
                if (key) { append_unique(provisional_demand.candidate_keys, *key); }
            }
        }
        std::optional<std::size_t> current_session_cell;
        if (cache_enabled_ && base.context_cache().session_key &&
            base.context_cache().update_session_index) {
            current_session_cell = find_session_cell(*base.context_cache().session_key);
        }
        std::vector<Candidate> candidates;
        candidates.reserve(1U + prefix_index_.size());
        std::optional<AdmissionCandidate> root = program.inspect_admission(
            prompt, base, *destination, nullptr, nullptr, std::nullopt, false);
        if (!root) { throw std::logic_error("Program rejected isolated root planning"); }
        candidates.push_back(Candidate{.plan = std::move(*root)});

        if (cache_enabled_) {
            // A program whose layers all keep per-token state (attention only) serves a prompt
            // which diverges below a resident endpoint from that endpoint's KV, cut back to a
            // neutral frontier of the common prefix. The digest shortlist cannot name that
            // frontier: the Program screens every catalogued endpoint without allocating
            // (truncated_reuse_bound), and only the best few are inspected in full.
            const bool truncated_reuse = program.supports_truncated_reuse();

            struct TruncatedScreen {
                PrefixIndexEntry index;
                std::uint32_t bound = 0;
                bool same_session   = false;
            };

            std::vector<TruncatedScreen> screens;
            for (const PrefixIndexEntry& index : prefix_index_) {
                if (!valid_prefix_index_entry(index)) { continue; }
                const std::optional<PrefixShortlistKey> incoming =
                    base.prefix_shortlist_key(index.key.frontier);
                const bool exact_digest = incoming && *incoming == index.key;
                const bool truncated    = !exact_digest && truncated_reuse && !index.shared &&
                                       index.checkpoint.kind == CheckpointKind::SessionEndpoint;
                if (!exact_digest && !truncated) { continue; }

                if (!index.shared) {
                    const CatalogEntry& entry = catalog_[index.slot];
                    if (entry.state != CatalogState::Catalogued || !entry.handle ||
                        private_has_active_edge(index.slot)) {
                        continue;
                    }
                    if (truncated) {
                        const std::uint32_t bound =
                            program.truncated_reuse_bound(base, *entry.handle);
                        if (bound != 0) {
                            screens.push_back(TruncatedScreen{
                                .index = index,
                                .bound = bound,
                                .same_session =
                                    entry.session && base.context_cache().session_key &&
                                    *entry.session == *base.context_cache().session_key &&
                                    base.context_cache().update_session_index,
                            });
                        }
                        continue;
                    }
                    const bool retain =
                        entry.session && (!base.context_cache().session_key ||
                                          *entry.session != *base.context_cache().session_key ||
                                          !base.context_cache().update_session_index);
                    const bool current_session_binding =
                        current_session_cell &&
                        session_index_[*current_session_cell].slot == index.slot &&
                        session_index_[*current_session_cell].owner_id == entry.id &&
                        session_index_[*current_session_cell].revision == entry.revision;
                    const auto add_candidate = [&](bool keeps_source) {
                        std::optional<AdmissionCandidate> plan =
                            program.inspect_admission(prompt, base, *destination, &*entry.handle,
                                                      nullptr, index.checkpoint, keeps_source);
                        if (!plan) { return true; }
                        const auto& identity = plan->identity_assessment();
                        if (plan->summary().reusable_prompt_tokens == 0 ||
                            (keeps_source && identity.source_mode != PrivateSourceMode::Retain)) {
                            throw std::logic_error("Program returned an invalid private candidate");
                        }
                        const bool fits =
                            identity.physical_status == MaterializationPhysicalStatus::Feasible &&
                            has_vacant_entry();
                        append_unique(provisional_demand.exact_resident_keys, index.key);
                        candidates.push_back(Candidate{
                            .plan                    = std::move(*plan),
                            .current_session_binding = current_session_binding,
                            .private_source          = private_capability(index.slot),
                            .selected_observation =
                                PolicyObservationKey{
                                    .shared     = false,
                                    .slot       = index.slot,
                                    .owner_id   = entry.id,
                                    .revision   = entry.revision,
                                    .checkpoint = index.checkpoint,
                                },
                            .source_key = index.key,
                            .next_turn  = !retain,
                        });
                        return fits;
                    };
                    // What a conversation holds past the anchor it goes on from is the branch it
                    // leaves. It stays while there is room for both; else the request takes the
                    // conversation over, and that branch is the first to go. Without this the
                    // request found no room beside its own source and began at the root.
                    const bool leaves_branch = index.checkpoint.kind == CheckpointKind::LongAnchor;
                    const bool fits          = add_candidate(retain || leaves_branch);
                    if (!fits && !retain && leaves_branch) { (void)add_candidate(false); }
                    continue;
                }

                const SharedCatalogEntry& entry = shared_catalog_[index.slot];
                if (entry.state != SharedCatalogState::Catalogued || !entry.handle) { continue; }
                std::optional<AdmissionCandidate> plan = program.inspect_admission(
                    prompt, base, *destination, nullptr, &*entry.handle, index.checkpoint, false);
                if (!plan) { continue; }
                if (plan->summary().reusable_prompt_tokens == 0 ||
                    plan->identity_assessment().source_mode != PrivateSourceMode::Retain) {
                    throw std::logic_error("Program returned an invalid shared candidate");
                }
                append_unique(provisional_demand.exact_resident_keys, index.key);
                candidates.push_back(Candidate{
                    .plan          = std::move(*plan),
                    .shared_source = shared_capability(index.slot),
                    .selected_observation =
                        PolicyObservationKey{
                            .shared     = true,
                            .slot       = index.slot,
                            .owner_id   = entry.id,
                            .revision   = entry.revision,
                            .checkpoint = index.checkpoint,
                        },
                    .source_key = index.key,
                });
            }

            // The truncated candidates, best first: the request's own session before another,
            // then the longer common prefix. A longer exact or shared hit may be on the Host or
            // need pressure while a shorter Device-resident truncated one is cheaper, so no token
            // count dominates: the planner prices them all. Two are inspected in full, more would
            // only add planning work.
            std::stable_sort(screens.begin(), screens.end(),
                             [](const TruncatedScreen& left, const TruncatedScreen& right) {
                                 return std::tie(right.same_session, right.bound) <
                                        std::tie(left.same_session, left.bound);
                             });
            constexpr std::size_t kTruncatedInspections = 2;
            if (screens.size() > kTruncatedInspections) { screens.resize(kTruncatedInspections); }
            for (const TruncatedScreen& screen : screens) {
                const PrefixIndexEntry& index = screen.index;
                const CatalogEntry& entry     = catalog_[index.slot];
                // A source of another session, or of none, is never consumed on a guess that the
                // two share a conversation: only the request's own session truncates its endpoint,
                // any other forks pages [0, f).
                const bool retain                      = !screen.same_session;
                std::optional<AdmissionCandidate> plan = program.inspect_truncated_admission(
                    prompt, base, *destination, *entry.handle, index.checkpoint, retain);
                if (!plan) { continue; }
                if (plan->summary().reusable_prompt_tokens == 0 ||
                    (retain &&
                     plan->identity_assessment().source_mode != PrivateSourceMode::Retain)) {
                    throw std::logic_error("Program returned an invalid truncated candidate");
                }
                const bool current_session_binding =
                    current_session_cell &&
                    session_index_[*current_session_cell].slot == index.slot &&
                    session_index_[*current_session_cell].owner_id == entry.id &&
                    session_index_[*current_session_cell].revision == entry.revision;
                // The candidate restores below its endpoint: the endpoint's digest is no resident
                // key of this request's, and no shared capture is based on it.
                candidates.push_back(Candidate{
                    .plan                    = std::move(*plan),
                    .current_session_binding = current_session_binding,
                    .private_source          = private_capability(index.slot),
                    .selected_observation =
                        PolicyObservationKey{
                            .shared     = false,
                            .slot       = index.slot,
                            .owner_id   = entry.id,
                            .revision   = entry.revision,
                            .checkpoint = index.checkpoint,
                        },
                    .source_key = std::nullopt,
                });
            }
        }

        std::optional<Choice> selected =
            plan_materialization(program, prompt, base, *destination, candidates, publication_order,
                                 stopwatch, provisional_demand, allowance);
        if (!selected) { return {.readiness = Readiness::TemporarilyBlocked}; }
        return {
            .readiness = selected->needs_transfer() ? Readiness::NeedsTransfer : Readiness::Ready,
            .choice    = std::move(selected),
        };
    }

    [[nodiscard]] std::optional<PersistentBackfillProof>
    prove_persistent_backfill(Program& program, const RequestBasePlan& blocked_head,
                              const Choice& candidate,
                              std::span<const SequenceHandle> persistent_borrowers) const {
        if (!candidate.plan_ || candidate.resource_revision() != program.resource_revision()) {
            return std::nullopt;
        }
        return program.prove_persistent_backfill(blocked_head, *candidate.plan_,
                                                 persistent_borrowers);
    }

    [[nodiscard]] MaterializationReserveResult
    reserve_materialization(Program& program, Choice&& choice, PreparedPrompt&& prompt,
                            CancellationFlagView cancellation) {
        if (!std::holds_alternative<std::monostate>(transaction_) ||
            program.has_context_transaction()) {
            throw std::logic_error("ResourceManager already owns a resource transaction");
        }
        const ProgramResourceRevision resource_revision = program.resource_revision();
        if (!choice.plan_ || resource_revision.value == 0) {
            throw std::logic_error("resource choice is malformed");
        }
        if (choice.plan_->resource_revision() != resource_revision) {
            return MaterializationReserveResult::Stale;
        }
        validate_choice(choice, resource_revision);
        MaterializationRecord record = take_materialization_record(choice);
        transaction_.template emplace<MaterializationRecord>(std::move(record));
        MaterializationRecord& open = std::get<MaterializationRecord>(transaction_);
        reserve_logical_materialization(open);

        const ContextTransactionReserveStatus status = program.start_resource_transaction(
            std::move(*choice.plan_), std::move(prompt), cancellation);
        choice.plan_.reset();
        if (status == ContextTransactionReserveStatus::Aborted) {
            rollback_logical_materialization(open);
            transaction_.template emplace<std::monostate>();
            return cancellation.requested() ? MaterializationReserveResult::Aborted
                                            : MaterializationReserveResult::Stale;
        }
        observe_planner_diagnostics(open.diagnostics);
        return MaterializationReserveResult::Reserved;
    }

    // The context tokens the kept sessions may hold together (ContextCacheOptions::kept_tokens).
    void set_kept_tokens(std::uint32_t tokens) noexcept {
        kept_tokens_ = tokens;
        enforce_kept_budget();
    }

    // A router's keep of `session` ends (its ttl passed, #338): the entry the session names falls
    // to the private weight, its session kept for the thread's next turn. InFlight: a turn of the
    // session runs under its keep (its index cell is consumed while it runs; the entry it
    // publishes is kept), so the release is to be asked again after it.
    KeptSessionRelease release_kept_session(const CacheSessionKey& session) noexcept {
        for (std::uint32_t lane = 0; lane < lane_count_; ++lane) {
            const ActiveEntry& active = active_[lane];
            if (active.occupied && active.kept && active.session && *active.session == session) {
                return KeptSessionRelease::InFlight;
            }
        }
        const auto cell = find_session_cell(session);
        if (!cell) { return KeptSessionRelease::None; }
        const SessionIndexEntry& index = session_index_[*cell];
        if (index.slot >= catalog_count_) { return KeptSessionRelease::None; }
        CatalogEntry& entry = catalog_[index.slot];
        if (entry.state != CatalogState::Catalogued || entry.id != index.owner_id || !entry.kept) {
            return KeptSessionRelease::None;
        }
        demote_to_private(entry);
        return KeptSessionRelease::Released;
    }

    [[nodiscard]] std::optional<ContextTransactionKind> context_transaction_kind() const noexcept {
        if (std::holds_alternative<MaterializationRecord>(transaction_)) {
            return ContextTransactionKind::Materialization;
        }
        if (std::holds_alternative<ActiveCaptureRecord>(transaction_)) {
            return ContextTransactionKind::ActiveCapture;
        }
        return std::nullopt;
    }

    [[nodiscard]] ContextTransactionOutcome
    progress_context_transaction(Program& program, CancellationFlagView cancellation) {
        if (std::holds_alternative<std::monostate>(transaction_) ||
            !program.has_context_transaction()) {
            throw std::logic_error("ResourceManager has no progressable resource transaction");
        }
        ProgramContextTransactionProgress progress =
            program.progress_context_transaction(cancellation);
        return std::visit(
            [&](auto&& result) -> ContextTransactionOutcome {
                using Result = std::decay_t<decltype(result)>;
                if constexpr (std::is_same_v<Result, ContextTransactionInProgress>) {
                    return ContextTransactionInProgress{};
                } else if constexpr (std::is_same_v<Result, ProgramMaterializationResult>) {
                    return adopt_materialization_progress(program, std::move(result));
                } else if constexpr (std::is_same_v<Result, ProgramActiveCaptureResult>) {
                    return adopt_active_capture_progress(program, std::move(result));
                } else {
                    throw std::logic_error("Program returned an unsupported resource operation");
                }
            },
            std::move(progress));
    }

    void adopt(Program& program, PublishedActivation&& activation) noexcept {
        if (activation.owner_ != this || !activation.result_ ||
            activation.destination_.value >= lane_count_ ||
            lanes_[activation.destination_.value] != LogicalLaneState::Materializing ||
            !active_[activation.destination_.value].occupied ||
            !std::holds_alternative<MaterializationRecord>(transaction_) ||
            !program.has_context_transaction()) {
            std::terminate();
        }
        lanes_[activation.destination_.value] = LogicalLaneState::Active;
        activation.result_.reset();
        activation.owner_ = nullptr;
        transaction_.template emplace<std::monostate>();
        program.finalize_context_transaction();
    }

    // Targets the last capture decision assessed over all its scenarios and the private fallback
    // (CapturePlanner::kDecisionWork bounds their work).
    [[nodiscard]] std::uint32_t last_capture_targets() const noexcept {
        return last_capture_targets_;
    }

    [[nodiscard]] ActiveCaptureReserveResult
    reserve_active_capture(Program& program, LaneId lane, CaptureOffer&& offer,
                           std::uint32_t blocked_runnable_requests,
                           std::uint32_t waiting_admissions, CancellationFlagView cancellation,
                           std::span<const RequestBasePlan* const> waiting = {}) {
        require_lane(lane, LogicalLaneState::Active);
        last_capture_targets_          = 0;
        const bool manager_transaction = !std::holds_alternative<std::monostate>(transaction_);
        const bool program_transaction = program.has_context_transaction();
        if (manager_transaction != program_transaction) {
            throw std::logic_error("capture observes inconsistent transaction ownership");
        }
        // A capture is optional: it yields to an open transaction and to another lane's open
        // StateImage Fork, which the Program refuses to reserve against.
        if (program_transaction || program.has_unsettled_state_fork()) {
            program.skip_capture(std::move(offer));
            return ActiveCaptureReserveResult::Skipped;
        }
        // No Fork is open, so the request runs on a state of its own, and what it went on from may
        // go: held to the end of the turn, a system prompt kept its image from the state that the
        // conversation's next turn needs, and that turn began at the system prompt again. Only a
        // conversation's first turn holds its beginning: another one has just asked for it.
        if (catalog_[active_[lane.value].publication_slot].pace.returns != 0) {
            release_active_references(lane);
            program.release_sources(offer);
        }
        rebuild_prefix_index();

        CaptureAssessment private_baseline = program.inspect_capture(
            offer, nullptr, nullptr, std::nullopt, false, waiting_admissions);
        // Of the anchors of one conversation the oldest is worth the least: it serves an edit
        // further back than the others do. It gives its place to a new one past their limit.
        std::optional<CheckpointRef> private_replacement;
        if (private_baseline.private_replacement_required) {
            private_replacement = private_baseline.own_anchors.front().ref;
            private_baseline = program.inspect_capture(offer, nullptr, nullptr, private_replacement,
                                                       false, waiting_admissions);
        }

        CaptureAssessment candidate = program.inspect_capture(
            offer, nullptr, nullptr, private_replacement, true, waiting_admissions);
        const SharedPrefixHandle* exact_shared = nullptr;
        if (candidate.publishes_shared) {
            for (const PrefixIndexEntry& index : prefix_index_) {
                if (!index.shared || !valid_prefix_index_entry(index) ||
                    index.key != candidate.shortlist_key) {
                    continue;
                }
                SharedCatalogEntry& entry = shared_catalog_[index.slot];
                if (program.shared_capture_matches(offer, *entry.handle)) {
                    exact_shared = &*entry.handle;
                    break;
                }
            }
        }
        if (exact_shared != nullptr) {
            if (!private_baseline.publishes_private || !private_baseline.physically_feasible) {
                program.skip_capture(std::move(offer));
                return ActiveCaptureReserveResult::Skipped;
            }
            transaction_.template emplace<ActiveCaptureRecord>(ActiveCaptureRecord{
                .lane              = lane,
                .publishes_private = true,
            });
            const ContextTransactionReserveStatus reserved = program.reserve_active_capture(
                std::move(offer), exact_shared, nullptr, private_replacement, false,
                waiting_admissions, cancellation);
            if (reserved == ContextTransactionReserveStatus::Aborted) {
                transaction_.template emplace<std::monostate>();
                return ActiveCaptureReserveResult::Skipped;
            }
            return ActiveCaptureReserveResult::Reserved;
        }

        struct CaptureScenario {
            CaptureAssessment assessment;
            std::uint32_t publication_slot        = kInvalidCatalogSlot;
            const SharedPrefixHandle* replacement = nullptr;
            std::uint64_t replacement_id          = 0;
            std::uint64_t replacement_revision    = 0;
            std::uint64_t replacement_worth       = 0;
            std::uint32_t stable_ordinal          = 0;
        };

        struct SelectedCapture {
            CaptureScenario scenario;
            typename CapturePlanner::Result plan;
        };

        std::optional<SelectedCapture> selected;
        std::vector<PlanningOwnerRecord> capture_owner_records;
        std::vector<typename CapturePlanner::OwnerPolicy> owner_policies;
        std::vector<typename CapturePlanner::CheckpointPolicy> checkpoint_policies;
        const Demands demands = demands_of_window();
        // The inactive portfolio every capture scenario is priced against: each catalogued owner
        // not held by an active edge, with its checkpoints' rebuild and recovery costs.
        const auto build_portfolio = [&] {
            const GivingUp giving_up_costs = giving_up(program, demands);
            owner_policies.reserve(catalog_count_ + shared_catalog_count_);
            checkpoint_policies.reserve(prefix_index_.size());
            capture_owner_records.reserve(catalog_count_ + shared_catalog_count_);
            const auto append_private_checkpoint = [&](PlanningOwnerId owner, std::uint32_t slot,
                                                       const auto& checkpoint) {
                const CatalogEntry& entry = catalog_[slot];
                const PortfolioDemandMask own = own_demand(demands, entry);
                checkpoint_policies.push_back(typename CapturePlanner::CheckpointPolicy{
                    .owner                = owner,
                    .checkpoint           = checkpoint.ref,
                    .demand_mask          = demand_mask(demands, checkpoint.shortlist_key) | own,
                    .own_demand           = own,
                    .use_share            = use_share_of(entry.summary, checkpoint.ref),
                    .rebuild_ns           = cost_model_.prefill_ns(checkpoint.rebuild_work),
                    .baseline_recovery_ns = price_checkpoint_recovery_work(
                        cost_model_,
                        program.checkpoint_recovery_work(*entry.handle, checkpoint.ref)),
                });
            };
            for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
                const CatalogEntry& entry = catalog_[slot];
                if (entry.state != CatalogState::Catalogued || !entry.handle ||
                    private_has_active_edge(slot)) {
                    continue;
                }
                const PlanningOwnerId owner{
                    .value = static_cast<std::uint32_t>(capture_owner_records.size())};
                capture_owner_records.push_back(PlanningOwnerRecord{
                    .id = owner,
                    .capability =
                        CatalogCapability{
                            .owner =
                                LogicalOwnerKey{
                                    .kind = LogicalOwnerKind::PrivateContinuation,
                                    .id   = entry.id,
                                },
                            .slot       = slot,
                            .generation = entry.revision,
                        },
                });
                owner_policies.push_back(typename CapturePlanner::OwnerPolicy{
                    .owner         = owner,
                    .expected_uses = uses_beside_running(entry),
                    .giving_up_ns  = giving_up_costs.private_ns[slot],
                    .left_by       = shares_state_with(entry),
                });
                if (entry.summary.endpoint) {
                    append_private_checkpoint(owner, slot, *entry.summary.endpoint);
                }
                if (entry.summary.rewrite) {
                    append_private_checkpoint(owner, slot, *entry.summary.rewrite);
                }
                for (const auto& checkpoint : entry.summary.long_anchors) {
                    append_private_checkpoint(owner, slot, checkpoint);
                }
            }
            for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                const SharedCatalogEntry& entry = shared_catalog_[slot];
                if (entry.state != SharedCatalogState::Catalogued || !entry.handle) { continue; }
                const PlanningOwnerId owner{
                    .value = static_cast<std::uint32_t>(capture_owner_records.size())};
                capture_owner_records.push_back(PlanningOwnerRecord{
                    .id = owner,
                    .capability =
                        CatalogCapability{
                            .owner =
                                LogicalOwnerKey{
                                    .kind = LogicalOwnerKind::SharedPrefix,
                                    .id   = entry.id,
                                },
                            .slot       = slot,
                            .generation = entry.revision,
                        },
                });
                owner_policies.push_back(typename CapturePlanner::OwnerPolicy{
                    .owner                  = owner,
                    .explicit_shared_credit = entry.explicit_credit,
                    .giving_up_ns           = giving_up_costs.shared_ns[slot],
                    .left_by                = shares_state_with(entry),
                });
                checkpoint_policies.push_back(typename CapturePlanner::CheckpointPolicy{
                    .owner       = owner,
                    .checkpoint  = entry.summary.checkpoint.ref,
                    .demand_mask = demand_mask(demands, entry.summary.checkpoint.shortlist_key),
                    .rebuild_ns  = cost_model_.prefill_ns(entry.summary.checkpoint.rebuild_work),
                    .baseline_recovery_ns = price_checkpoint_recovery_work(
                        cost_model_, program.checkpoint_recovery_work(
                                         *entry.handle, entry.summary.checkpoint.ref)),
                });
            }
        };
        const auto owner_id_for = [&](LogicalOwnerKind kind, std::uint32_t slot) -> PlanningOwnerId {
            const auto found =
                std::find_if(capture_owner_records.begin(), capture_owner_records.end(),
                             [&](const auto& record) {
                                 return record.capability.owner.kind == kind &&
                                        record.capability.slot == slot;
                             });
            if (found == capture_owner_records.end()) {
                throw std::logic_error("capture owner has no planning ID");
            }
            return found->id;
        };
        // Requests sent at once begin alike (an agent's subtasks): the first one is read while the
        // others wait, and they read all of it again unless it leaves its beginning.
        const bool waited_for =
            candidate.publishes_shared &&
            std::any_of(waiting.begin(), waiting.end(), [&](const RequestBasePlan* plan) {
                return plan->prefix_shortlist_key(candidate.shortlist_key.frontier) ==
                       candidate.shortlist_key;
            });
        // One capture scenario through the planner. Without pressure evidence the scenario may
        // only use spare capacity (no victims), and an end of a prompt that the engine proposes
        // also the room of those before it that never paid back and are worth nothing, and of
        // branches that nobody is expected to come back to; with evidence every eligible inactive
        // owner may be demoted or evicted when the complete post-state has strictly positive net
        // value.
        enum class Victims : std::uint8_t { None, WorthNothing, All };
        const auto plan_scenario =
            [&](const CaptureScenario& scenario, Victims victims, std::uint32_t candidate_uses,
                std::uint64_t baseline_immediate_ns,
                std::uint64_t budget) -> std::optional<typename CapturePlanner::Result> {
            std::vector<const ContinuationHandle*> private_owners;
            std::vector<PlanningOwnerId> private_owner_ids;
            std::vector<const SharedPrefixHandle*> shared_owners;
            std::vector<PlanningOwnerId> shared_owner_ids;
            if (victims != Victims::None) {
                private_owners.reserve(catalog_count_);
                private_owner_ids.reserve(catalog_count_);
                shared_owners.reserve(shared_catalog_count_);
                shared_owner_ids.reserve(shared_catalog_count_);
                for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
                    const CatalogEntry& entry = catalog_[slot];
                    if (entry.state != CatalogState::Catalogued || !entry.handle ||
                        private_has_active_edge(slot) ||
                        (victims == Victims::WorthNothing &&
                         entry.retention != RetentionClass::Disposable)) {
                        continue;
                    }
                    private_owners.push_back(&*entry.handle);
                    private_owner_ids.push_back(
                        owner_id_for(LogicalOwnerKind::PrivateContinuation, slot));
                }
                for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                    const SharedCatalogEntry& entry = shared_catalog_[slot];
                    if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                        entry.transaction_pins != 0 || shared_active_edge_count(slot) != 0 ||
                        entry.id == scenario.replacement_id ||
                        (victims == Victims::WorthNothing &&
                         (!shared_entry_unproven(slot) || shared_worth_ns(demands, entry) != 0))) {
                        continue;
                    }
                    shared_owners.push_back(&*entry.handle);
                    shared_owner_ids.push_back(owner_id_for(LogicalOwnerKind::SharedPrefix, slot));
                }
            }
            const std::uint64_t rebuild_ns =
                cost_model_.prefill_ns(scenario.assessment.protected_rebuild_work);
            const typename CapturePlanner::Input input{
                .capture             = &scenario.assessment,
                .private_owners      = private_owners,
                .private_owner_ids   = private_owner_ids,
                .shared_owners       = shared_owners,
                .shared_owner_ids    = shared_owner_ids,
                .owner_policies      = owner_policies,
                .checkpoint_policies = checkpoint_policies,
                .direct_shared_victim =
                    scenario.replacement == nullptr
                        ? std::nullopt
                        : std::optional<PlanningOwnerId>(owner_id_for(
                              LogicalOwnerKind::SharedPrefix, scenario.publication_slot)),
                .demand_uses           = demands.uses,
                .candidate_demand_mask = demand_mask(demands, scenario.assessment.shortlist_key),
                .candidate_request     = request_demand(
                    demands, catalog_[active_[lane.value].publication_slot].pace.latest),
                .candidate_waited_for    = scenario.assessment.publishes_shared && waited_for,
                .candidate_rebuild_ns    = rebuild_ns,
                .candidate_expected_uses = candidate_uses,
                .candidate_recompute_ns  = recompute_ns(
                    scenario.assessment, catalog_[active_[lane.value].publication_slot],
                    private_replacement),
                .candidate_use_share           = capture_use_share(scenario.assessment),
                .private_baseline_immediate_ns = baseline_immediate_ns,
                .blocked_runnable_requests     = blocked_runnable_requests,
                .stable_scenario_ordinal       = scenario.stable_ordinal,
                .work_budget                   = budget,
            };
            auto planned = capture_planner_.plan(program, cost_model_, input);
            last_capture_targets_ += capture_planner_.last_targets_evaluated();
            return planned;
        };

        // The private part of a capture is the baseline every scenario is compared with: when it
        // fits as it is, a shared scenario is valued on top of it (its immediate cost is the
        // baseline's and the private checkpoint is no gain); when it does not fit, the baseline is
        // Skip and the private checkpoint is a gain, counted by the turns expected of the active
        // continuation it joins.
        const bool private_baseline_fits =
            private_baseline.publishes_private && private_baseline.physically_feasible;
        const std::uint32_t private_candidate_uses =
            private_baseline.publishes_private && !private_baseline.physically_feasible
                ? expected_turns_of(catalog_[active_[lane.value].publication_slot])
                : 0U;
        const std::uint64_t private_baseline_immediate_ns =
            private_baseline_fits
                ? price_context_transfer_requirements(cost_model_,
                                                      private_baseline.transfer_requirements)
                : 0U;
        bool portfolio_built = false;
        // Every scenario and the private fallback share the work of one decision
        // (CapturePlanner::kDecisionWork), so that it holds the lanes for a bounded worst time; the
        // fallback keeps half when it may run. The scenario that replaces the prefix worth least
        // comes first, and each may take half of what is left: an equal part of thirty was one
        // target, and none was found where room is short as well.
        const bool private_fallback =
            private_baseline.publishes_private && !private_baseline.physically_feasible;
        const std::uint64_t shared_work =
            private_fallback ? CapturePlanner::kDecisionWork / 2U : CapturePlanner::kDecisionWork;
        std::uint64_t work = 0;
        if (candidate.publishes_shared) {
            const bool pressure_evidence =
                waited_for ||
                has_shared_candidate_evidence(candidate.shared_evidence,
                                              SharedCandidateEvidence::ExplicitBoundary) ||
                has_shared_candidate_evidence(candidate.shared_evidence,
                                              SharedCandidateEvidence::RequestedAutomatic) ||
                matching_reuse_domains(candidate.shortlist_key) >= 2U;

            std::vector<CaptureScenario> scenarios;
            scenarios.reserve(static_cast<std::size_t>(shared_catalog_count_) + 1U);
            for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                if (shared_catalog_[slot].state != SharedCatalogState::Vacant) { continue; }
                scenarios.push_back(CaptureScenario{
                    .assessment       = candidate,
                    .publication_slot = slot,
                    .stable_ordinal   = 0,
                });
                break;
            }
            // An engine-proposed candidate (the automatic prompt end, the leading instructions)
            // has no pressure evidence of its own, so it never moves owners that are worth
            // something. With every slot taken it may still take over a slot that never paid back
            // (shared_entry_unproven): a conversation's own prompt ends fill the slots one turn at
            // a time, and the first request of a new system prompt otherwise finds none free
            // (#462). With every state taken it may take the state of one: a long chat otherwise
            // keeps the ends of its first turns and none of its last (#2307).
            const bool engine_proposed =
                !pressure_evidence && engine_proposed_shared_candidate(candidate.shared_evidence);
            const bool take_unproven_slot = engine_proposed && scenarios.empty();
            const Victims victims         = pressure_evidence ? Victims::All
                                            : engine_proposed ? Victims::WorthNothing
                                                              : Victims::None;
            if (pressure_evidence || take_unproven_slot) {
                for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                    SharedCatalogEntry& entry = shared_catalog_[slot];
                    if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                        entry.transaction_pins != 0 || shared_active_edge_count(slot) != 0 ||
                        (!pressure_evidence && !shared_entry_unproven(slot))) {
                        continue;
                    }
                    CaptureAssessment assessment =
                        program.inspect_capture(offer, nullptr, &*entry.handle, private_replacement,
                                                true, waiting_admissions);
                    if (!assessment.publishes_shared) { continue; }
                    scenarios.push_back(CaptureScenario{
                        .assessment           = std::move(assessment),
                        .publication_slot     = slot,
                        .replacement          = &*entry.handle,
                        .replacement_id       = entry.id,
                        .replacement_revision = entry.revision,
                        .replacement_worth    = shared_worth_ns(demands, entry),
                        .stable_ordinal       = 1U + slot,
                    });
                }
                std::stable_sort(scenarios.begin(), scenarios.end(),
                                 [](const CaptureScenario& left, const CaptureScenario& right) {
                                     return left.replacement_worth < right.replacement_worth;
                                 });
            }

            build_portfolio();
            portfolio_built = true;
            for (CaptureScenario& scenario : scenarios) {
                if (work >= shared_work) { break; }
                std::optional<typename CapturePlanner::Result> planned = plan_scenario(
                    scenario, victims,
                    scenario.assessment.publishes_private ? private_candidate_uses : 0U,
                    private_baseline_immediate_ns, (shared_work - work + 1U) / 2U);
                work += capture_planner_.last_work();
                if (!planned) { continue; }
                const bool better =
                    !selected || planned->net_gain > selected->plan.net_gain ||
                    (planned->net_gain == selected->plan.net_gain &&
                     planned->stable_scenario_ordinal < selected->plan.stable_scenario_ordinal);
                if (better) {
                    selected.emplace(SelectedCapture{
                        .scenario = std::move(scenario),
                        .plan     = std::move(*planned),
                    });
                }
            }
        }

        // A private checkpoint that does not fit is priced by the same planner: its own saving,
        // for the uses expected of the continuation, against what its pressure takes from the
        // inactive owners. The request's own lineage is the evidence a private checkpoint needs,
        // so every eligible owner may be a victim.
        if (!selected && private_fallback) {
            if (!portfolio_built) { build_portfolio(); }
            CaptureScenario scenario{
                .assessment     = private_baseline,
                .stable_ordinal = 0,
            };
            std::optional<typename CapturePlanner::Result> planned =
                plan_scenario(scenario, Victims::All, private_candidate_uses, 0U,
                              CapturePlanner::kDecisionWork - std::min(work, shared_work));
            if (planned) {
                selected.emplace(SelectedCapture{
                    .scenario = std::move(scenario),
                    .plan     = std::move(*planned),
                });
            }
        }

        // An anchor of the conversation's own may give up its place as well, by the same prices:
        // any that frees an image, which one that is also a shared prefix does not.
        bool private_fits = private_baseline_fits;
        if (private_fallback && (!selected || !selected->scenario.assessment.publishes_shared)) {
            for (const OwnReplacement& own :
                 own_replacements(private_baseline, catalog_[active_[lane.value].publication_slot],
                                  private_candidate_uses,
                                  price_checkpoint_recovery_work(
                                      cost_model_, private_baseline.projected_recovery_work))) {
                if (own.net_gain <= (selected ? selected->plan.net_gain : 0U)) { break; }
                if (!program
                         .inspect_capture(offer, nullptr, nullptr, own.anchor, false,
                                          waiting_admissions)
                         .physically_feasible) {
                    continue;
                }
                selected.reset();
                private_replacement = own.anchor;
                private_fits        = true;
                break;
            }
        }

        if (!selected) {
            if (!private_fits) {
                program.skip_capture(std::move(offer));
                return ActiveCaptureReserveResult::Skipped;
            }
            transaction_.template emplace<ActiveCaptureRecord>(ActiveCaptureRecord{
                .lane              = lane,
                .publishes_private = true,
            });
            const ContextTransactionReserveStatus reserved = program.reserve_active_capture(
                std::move(offer), nullptr, nullptr, private_replacement, false, waiting_admissions,
                cancellation);
            if (reserved == ContextTransactionReserveStatus::Aborted) {
                transaction_.template emplace<std::monostate>();
                return ActiveCaptureReserveResult::Skipped;
            }
            return ActiveCaptureReserveResult::Reserved;
        }

        const bool publishes_shared = selected->scenario.assessment.publishes_shared;
        ActiveCaptureRecord record{
            .lane                 = lane,
            .publishes_private    = selected->scenario.assessment.publishes_private,
            .publishes_shared     = publishes_shared,
            .publication_slot     = selected->scenario.publication_slot,
            .replacement_id       = selected->scenario.replacement_id,
            .replacement_revision = selected->scenario.replacement_revision,
            .shared_evidence      = selected->scenario.assessment.shared_evidence,
        };
        for (const PressureOwnerOutcome& outcome : selected->plan.owner_outcomes) {
            const auto owner_record =
                std::find_if(capture_owner_records.begin(), capture_owner_records.end(),
                             [&](const PlanningOwnerRecord& candidate) {
                                 return candidate.id == outcome.owner;
                             });
            if (owner_record == capture_owner_records.end()) {
                throw std::logic_error("capture pressure owner ID is invalid");
            }
            const bool shared =
                owner_record->capability.owner.kind == LogicalOwnerKind::SharedPrefix;
            const std::uint32_t slot = owner_record->capability.slot;
            if (!shared) {
                if (slot >= catalog_count_) {
                    throw std::logic_error("capture private pressure owner is invalid");
                }
                const CatalogEntry& entry = catalog_[slot];
                if (entry.state != CatalogState::Catalogued || !entry.handle ||
                    entry.id != owner_record->capability.owner.id ||
                    entry.revision != owner_record->capability.generation ||
                    private_has_active_edge(slot)) {
                    throw std::logic_error("capture private pressure owner is stale");
                }
                std::vector<CheckpointRef> dropped = selected_checkpoint_drops(
                    outcome.owner, outcome.disposition, outcome.dropped_checkpoints,
                    selected->plan.checkpoint_outcomes,
                    continuation_checkpoint_count(entry.summary), [&](CheckpointRef checkpoint) {
                        return continuation_contains_checkpoint(entry.summary, checkpoint);
                    });
                record.private_claims.push_back(OwnerClaim{
                    .planning_id         = outcome.owner,
                    .capability          = owner_record->capability,
                    .disposition         = outcome.disposition,
                    .dropped_checkpoints = std::move(dropped),
                });
            } else {
                if (slot >= shared_catalog_count_ ||
                    (publishes_shared && slot == record.publication_slot)) {
                    throw std::logic_error("capture shared pressure owner is duplicated");
                }
                const SharedCatalogEntry& entry = shared_catalog_[slot];
                if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                    entry.id != owner_record->capability.owner.id ||
                    entry.revision != owner_record->capability.generation ||
                    entry.transaction_pins != 0 || shared_active_edge_count(slot) != 0) {
                    throw std::logic_error("capture shared pressure owner is stale");
                }
                std::vector<CheckpointRef> dropped = selected_checkpoint_drops(
                    outcome.owner, outcome.disposition, outcome.dropped_checkpoints,
                    selected->plan.checkpoint_outcomes, 1U, [&](CheckpointRef checkpoint) {
                        return checkpoint == entry.summary.checkpoint.ref;
                    });
                record.shared_claims.push_back(OwnerClaim{
                    .planning_id         = outcome.owner,
                    .capability          = owner_record->capability,
                    .disposition         = outcome.disposition,
                    .dropped_checkpoints = std::move(dropped),
                });
            }
        }
        if (!selected->plan.pressure) {
            throw std::logic_error("selected capture has no pressure plan");
        }
        if (publishes_shared) {
            if (record.publication_slot >= shared_catalog_count_) {
                throw std::logic_error("selected shared publication slot is invalid");
            }
            const SharedCatalogEntry& publication = shared_catalog_[record.publication_slot];
            if (record.replacement_id == 0) {
                if (publication.state != SharedCatalogState::Vacant || publication.id != 0 ||
                    publication.handle || publication.transaction_pins != 0 ||
                    shared_active_edge_count(record.publication_slot) != 0) {
                    throw std::logic_error("selected vacant shared publication slot changed");
                }
            } else if (publication.state != SharedCatalogState::Catalogued ||
                       !publication.handle || publication.id != record.replacement_id ||
                       publication.revision != record.replacement_revision ||
                       publication.transaction_pins != 0 ||
                       shared_active_edge_count(record.publication_slot) != 0) {
                throw std::logic_error("selected shared replacement changed before reservation");
            }
        } else if (record.publication_slot != kInvalidCatalogSlot || record.replacement_id != 0) {
            throw std::logic_error("selected private capture has shared publication state");
        }

        transaction_.template emplace<ActiveCaptureRecord>(std::move(record));
        ActiveCaptureRecord& open = std::get<ActiveCaptureRecord>(transaction_);
        reserve_logical_active_capture(open);
        const ContextTransactionReserveStatus reserved =
            program.reserve_active_capture_with_pressure(
                std::move(offer), nullptr, selected->scenario.replacement, private_replacement,
                publishes_shared, waiting_admissions, std::move(*selected->plan.pressure),
                cancellation);
        if (reserved == ContextTransactionReserveStatus::Aborted) {
            rollback_logical_active_capture(open);
            transaction_.template emplace<std::monostate>();
            return ActiveCaptureReserveResult::Skipped;
        }
        return ActiveCaptureReserveResult::Reserved;
    }

    // Device KV for an active sequence whose lease (EngineOptions::kv_lease_window) ran out of pool
    // space, so a live answer is not cut short while cached context holds the pool (#495).
    // `full` is the pages the whole lease window wants, `minimum` what resuming it needs at least.
    // Idle private continuations (catalogued, no active edge) go first, against `full`: the one of
    // the fewest expected uses first. Idle shared prefixes (catalogued, no
    // active edge, no transaction pin: admission's eligibility) go only for `minimum`, so a
    // credited system prompt is never destroyed to widen an optional window; their order is
    // shared_eviction_key. Owners that hold none of the short pool's pages are skipped, and a
    // shared prefix a retained private entry aliases frees none (the Program counts exclusive
    // pages), so it goes only after that entry. Owners that hold pages only together are left to
    // give_way_for_lease. A known gap: admission can demote a shared prefix's pages to Host where
    // this releases it outright. Returns the owners released.
    template <class Pages> // of the pools: main, backend, ring (DeviceKVPages)
    std::uint32_t reclaim_device_kv_for_lease(Program& program, const Pages& full,
                                              const Pages& minimum) {
        if (!std::holds_alternative<std::monostate>(transaction_)) { return 0; }

        struct Freed {
            std::uint64_t main = 0, backend = 0, ring = 0;
        } freed;

        const auto count = [&](const Pages& pages) {
            freed.main += pages.main;
            freed.backend += pages.backend;
            freed.ring += pages.ring;
        };
        // Whether an owner's pages are of a pool that still lacks some of `wanted`.
        const auto helps = [&](const Pages& pages, const Pages& wanted) {
            return (freed.main < wanted.main && pages.main != 0) ||
                   (freed.backend < wanted.backend && pages.backend != 0) ||
                   (freed.ring < wanted.ring && pages.ring != 0);
        };
        const auto lacks = [&](const Pages& wanted) {
            return freed.main < wanted.main || freed.backend < wanted.backend ||
                   freed.ring < wanted.ring;
        };
        std::uint32_t released = 0;
        while (lacks(full)) {
            std::optional<std::uint32_t> victim;
            std::pair<std::uint32_t, std::uint64_t> best{};
            Pages victim_pages{};
            for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
                const CatalogEntry& entry = catalog_[slot];
                if (entry.state != CatalogState::Catalogued || !entry.handle ||
                    private_has_active_edge(slot)) {
                    continue;
                }
                const auto pages = program.retained_device_kv_pages(*entry.handle);
                if (!helps(pages, full)) { continue; }
                const std::pair<std::uint32_t, std::uint64_t> key{expected_uses_of(entry),
                                                                  entry.id};
                if (!victim || key < best) {
                    victim         = slot;
                    best           = key;
                    victim_pages   = pages;
                }
            }
            if (victim) {
                if (!release_private_for_lease(program, *victim)) { break; }
                count(victim_pages);
                ++released;
                continue;
            }
            // No private continuation left to give: a catalog-only shared prefix, for the minimum.
            if (!lacks(minimum)) { break; }
            SharedEvictionKey shared_best{};
            for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                const SharedCatalogEntry& entry = shared_catalog_[slot];
                if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                    entry.transaction_pins != 0 || shared_active_edge_count(slot) != 0) {
                    continue;
                }
                const auto pages = program.retained_device_kv_pages(*entry.handle);
                if (!helps(pages, minimum)) { continue; }
                const SharedEvictionKey key = shared_eviction_key(entry);
                if (!victim || key < shared_best) {
                    victim         = slot;
                    shared_best    = key;
                    victim_pages   = pages;
                }
            }
            if (!victim || !release_shared_for_lease(program, *victim)) { break; }
            count(victim_pages);
            ++released;
        }
        return released;
    }

    // What is left to give a lease that still lacks the pages of `lacking` when no owner frees any
    // alone: one owner that takes part in holding them (Program::gives_way), an idle one before one
    // that a running request started from, a conversation before a shared prefix, each in the order
    // above; and where no owner does, one checkpoint of the running requests. For the caller to
    // repeat while the lease is short: a step may free nothing yet. False where nothing is left, so
    // that only running requests hold the pages.
    template <class Pages>
    bool give_way_for_lease(Program& program, SequenceHandle needing, const Pages& lacking) {
        if (!std::holds_alternative<std::monostate>(transaction_)) { return false; }
        for (const bool in_use : {false, true}) {
            std::optional<std::uint32_t> victim;
            std::pair<std::uint32_t, std::uint64_t> best{};
            for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
                const CatalogEntry& entry = catalog_[slot];
                if (entry.state != CatalogState::Catalogued || !entry.handle ||
                    private_has_active_edge(slot) != in_use ||
                    !program.gives_way(*entry.handle, lacking)) {
                    continue;
                }
                const std::pair<std::uint32_t, std::uint64_t> key{expected_uses_of(entry),
                                                                  entry.id};
                if (!victim || key < best) {
                    victim = slot;
                    best   = key;
                }
            }
            if (victim) {
                if (in_use) {
                    for (ActiveEntry& active : active_) {
                        if (active.retained_private_source &&
                            active.retained_private_source->slot == *victim) {
                            active.retained_private_source.reset();
                        }
                    }
                    program.forget_source(*catalog_[*victim].handle);
                }
                return release_private_for_lease(program, *victim);
            }
            SharedEvictionKey shared_best{};
            for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                const SharedCatalogEntry& entry = shared_catalog_[slot];
                if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                    entry.transaction_pins != 0 ||
                    (shared_active_edge_count(slot) != 0) != in_use ||
                    !program.gives_way(*entry.handle, lacking)) {
                    continue;
                }
                const SharedEvictionKey key = shared_eviction_key(entry);
                if (!victim || key < shared_best) {
                    victim      = slot;
                    shared_best = key;
                }
            }
            if (victim) {
                if (in_use) {
                    for (ActiveEntry& active : active_) {
                        std::erase_if(active.shared_sources, [&](const ActiveOwnerEdge& edge) {
                            return edge.slot == *victim;
                        });
                    }
                    program.forget_source(*shared_catalog_[*victim].handle);
                }
                return release_shared_for_lease(program, *victim);
            }
        }
        if (lacking.ring == 0 || !program.drop_running_checkpoint(needing)) { return false; }
        record_checkpoint_drops(context_stats_, 1U);
        return true;
    }

    void mark_terminal_pending(LaneId lane) {
        require_lane(lane, LogicalLaneState::Active);
        lanes_[lane.value] = LogicalLaneState::TerminalPending;
    }

    // cancelled: the request was cancelled at a boundary. The Program catalogues it at its
    // committed frontier where it can (Program::finish_cancelled) and the result is that of a
    // finished request; where it cannot, the sequence is discarded as abort does.
    [[nodiscard]] FinishResult finish(Program& program, LaneId lane, SequenceHandle sequence,
                                      bool cancelled = false) {
        if (cancelled && lanes_.at(lane.value) == LogicalLaneState::Active) {
            lanes_[lane.value] = LogicalLaneState::TerminalPending;
        }
        require_lane(lane, LogicalLaneState::TerminalPending);
        if (!std::holds_alternative<std::monostate>(transaction_) ||
            program.has_context_transaction()) {
            throw std::logic_error("terminal finish overlaps an open resource transaction");
        }
        ActiveEntry& active = active_[lane.value];
        FinishResult result =
            cancelled ? program.finish_cancelled(sequence) : program.finish(sequence);
        if (result.status != ConsumeStatus::Consumed) {
            AbortResult discarded = program.abort(sequence);
            if (discarded.status != ConsumeStatus::Consumed) {
                throw std::logic_error(
                    "Program could neither retain nor discard terminal sequence");
            }
            release_active_references(lane);
            clear_catalog_entry(catalog_.at(active.publication_slot));
            reset_active_entry(active);
            lanes_[lane.value] = LogicalLaneState::Free;

            FinishResult released;
            released.status      = ConsumeStatus::Consumed;
            released.disposition = FinishDisposition::Released;
            released.timings     = discarded.timings;
            released.speculative = std::move(discarded.speculative);
            return released;
        }
        CatalogEntry& publication = catalog_.at(active.publication_slot);
        if (!cache_enabled_ || result.disposition == FinishDisposition::Released) {
            if (result.disposition != FinishDisposition::Released || result.continuation) {
                throw std::logic_error("released finish returned a continuation");
            }
            release_active_references(lane);
            clear_catalog_entry(publication);
            reset_active_entry(active);
            lanes_[lane.value] = LogicalLaneState::Free;
            return result;
        }
        if (result.disposition != FinishDisposition::Catalogued || !result.continuation ||
            !valid_continuation_summary(result.summary) ||
            publication.state != CatalogState::ReservedForActive ||
            publication.id != active.continuation_id) {
            if (result.continuation) {
                (void)program.release_continuation(std::move(*result.continuation));
                result.continuation.reset();
            }
            throw std::logic_error("Program returned an invalid terminal continuation");
        }

        release_active_references(lane);
        publication.state = CatalogState::Catalogued;
        assign_continuation_summary(publication.summary, result.summary);
        publication.handle.emplace(std::move(*result.continuation));
        result.continuation.reset();
        publication.session   = active.session;
        publication.retention = active.retention;
        // Kept only where the session index names it: a release finds it there.
        publication.kept = active.kept && active.retention == RetentionClass::LiveSession &&
                           publication.session && active.update_session_index;
        migrate_observations(publication, result.summary, active.retention, &active.inherited);
        advance_revision(publication.revision);
        for (PrefixDemandRecord& demand : demand_window_) {
            if (demand.publication == publication.id && publication.summary.endpoint) {
                demand.answer_end = publication.summary.endpoint->shortlist_key;
            }
        }
        if (publication.session && active.update_session_index) {
            if (!publish_session(*publication.session, active.publication_slot, publication.id,
                                 publication.revision, active.publication_order)) {
                publication.session.reset();
                demote_to_private(publication);
            }
        }
        if (publication.kept) { enforce_kept_budget(); }
        reset_active_entry(active);
        lanes_[lane.value] = LogicalLaneState::Free;
        return result;
    }

    [[nodiscard]] AbortResult abort(Program& program, LaneId lane, SequenceHandle sequence) {
        if (!std::holds_alternative<std::monostate>(transaction_) ||
            program.has_context_transaction()) {
            throw std::logic_error("terminal abort overlaps an open resource transaction");
        }
        if (lanes_.at(lane.value) == LogicalLaneState::Active) {
            lanes_[lane.value] = LogicalLaneState::TerminalPending;
        }
        require_lane(lane, LogicalLaneState::TerminalPending);
        AbortResult result = program.abort(sequence);
        if (result.status != ConsumeStatus::Consumed) {
            throw std::logic_error("Program did not consume aborted sequence");
        }
        release_active_references(lane);
        clear_catalog_entry(catalog_.at(active_[lane.value].publication_slot));
        reset_active_entry(active_[lane.value]);
        lanes_[lane.value] = LogicalLaneState::Free;
        return result;
    }

    void apply_commit(std::span<const LaneId> lanes,
                      const typename ModelContract::CommitResult& result) {
        if (lanes.size() != result.row_count) {
            throw std::logic_error("commit result membership is not row aligned");
        }
        for (std::size_t row = 0; row < lanes.size(); ++row) {
            const LaneId lane = lanes[row];
            require_lane(lane, LogicalLaneState::Active);
            switch (result.rows[row].disposition) {
            case CommitDisposition::Active:
                break;
            case CommitDisposition::Finishable:
                lanes_[lane.value] = LogicalLaneState::TerminalPending;
                break;
            case CommitDisposition::CancelledReleased:
                release_cancelled_lane(lane);
                break;
            }
        }
    }

    void apply_discard(std::span<const LaneId> lanes,
                       const typename ModelContract::DiscardResult& result) {
        if (lanes.size() != result.row_count || result.status != ConsumeStatus::Consumed) {
            throw std::logic_error("pending discard did not consume its membership");
        }
        for (const LaneId lane : lanes) { release_cancelled_lane(lane); }
    }

    void release_failed_commit(std::span<const LaneId> lanes) noexcept {
        for (const LaneId lane : lanes) {
            if (lane.value < lane_count_ && active_[lane.value].occupied) {
                try {
                    release_cancelled_lane(lane);
                } catch (...) {}
            }
        }
    }

    void populate_runtime_stats(Program& program, RuntimeStats& out) const noexcept {
        out.state_moves                        = context_stats_.state_moves;
        out.state_forks                        = context_stats_.state_forks;
        out.state_restores                     = context_stats_.state_restores;
        out.state_d2h_count                    = context_stats_.state_d2h_count;
        out.state_h2d_count                    = context_stats_.state_h2d_count;
        out.state_d2d_count                    = context_stats_.state_d2d_count;
        out.state_d2h_bytes                    = context_stats_.state_d2h_bytes;
        out.state_h2d_bytes                    = context_stats_.state_h2d_bytes;
        out.state_d2d_bytes                    = context_stats_.state_d2d_bytes;
        out.state_d2h_seconds                  = context_stats_.state_d2h_seconds;
        out.state_h2d_seconds                  = context_stats_.state_h2d_seconds;
        out.state_d2d_seconds                  = context_stats_.state_d2d_seconds;
        out.main_kv_d2h_pages                  = context_stats_.main_kv_d2h_pages;
        out.main_kv_h2d_pages                  = context_stats_.main_kv_h2d_pages;
        out.main_kv_d2d_pages                  = context_stats_.main_kv_d2d_pages;
        out.main_kv_d2h_bytes                  = context_stats_.main_kv_d2h_bytes;
        out.main_kv_h2d_bytes                  = context_stats_.main_kv_h2d_bytes;
        out.main_kv_d2d_bytes                  = context_stats_.main_kv_d2d_bytes;
        out.main_kv_d2h_seconds                = context_stats_.main_kv_d2h_seconds;
        out.main_kv_h2d_seconds                = context_stats_.main_kv_h2d_seconds;
        out.main_kv_d2d_seconds                = context_stats_.main_kv_d2d_seconds;
        out.backend_kv_d2h_pages               = context_stats_.backend_kv_d2h_pages;
        out.backend_kv_h2d_pages               = context_stats_.backend_kv_h2d_pages;
        out.backend_kv_d2d_pages               = context_stats_.backend_kv_d2d_pages;
        out.backend_kv_d2h_bytes               = context_stats_.backend_kv_d2h_bytes;
        out.backend_kv_h2d_bytes               = context_stats_.backend_kv_h2d_bytes;
        out.backend_kv_d2d_bytes               = context_stats_.backend_kv_d2d_bytes;
        out.backend_kv_d2h_seconds             = context_stats_.backend_kv_d2h_seconds;
        out.backend_kv_h2d_seconds             = context_stats_.backend_kv_h2d_seconds;
        out.backend_kv_d2d_seconds             = context_stats_.backend_kv_d2d_seconds;
        out.pressure_spill_pages               = context_stats_.pressure_spill_pages;
        out.partial_tail_cow_pages             = context_stats_.partial_tail_cow_pages;
        out.pressure_private_owners_degraded   = context_stats_.pressure_private_owners_degraded;
        out.pressure_private_owners_evicted    = context_stats_.pressure_private_owners_evicted;
        out.pressure_shared_owners_degraded    = context_stats_.pressure_shared_owners_degraded;
        out.pressure_shared_owners_evicted     = context_stats_.pressure_shared_owners_evicted;
        out.pressure_checkpoints_dropped       = context_stats_.pressure_checkpoints_dropped;
        out.pressure_searches                  = context_stats_.pressure_searches;
        out.pressure_search_budget_exhaustions = context_stats_.pressure_search_budget_exhaustions;
        out.pressure_maximal_fallback_selections =
            context_stats_.pressure_maximal_fallback_selections;
        out.historical_fork_hits            = context_stats_.historical_fork_hits;
        out.truncated_source_aborts         = context_stats_.truncated_source_aborts;
        out.actual_context_transfer_seconds = context_stats_.actual_context_transfer_seconds;

        // The expert offload cache's counters, where the program has a model that keeps them.
        if constexpr (requires { program.report_expert_cache(out); }) {
            program.report_expert_cache(out);
        }
        if constexpr (requires { program.report_weight_walk(out); }) {
            program.report_weight_walk(out);
        }
        if constexpr (requires { program.report_copies_ahead(out); }) {
            program.report_copies_ahead(out);
        }
        const auto usage                     = program.physical_usage();
        out.device_state_occupied_slots      = usage.device_state_slots;
        out.host_state_occupied_slots        = usage.host_state_slots;
        out.device_main_kv_occupied_pages    = usage.device_main_kv_pages;
        out.device_backend_kv_occupied_pages = usage.device_backend_kv_pages;
        out.host_kv_occupied_bytes           = usage.host_kv_bytes;
        std::uint64_t shared_references      = 0;
        for (std::uint32_t lane = 0; lane < lane_count_; ++lane) {
            if (active_[lane].occupied) {
                shared_references += active_[lane].shared_sources.size();
            }
        }
        out.shared_active_references = shared_references > std::numeric_limits<std::uint32_t>::max()
                                           ? std::numeric_limits<std::uint32_t>::max()
                                           : static_cast<std::uint32_t>(shared_references);
    }

    [[nodiscard]] CatalogState catalog_state(std::uint32_t slot) const noexcept {
        return slot < catalog_count_ ? catalog_[slot].state : CatalogState::Vacant;
    }

    [[nodiscard]] RetentionClass catalog_retention(std::uint32_t slot) const noexcept {
        return slot < catalog_count_ ? catalog_[slot].retention : RetentionClass::RecentPrivate;
    }

    [[nodiscard]] std::uint32_t catalog_expected_uses(std::uint32_t slot) const noexcept {
        return slot < catalog_count_ ? expected_uses_of(catalog_[slot]) : 0U;
    }

    // Where the turns of this server's conversations have begun.
    [[nodiscard]] const TurnPoints& turn_points() const noexcept { return turn_points_; }

    // The requests to come that a prefix is expected to serve, in 1/kPaceUnit.
    [[nodiscard]] std::uint64_t prefix_expected_uses(const PrefixShortlistKey& key) const {
        const Demands demands = demands_of_window();
        return uses_of(demands, demand_mask(demands, key));
    }

    [[nodiscard]] bool catalog_kept(std::uint32_t slot) const noexcept {
        return slot < catalog_count_ && catalog_[slot].kept;
    }

    [[nodiscard]] LogicalLaneState lane_state(LaneId lane) const noexcept {
        return lane.value < lane_count_ ? lanes_[lane.value] : LogicalLaneState::Free;
    }

    void clear_after_program_cleanup() noexcept {
        transaction_.template emplace<std::monostate>();
        for (CatalogEntry& entry : catalog_) {
            entry.handle.reset();
            clear_catalog_entry(entry);
        }
        for (SharedCatalogEntry& entry : shared_catalog_) {
            entry.handle.reset();
            clear_shared_entry(entry);
        }
        for (SessionIndexEntry& entry : session_index_) { entry = {}; }
        for (std::uint32_t lane = 0; lane < lane_count_; ++lane) {
            lanes_[lane] = LogicalLaneState::Free;
            reset_active_entry(active_[lane]);
        }
        demand_window_.clear();
        demand_epoch_ = 0;
    }

private:
    struct Candidate {
        std::optional<AdmissionCandidate> plan;
        bool current_session_binding = false;
        std::optional<CatalogCapability> private_source;
        std::optional<CatalogCapability> shared_source;
        std::optional<PolicyObservationKey> selected_observation;
        std::optional<PrefixShortlistKey> source_key;
        bool next_turn = false; // of the private source's conversation
    };

    struct CatalogEntry {
        CatalogState state     = CatalogState::Vacant;
        std::uint64_t id       = 0;
        std::uint64_t revision = 1;
        ContinuationSummary summary;
        std::optional<ContinuationHandle> handle;
        std::optional<CacheSessionKey> session;
        std::vector<CheckpointObservation> observations;
        RetentionClass retention = RetentionClass::RecentPrivate;
        bool kept                = false; // a router's keep, within kept_tokens_ (#338)
        ConversationPace pace;            // in continuation ids
    };

    struct SharedCatalogEntry {
        SharedCatalogState state = SharedCatalogState::Vacant;
        std::uint64_t id         = 0;
        std::uint64_t revision   = 1;
        SharedPrefixSummary summary;
        ConversationPace pace; // of the conversation that left it, at that turn
        std::optional<SharedPrefixHandle> handle;
        RetentionObservation observation{.retention_class = RetentionClass::SharedStable};
        std::uint32_t transaction_pins    = 0;
        bool explicit_credit              = false;
        std::uint64_t credit_expiry_epoch = 0;
    };

    // The order the lease releases idle shared prefixes in, least valuable first: what rebuilding
    // the prefix would cost (the lead of admission's GuidanceCost::key, estimated_total_ns), then
    // the leading hit terms of that key (selected hits, explicit credit, newest hit), then id.
    // Admission itself does not sort by this key: it hands the same fields to the pressure search
    // as owner policy and prices the whole target. It mirrors only the order of those terms.
    using SharedEvictionKey =
        std::tuple<std::uint64_t, std::uint64_t, bool, std::uint64_t, std::uint64_t>;

    [[nodiscard]] SharedEvictionKey shared_eviction_key(const SharedCatalogEntry& entry) const {
        return {cost_model_.prefill_ns(entry.summary.checkpoint.rebuild_work),
                entry.observation.selected_hit_count, entry.explicit_credit,
                entry.observation.last_hit_epoch, entry.id};
    }

    enum class SessionIndexState : std::uint8_t {
        Empty,
        Occupied,
        Deleted,
    };

    struct SessionIndexEntry {
        SessionIndexState state = SessionIndexState::Empty;
        CacheSessionKey key;
        std::uint32_t slot              = kInvalidCatalogSlot;
        std::uint64_t owner_id          = 0;
        std::uint64_t revision          = 0;
        std::uint64_t publication_order = 0;
    };

    struct PrefixIndexEntry {
        bool occupied = false;
        bool shared   = false;
        PrefixShortlistKey key;
        std::uint32_t slot     = kInvalidCatalogSlot;
        std::uint64_t owner_id = 0;
        std::uint64_t revision = 0;
        CheckpointRef checkpoint;
    };

    struct ActiveEntry {
        bool occupied                  = false;
        std::uint32_t publication_slot = kInvalidCatalogSlot;
        std::uint64_t continuation_id  = 0;
        std::optional<CacheSessionKey> session;
        RetentionClass retention        = RetentionClass::RecentPrivate;
        bool kept                       = false;
        bool update_session_index       = true;
        std::uint64_t publication_order = 0;
        std::optional<ActiveOwnerEdge> retained_private_source;
        std::vector<ActiveOwnerEdge> shared_sources;
        // The hit history of the private checkpoint this request materialized from: the branch it
        // publishes continues that conversation, so its new checkpoints start from it.
        RetentionObservation inherited;
    };

    struct MaterializationRecord {
        LaneId destination;
        std::optional<CatalogCapability> private_source;
        PrivateSourceMode source_mode = PrivateSourceMode::ConsumeToActive;
        std::optional<CatalogCapability> shared_source;
        std::optional<EarlierTurns> earlier;
        std::uint32_t publication_slot = kInvalidCatalogSlot;
        std::vector<OwnerClaim> private_claims;
        std::vector<OwnerClaim> shared_claims;
        std::optional<PolicyObservationKey> selected_observation;
        std::optional<CacheSessionKey> session;
        RetentionClass retention        = RetentionClass::RecentPrivate;
        bool kept                       = false;
        bool update_session_index       = true;
        std::uint64_t publication_order = 0;
        MaterializationDiagnostics diagnostics;
        PrefixDemandRecord demand;
    };

    struct ActiveCaptureRecord {
        LaneId lane;
        bool publishes_private                  = false;
        bool publishes_shared                   = false;
        std::uint32_t publication_slot          = kInvalidCatalogSlot;
        std::uint64_t replacement_id            = 0;
        std::uint64_t replacement_revision      = 0;
        SharedCandidateEvidence shared_evidence = SharedCandidateEvidence::None;
        std::vector<OwnerClaim> private_claims;
        std::vector<OwnerClaim> shared_claims;
    };

    [[nodiscard]] CatalogCapability private_capability(std::uint32_t slot) const {
        const CatalogEntry& entry = catalog_.at(slot);
        return CatalogCapability{
            .owner =
                LogicalOwnerKey{
                    .kind = LogicalOwnerKind::PrivateContinuation,
                    .id   = entry.id,
                },
            .slot       = slot,
            .generation = entry.revision,
        };
    }

    [[nodiscard]] CatalogCapability shared_capability(std::uint32_t slot) const {
        const SharedCatalogEntry& entry = shared_catalog_.at(slot);
        return CatalogCapability{
            .owner =
                LogicalOwnerKey{
                    .kind = LogicalOwnerKind::SharedPrefix,
                    .id   = entry.id,
                },
            .slot       = slot,
            .generation = entry.revision,
        };
    }

    [[nodiscard]] static constexpr ActiveOwnerEdge
    active_edge(CatalogCapability capability) noexcept {
        return ActiveOwnerEdge{.owner = capability.owner, .slot = capability.slot};
    }

    [[nodiscard]] bool private_has_active_edge(std::uint32_t slot) const noexcept {
        return std::any_of(active_.begin(), active_.begin() + lane_count_,
                           [&](const ActiveEntry& active) {
                               return active.occupied && active.retained_private_source &&
                                      active.retained_private_source->slot == slot;
                           });
    }

    [[nodiscard]] std::uint32_t shared_active_edge_count(std::uint32_t slot) const noexcept {
        std::uint32_t count = 0;
        for (std::uint32_t lane = 0; lane < lane_count_; ++lane) {
            const ActiveEntry& active = active_[lane];
            if (!active.occupied) { continue; }
            count += static_cast<std::uint32_t>(
                std::count_if(active.shared_sources.begin(), active.shared_sources.end(),
                              [&](const ActiveOwnerEdge& edge) { return edge.slot == slot; }));
        }
        return count;
    }

    // Candidates the engine proposes on its own (the automatic prompt end, the leading
    // instructions), as opposed to a client's boundary or an observed repeat.
    [[nodiscard]] static bool
    engine_proposed_shared_candidate(SharedCandidateEvidence evidence) noexcept {
        return has_shared_candidate_evidence(evidence, SharedCandidateEvidence::DefaultAutomatic) ||
               has_shared_candidate_evidence(evidence, SharedCandidateEvidence::EngineStructural);
    }

    // A resident shared prefix that never paid back: no declared boundary's credit, never selected
    // for a request, and no holder. Such a slot is speculation (an engine candidate published into
    // a vacant slot) and may be taken by a new engine candidate when none is vacant. Reuse
    // domains are no evidence of use here: stateless requests of one conversation are
    // independent domains, and each turn's prompt end is a candidate of its own (#462).
    [[nodiscard]] bool shared_entry_unproven(std::uint32_t slot) const noexcept {
        const SharedCatalogEntry& entry = shared_catalog_[slot];
        return entry.state == SharedCatalogState::Catalogued && entry.handle &&
               entry.transaction_pins == 0 && shared_active_edge_count(slot) == 0 &&
               !entry.explicit_credit && entry.observation.selected_hit_count == 0;
    }

    void reset_active_entry(ActiveEntry& active) noexcept {
        active.occupied         = false;
        active.publication_slot = kInvalidCatalogSlot;
        active.continuation_id  = 0;
        active.session.reset();
        active.retention            = RetentionClass::RecentPrivate;
        active.kept                 = false;
        active.update_session_index = true;
        active.publication_order    = 0;
        active.retained_private_source.reset();
        active.shared_sources.clear();
        active.inherited = {};
    }

    [[nodiscard]] static std::size_t checked_prefix_index_capacity(std::uint32_t private_capacity,
                                                                   std::uint32_t shared_capacity,
                                                                   std::uint32_t max_long_anchors) {
        const std::size_t width = static_cast<std::size_t>(max_long_anchors) + 2U;
        if (private_capacity != 0 &&
            width >
                (std::numeric_limits<std::size_t>::max() - shared_capacity) / private_capacity) {
            throw std::overflow_error("prefix index capacity overflow");
        }
        return static_cast<std::size_t>(private_capacity) * width + shared_capacity;
    }

    [[nodiscard]] bool has_vacant_entry() const noexcept {
        return std::any_of(catalog_.begin(), catalog_.begin() + catalog_count_,
                           [](const auto& entry) { return entry.state == CatalogState::Vacant; });
    }

    static void advance_revision(std::uint64_t& revision) noexcept {
        if (++revision == 0) { ++revision; }
    }

    static void saturating_increment(std::uint64_t& value) noexcept {
        if (value != std::numeric_limits<std::uint64_t>::max()) { ++value; }
    }

    static void append_unique(std::vector<PrefixShortlistKey>& destination,
                              const PrefixShortlistKey& key) {
        if (std::find(destination.begin(), destination.end(), key) == destination.end()) {
            destination.push_back(key);
        }
    }

    [[nodiscard]] static bool demand_matches(const PrefixDemandRecord& demand,
                                             const PrefixShortlistKey& key) noexcept {
        return std::find(demand.candidate_keys.begin(), demand.candidate_keys.end(), key) !=
                   demand.candidate_keys.end() ||
               std::find(demand.exact_resident_keys.begin(), demand.exact_resident_keys.end(),
                         key) != demand.exact_resident_keys.end() ||
               (demand.selected_source_key && *demand.selected_source_key == key);
    }

    // Whether another request like it would ask for `key`, which it matches: for what it found, and
    // for the beginnings it marked (the end of a system prompt). Behind its own question only its
    // own conversation goes on.
    [[nodiscard]] static bool asks_for(const PrefixDemandRecord& demand,
                                       const PrefixShortlistKey& key) noexcept {
        return !demand.question_end || key.frontier < demand.question_end->frontier ||
               std::find(demand.exact_resident_keys.begin(), demand.exact_resident_keys.end(),
                         key) != demand.exact_resident_keys.end();
    }

    [[nodiscard]] static ReuseDomainId reuse_domain(const std::optional<CacheSessionKey>& session,
                                                    std::uint64_t publication_order) noexcept {
        if (!session) {
            return ReuseDomainId{
                .low  = publication_order,
                .high = publication_order ^ 0xD6E8FEB86659FD93ULL,
            };
        }
        std::uint64_t low  = fnv::kOffset;
        std::uint64_t high = fnv::kPrime ^ 0x9E3779B97F4A7C15ULL;
        for (const unsigned char value : session->view()) {
            low = fnv::mix(low, value);
            high ^= static_cast<std::uint64_t>(value) + 0x9E3779B97F4A7C15ULL + (high << 6U) +
                    (high >> 2U);
            high *= 0xD6E8FEB86659FD93ULL;
        }
        return ReuseDomainId{.low = low, .high = high};
    }

    // The requests to come, told by those of the window. For each conversation that began in it,
    // others that begin the same way, as many of the next 32 requests as it was of those seen: bit
    // i for record i. For each idle one that it tells of,
    // its next turns: bit 32 + i for the record of the last one, as often as they are expected.
    // They go on from the conversation's own checkpoints or, with none left, from the deepest
    // prefix of others that the last one asked for.
    struct Demands {
        std::vector<const PrefixDemandRecord*> records; // the latest one last
        const PrefixDemandRecord* planned = nullptr;    // of them, the request being planned
        PortfolioDemandMask counted       = 0;
        PortfolioDemandUses uses;
    };

    // The requests that a share of them is told by at least: as many as the pause between two
    // turns begins with (UsualPause).
    static constexpr std::size_t kFewestSeen = 8;

    [[nodiscard]] Demands demands_of_window(const PrefixDemandRecord* planned = nullptr) const {
        Demands out;
        out.planned = planned;
        out.records.reserve(kDemandWindowCapacity);
        const bool full = demand_window_.size() == kDemandWindowCapacity;
        for (std::size_t index = planned != nullptr && full ? 1U : 0U;
             index < demand_window_.size(); ++index) {
            out.records.push_back(&demand_window_[index]);
        }
        if (planned != nullptr) { out.records.push_back(planned); }
        // The next turns are expected over 32 requests. Where fewer have been seen a conversation
        // that began counts for that many too, or a young server's system prompt gives way to the
        // ends of chats nobody comes back to (DECISIONS 528).
        const std::uint32_t begins_alike =
            static_cast<std::uint32_t>(std::uint64_t{kDemandWindowCapacity} * kPaceUnit /
                                       std::max(out.records.size(), kFewestSeen));
        for (std::size_t index = 0; index < out.records.size(); ++index) {
            const PrefixDemandRecord& demand = *out.records[index];
            if (demand.begins || &demand == planned) {
                out.counted |= begin_bit(index);
                out.uses.of[index] = begins_alike;
            }
            const bool goes_on =
                &demand == planned || is_running(demand.publication) ||
                std::any_of(out.records.begin() + static_cast<std::ptrdiff_t>(index + 1U),
                            out.records.end(), [&](const PrefixDemandRecord* later) {
                                return later->pace.first == demand.pace.first;
                            });
            if (goes_on) { continue; }
            out.counted |= next_turns_bit(index);
            out.uses.of[kDemandWindowCapacity + index] =
                expected_uses(demand.retention, demand.pace, next_continuation_id_, usual_pace_);
        }
        return out;
    }

    [[nodiscard]] static PortfolioDemandMask begin_bit(std::size_t record) noexcept {
        return PortfolioDemandMask{1} << record;
    }

    [[nodiscard]] static PortfolioDemandMask next_turns_bit(std::size_t record) noexcept {
        return PortfolioDemandMask{1} << (kDemandWindowCapacity + record);
    }

    [[nodiscard]] bool is_running(std::uint64_t publication) const noexcept {
        return std::any_of(active_.begin(), active_.begin() + lane_count_,
                           [&](const ActiveEntry& active) {
                               return active.occupied && active.continuation_id == publication;
                           });
    }

    // A conversation without the end of its answer has one state, the end of its question, and the
    // prefix that the same request left there has the same: the number of that request for both. 0:
    // the state is its own.
    [[nodiscard]] static std::uint64_t shares_state_with(const CatalogEntry& entry) noexcept {
        return entry.summary.rewrite && !entry.summary.endpoint ? entry.id : 0U;
    }

    [[nodiscard]] std::uint64_t shares_state_with(const SharedCatalogEntry& entry) const noexcept {
        for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
            const CatalogEntry& other = catalog_[slot];
            if (other.state == CatalogState::Catalogued && other.id == entry.pace.latest &&
                shares_state_with(other) != 0 &&
                other.summary.rewrite->ref.frontier == entry.summary.checkpoint.ref.frontier) {
                return other.id;
            }
        }
        return 0;
    }

    [[nodiscard]] static bool asked_by_two(const Demands& demands,
                                           const PrefixShortlistKey& key) noexcept {
        const PrefixDemandRecord* first = nullptr;
        return std::any_of(demands.records.begin(), demands.records.end(),
                           [&](const PrefixDemandRecord* demand) {
                               if (!demand_matches(*demand, key)) { return false; }
                               if (first == nullptr) { first = demand; }
                               return demand->pace.first != first->pace.first;
                           });
    }

    // Those that `key` serves. What two conversations have asked for word for word is a shared
    // beginning, behind their question too.
    [[nodiscard]] static PortfolioDemandMask demand_mask(const Demands& demands,
                                                         const PrefixShortlistKey& key) noexcept {
        PortfolioDemandMask matched = 0, asked = 0;
        for (std::size_t index = 0; index < demands.records.size(); ++index) {
            const PrefixDemandRecord& demand = *demands.records[index];
            if (!demand_matches(demand, key)) { continue; }
            const PortfolioDemandMask bits = begin_bit(index) | next_turns_bit(index);
            matched |= bits;
            if (&demand == demands.planned || asks_for(demand, key)) { asked |= bits; }
        }
        return (asked_by_two(demands, key) ? matched : asked) & demands.counted;
    }

    [[nodiscard]] static std::uint64_t uses_of(const Demands& demands,
                                               PortfolioDemandMask mask) noexcept {
        std::uint64_t uses = 0;
        for (; mask != 0; mask &= mask - 1U) {
            uses += demands.uses.of[static_cast<std::size_t>(std::countr_zero(mask))];
        }
        return uses;
    }

    // What it costs to give up an owner's state, beside the requests expected to ask for it. Nobody
    // is expected at the ends of a chat's old turns nor at a branch it has left, and priced at
    // nothing the newest went, or all of them, to save one copy to Host: the oldest is there by
    // then, the newest still on the Device. A question a few turns back that was put in other words
    // was read from far below it. So the one that is missed least costs nothing, and every other
    // more than that copy, the one missed most the most, and the tokens expected to be read again
    // without it: what a system prompt holds may be worth many copies.
    struct GivingUp {
        std::vector<std::uint64_t> private_ns, shared_ns; // by slot
    };

    [[nodiscard]] GivingUp giving_up(const Program& program, const Demands& demands) const {
        struct Owner {
            std::uint64_t born;
            ConversationPace pace;
            bool is_private;
            std::uint32_t slot;
            // The state of a conversation that may come back, or a prefix that several have asked
            // for: these come after all others. Who has been silent for long has the oldest state
            // here, and so has a system prompt.
            bool lasting;
            std::uint64_t end = 0; // the tokens of its state
            std::uint64_t frontier =
                0; // the same, 0: no beginning of the chat's last prompt, but left
            double missed          = 0;
            double read            = 0; // the tokens expected to be read again without it
        };

        std::vector<Owner> owners;
        const auto last_prompt = [&](std::uint64_t chat) {
            const PrefixDemandRecord* last = nullptr;
            for (const PrefixDemandRecord* demand : demands.records) {
                if (demand->pace.first == chat &&
                    (last == nullptr || demand->pace.latest > last->pace.latest)) {
                    last = demand;
                }
            }
            return last;
        };
        const auto reaches = [&](const Owner& owner, const auto& checkpoint) -> std::uint64_t {
            const PrefixDemandRecord* last = last_prompt(owner.pace.first);
            return last == nullptr || owner.born >= last->pace.latest ||
                           demand_matches(*last, checkpoint.shortlist_key)
                       ? checkpoint.ref.frontier
                       : 0U;
        };
        for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
            const CatalogEntry& entry = catalog_[slot];
            if (entry.state != CatalogState::Catalogued) { continue; }
            Owner owner{.born       = entry.id,
                        .pace       = entry.pace,
                        .is_private = true,
                        .slot       = slot,
                        .lasting    = entry.retention != RetentionClass::Disposable};
            for (const auto* checkpoint : {&entry.summary.rewrite, &entry.summary.endpoint}) {
                if (*checkpoint) {
                    owner.end = std::max<std::uint64_t>(owner.end, (*checkpoint)->ref.frontier);
                    owner.frontier = std::max(owner.frontier, reaches(owner, **checkpoint));
                }
            }
            owners.push_back(owner);
        }
        for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
            const SharedCatalogEntry& entry = shared_catalog_[slot];
            if (entry.state != SharedCatalogState::Catalogued) { continue; }
            const auto& checkpoint = entry.summary.checkpoint;
            Owner owner{.born       = entry.pace.latest,
                        .pace       = entry.pace,
                        .is_private = false,
                        .slot       = slot,
                        .lasting    = asked_by_two(demands, checkpoint.shortlist_key)};
            owner.end      = checkpoint.ref.frontier;
            owner.frontier = reaches(owner, checkpoint);
            owners.push_back(owner);
        }
        // The tokens of a chat that are read again without a state, down to the one below it, by
        // how likely an earlier question between it and the one above is put in other words: one
        // twice as far back half as often, so the states a chat keeps lie further apart the older
        // they are. And by the turns that the chat is expected to have.
        std::sort(owners.begin(), owners.end(), [](const Owner& a, const Owner& b) {
            return std::tie(a.pace.first, a.frontier, a.born) <
                   std::tie(b.pace.first, b.frontier, b.born);
        });
        const double edit_share = turn_points_.edit.value() / (1.0 * kPaceUnit) / kPaceUnit;
        for (auto next = owners.begin(); next != owners.end();) {
            const std::uint64_t chat = next->pace.first;
            const auto end           = std::find_if(
                next, owners.end(), [&](const Owner& owner) { return owner.pace.first != chat; });
            ConversationPace pace;
            for (auto owner = next; owner != end; ++owner) {
                if (owner->pace.latest >= pace.latest) { pace = owner->pace; }
            }
            // One turn's tokens. The turns that the chat has had are more than its prompt holds,
            // once questions were asked in other words.
            const PrefixDemandRecord* last = last_prompt(chat);
            // Up to the question in hand, which has no state yet: the one below it is the first
            // that an edit of it goes on from.
            const auto length = static_cast<double>(std::max<std::uint64_t>(
                std::prev(end)->frontier,
                last != nullptr && last->question_end ? last->question_end->frontier : 0U));
            const double turn =
                last != nullptr && last->question_end && last->question_before
                    ? std::max(1.0, static_cast<double>(last->question_end->frontier) -
                                        static_cast<double>(last->question_before->frontier))
                    : std::max(1.0, length / (pace.returns + 1.0));
            const auto before = [&](std::uint64_t frontier) { // the share of the edits up to there
                return turn / (length - static_cast<double>(frontier) + turn);
            };
            const double to_come = expected_turns(RetentionClass::RecentPrivate, pace,
                                                  next_continuation_id_, usual_pace_);
            // What the chat has left is not missed, unless others have asked for it. But the turn
            // before its last prompt may be the one it goes on from, after a question aside.
            const std::uint64_t last_number = last != nullptr ? last->pace.latest : pace.latest;
            std::uint64_t before_last       = 0;
            for (auto owner = next; owner != end; ++owner) {
                if (owner->born < last_number) { before_last = std::max(before_last, owner->born); }
            }
            const auto kept =
                std::find_if(next, end, [](const Owner& owner) { return owner.frontier != 0; });
            for (; next != kept; ++next) {
                next->lasting = next->born == before_last || (next->lasting && !next->is_private);
                if (next->born != before_last) { continue; }
                // If the chat goes back there, all that the two branches do not share is read
                // again.
                std::uint64_t common = 0;
                for (auto owner = kept; owner != end; ++owner) {
                    if (owner->born < next->born && owner->frontier < next->end) {
                        common = owner->frontier;
                    }
                }
                next->missed = turn * to_come;
                next->read   = static_cast<double>(next->end - common) *
                             std::min(1.0, to_come / kPaceUnit) * turn_points_.back.value() /
                             kPaceUnit;
            }
            // An edit before its first state goes on from what it begins with like other chats.
            Owner* common = nullptr;
            if (last != nullptr && next != end) {
                for (Owner& owner : owners) {
                    if (owner.lasting && !owner.is_private && owner.frontier < next->frontier &&
                        demand_matches(
                            *last, shared_catalog_[owner.slot].summary.checkpoint.shortlist_key)) {
                        if (common == nullptr || owner.frontier > common->frontier) {
                            common = &owner;
                        }
                    }
                }
            }
            std::uint64_t below = 0;
            if (common != nullptr) {
                below = common->frontier;
                const double read = before(next->frontier) * static_cast<double>(below) * to_come;
                common->missed += read;
                common->read += read * edit_share;
            }
            for (; next != end; ++next) {
                const auto above = std::next(next);
                const double again = static_cast<double>(next->frontier - below) * to_come;
                const double share =
                    (above == end ? 1.0 : before(above->frontier)) - before(next->frontier);
                next->read += share * again * edit_share;
                next->missed += (share + (above == end ? 1.0 : 0.0)) * again;
                below = next->frontier;
            }
        }
        std::sort(owners.begin(), owners.end(), [](const Owner& a, const Owner& b) {
            return std::tie(a.lasting, a.missed, a.born, a.is_private) <
                   std::tie(b.lasting, b.missed, b.born, b.is_private);
        });
        const std::uint64_t copy_ns = cost_model_.transfer_ns(
            ContextTransferDirection::DeviceToHost, program.state_copy_work());
        const double token_ns =
            static_cast<double>(cost_model_.prefill_ns(PrefillWork{.tokens = 1024})) / 1024.0;
        GivingUp out{.private_ns = std::vector<std::uint64_t>(catalog_count_, 0U),
                     .shared_ns  = std::vector<std::uint64_t>(shared_catalog_count_, 0U)};
        double read = 0; // no state costs less than one that is missed less
        for (std::size_t place = 1; place < owners.size(); ++place) {
            const Owner& owner = owners[place];
            read               = std::max(read, owner.read);
            (owner.is_private ? out.private_ns : out.shared_ns)[owner.slot] =
                copy_ns + copy_ns * place / owners.size() +
                static_cast<std::uint64_t>(read * token_ns);
        }
        return out;
    }

    // What a shared prefix saves the requests that are expected to ask for it.
    [[nodiscard]] std::uint64_t shared_worth_ns(const Demands& demands,
                                                const SharedCatalogEntry& entry) const {
        const auto& checkpoint = entry.summary.checkpoint;
        const std::uint64_t uses =
            uses_of(demands, demand_mask(demands, checkpoint.shortlist_key)) +
            (entry.explicit_credit ? kPaceUnit : 0U);
        std::uint64_t worth = 0;
        bool saturated      = false;
        portfolio_add_uses(worth, cost_model_.prefill_ns(checkpoint.rebuild_work),
                           static_cast<std::uint32_t>(uses), saturated);
        return worth;
    }

    // Those that the entry's own checkpoints serve: the next turns of its conversation.
    [[nodiscard]] static PortfolioDemandMask own_demand(const Demands& demands,
                                                        const CatalogEntry& entry) noexcept {
        for (std::size_t index = 0; index < demands.records.size(); ++index) {
            if (demands.records[index]->publication == entry.pace.latest) {
                return next_turns_bit(index) & demands.counted;
            }
        }
        return 0;
    }

    // The request of that publication itself.
    [[nodiscard]] static PortfolioDemandMask request_demand(const Demands& demands,
                                                            std::uint64_t publication) noexcept {
        for (std::size_t index = 0; index < demands.records.size(); ++index) {
            if (demands.records[index]->publication == publication) { return begin_bit(index); }
        }
        return 0;
    }

    [[nodiscard]] std::size_t matching_reuse_domains(const PrefixShortlistKey& key) const noexcept {
        std::array<ReuseDomainId, kDemandWindowCapacity> domains{};
        std::size_t count = 0;
        for (const PrefixDemandRecord& demand : demand_window_) {
            if (!demand_matches(demand, key) ||
                std::find(domains.begin(), domains.begin() + static_cast<std::ptrdiff_t>(count),
                          demand.domain) != domains.begin() + static_cast<std::ptrdiff_t>(count)) {
                continue;
            }
            domains[count++] = demand.domain;
        }
        return count;
    }

    [[nodiscard]] std::size_t
    matching_reuse_domains(const PrefixShortlistKey& key,
                           const PrefixDemandRecord& provisional) const noexcept {
        std::array<ReuseDomainId, kDemandWindowCapacity> domains{};
        std::size_t count       = 0;
        const std::size_t begin = demand_window_.size() == kDemandWindowCapacity ? 1U : 0U;
        const auto append       = [&](const PrefixDemandRecord& demand) {
            if (!demand_matches(demand, key) ||
                std::find(domains.begin(), domains.begin() + static_cast<std::ptrdiff_t>(count),
                                demand.domain) != domains.begin() + static_cast<std::ptrdiff_t>(count)) {
                return;
            }
            domains[count++] = demand.domain;
        };
        for (std::size_t index = begin; index < demand_window_.size(); ++index) {
            append(demand_window_[index]);
        }
        append(provisional);
        return count;
    }

    // At the next admission. A session a router keeps is not late, however long it is silent: the
    // router's clock says when it is (release_kept_session).
    [[nodiscard]] std::uint32_t expected_uses_of(const CatalogEntry& entry) const noexcept {
        return expected_uses(entry.retention, entry.pace, next_request(entry), usual_pace_);
    }

    // What the states of an idle conversation are weighed with where the running one's asks for a
    // place. That one's is a turn longer than it was, and so will the idle one's be after its next
    // turn: it counts as long as it is then, if that turn adds what the last one did. Weighed as
    // they are, each new state was the longest among conversations of a length that take turns, and
    // took the place of the one whose turn was next.
    [[nodiscard]] std::uint32_t uses_beside_running(const CatalogEntry& entry) const noexcept {
        const PrefixDemandRecord *last = nullptr, *before = nullptr;
        for (const PrefixDemandRecord& demand : demand_window_) {
            if (demand.pace.first == entry.pace.first && demand.pace.latest <= entry.pace.latest &&
                demand.question_end) {
                before = last;
                last   = &demand;
            }
        }
        const std::uint32_t uses = expected_uses_of(entry);
        if (before == nullptr) { return uses; }
        const std::uint64_t from = before->question_end->frontier,
                            to   = last->question_end->frontier;
        return to <= from ? uses
                          : static_cast<std::uint32_t>(
                                std::min<std::uint64_t>(uses + uses * (to - from) / to,
                                                        std::numeric_limits<std::uint32_t>::max()));
    }

    [[nodiscard]] std::uint32_t expected_turns_of(const CatalogEntry& entry) const noexcept {
        return expected_turns(entry.retention, entry.pace, next_request(entry), usual_pace_);
    }

    [[nodiscard]] std::uint64_t next_request(const CatalogEntry& entry) const noexcept {
        return entry.kept ? entry.pace.latest + 1U : next_continuation_id_;
    }

    // Of the branch a conversation leaves: the turns to come are the new branch's, and a return to
    // this one would be its first.
    [[nodiscard]] static ConversationPace left_branch_pace(const ConversationPace& pace) noexcept {
        return {.first = pace.latest, .latest = pace.latest};
    }

    [[nodiscard]] static RetentionClass left_retention(const CatalogEntry& entry) noexcept {
        return entry.session ? RetentionClass::RecentPrivate : RetentionClass::Disposable;
    }

    // The conversation whose next turn the request is, whatever state it goes on from and even if
    // none is left: its session's, or the one with a question that the prompt begins with: its last
    // one, or an earlier one when the prompt asks a later one in other words.
    [[nodiscard]] std::optional<EarlierTurns>
    earlier_turns_of(const RequestBasePlan& base, const PrefixDemandRecord& request) const {
        const auto& cache = base.context_cache();
        if (cache.session_key && !cache.update_session_index) { return std::nullopt; }
        const PrefixDemandRecord* asked = nullptr; // its last question that the window tells of
        std::optional<PrefixShortlistKey> question;
        for (const PrefixDemandRecord& demand : demand_window_) {
            if (demand.session != request.session ||
                (request.session && demand.domain != request.domain)) {
                continue;
            }
            for (const auto* end : {&demand.question_before, &demand.question_end}) {
                if (begins_with(base, *end) &&
                    (!question || (*end)->frontier >= question->frontier)) {
                    asked    = &demand;
                    question = *end;
                }
            }
        }
        const CatalogEntry* found = nullptr;
        EarlierTurns out;
        for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
            const CatalogEntry& entry = catalog_[slot];
            if (entry.state != CatalogState::Catalogued || !entry.handle ||
                entry.session != cache.session_key ||
                (!entry.session && (asked == nullptr || entry.pace.first != asked->pace.first)) ||
                (found != nullptr && entry.pace.latest < found->pace.latest)) {
                continue;
            }
            found     = &entry;
            out.pace  = entry.pace;
            out.entry = private_capability(slot);
        }
        if (found == nullptr) {
            if (asked == nullptr) { return std::nullopt; }
            out.pace = asked->pace;
        }
        out.asked = asked != nullptr && asked->pace.first == out.pace.first;
        if (out.asked) {
            out.question_before =
                question == request.question_end ? asked->question_before : question;
        }
        for (const PrefixDemandRecord& demand : demand_window_) {
            if (demand.pace.first == out.pace.first && demand.pace.latest > out.pace.latest) {
                out.pace = demand.pace;
            }
        }
        tell_where_it_begins(out, base);
        return out;
    }

    [[nodiscard]] static bool begins_with(const RequestBasePlan& base,
                                          const std::optional<PrefixShortlistKey>& key) {
        return key && base.prefix_shortlist_key(key->frontier) == key;
    }

    // Whether the request asks a question of the conversation in other words: it begins with an
    // earlier one, but not with the last. And if not, whether it begins with the last answer as it
    // was generated. And if its last question had been put in other words itself, whether it goes
    // back to where the conversation stood before. None when the window does not tell.
    void tell_where_it_begins(EarlierTurns& conversation, const RequestBasePlan& base) const {
        const PrefixDemandRecord* last        = nullptr;
        const PrefixDemandRecord* before_last = nullptr;
        bool earlier                          = false;
        for (const PrefixDemandRecord& demand : demand_window_) {
            if (demand.pace.first != conversation.pace.first) { continue; }
            if (demand.publication == conversation.pace.latest) {
                last = &demand;
            } else {
                earlier = earlier || begins_with(base, demand.question_end);
                if (before_last == nullptr || demand.publication > before_last->publication) {
                    before_last = &demand;
                }
            }
        }
        if (last == nullptr || !last->question_end) { return; }
        if (begins_with(base, last->question_end)) {
            conversation.edit = false;
            if (last->answer_end) { conversation.answered = begins_with(base, last->answer_end); }
        } else if (earlier) {
            conversation.edit = true;
        }
        if (before_last != nullptr && before_last->question_end &&
            last->question_before != before_last->question_end) {
            conversation.back = !begins_with(base, last->question_end) &&
                                begins_with(base, before_last->question_end);
        }
    }

    // Of the uses expected of a conversation, those that go on from `checkpoint`: with all its
    // points there, the next turn goes on from the last question's end or the last answer's, and
    // an edited question from the anchor before it.
    [[nodiscard]] std::uint32_t use_share_of(const ContinuationSummary& summary,
                                             CheckpointRef checkpoint) const noexcept {
        if (checkpoint.kind == CheckpointKind::SessionEndpoint) {
            return turn_points_.answer_end.value();
        }
        return turn_points_.edits(later_points(summary, checkpoint));
    }

    // Its points after `checkpoint`, the answer's end aside.
    [[nodiscard]] static std::uint32_t later_points(const ContinuationSummary& summary,
                                                    CheckpointRef checkpoint) noexcept {
        const auto later = [&](const auto& other) {
            return other.ref.frontier > checkpoint.frontier ? 1U : 0U;
        };
        std::uint32_t count = summary.rewrite ? later(*summary.rewrite) : 0U;
        for (const auto& anchor : summary.long_anchors) { count += later(anchor); }
        return count;
    }

    // What a turn tells about the turns to come, whatever state it goes on from.
    void observe_turn(const EarlierTurns& earlier) noexcept {
        if (earlier.edit) { turn_points_.edit.observe(*earlier.edit); }
        if (earlier.answered) { turn_points_.answer_end.observe(*earlier.answered); }
        if (earlier.back) { turn_points_.back.observe(*earlier.back); }
    }

    [[nodiscard]] std::uint32_t capture_use_share(const CaptureAssessment& capture) const noexcept {
        return turn_points_.edits(capture.last_of_prompt ? 0U : 1U);
    }

    // Of a prefill of the entry's prompt, what the resident shared prefixes at its marked
    // beginnings save, whatever becomes of its own checkpoints.
    [[nodiscard]] std::uint64_t shared_beginning_ns(const CatalogEntry& entry) const {
        std::uint64_t saved = 0;
        for (const PrefixDemandRecord& demand : demand_window_) {
            if (demand.publication != entry.pace.latest || !demand.question_end) { continue; }
            for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                const SharedCatalogEntry& shared = shared_catalog_[slot];
                if (shared.state != SharedCatalogState::Catalogued || !shared.handle) { continue; }
                const auto& checkpoint = shared.summary.checkpoint;
                if (checkpoint.ref.frontier < demand.question_end->frontier &&
                    std::find(demand.candidate_keys.begin(), demand.candidate_keys.end(),
                              checkpoint.shortlist_key) != demand.candidate_keys.end()) {
                    saved = std::max(saved, cost_model_.prefill_ns(checkpoint.rebuild_work));
                }
            }
        }
        return saved;
    }

    // What a turn that goes on from the capture's place computes up to there without it: from the
    // last of the conversation's anchors below it, or from a shared beginning.
    [[nodiscard]] std::uint64_t recompute_ns(const CaptureAssessment& capture,
                                             const CatalogEntry& conversation,
                                             const std::optional<CheckpointRef>& replaced) const {
        const std::uint64_t rebuild = cost_model_.prefill_ns(capture.protected_rebuild_work);
        std::uint64_t kept          = shared_beginning_ns(conversation);
        for (const auto& anchor : capture.own_anchors) {
            if (anchor.ref != replaced) {
                kept = std::max(kept, cost_model_.prefill_ns(anchor.rebuild_work));
            }
        }
        return rebuild - std::min(rebuild, kept);
    }

    struct OwnReplacement {
        CheckpointRef anchor;
        std::uint64_t net_gain = 0;
    };

    // The trades of a private capture for one of the conversation's own anchors, the best first:
    // what the turns expected save by the capture (`captured_ns`: what going on from it costs) less
    // what the edits expected lose by the anchor, which then begin at the anchor before it.
    [[nodiscard]] std::vector<OwnReplacement> own_replacements(const CaptureAssessment& capture,
                                                               const CatalogEntry& conversation,
                                                               std::uint32_t uses,
                                                               std::uint64_t captured_ns) const {
        const auto expected = [&](std::uint64_t saving, std::uint32_t share) {
            std::uint64_t value = 0;
            bool saturated      = false;
            portfolio_add_uses(value, portfolio_share(saving, share), uses, saturated);
            return value;
        };
        const std::uint64_t gain = expected(
            portfolio_saving(recompute_ns(capture, conversation, std::nullopt), captured_ns),
            capture_use_share(capture));
        std::vector<OwnReplacement> trades;
        std::uint64_t before = shared_beginning_ns(conversation);
        auto later           = static_cast<std::uint32_t>(capture.own_anchors.size()) +
                     (capture.last_of_prompt ? 0U : 1U);
        for (const auto& anchor : capture.own_anchors) {
            const std::uint64_t rebuild = cost_model_.prefill_ns(anchor.rebuild_work);
            const std::uint64_t loss =
                expected(portfolio_saving(rebuild, before), turn_points_.edits(later--));
            before = std::max(before, rebuild);
            if (gain > loss) { trades.push_back({.anchor = anchor.ref, .net_gain = gain - loss}); }
        }
        std::stable_sort(trades.begin(), trades.end(),
                         [](const OwnReplacement& lhs, const OwnReplacement& rhs) {
                             return lhs.net_gain > rhs.net_gain;
                         });
        return trades;
    }

    void require_lane(LaneId lane, LogicalLaneState expected) const {
        if (lane.value >= lane_count_ || lanes_[lane.value] != expected ||
            ((expected == LogicalLaneState::Active ||
              expected == LogicalLaneState::TerminalPending) &&
             !active_[lane.value].occupied)) {
            throw std::logic_error("logical lane is not in the required state");
        }
    }

    [[nodiscard]] bool valid_checkpoint_summary(const auto& checkpoint,
                                                CheckpointScope scope) const noexcept {
        return checkpoint.ref.frontier != 0 && checkpoint.ref.ordinal == 0 &&
               checkpoint.scope == scope &&
               checkpoint.shortlist_key.frontier == checkpoint.ref.frontier &&
               checkpoint.required_kv.main_pages != 0 && checkpoint.rebuild_work.tokens != 0;
    }

    [[nodiscard]] bool
    valid_continuation_summary(const ContinuationSummary& summary) const noexcept {
        if ((!summary.endpoint && !summary.rewrite && summary.long_anchors.empty()) ||
            summary.long_anchors.size() > max_long_anchors_) {
            return false;
        }
        if (summary.endpoint &&
            (summary.endpoint->ref.kind != CheckpointKind::SessionEndpoint ||
             !valid_checkpoint_summary(*summary.endpoint, CheckpointScope::Private))) {
            return false;
        }
        if (summary.rewrite &&
            (summary.rewrite->ref.kind == CheckpointKind::SessionEndpoint ||
             summary.rewrite->ref.kind == CheckpointKind::SharedStablePrefix ||
             summary.rewrite->ref.kind == CheckpointKind::LongAnchor ||
             !valid_checkpoint_summary(*summary.rewrite, CheckpointScope::Private))) {
            return false;
        }
        for (std::size_t index = 0; index < summary.long_anchors.size(); ++index) {
            const auto& anchor = summary.long_anchors[index];
            if (anchor.ref.kind != CheckpointKind::LongAnchor || anchor.ref.ordinal == 0 ||
                anchor.ref.ordinal > max_long_anchors_ || anchor.ref.frontier == 0 ||
                anchor.scope != CheckpointScope::Private ||
                anchor.shortlist_key.frontier != anchor.ref.frontier ||
                anchor.required_kv.main_pages == 0 || anchor.rebuild_work.tokens == 0) {
                return false;
            }
            for (std::size_t previous = 0; previous < index; ++previous) {
                if (summary.long_anchors[previous].ref.ordinal == anchor.ref.ordinal) {
                    return false;
                }
            }
        }
        return true;
    }

    [[nodiscard]] static bool
    valid_shared_prefix_summary(const SharedPrefixSummary& summary) noexcept {
        const auto& checkpoint = summary.checkpoint;
        return checkpoint.ref.kind == CheckpointKind::SharedStablePrefix &&
               checkpoint.ref.frontier != 0 && checkpoint.ref.ordinal == 0 &&
               checkpoint.scope == CheckpointScope::Shared &&
               checkpoint.shortlist_key.frontier == checkpoint.ref.frontier &&
               checkpoint.required_kv.main_pages != 0 && checkpoint.rebuild_work.tokens != 0;
    }

    static void assign_continuation_summary(ContinuationSummary& destination,
                                            const ContinuationSummary& source) noexcept {
        if (source.long_anchors.size() > destination.long_anchors.capacity()) { std::terminate(); }
        destination.endpoint          = source.endpoint;
        destination.rewrite           = source.rewrite;
        destination.active_references = 0;
        destination.long_anchors.clear();
        for (const auto& anchor : source.long_anchors) {
            destination.long_anchors.push_back(anchor);
        }
    }

    static RetentionObservation* find_observation(std::vector<CheckpointObservation>& observations,
                                                  CheckpointRef checkpoint) noexcept {
        const auto found = std::find_if(
            observations.begin(), observations.end(),
            [&](const CheckpointObservation& value) { return value.checkpoint == checkpoint; });
        return found == observations.end() ? nullptr : &found->observation;
    }

    static const RetentionObservation*
    find_observation(const std::vector<CheckpointObservation>& observations,
                     CheckpointRef checkpoint) noexcept {
        const auto found = std::find_if(
            observations.begin(), observations.end(),
            [&](const CheckpointObservation& value) { return value.checkpoint == checkpoint; });
        return found == observations.end() ? nullptr : &found->observation;
    }

    void migrate_observations(CatalogEntry& entry, const ContinuationSummary& summary,
                              RetentionClass retention,
                              const RetentionObservation* inherited = nullptr) noexcept {
        observation_scratch_.clear();
        const auto append = [&](const auto& checkpoint) {
            if (observation_scratch_.size() == observation_scratch_.capacity()) {
                std::terminate();
            }
            RetentionObservation observation{.retention_class = retention};
            if (const RetentionObservation* old =
                    find_observation(entry.observations, checkpoint.ref)) {
                observation                 = *old;
                observation.retention_class = retention;
            } else if (inherited != nullptr) {
                observation.selected_hit_count = inherited->selected_hit_count;
                observation.last_hit_epoch     = inherited->last_hit_epoch;
            }
            observation_scratch_.push_back(
                CheckpointObservation{.checkpoint = checkpoint.ref, .observation = observation});
        };
        if (summary.endpoint) { append(*summary.endpoint); }
        if (summary.rewrite) { append(*summary.rewrite); }
        for (const auto& anchor : summary.long_anchors) { append(anchor); }
        entry.observations.clear();
        for (const CheckpointObservation& observation : observation_scratch_) {
            entry.observations.push_back(observation);
        }
    }

    void clear_catalog_entry(CatalogEntry& entry) noexcept {
        entry.state = CatalogState::Vacant;
        entry.id    = 0;
        entry.summary.endpoint.reset();
        entry.summary.rewrite.reset();
        entry.summary.long_anchors.clear();
        entry.summary.active_references = 0;
        entry.handle.reset();
        entry.session.reset();
        entry.observations.clear();
        entry.retention = RetentionClass::RecentPrivate;
        entry.kept      = false;
        entry.pace      = {};
        advance_revision(entry.revision);
    }

    void clear_shared_entry(SharedCatalogEntry& entry) noexcept {
        entry.state = SharedCatalogState::Vacant;
        entry.id    = 0;
        entry.handle.reset();
        entry.summary     = {};
        entry.observation = RetentionObservation{.retention_class = RetentionClass::SharedStable};
        entry.transaction_pins    = 0;
        entry.explicit_credit     = false;
        entry.credit_expiry_epoch = 0;
        advance_revision(entry.revision);
    }

    void rebuild_prefix_index() {
        for (PrefixIndexEntry& entry : prefix_index_) { entry = {}; }
        std::size_t cursor = 0;
        const auto append  = [&](bool shared, std::uint32_t slot, std::uint64_t owner_id,
                                std::uint64_t revision, const auto& checkpoint) {
            if (cursor >= prefix_index_.size()) {
                throw std::logic_error("prefix index exceeded fixed capacity");
            }
            prefix_index_[cursor++] = PrefixIndexEntry{
                 .occupied   = true,
                 .shared     = shared,
                 .key        = checkpoint.shortlist_key,
                 .slot       = slot,
                 .owner_id   = owner_id,
                 .revision   = revision,
                 .checkpoint = checkpoint.ref,
            };
        };
        for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
            const CatalogEntry& entry = catalog_[slot];
            if (entry.state != CatalogState::Catalogued || !entry.handle) { continue; }
            if (entry.summary.endpoint) {
                append(false, slot, entry.id, entry.revision, *entry.summary.endpoint);
            }
            if (entry.summary.rewrite) {
                append(false, slot, entry.id, entry.revision, *entry.summary.rewrite);
            }
            for (const auto& anchor : entry.summary.long_anchors) {
                append(false, slot, entry.id, entry.revision, anchor);
            }
        }
        for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
            const SharedCatalogEntry& entry = shared_catalog_[slot];
            if (entry.state == SharedCatalogState::Catalogued && entry.handle) {
                append(true, slot, entry.id, entry.revision, entry.summary.checkpoint);
            }
        }
    }

    [[nodiscard]] bool valid_prefix_index_entry(const PrefixIndexEntry& index) const noexcept {
        if (!index.occupied) { return false; }
        if (!index.shared) {
            if (index.slot >= catalog_count_) { return false; }
            const CatalogEntry& entry = catalog_[index.slot];
            return entry.state == CatalogState::Catalogued && entry.handle &&
                   entry.id == index.owner_id && entry.revision == index.revision;
        }
        if (index.slot >= shared_catalog_count_) { return false; }
        const SharedCatalogEntry& entry = shared_catalog_[index.slot];
        return entry.state == SharedCatalogState::Catalogued && entry.handle &&
               entry.id == index.owner_id && entry.revision == index.revision;
    }

    [[nodiscard]] std::uint64_t newest_hit_epoch(const CatalogEntry& entry) const noexcept {
        std::uint64_t epoch = 0;
        for (const CheckpointObservation& observation : entry.observations) {
            epoch = std::max(epoch, observation.observation.last_hit_epoch);
        }
        return epoch;
    }

    template <class SplitCostFn>
    [[nodiscard]] std::vector<std::uint32_t> select_materialization_shared_captures(
        Program& program, const RequestBasePlan& base, const Candidate& selected_candidate,
        const RequestPlanSummary& selected_summary, const PrefixDemandRecord& provisional_demand,
        SplitCostFn&& split_cost) const {
        struct ProjectedSharedCandidate {
            PrefixShortlistKey key;
            SharedCandidateEvidence evidence = SharedCandidateEvidence::None;
            std::uint32_t frontier           = 0;
            PortfolioDemandMask demand_mask  = 0;
            std::uint64_t rebuild_ns         = 0;
            bool pressure_capable            = false;
        };

        const Demands demands = demands_of_window(&provisional_demand);
        std::vector<ProjectedSharedCandidate> shared_candidates;
        shared_candidates.reserve(base.context_cache().opportunities.size());
        const std::uint32_t vacant_shared_slots = static_cast<std::uint32_t>(
            std::count_if(shared_catalog_.begin(), shared_catalog_.end(), [](const auto& entry) {
                return entry.state == SharedCatalogState::Vacant;
            }));
        // What an engine-proposed candidate may occupy: a vacant slot, or a resident entry nothing
        // has vouched for (capture takes it over, see reserve_active_capture). The request's own
        // shared source is not one: it gains a holder and a hit before any capture.
        const auto takeable_unproven = [&](std::uint32_t slot) {
            return shared_entry_unproven(slot) && !(selected_candidate.shared_source &&
                                                    slot == selected_candidate.shared_source->slot);
        };
        std::uint32_t surplus_shared_slots = vacant_shared_slots;
        for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
            if (takeable_unproven(slot)) { ++surplus_shared_slots; }
        }
        for (const auto& opportunity : base.context_cache().opportunities) {
            if (opportunity.kind != PromptCacheMarkerKind::SharedStablePrefix ||
                opportunity.frontier < selected_summary.reusable_prompt_tokens) {
                continue;
            }
            const std::optional<PrefixShortlistKey> key =
                base.prefix_shortlist_key(opportunity.frontier);
            if (!key) { continue; }
            const bool selected_private_base =
                opportunity.frontier == selected_summary.reusable_prompt_tokens &&
                selected_candidate.private_source && selected_candidate.source_key &&
                *selected_candidate.source_key == *key;
            const bool exact_shared_resident = std::any_of(
                prefix_index_.begin(), prefix_index_.end(), [&](const PrefixIndexEntry& entry) {
                    return entry.shared && valid_prefix_index_entry(entry) && entry.key == *key;
                });
            const bool exact_resident =
                std::find(provisional_demand.exact_resident_keys.begin(),
                          provisional_demand.exact_resident_keys.end(),
                          *key) != provisional_demand.exact_resident_keys.end();
            if (exact_shared_resident || (exact_resident && !selected_private_base)) { continue; }
            const bool declared =
                has_shared_candidate_evidence(opportunity.evidence,
                                              SharedCandidateEvidence::ExplicitBoundary) ||
                has_shared_candidate_evidence(opportunity.evidence,
                                              SharedCandidateEvidence::RequestedAutomatic);
            const bool repeated = matching_reuse_domains(*key, provisional_demand) >= 2U;
            const bool surplus_candidate =
                surplus_shared_slots != 0 && engine_proposed_shared_candidate(opportunity.evidence);
            if (!declared && !repeated && !surplus_candidate) { continue; }
            const std::optional<PrefillWork> rebuild =
                base.shared_candidate_rebuild_work(opportunity.frontier);
            if (!rebuild) {
                throw std::logic_error("prepared shared candidate has no canonical rebuild work");
            }
            shared_candidates.push_back(ProjectedSharedCandidate{
                .key              = *key,
                .evidence         = opportunity.evidence,
                .frontier         = opportunity.frontier,
                .demand_mask      = demand_mask(demands, *key),
                .rebuild_ns       = cost_model_.prefill_ns(*rebuild),
                .pressure_capable = declared || repeated,
            });
        }

        std::vector<ContextPortfolioOwnerPolicy> projected_owners;
        std::vector<ContextPortfolioCheckpointValue> projected_checkpoints;
        std::uint32_t next_projected_owner = 0;
        projected_owners.reserve(catalog_count_ + shared_catalog_count_ + shared_candidates.size());
        projected_checkpoints.reserve(prefix_index_.size() + shared_candidates.size());
        const auto append_existing = [&](PlanningOwnerId owner, const auto& handle,
                                         const auto& checkpoint, PortfolioDemandMask own = 0,
                                         std::uint32_t use_share = kPaceUnit) {
            const std::uint64_t rebuild  = cost_model_.prefill_ns(checkpoint.rebuild_work);
            const std::uint64_t recovery = price_checkpoint_recovery_work(
                cost_model_, program.checkpoint_recovery_work(handle, checkpoint.ref));
            projected_checkpoints.push_back(ContextPortfolioCheckpointValue{
                .owner                = owner,
                .demand_mask          = demand_mask(demands, checkpoint.shortlist_key) | own,
                .own_demand           = own,
                .use_share            = use_share,
                .rebuild_ns           = rebuild,
                .baseline_recovery_ns = recovery,
                .target_recovery_ns   = recovery,
            });
        };
        for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
            const CatalogEntry& entry = catalog_[slot];
            if (entry.state != CatalogState::Catalogued || !entry.handle ||
                private_has_active_edge(slot) ||
                (selected_candidate.private_source &&
                 slot == selected_candidate.private_source->slot)) {
                continue;
            }
            const PlanningOwnerId owner{.value = next_projected_owner++};
            projected_owners.push_back(ContextPortfolioOwnerPolicy{
                .owner         = owner,
                .expected_uses = uses_beside_running(entry),
            });
            const auto append_own = [&](const auto& checkpoint) {
                append_existing(owner, *entry.handle, checkpoint, own_demand(demands, entry),
                                use_share_of(entry.summary, checkpoint.ref));
            };
            if (entry.summary.endpoint) { append_own(*entry.summary.endpoint); }
            if (entry.summary.rewrite) { append_own(*entry.summary.rewrite); }
            for (const auto& checkpoint : entry.summary.long_anchors) { append_own(checkpoint); }
        }
        // The unproven entries a surplus candidate beyond the vacant slots displaces, cheapest
        // rebuild first: their checkpoints, priced lost in such a subset as capture prices its
        // direct victim.
        std::vector<std::size_t> unproven_victims;
        for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
            const SharedCatalogEntry& entry = shared_catalog_[slot];
            if (entry.state != SharedCatalogState::Catalogued || !entry.handle) { continue; }
            const PlanningOwnerId owner{.value = next_projected_owner++};
            projected_owners.push_back(ContextPortfolioOwnerPolicy{
                .owner                  = owner,
                .explicit_shared_credit = entry.explicit_credit,
            });
            if (takeable_unproven(slot)) { unproven_victims.push_back(projected_checkpoints.size()); }
            append_existing(owner, *entry.handle, entry.summary.checkpoint);
        }
        // Ranked by what losing each costs the portfolio (the fold capture prices a direct victim
        // by: its recovery, demand and overlap with the other checkpoints), not its rebuild alone.
        ContextPortfolioValue victim_value;
        const std::uint64_t kept_value =
            victim_value.fold(projected_owners, projected_checkpoints, demands.uses)
                .target_public_value;
        std::vector<std::pair<std::uint64_t, std::size_t>> victim_losses;
        victim_losses.reserve(unproven_victims.size());
        for (const std::size_t victim : unproven_victims) {
            std::vector<ContextPortfolioCheckpointValue> lost = projected_checkpoints;
            lost[victim].target_recovery_ns = lost[victim].rebuild_ns;
            const std::uint64_t value =
                victim_value.fold(projected_owners, lost, demands.uses).target_public_value;
            victim_losses.emplace_back(kept_value > value ? kept_value - value : 0U, victim);
        }
        std::sort(victim_losses.begin(), victim_losses.end());
        for (std::size_t index = 0; index < victim_losses.size(); ++index) {
            unproven_victims[index] = victim_losses[index].second;
        }

        std::vector<std::uint32_t> selected_frontiers;
        std::uint64_t selected_gain = 0;
        ContextPortfolioValue projected_value;
        if (shared_candidates.size() > 7U) {
            throw std::logic_error("prepared shared candidates exceeded the fixed subset bound");
        }
        // The longest automatic candidate (OpenAI's automatic boundary at the prompt's end, by
        // default or requested): a default one below it is the leading system/developer run, the
        // head sibling sessions share.
        std::uint32_t longest_default = 0;
        for (const ProjectedSharedCandidate& candidate : shared_candidates) {
            if (has_shared_candidate_evidence(candidate.evidence,
                                              SharedCandidateEvidence::DefaultAutomatic) ||
                has_shared_candidate_evidence(candidate.evidence,
                                              SharedCandidateEvidence::RequestedAutomatic)) {
                longest_default = std::max(longest_default, candidate.frontier);
            }
        }
        const std::uint32_t subset_count = 1U << shared_candidates.size();
        for (std::uint32_t mask = 1; mask < subset_count; ++mask) {
            const std::uint32_t selected_count = std::popcount(mask);
            if (selected_count > shared_catalog_count_) { continue; }
            std::uint32_t surplus_only_count = 0;
            for (std::size_t index = 0; index < shared_candidates.size(); ++index) {
                if ((mask & (1U << index)) != 0 && !shared_candidates[index].pressure_capable) {
                    ++surplus_only_count;
                }
            }
            if (surplus_only_count > surplus_shared_slots) { continue; }
            const std::uint32_t displaced =
                surplus_only_count > vacant_shared_slots ? surplus_only_count - vacant_shared_slots
                                                         : 0U;
            std::vector<std::uint32_t> frontiers;
            frontiers.reserve(selected_count);
            std::vector<ContextPortfolioOwnerPolicy> owners          = projected_owners;
            std::vector<ContextPortfolioCheckpointValue> checkpoints = projected_checkpoints;
            for (std::uint32_t victim = 0; victim < displaced; ++victim) {
                ContextPortfolioCheckpointValue& lost = checkpoints[unproven_victims[victim]];
                lost.target_recovery_ns = lost.rebuild_ns;
            }
            for (std::size_t index = 0; index < shared_candidates.size(); ++index) {
                if ((mask & (1U << index)) == 0) { continue; }
                const ProjectedSharedCandidate& candidate = shared_candidates[index];
                frontiers.push_back(candidate.frontier);
                const PlanningOwnerId owner{.value = next_projected_owner +
                                                     static_cast<std::uint32_t>(index)};
                // The request's one demand bit counts only its longest candidate, so nested
                // candidates are valued at the margin. A default-automatic system head below the
                // automatic prompt end is the one exception: its value is the sibling sessions'
                // (a request of another domain), which this request's bit cannot show, so in a
                // vacant slot (no victim) it is worth its own saving; otherwise the prompt end
                // always won and Chat never shared the head (#316). The same holds in a slot an
                // unproven entry gives up (its loss priced above): the head is the system prompt a
                // new conversation's next request reuses (#462).
                const bool sibling_head =
                    !candidate.pressure_capable &&
                    has_shared_candidate_evidence(candidate.evidence,
                                                  SharedCandidateEvidence::DefaultAutomatic) &&
                    candidate.frontier < longest_default;
                const bool credit =
                    sibling_head ||
                    has_shared_candidate_evidence(candidate.evidence,
                                                  SharedCandidateEvidence::ExplicitBoundary) ||
                    has_shared_candidate_evidence(candidate.evidence,
                                                  SharedCandidateEvidence::RequestedAutomatic);
                owners.push_back(ContextPortfolioOwnerPolicy{
                    .owner                  = owner,
                    .explicit_shared_credit = credit,
                });
                checkpoints.push_back(ContextPortfolioCheckpointValue{
                    .owner                = owner,
                    .demand_mask          = candidate.demand_mask,
                    .rebuild_ns           = candidate.rebuild_ns,
                    .baseline_recovery_ns = candidate.rebuild_ns,
                    .target_recovery_ns   = 0,
                });
            }
            std::sort(frontiers.begin(), frontiers.end());
            const ContextPortfolioValueResult value =
                projected_value.fold(owners, checkpoints, demands.uses);
            const std::uint64_t schedule_cost       = split_cost(frontiers);
            if (value.saturated ||
                value.private_transition_loss >
                    std::numeric_limits<std::uint64_t>::max() - value.baseline_public_value) {
                continue;
            }
            std::uint64_t threshold = value.baseline_public_value + value.private_transition_loss;
            if (schedule_cost > std::numeric_limits<std::uint64_t>::max() - threshold) { continue; }
            threshold += schedule_cost;
            if (value.target_public_value <= threshold) { continue; }
            const std::uint64_t gain = value.target_public_value - threshold;
            const bool better =
                gain > selected_gain ||
                (gain == selected_gain &&
                 (selected_frontiers.empty() || frontiers.size() < selected_frontiers.size() ||
                  (frontiers.size() == selected_frontiers.size() &&
                   std::lexicographical_compare(frontiers.begin(), frontiers.end(),
                                                selected_frontiers.begin(),
                                                selected_frontiers.end()))));
            if (better) {
                selected_gain      = gain;
                selected_frontiers = std::move(frontiers);
            }
        }
        return selected_frontiers;
    }

    [[nodiscard]] std::optional<Choice>
    plan_materialization(Program& program, const PreparedPrompt& prompt,
                         const RequestBasePlan& base, LaneId destination,
                         std::vector<Candidate>& candidates, std::uint64_t publication_order,
                         BasicPlanningStopwatch<PlanningClock>& stopwatch,
                         PrefixDemandRecord& provisional_demand, PlanningAllowance allowance) {
        std::optional<EarlierTurns> earlier =
            cache_enabled_ ? earlier_turns_of(base, provisional_demand) : std::nullopt;
        if (earlier) {
            provisional_demand.pace.first      = earlier->pace.first;
            provisional_demand.question_before = earlier->question_before;
        }
        std::vector<typename Planner::CandidateInput> candidate_inputs;
        std::vector<const ContinuationHandle*> private_owners;
        std::vector<PlanningOwnerId> private_owner_ids;
        std::vector<const SharedPrefixHandle*> shared_owners;
        std::vector<PlanningOwnerId> shared_owner_ids;
        std::vector<PlanningOwnerRecord> owner_records;
        std::vector<MaterializationOwnerPolicy> owner_policies;
        std::vector<MaterializationCheckpointPolicy> checkpoint_policies;
        candidate_inputs.reserve(candidates.size());

        for (std::size_t index = 0; index < candidates.size(); ++index) {
            if (!candidates[index].plan) {
                throw std::logic_error("materialization candidate is empty");
            }
            candidate_inputs.push_back(typename Planner::CandidateInput{
                .candidate      = &*candidates[index].plan,
                .id             = PlanningCandidateId{.value = static_cast<std::uint32_t>(index)},
                .stable_ordinal = static_cast<std::uint32_t>(index),
                .current_session_binding = candidates[index].current_session_binding,
            });
        }

        bool pressure_inputs_built       = false;
        const auto build_pressure_inputs = [&]() -> typename Planner::PressureInputs {
            const Demands demands          = demands_of_window(&provisional_demand);
            const GivingUp giving_up_costs = giving_up(program, demands);
            if (pressure_inputs_built) {
                throw std::logic_error("materialization pressure inputs requested twice");
            }
            pressure_inputs_built = true;
            private_owners.reserve(catalog_count_);
            private_owner_ids.reserve(catalog_count_);
            shared_owners.reserve(shared_catalog_count_);
            shared_owner_ids.reserve(shared_catalog_count_);
            owner_records.reserve(catalog_count_ + shared_catalog_count_);
            owner_policies.reserve(catalog_count_ + shared_catalog_count_);
            checkpoint_policies.reserve(prefix_index_.size());

            for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
                const CatalogEntry& entry = catalog_[slot];
                if (entry.state != CatalogState::Catalogued || !entry.handle ||
                    private_has_active_edge(slot)) {
                    continue;
                }
                const PlanningOwnerId owner{.value =
                                                static_cast<std::uint32_t>(owner_records.size())};
                private_owners.push_back(&*entry.handle);
                private_owner_ids.push_back(owner);
                owner_records.push_back(PlanningOwnerRecord{
                    .id = owner,
                    .capability =
                        CatalogCapability{
                            .owner =
                                LogicalOwnerKey{
                                    .kind = LogicalOwnerKind::PrivateContinuation,
                                    .id   = entry.id,
                                },
                            .slot       = slot,
                            .generation = entry.revision,
                        },
                });
                const PortfolioDemandMask own = own_demand(demands, entry);

                std::uint64_t selected_hits  = 0;
                const auto append_checkpoint = [&](const auto& checkpoint) {
                    const RetentionObservation* observation =
                        find_observation(entry.observations, checkpoint.ref);
                    if (observation == nullptr) {
                        throw std::logic_error("catalogued checkpoint has no policy observation");
                    }
                    selected_hits = std::max(selected_hits, observation->selected_hit_count);
                    checkpoint_policies.push_back(MaterializationCheckpointPolicy{
                        .owner              = owner,
                        .checkpoint         = checkpoint.ref,
                        .retention_class    = observation->retention_class,
                        .selected_hit_count = observation->selected_hit_count,
                        .last_hit_epoch     = observation->last_hit_epoch,
                        .demand_mask        = demand_mask(demands, checkpoint.shortlist_key) | own,
                        .own_demand         = own,
                        .use_share          = use_share_of(entry.summary, checkpoint.ref),
                        .rebuild_ns         = cost_model_.prefill_ns(checkpoint.rebuild_work),
                        .baseline_recovery_ns = price_checkpoint_recovery_work(
                            cost_model_,
                            program.checkpoint_recovery_work(*entry.handle, checkpoint.ref)),
                    });
                };
                if (entry.summary.endpoint) { append_checkpoint(*entry.summary.endpoint); }
                if (entry.summary.rewrite) { append_checkpoint(*entry.summary.rewrite); }
                for (const auto& checkpoint : entry.summary.long_anchors) {
                    append_checkpoint(checkpoint);
                }
                // Of the request's own conversation it is the branch that this turn leaves, unless
                // the turn goes on from it, and then it is no victim.
                const bool left = earlier && earlier->entry && earlier->entry->slot == slot;
                owner_policies.push_back(MaterializationOwnerPolicy{
                    .owner              = owner,
                    .retention_class    = left ? left_retention(entry) : entry.retention,
                    .selected_hit_count = selected_hits,
                    .last_hit_epoch     = newest_hit_epoch(entry),
                    .expected_uses =
                        left ? expected_uses(left_retention(entry), left_branch_pace(entry.pace),
                                             next_continuation_id_, usual_pace_)
                             : expected_uses_of(entry),
                    .giving_up_ns = giving_up_costs.private_ns[slot],
                    .left_by      = shares_state_with(entry),
                });
            }
            for (std::uint32_t slot = 0; slot < shared_catalog_count_; ++slot) {
                const SharedCatalogEntry& entry = shared_catalog_[slot];
                if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                    entry.transaction_pins != 0 || shared_active_edge_count(slot) != 0) {
                    continue;
                }
                const PlanningOwnerId owner{.value =
                                                static_cast<std::uint32_t>(owner_records.size())};
                shared_owners.push_back(&*entry.handle);
                shared_owner_ids.push_back(owner);
                owner_records.push_back(PlanningOwnerRecord{
                    .id = owner,
                    .capability =
                        CatalogCapability{
                            .owner =
                                LogicalOwnerKey{
                                    .kind = LogicalOwnerKind::SharedPrefix,
                                    .id   = entry.id,
                                },
                            .slot       = slot,
                            .generation = entry.revision,
                        },
                });
                owner_policies.push_back(MaterializationOwnerPolicy{
                    .owner                  = owner,
                    .retention_class        = RetentionClass::SharedStable,
                    .selected_hit_count     = entry.observation.selected_hit_count,
                    .last_hit_epoch         = entry.observation.last_hit_epoch,
                    .explicit_shared_credit = entry.explicit_credit,
                    .giving_up_ns           = giving_up_costs.shared_ns[slot],
                    .left_by                = shares_state_with(entry),
                });
                checkpoint_policies.push_back(MaterializationCheckpointPolicy{
                    .owner              = owner,
                    .checkpoint         = entry.summary.checkpoint.ref,
                    .retention_class    = RetentionClass::SharedStable,
                    .selected_hit_count = entry.observation.selected_hit_count,
                    .last_hit_epoch     = entry.observation.last_hit_epoch,
                    .demand_mask = demand_mask(demands, entry.summary.checkpoint.shortlist_key),
                    .rebuild_ns  = cost_model_.prefill_ns(entry.summary.checkpoint.rebuild_work),
                    .baseline_recovery_ns = price_checkpoint_recovery_work(
                        cost_model_, program.checkpoint_recovery_work(
                                         *entry.handle, entry.summary.checkpoint.ref)),
                });
            }

            return typename Planner::PressureInputs{
                .private_owners    = private_owners,
                .private_owner_ids = private_owner_ids,
                .shared_owners     = shared_owners,
                .shared_owner_ids  = shared_owner_ids,
                .owner_policy      = owner_policies,
                .checkpoint_policy = checkpoint_policies,
                .demand_uses       = demands.uses,
            };
        };

        const auto logical_goal = [&](PlanningCandidateId candidate_id,
                                      PrivateSourceMode source_mode,
                                      std::span<const PressureOwnerOutcome> outcomes)
            -> std::optional<typename Planner::LogicalGoal> {
            const auto candidate_record =
                std::find_if(candidate_inputs.begin(), candidate_inputs.end(),
                             [&](const typename Planner::CandidateInput& input) {
                                 return input.id == candidate_id;
                             });
            if (candidate_record == candidate_inputs.end()) { return std::nullopt; }
            const std::size_t candidate_index =
                static_cast<std::size_t>(candidate_record - candidate_inputs.begin());
            const Candidate& candidate = candidates[candidate_index];
            if (candidate.shared_source && source_mode != PrivateSourceMode::Retain) {
                return std::nullopt;
            }
            if (!candidate.private_source && !candidate.shared_source &&
                source_mode == PrivateSourceMode::Retain) {
                return std::nullopt;
            }
            if (candidate.private_source && source_mode != PrivateSourceMode::Retain &&
                source_mode != PrivateSourceMode::ConsumeToActive) {
                return std::nullopt;
            }

            std::uint32_t publication_slot = kInvalidCatalogSlot;
            if (candidate.private_source && source_mode == PrivateSourceMode::ConsumeToActive) {
                publication_slot = candidate.private_source->slot;
            } else {
                for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
                    if (catalog_[slot].state == CatalogState::Vacant) {
                        publication_slot = slot;
                        break;
                    }
                }
            }

            for (std::size_t row = 0; row < outcomes.size(); ++row) {
                const PressureOwnerOutcome& outcome = outcomes[row];
                if (outcome.disposition != VictimDisposition::Retained &&
                    outcome.disposition != VictimDisposition::Evicted) {
                    return std::nullopt;
                }
                if (std::find_if(outcomes.begin(), outcomes.begin() + row,
                                 [&](const PressureOwnerOutcome& prior) {
                                     return prior.owner == outcome.owner;
                                 }) != outcomes.begin() + row) {
                    return std::nullopt;
                }
                const auto record = std::find_if(
                    owner_records.begin(), owner_records.end(),
                    [&](const PlanningOwnerRecord& item) { return item.id == outcome.owner; });
                if (record == owner_records.end()) { return std::nullopt; }
                const bool shared = record->capability.owner.kind == LogicalOwnerKind::SharedPrefix;
                if (!shared) {
                    const std::uint32_t slot = record->capability.slot;
                    if (slot >= catalog_count_ ||
                        (candidate.private_source && slot == candidate.private_source->slot)) {
                        return std::nullopt;
                    }
                    const CatalogEntry& entry = catalog_[slot];
                    if (entry.state != CatalogState::Catalogued || !entry.handle ||
                        entry.id != record->capability.owner.id ||
                        entry.revision != record->capability.generation ||
                        private_has_active_edge(slot)) {
                        return std::nullopt;
                    }
                    if (publication_slot == kInvalidCatalogSlot &&
                        outcome.disposition == VictimDisposition::Evicted) {
                        publication_slot = slot;
                    }
                } else {
                    const std::uint32_t slot = record->capability.slot;
                    if (slot >= shared_catalog_count_ ||
                        (candidate.shared_source && slot == candidate.shared_source->slot)) {
                        return std::nullopt;
                    }
                    const SharedCatalogEntry& entry = shared_catalog_[slot];
                    if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                        entry.id != record->capability.owner.id ||
                        entry.revision != record->capability.generation ||
                        entry.transaction_pins != 0 || shared_active_edge_count(slot) != 0) {
                        return std::nullopt;
                    }
                }
            }
            if (publication_slot == kInvalidCatalogSlot) { return std::nullopt; }
            return typename Planner::LogicalGoal{.publication_slot = publication_slot};
        };

        const auto final_schedule = [&](PlanningCandidateId candidate_id,
                                        const RequestPlanSummary& summary,
                                        const auto& split_cost) -> std::vector<std::uint32_t> {
            const auto selected = std::find_if(candidate_inputs.begin(), candidate_inputs.end(),
                                               [&](const typename Planner::CandidateInput& input) {
                                                   return input.id == candidate_id;
                                               });
            if (selected == candidate_inputs.end()) {
                throw std::logic_error("final schedule references an unknown candidate");
            }
            const Candidate& candidate =
                candidates[static_cast<std::size_t>(selected - candidate_inputs.begin())];
            return select_materialization_shared_captures(program, base, candidate, summary,
                                                          provisional_demand, split_cost);
        };

        std::optional<typename Planner::Result> planned =
            planner_.plan(program, prompt, cost_model_, candidate_inputs, 0, build_pressure_inputs,
                          logical_goal, final_schedule, allowance, &stopwatch);
        if (planned) { stopwatch.stamp(planned->diagnostics); }
        const auto selected_candidate =
            planned ? std::find_if(candidate_inputs.begin(), candidate_inputs.end(),
                                   [&](const typename Planner::CandidateInput& input) {
                                       return input.id == planned->candidate;
                                   })
                    : candidate_inputs.end();
        if (!planned || !planned->plan || selected_candidate == candidate_inputs.end()) {
            return std::nullopt;
        }

        Candidate& candidate =
            candidates[static_cast<std::size_t>(selected_candidate - candidate_inputs.begin())];

        Choice choice(destination, std::move(*planned->plan), catalog_count_,
                      base.context_cache().session_key, base.context_cache().retention,
                      base.context_cache().update_session_index, publication_order);
        choice.kept_                           = base.context_cache().kept;
        choice.private_source_                 = candidate.private_source;
        if (candidate.next_turn && !(earlier && earlier->entry == candidate.private_source)) {
            earlier = EarlierTurns{.pace  = catalog_[candidate.private_source->slot].pace,
                                   .entry = candidate.private_source};
            tell_where_it_begins(*earlier, base);
        }
        provisional_demand.begins =
            !earlier || (!earlier->asked && earlier->entry != candidate.private_source);
        choice.earlier_                        = std::move(earlier);
        choice.source_mode_                    = planned->source_mode;
        choice.shared_source_                  = candidate.shared_source;
        choice.publication_slot_               = planned->publication_slot;
        choice.selected_observation_           = candidate.selected_observation;
        choice.diagnostics_                    = planned->diagnostics;
        provisional_demand.selected_source_key = candidate.source_key;
        choice.demand_                         = std::move(provisional_demand);
        for (const PressureOwnerOutcome& outcome : planned->owner_outcomes) {
            const auto record = std::find_if(
                owner_records.begin(), owner_records.end(),
                [&](const PlanningOwnerRecord& item) { return item.id == outcome.owner; });
            if (record == owner_records.end()) {
                throw std::logic_error("selected pressure outcome has no logical owner record");
            }
            const bool shared = record->capability.owner.kind == LogicalOwnerKind::SharedPrefix;
            if (!shared) {
                const CatalogEntry& entry          = catalog_.at(record->capability.slot);
                std::vector<CheckpointRef> dropped = selected_checkpoint_drops(
                    outcome.owner, outcome.disposition, outcome.dropped_checkpoints,
                    planned->checkpoint_outcomes, continuation_checkpoint_count(entry.summary),
                    [&](CheckpointRef checkpoint) {
                        return continuation_contains_checkpoint(entry.summary, checkpoint);
                    });
                choice.private_claims_.push_back(OwnerClaim{
                    .planning_id         = outcome.owner,
                    .capability          = record->capability,
                    .disposition         = outcome.disposition,
                    .dropped_checkpoints = std::move(dropped),
                });
            } else {
                const SharedCatalogEntry& entry    = shared_catalog_.at(record->capability.slot);
                std::vector<CheckpointRef> dropped = selected_checkpoint_drops(
                    outcome.owner, outcome.disposition, outcome.dropped_checkpoints,
                    planned->checkpoint_outcomes, 1U, [&](CheckpointRef checkpoint) {
                        return checkpoint == entry.summary.checkpoint.ref;
                    });
                choice.shared_claims_.push_back(OwnerClaim{
                    .planning_id         = outcome.owner,
                    .capability          = record->capability,
                    .disposition         = outcome.disposition,
                    .dropped_checkpoints = std::move(dropped),
                });
            }
        }
        return choice;
    }

    void validate_choice(const Choice& choice, ProgramResourceRevision revision) const {
        if (!choice.plan_ || choice.destination_.value >= lane_count_ ||
            lanes_[choice.destination_.value] != LogicalLaneState::Free || revision.value == 0 ||
            choice.publication_slot_ >= catalog_count_ || choice.publication_order_ == 0) {
            throw std::logic_error("resource choice is stale or malformed");
        }
        if (choice.private_source_) {
            const CatalogCapability& capability = *choice.private_source_;
            if (capability.owner.kind != LogicalOwnerKind::PrivateContinuation ||
                capability.slot >= catalog_count_) {
                throw std::logic_error("private source slot is invalid");
            }
            const CatalogEntry& source = catalog_[capability.slot];
            if (source.state != CatalogState::Catalogued || !source.handle ||
                source.id != capability.owner.id || source.revision != capability.generation ||
                private_has_active_edge(capability.slot)) {
                throw std::logic_error("private source changed after planning");
            }
        }
        if (choice.shared_source_) {
            const CatalogCapability& capability = *choice.shared_source_;
            if (capability.owner.kind != LogicalOwnerKind::SharedPrefix ||
                capability.slot >= shared_catalog_count_) {
                throw std::logic_error("shared source slot is invalid");
            }
            const SharedCatalogEntry& source = shared_catalog_[capability.slot];
            if (source.state != SharedCatalogState::Catalogued || !source.handle ||
                source.id != capability.owner.id || source.revision != capability.generation) {
                throw std::logic_error("shared source changed after planning");
            }
        }
        for (const OwnerClaim& claim : choice.private_claims_) {
            const std::uint32_t slot = claim.capability.slot;
            if (slot >= catalog_count_ ||
                (choice.private_source_ && slot == choice.private_source_->slot)) {
                throw std::logic_error("private pressure owner is invalid");
            }
            const CatalogEntry& entry = catalog_[slot];
            if (entry.state != CatalogState::Catalogued || !entry.handle ||
                claim.capability.owner.kind != LogicalOwnerKind::PrivateContinuation ||
                entry.id != claim.capability.owner.id ||
                entry.revision != claim.capability.generation || private_has_active_edge(slot) ||
                (claim.disposition != VictimDisposition::Retained &&
                 claim.disposition != VictimDisposition::Evicted)) {
                throw std::logic_error("private pressure owner changed after planning");
            }
        }
        for (const OwnerClaim& claim : choice.shared_claims_) {
            const std::uint32_t slot = claim.capability.slot;
            if (slot >= shared_catalog_count_ ||
                (choice.shared_source_ && slot == choice.shared_source_->slot)) {
                throw std::logic_error("shared pressure owner is invalid");
            }
            const SharedCatalogEntry& entry = shared_catalog_[slot];
            if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                claim.capability.owner.kind != LogicalOwnerKind::SharedPrefix ||
                entry.id != claim.capability.owner.id ||
                entry.revision != claim.capability.generation || entry.transaction_pins != 0 ||
                shared_active_edge_count(slot) != 0 ||
                (claim.disposition != VictimDisposition::Retained &&
                 claim.disposition != VictimDisposition::Evicted)) {
                throw std::logic_error("shared pressure owner changed after planning");
            }
        }
        const CatalogEntry& publication = catalog_[choice.publication_slot_];
        const bool source_cell          = choice.private_source_ &&
                                 choice.publication_slot_ == choice.private_source_->slot &&
                                 choice.source_mode_ == PrivateSourceMode::ConsumeToActive;
        const auto victim =
            std::find_if(choice.private_claims_.begin(), choice.private_claims_.end(),
                         [&](const OwnerClaim& claim) {
                             return claim.capability.slot == choice.publication_slot_;
                         });
        const bool victim_cell = victim != choice.private_claims_.end() &&
                                 victim->disposition == VictimDisposition::Evicted;
        if (publication.state != CatalogState::Vacant && !source_cell && !victim_cell) {
            throw std::logic_error("resource choice has no publication cell");
        }
    }

    [[nodiscard]] MaterializationRecord take_materialization_record(Choice& choice) {
        return MaterializationRecord{
            .destination          = choice.destination_,
            .private_source       = choice.private_source_,
            .source_mode          = choice.source_mode_,
            .shared_source        = choice.shared_source_,
            .earlier              = choice.earlier_,
            .publication_slot     = choice.publication_slot_,
            .private_claims       = std::move(choice.private_claims_),
            .shared_claims        = std::move(choice.shared_claims_),
            .selected_observation = choice.selected_observation_,
            .session              = std::move(choice.session_),
            .retention            = choice.retention_,
            .kept                 = choice.kept_,
            .update_session_index = choice.update_session_index_,
            .publication_order    = choice.publication_order_,
            .diagnostics          = choice.diagnostics_,
            .demand               = std::move(choice.demand_),
        };
    }

    void reserve_logical_materialization(const MaterializationRecord& record) noexcept {
        lanes_[record.destination.value] = LogicalLaneState::Materializing;
        if (record.private_source) {
            catalog_[record.private_source->slot].state = CatalogState::Claimed;
        }
        if (record.shared_source) {
            ++shared_catalog_[record.shared_source->slot].transaction_pins;
        }
        for (const OwnerClaim& claim : record.private_claims) {
            catalog_[claim.capability.slot].state = CatalogState::Claimed;
        }
        for (const OwnerClaim& claim : record.shared_claims) {
            shared_catalog_[claim.capability.slot].state = SharedCatalogState::Claimed;
        }
        CatalogEntry& publication = catalog_[record.publication_slot];
        if (publication.state == CatalogState::Vacant) {
            publication.state = CatalogState::Claimed;
        }
    }

    void rollback_logical_materialization(const MaterializationRecord& record) noexcept {
        lanes_[record.destination.value] = LogicalLaneState::Free;
        if (record.private_source) {
            catalog_[record.private_source->slot].state = CatalogState::Catalogued;
        }
        if (record.shared_source) {
            SharedCatalogEntry& source = shared_catalog_[record.shared_source->slot];
            if (source.transaction_pins != 0) { --source.transaction_pins; }
        }
        for (const OwnerClaim& claim : record.private_claims) {
            catalog_[claim.capability.slot].state = CatalogState::Catalogued;
        }
        for (const OwnerClaim& claim : record.shared_claims) {
            shared_catalog_[claim.capability.slot].state = SharedCatalogState::Catalogued;
        }
        CatalogEntry& publication = catalog_[record.publication_slot];
        if (publication.id == 0 && !publication.handle) {
            publication.state = CatalogState::Vacant;
        }
    }

    void reserve_logical_active_capture(const ActiveCaptureRecord& record) noexcept {
        for (const OwnerClaim& claim : record.private_claims) {
            catalog_[claim.capability.slot].state = CatalogState::Claimed;
        }
        for (const OwnerClaim& claim : record.shared_claims) {
            shared_catalog_[claim.capability.slot].state = SharedCatalogState::Claimed;
        }
        if (record.publishes_shared) {
            shared_catalog_[record.publication_slot].state = SharedCatalogState::ReservedCapture;
        }
    }

    void rollback_logical_active_capture(const ActiveCaptureRecord& record) noexcept {
        for (const OwnerClaim& claim : record.private_claims) {
            catalog_[claim.capability.slot].state = CatalogState::Catalogued;
        }
        for (const OwnerClaim& claim : record.shared_claims) {
            shared_catalog_[claim.capability.slot].state = SharedCatalogState::Catalogued;
        }
        if (record.publishes_shared) {
            shared_catalog_[record.publication_slot].state = record.replacement_id == 0
                                                                 ? SharedCatalogState::Vacant
                                                                 : SharedCatalogState::Catalogued;
        }
    }

    void observe_selected_hit(const MaterializationRecord& record) noexcept {
        if (record.selected_observation) {
            RetentionObservation* selected = resolve_observation(*record.selected_observation);
            if (selected) {
                saturating_increment(selected->selected_hit_count);
                selected->last_hit_epoch = ++retention_epoch_;
            }
        }
    }

    void commit_demand(PrefixDemandRecord&& demand) noexcept {
        if (demand_window_.capacity() < kDemandWindowCapacity) { std::terminate(); }
        if (demand_window_.size() == kDemandWindowCapacity) {
            demand_window_.erase(demand_window_.begin());
        }
        demand_window_.push_back(std::move(demand));
        saturating_increment(demand_epoch_);
        const PrefixDemandRecord& committed = demand_window_.back();
        for (SharedCatalogEntry& entry : shared_catalog_) {
            if (entry.state != SharedCatalogState::Catalogued || !entry.handle ||
                !entry.explicit_credit) {
                continue;
            }
            if (std::find(committed.exact_resident_keys.begin(),
                          committed.exact_resident_keys.end(),
                          entry.summary.checkpoint.shortlist_key) !=
                committed.exact_resident_keys.end()) {
                entry.explicit_credit     = false;
                entry.credit_expiry_epoch = 0;
                continue;
            }
            if (demand_epoch_ >= entry.credit_expiry_epoch) {
                entry.explicit_credit     = false;
                entry.credit_expiry_epoch = 0;
            }
        }
    }

    void observe_planner_diagnostics(const MaterializationDiagnostics& diagnostics) noexcept {
        if (diagnostics.stop_reason != MaterializationStopReason::NoPressure) {
            saturating_increment(context_stats_.pressure_searches);
        }
        if (diagnostics.budget_exhausted) {
            saturating_increment(context_stats_.pressure_search_budget_exhaustions);
        }
        if (diagnostics.selected_maximal_fallback) {
            saturating_increment(context_stats_.pressure_maximal_fallback_selections);
        }
    }

    [[nodiscard]] RetentionObservation*
    resolve_observation(const PolicyObservationKey& key) noexcept {
        if (!key.shared) {
            if (key.slot >= catalog_count_) { return nullptr; }
            CatalogEntry& entry = catalog_[key.slot];
            if (entry.id != key.owner_id || entry.revision != key.revision) { return nullptr; }
            return find_observation(entry.observations, key.checkpoint);
        }
        if (key.slot >= shared_catalog_count_) { return nullptr; }
        SharedCatalogEntry& entry = shared_catalog_[key.slot];
        if (entry.id != key.owner_id || entry.revision != key.revision ||
            entry.summary.checkpoint.ref != key.checkpoint) {
            return nullptr;
        }
        return &entry.observation;
    }

    [[nodiscard]] static bool continuation_contains_checkpoint(const ContinuationSummary& summary,
                                                               CheckpointRef checkpoint) noexcept {
        if (summary.endpoint && summary.endpoint->ref == checkpoint) { return true; }
        if (summary.rewrite && summary.rewrite->ref == checkpoint) { return true; }
        return std::any_of(summary.long_anchors.begin(), summary.long_anchors.end(),
                           [&](const auto& anchor) { return anchor.ref == checkpoint; });
    }

    [[nodiscard]] static std::uint32_t
    continuation_checkpoint_count(const ContinuationSummary& summary) noexcept {
        const std::size_t count = static_cast<std::size_t>(summary.endpoint.has_value()) +
                                  static_cast<std::size_t>(summary.rewrite.has_value()) +
                                  summary.long_anchors.size();
        return count > std::numeric_limits<std::uint32_t>::max()
                   ? std::numeric_limits<std::uint32_t>::max()
                   : static_cast<std::uint32_t>(count);
    }

    template <class ContainsCheckpoint>
    [[nodiscard]] static std::vector<CheckpointRef> selected_checkpoint_drops(
        PlanningOwnerId owner, VictimDisposition disposition, std::uint32_t expected_drop_count,
        std::span<const PressureCheckpointOutcome> outcomes, std::uint32_t checkpoint_count,
        ContainsCheckpoint&& contains_checkpoint) {
        std::vector<CheckpointRef> dropped;
        dropped.reserve(expected_drop_count);
        std::uint32_t observed = 0;
        for (std::size_t index = 0; index < outcomes.size(); ++index) {
            const PressureCheckpointOutcome& outcome = outcomes[index];
            if (outcome.owner != owner) { continue; }
            if (!contains_checkpoint(outcome.checkpoint) ||
                std::find_if(outcomes.begin(), outcomes.begin() + index,
                             [&](const PressureCheckpointOutcome& prior) {
                                 return prior.owner == owner &&
                                        prior.checkpoint == outcome.checkpoint;
                             }) != outcomes.begin() + index) {
                throw std::logic_error("selected checkpoint outcome is unknown or duplicated");
            }
            ++observed;
            if (!outcome.survives) { dropped.push_back(outcome.checkpoint); }
        }
        if (observed != checkpoint_count || dropped.size() != expected_drop_count ||
            (disposition == VictimDisposition::Evicted) != (dropped.size() == checkpoint_count)) {
            throw std::logic_error("selected checkpoint outcome is incomplete");
        }
        return dropped;
    }

    [[nodiscard]] static bool continuation_matches_claim(
        const ContinuationSummary& before, const std::optional<ContinuationSummary>& after,
        VictimDisposition disposition, std::span<const CheckpointRef> expected_drops) noexcept {
        const std::uint32_t before_count = continuation_checkpoint_count(before);
        if (disposition == VictimDisposition::Evicted) {
            return !after && expected_drops.size() == before_count;
        }
        if (disposition != VictimDisposition::Retained || !after ||
            continuation_checkpoint_count(*after) + expected_drops.size() != before_count) {
            return false;
        }
        const auto expected_drop = [&](CheckpointRef checkpoint) {
            return std::find(expected_drops.begin(), expected_drops.end(), checkpoint) !=
                   expected_drops.end();
        };
        const auto check = [&](CheckpointRef checkpoint) {
            return continuation_contains_checkpoint(*after, checkpoint) !=
                   expected_drop(checkpoint);
        };
        if ((before.endpoint && !check(before.endpoint->ref)) ||
            (before.rewrite && !check(before.rewrite->ref))) {
            return false;
        }
        for (const auto& anchor : before.long_anchors) {
            if (!check(anchor.ref)) { return false; }
        }
        return std::all_of(expected_drops.begin(), expected_drops.end(), [&](CheckpointRef drop) {
            return continuation_contains_checkpoint(before, drop);
        });
    }

    [[nodiscard]] static std::uint32_t
    dropped_checkpoint_count(const ContinuationSummary& before,
                             const std::optional<ContinuationSummary>& after,
                             VictimDisposition disposition) noexcept {
        if (disposition == VictimDisposition::Evicted) {
            return continuation_checkpoint_count(before);
        }
        if (!after) { return 0; }
        std::uint32_t dropped = 0;
        const auto visit      = [&](const auto& checkpoint) {
            if (checkpoint && !continuation_contains_checkpoint(*after, checkpoint->ref)) {
                ++dropped;
            }
        };
        visit(before.endpoint);
        visit(before.rewrite);
        for (const auto& anchor : before.long_anchors) {
            if (!continuation_contains_checkpoint(*after, anchor.ref)) { ++dropped; }
        }
        return dropped;
    }

    static void record_checkpoint_drops(RuntimeStats& stats, std::uint32_t count) noexcept {
        for (std::uint32_t index = 0; index < count; ++index) {
            saturating_increment(stats.pressure_checkpoints_dropped);
        }
    }

    template <class Result>
    void validate_private_action(const OwnerClaim& claim, bool target_committed,
                                 const Result& result) const {
        const std::uint32_t slot = claim.capability.slot;
        if (slot >= catalog_count_) {
            throw std::logic_error("private action result has an invalid slot");
        }
        const CatalogEntry& entry = catalog_[slot];
        if (claim.capability.owner.kind != LogicalOwnerKind::PrivateContinuation ||
            entry.state != CatalogState::Claimed || entry.id != claim.capability.owner.id ||
            entry.revision != claim.capability.generation || !entry.handle) {
            throw std::logic_error("private action owner changed before adoption");
        }
        if (result.final_summary && !valid_continuation_summary(*result.final_summary)) {
            throw std::logic_error("private action returned an invalid final summary");
        }
        const std::uint32_t dropped =
            dropped_checkpoint_count(entry.summary, result.final_summary, result.disposition);
        if (target_committed && !result.pressure_committed) {
            throw std::logic_error("selected private pressure action was not committed");
        }
        if (result.pressure_committed &&
            (result.disposition != claim.disposition ||
             !continuation_matches_claim(entry.summary, result.final_summary, result.disposition,
                                         claim.dropped_checkpoints))) {
            throw std::logic_error("private owner outcome differs from the selected target");
        }
        if (result.disposition == VictimDisposition::Evicted) {
            if (!result.pressure_committed || result.final_summary) {
                throw std::logic_error("private eviction result is malformed");
            }
            return;
        }
        if (result.disposition != VictimDisposition::Retained) {
            throw std::logic_error("private pressure action returned an invalid disposition");
        }
        if (!result.pressure_committed &&
            (result.disposition != VictimDisposition::Retained || dropped != 0 ||
             (result.final_summary &&
              !continuation_matches_claim(entry.summary, result.final_summary,
                                          VictimDisposition::Retained, {})))) {
            throw std::logic_error("uncommitted private pressure action changed checkpoints");
        }
        if (result.pressure_committed && !result.final_summary) {
            throw std::logic_error("committed private pressure action has no final summary");
        }
    }

    template <class Result>
    void validate_shared_action(const OwnerClaim& claim, bool target_committed,
                                const Result& result) const {
        const std::uint32_t slot = claim.capability.slot;
        if (slot >= shared_catalog_count_) {
            throw std::logic_error("shared action result has an invalid slot");
        }
        const SharedCatalogEntry& entry = shared_catalog_[slot];
        if (claim.capability.owner.kind != LogicalOwnerKind::SharedPrefix ||
            entry.state != SharedCatalogState::Claimed || entry.id != claim.capability.owner.id ||
            entry.revision != claim.capability.generation || !entry.handle) {
            throw std::logic_error("shared action owner changed before adoption");
        }
        if (result.final_summary && !valid_shared_prefix_summary(*result.final_summary)) {
            throw std::logic_error("shared action returned an invalid final summary");
        }
        if (target_committed && !result.pressure_committed) {
            throw std::logic_error("selected shared pressure action was not committed");
        }
        const bool exact_committed_outcome =
            result.disposition == VictimDisposition::Evicted
                ? claim.dropped_checkpoints.size() == 1U &&
                      claim.dropped_checkpoints.front() == entry.summary.checkpoint.ref &&
                      !result.final_summary
                : result.disposition == VictimDisposition::Retained &&
                      claim.dropped_checkpoints.empty() && result.final_summary &&
                      result.final_summary->checkpoint.ref == entry.summary.checkpoint.ref;
        if (result.pressure_committed &&
            (result.disposition != claim.disposition || !exact_committed_outcome)) {
            throw std::logic_error("shared owner outcome differs from the selected target");
        }
        if (result.disposition == VictimDisposition::Evicted) {
            if (!result.pressure_committed || result.final_summary) {
                throw std::logic_error("shared eviction result is malformed");
            }
            return;
        }
        if (result.disposition != VictimDisposition::Retained) {
            throw std::logic_error("shared pressure action returned an invalid disposition");
        }
        if (!result.pressure_committed && result.final_summary &&
            result.final_summary->checkpoint.ref != entry.summary.checkpoint.ref) {
            throw std::logic_error(
                "uncommitted shared pressure action changed checkpoint identity");
        }
        if (result.pressure_committed && !result.final_summary) {
            throw std::logic_error("committed shared pressure action has no final summary");
        }
    }

    template <class Result>
    void apply_private_action(const OwnerClaim& claim, const Result& result) noexcept {
        const std::uint32_t slot = claim.capability.slot;
        CatalogEntry& entry      = catalog_[slot];
        const std::uint32_t dropped =
            dropped_checkpoint_count(entry.summary, result.final_summary, result.disposition);
        if (result.disposition == VictimDisposition::Evicted) {
            erase_session_if_owner(claim.capability.owner.id);
            clear_catalog_entry(entry);
            saturating_increment(context_stats_.pressure_private_owners_evicted);
            record_checkpoint_drops(context_stats_, dropped);
            return;
        }
        if (!result.pressure_committed) {
            entry.state = CatalogState::Catalogued;
            return;
        }
        assign_continuation_summary(entry.summary, *result.final_summary);
        migrate_observations(entry, *result.final_summary, entry.retention);
        advance_revision(entry.revision);
        refresh_session_owner_revision(claim.capability.owner.id, slot, entry.revision);
        saturating_increment(context_stats_.pressure_private_owners_degraded);
        record_checkpoint_drops(context_stats_, dropped);
        entry.state = CatalogState::Catalogued;
    }

    template <class Result>
    void apply_shared_action(const OwnerClaim& claim, const Result& result) noexcept {
        const std::uint32_t slot    = claim.capability.slot;
        SharedCatalogEntry& entry   = shared_catalog_[slot];
        const std::uint32_t dropped = result.disposition == VictimDisposition::Evicted ? 1U : 0U;
        if (result.disposition == VictimDisposition::Evicted) {
            clear_shared_entry(entry);
            saturating_increment(context_stats_.pressure_shared_owners_evicted);
            record_checkpoint_drops(context_stats_, dropped);
            return;
        }
        if (!result.pressure_committed) {
            entry.state = SharedCatalogState::Catalogued;
            return;
        }
        entry.summary = *result.final_summary;
        advance_revision(entry.revision);
        saturating_increment(context_stats_.pressure_shared_owners_degraded);
        record_checkpoint_drops(context_stats_, dropped);
        entry.state = SharedCatalogState::Catalogued;
    }

    void restore_unreported_materialization(const MaterializationRecord& record) noexcept {
        if (record.private_source &&
            catalog_[record.private_source->slot].state == CatalogState::Claimed) {
            catalog_[record.private_source->slot].state = CatalogState::Catalogued;
        }
        if (record.shared_source) {
            SharedCatalogEntry& source = shared_catalog_[record.shared_source->slot];
            if (source.transaction_pins != 0) { --source.transaction_pins; }
        }
        for (const OwnerClaim& claim : record.private_claims) {
            CatalogEntry& entry = catalog_[claim.capability.slot];
            if (entry.state == CatalogState::Claimed) { entry.state = CatalogState::Catalogued; }
        }
        for (const OwnerClaim& claim : record.shared_claims) {
            SharedCatalogEntry& entry = shared_catalog_[claim.capability.slot];
            if (entry.state == SharedCatalogState::Claimed) {
                entry.state = SharedCatalogState::Catalogued;
            }
        }
        CatalogEntry& publication = catalog_[record.publication_slot];
        if (publication.state == CatalogState::Claimed && publication.id == 0 &&
            !publication.handle) {
            publication.state = CatalogState::Vacant;
        }
    }

    [[nodiscard]] MaterializationOutcome
    adopt_materialization_progress(Program& program, ProgramMaterializationResult&& result) {
        MaterializationRecord* record = std::get_if<MaterializationRecord>(&transaction_);
        if (record == nullptr || !program.has_context_transaction()) {
            throw std::logic_error("materialization result has no logical transaction");
        }
        if (result.status == ContextTransactionStatus::InProgress) {
            throw std::logic_error("terminal materialization result is marked in progress");
        }
        if (result.victims.size() != record->private_claims.size() ||
            result.shared_victims.size() != record->shared_claims.size()) {
            throw std::logic_error("materialization result is not action aligned");
        }
        const auto private_result_for = [&](const OwnerClaim& claim) -> const auto& {
            const auto found =
                std::find_if(result.victims.begin(), result.victims.end(),
                             [&](const auto& row) { return row.owner == claim.planning_id; });
            if (found == result.victims.end() ||
                std::find_if(found + 1, result.victims.end(), [&](const auto& row) {
                    return row.owner == claim.planning_id;
                }) != result.victims.end()) {
                throw std::logic_error("materialization private result ID is not unique");
            }
            return *found;
        };
        const auto shared_result_for = [&](const OwnerClaim& claim) -> const auto& {
            const auto found =
                std::find_if(result.shared_victims.begin(), result.shared_victims.end(),
                             [&](const auto& row) { return row.owner == claim.planning_id; });
            if (found == result.shared_victims.end() ||
                std::find_if(found + 1, result.shared_victims.end(), [&](const auto& row) {
                    return row.owner == claim.planning_id;
                }) != result.shared_victims.end()) {
                throw std::logic_error("materialization shared result ID is not unique");
            }
            return *found;
        };

        const bool published = result.status == ContextTransactionStatus::Published;
        if ((!published && result.status != ContextTransactionStatus::Aborted) ||
            published != result.published.has_value()) {
            throw std::logic_error("materialization terminal status is invalid");
        }
        if (record->destination.value >= lane_count_ ||
            lanes_[record->destination.value] != LogicalLaneState::Materializing ||
            active_[record->destination.value].occupied ||
            active_[record->destination.value].retained_private_source ||
            !active_[record->destination.value].shared_sources.empty() ||
            active_[record->destination.value].shared_sources.capacity() < shared_catalog_count_ ||
            record->publication_slot >= catalog_count_ ||
            catalog_[record->publication_slot].state != CatalogState::Claimed) {
            throw std::logic_error("materialization logical destination changed before adoption");
        }
        for (std::size_t row = 0; row < record->private_claims.size(); ++row) {
            const OwnerClaim& claim = record->private_claims[row];
            if ((record->private_source && claim.capability.slot == record->private_source->slot) ||
                std::find_if(record->private_claims.begin(),
                             record->private_claims.begin() + static_cast<std::ptrdiff_t>(row),
                             [&](const OwnerClaim& prior) {
                                 return prior.planning_id == claim.planning_id ||
                                        prior.capability == claim.capability;
                             }) !=
                    record->private_claims.begin() + static_cast<std::ptrdiff_t>(row)) {
                throw std::logic_error("materialization private claim manifest is not unique");
            }
        }
        for (std::size_t row = 0; row < record->shared_claims.size(); ++row) {
            const OwnerClaim& claim = record->shared_claims[row];
            if (std::any_of(record->private_claims.begin(), record->private_claims.end(),
                            [&](const OwnerClaim& prior) {
                                return prior.planning_id == claim.planning_id;
                            })) {
                throw std::logic_error("materialization owner ID changes kind");
            }
            if ((record->shared_source && claim.capability.slot == record->shared_source->slot) ||
                std::find_if(record->shared_claims.begin(),
                             record->shared_claims.begin() + static_cast<std::ptrdiff_t>(row),
                             [&](const OwnerClaim& prior) {
                                 return prior.planning_id == claim.planning_id ||
                                        prior.capability == claim.capability;
                             }) !=
                    record->shared_claims.begin() + static_cast<std::ptrdiff_t>(row)) {
                throw std::logic_error("materialization shared claim manifest is not unique");
            }
        }
        for (const OwnerClaim& claim : record->private_claims) {
            validate_private_action(claim, published, private_result_for(claim));
        }
        for (const OwnerClaim& claim : record->shared_claims) {
            validate_shared_action(claim, published, shared_result_for(claim));
        }

        if (record->private_source) {
            const CatalogCapability& capability = *record->private_source;
            if (capability.owner.kind != LogicalOwnerKind::PrivateContinuation ||
                capability.slot >= catalog_count_) {
                throw std::logic_error("materialization private source capability is malformed");
            }
            const CatalogEntry& source = catalog_[capability.slot];
            if (!result.source || source.state != CatalogState::Claimed ||
                source.id != capability.owner.id || source.revision != capability.generation ||
                (!published && result.source->mode != PrivateSourceMode::Retain) ||
                (published && result.source->mode != record->source_mode) ||
                (result.source->final_summary &&
                 !valid_continuation_summary(*result.source->final_summary)) ||
                (result.source->mode == PrivateSourceMode::ConsumeToActive &&
                 result.source->final_summary) ||
                (published && result.source->mode == PrivateSourceMode::Retain &&
                 private_has_active_edge(capability.slot))) {
                throw std::logic_error("materialization private source result is invalid");
            }
        } else if (result.source) {
            throw std::logic_error("root materialization returned a private source result");
        }

        if (record->shared_source) {
            const CatalogCapability& capability = *record->shared_source;
            if (capability.owner.kind != LogicalOwnerKind::SharedPrefix ||
                capability.slot >= shared_catalog_count_) {
                throw std::logic_error("materialization shared source capability is malformed");
            }
            const SharedCatalogEntry& source       = shared_catalog_[capability.slot];
            const std::uint32_t current_references = shared_active_edge_count(capability.slot);
            if (!result.shared_source || source.transaction_pins == 0 ||
                source.id != capability.owner.id || source.revision != capability.generation ||
                current_references == std::numeric_limits<std::uint32_t>::max()) {
                throw std::logic_error("materialization shared source result is invalid");
            }
            const std::uint32_t expected_references =
                published ? current_references + 1U : current_references;
            if (result.shared_source->final_summary) {
                const SharedPrefixSummary& final = *result.shared_source->final_summary;
                SharedPrefixSummary expected     = source.summary;
                expected.active_references       = expected_references;
                // Source reuse cannot rewrite the checkpoint identity or its recovery contract.
                if (!valid_shared_prefix_summary(final) || final != expected) {
                    throw std::logic_error("materialization shared source summary is invalid");
                }
            }
        } else if (result.shared_source) {
            throw std::logic_error("materialization returned an unexpected shared source result");
        }

        if (published) {
            const CatalogEntry& publication = catalog_[record->publication_slot];
            bool publication_released       = !publication.handle && publication.id == 0;
            publication_released =
                publication_released ||
                (record->private_source &&
                 record->publication_slot == record->private_source->slot && result.source &&
                 result.source->mode == PrivateSourceMode::ConsumeToActive);
            for (const OwnerClaim& claim : record->private_claims) {
                if (publication_released || claim.capability.slot != record->publication_slot) {
                    continue;
                }
                const auto& victim = private_result_for(claim);
                publication_released =
                    victim.disposition == VictimDisposition::Evicted && victim.pressure_committed;
            }
            if (!publication_released) {
                throw std::logic_error(
                    "materialization result cannot release its publication cell");
            }
        }

        if (published) { observe_selected_hit(*record); }
        // The new branch carries on the private conversation it materialized from:
        // with fresh hit counts a live branch lost every eviction contest to the branch it left.
        RetentionObservation inherited;
        if (published && record->selected_observation && !record->selected_observation->shared) {
            if (const RetentionObservation* selected =
                    resolve_observation(*record->selected_observation)) {
                inherited.selected_hit_count = selected->selected_hit_count;
                inherited.last_hit_epoch     = selected->last_hit_epoch;
            }
        }
        if (published && record->earlier) { observe_turn(*record->earlier); }
        for (const OwnerClaim& claim : record->private_claims) {
            apply_private_action(claim, private_result_for(claim));
        }
        for (const OwnerClaim& claim : record->shared_claims) {
            apply_shared_action(claim, shared_result_for(claim));
        }

        bool retained_private_source = false;
        if (record->private_source) {
            const CatalogCapability capability = *record->private_source;
            CatalogEntry& source               = catalog_[capability.slot];
            if (result.source->mode == PrivateSourceMode::Retain) {
                if (result.source->final_summary) {
                    assign_continuation_summary(source.summary, *result.source->final_summary);
                    migrate_observations(source, *result.source->final_summary, source.retention);
                    advance_revision(source.revision);
                    refresh_session_owner_revision(capability.owner.id, capability.slot,
                                                   source.revision);
                }
                source.state            = CatalogState::Catalogued;
                retained_private_source = published;
            } else if (result.source->mode == PrivateSourceMode::ConsumeToActive) {
                erase_session_if_owner(source.id);
                source.handle.reset();
                source.summary.endpoint.reset();
                source.summary.rewrite.reset();
                source.summary.long_anchors.clear();
                source.observations.clear();
                source.session.reset();
            }
        }

        // What the conversation still holds are the branches it left (an edit, a question aside, or
        // a turn whose replayed reply re-tokenized): they serve only a return to them, so they
        // yield first under pressure. A named session's index entry moves through
        // demote_replaced_session instead.
        if (published && record->earlier) {
            for (CatalogEntry& branch : catalog_) {
                if (branch.state != CatalogState::Catalogued || branch.session ||
                    branch.pace.first != record->earlier->pace.first) {
                    continue;
                }
                branch.retention = RetentionClass::Disposable;
                for (CheckpointObservation& observation : branch.observations) {
                    observation.observation = {.retention_class = RetentionClass::Disposable};
                }
            }
        }

        if (record->shared_source) {
            SharedCatalogEntry& source = shared_catalog_[record->shared_source->slot];
            --source.transaction_pins;
            if (result.shared_source->final_summary) {
                SharedPrefixSummary updated = *result.shared_source->final_summary;
                updated.active_references   = 0;
                if (updated != source.summary) {
                    source.summary = std::move(updated);
                    advance_revision(source.revision);
                }
            }
        }

        observe_transfers(result);
        observe_operations(result);

        if (result.status == ContextTransactionStatus::Aborted) {
            restore_unreported_materialization(*record);
            lanes_[record->destination.value] = LogicalLaneState::Free;
            transaction_.template emplace<std::monostate>();
            program.finalize_context_transaction();
            return {.status = ContextTransactionStatus::Aborted};
        }

        CatalogEntry& publication = catalog_[record->publication_slot];
        publication.state         = CatalogState::ReservedForActive;
        publication.id            = next_continuation_id_++;
        publication.session       = record->session;
        publication.retention     = record->retention;
        advance_revision(publication.revision);
        if (publication.id == 0) { publication.id = next_continuation_id_++; }
        record->demand.publication = publication.id;
        publication.pace           = {.first = publication.id, .latest = publication.id};
        if (record->earlier) {
            const ConversationPace& earlier = record->earlier->pace;
            usual_pace_.observe(publication.id - earlier.latest);
            publication.pace = next_turn(earlier, publication.id);
        }
        if (record->retention != RetentionClass::Disposable) {
            usual_pace_.returning(record->retention).observe(publication.pace.returns);
        }

        ActiveEntry& active         = active_[record->destination.value];
        active.occupied             = true;
        active.publication_slot     = record->publication_slot;
        active.continuation_id      = publication.id;
        active.session              = record->session;
        active.retention            = record->retention;
        active.kept                 = record->kept;
        active.update_session_index = record->update_session_index;
        active.publication_order    = record->publication_order;
        active.inherited            = inherited;
        if (retained_private_source) {
            active.retained_private_source =
                active_edge(private_capability(record->private_source->slot));
        }
        if (record->shared_source) {
            active.shared_sources.push_back(
                active_edge(shared_capability(record->shared_source->slot)));
        }
        StartResult start = std::move(*result.published);
        result.published.reset();
        record->demand.pace = publication.pace;
        commit_demand(std::move(record->demand));
        return MaterializationOutcome{
            .status      = ContextTransactionStatus::Published,
            .activation  = PublishedActivation(*this, std::move(start), record->destination),
            .diagnostics = record->diagnostics,
        };
    }

    [[nodiscard]] ActiveCaptureOutcome
    adopt_active_capture_progress(Program& program, ProgramActiveCaptureResult&& result) {
        ActiveCaptureRecord* record = std::get_if<ActiveCaptureRecord>(&transaction_);
        if (record == nullptr || !program.has_context_transaction()) {
            throw std::logic_error("active capture result has no logical transaction");
        }
        if (result.status == ContextTransactionStatus::InProgress) {
            throw std::logic_error("terminal capture result is marked in progress");
        }
        if (result.victims.size() != record->private_claims.size() ||
            result.shared_victims.size() != record->shared_claims.size()) {
            throw std::logic_error("active capture result is not pressure-action aligned");
        }
        const auto private_result_for = [&](const OwnerClaim& claim) -> const auto& {
            const auto found =
                std::find_if(result.victims.begin(), result.victims.end(),
                             [&](const auto& row) { return row.owner == claim.planning_id; });
            if (found == result.victims.end() ||
                std::find_if(found + 1, result.victims.end(), [&](const auto& row) {
                    return row.owner == claim.planning_id;
                }) != result.victims.end()) {
                throw std::logic_error("active capture private result ID is not unique");
            }
            return *found;
        };
        const auto shared_result_for = [&](const OwnerClaim& claim) -> const auto& {
            const auto found =
                std::find_if(result.shared_victims.begin(), result.shared_victims.end(),
                             [&](const auto& row) { return row.owner == claim.planning_id; });
            if (found == result.shared_victims.end() ||
                std::find_if(found + 1, result.shared_victims.end(), [&](const auto& row) {
                    return row.owner == claim.planning_id;
                }) != result.shared_victims.end()) {
                throw std::logic_error("active capture shared result ID is not unique");
            }
            return *found;
        };
        const bool published = result.status == ContextTransactionStatus::Published;
        if (!published && result.status != ContextTransactionStatus::Aborted) {
            throw std::logic_error("active capture terminal status is invalid");
        }
        for (std::size_t row = 0; row < record->private_claims.size(); ++row) {
            const OwnerClaim& claim = record->private_claims[row];
            if (std::find_if(record->private_claims.begin(),
                             record->private_claims.begin() + static_cast<std::ptrdiff_t>(row),
                             [&](const OwnerClaim& prior) {
                                 return prior.planning_id == claim.planning_id ||
                                        prior.capability == claim.capability;
                             }) !=
                record->private_claims.begin() + static_cast<std::ptrdiff_t>(row)) {
                throw std::logic_error("active capture private claim manifest is not unique");
            }
        }
        for (std::size_t row = 0; row < record->shared_claims.size(); ++row) {
            const OwnerClaim& claim = record->shared_claims[row];
            if (std::any_of(record->private_claims.begin(), record->private_claims.end(),
                            [&](const OwnerClaim& prior) {
                                return prior.planning_id == claim.planning_id;
                            })) {
                throw std::logic_error("active capture owner ID changes kind");
            }
            if (claim.capability.slot == record->publication_slot ||
                std::find_if(record->shared_claims.begin(),
                             record->shared_claims.begin() + static_cast<std::ptrdiff_t>(row),
                             [&](const OwnerClaim& prior) {
                                 return prior.planning_id == claim.planning_id ||
                                        prior.capability == claim.capability;
                             }) !=
                    record->shared_claims.begin() + static_cast<std::ptrdiff_t>(row)) {
                throw std::logic_error("active capture shared claim manifest is not unique");
            }
        }
        for (const OwnerClaim& claim : record->private_claims) {
            validate_private_action(claim, published, private_result_for(claim));
        }
        for (const OwnerClaim& claim : record->shared_claims) {
            validate_shared_action(claim, published, shared_result_for(claim));
        }
        if (record->lane.value >= lane_count_ || !active_[record->lane.value].occupied ||
            lanes_[record->lane.value] != LogicalLaneState::Active) {
            throw std::logic_error("active capture owner left its lane");
        }
        if (record->publishes_shared) {
            if (record->publication_slot >= shared_catalog_count_) {
                throw std::logic_error("active capture shared publication slot is invalid");
            }
            const SharedCatalogEntry& publication = shared_catalog_[record->publication_slot];
            if (publication.state != SharedCatalogState::ReservedCapture ||
                shared_active_edge_count(record->publication_slot) != 0 ||
                (record->replacement_id == 0 && (publication.id != 0 || publication.handle ||
                                                 result.capacity_preparation_committed)) ||
                (record->replacement_id != 0 &&
                 (publication.id != record->replacement_id ||
                  publication.revision != record->replacement_revision || !publication.handle ||
                  (published && !result.capacity_preparation_committed)))) {
                throw std::logic_error("active capture publication changed before adoption");
            }
        } else if (record->publication_slot != kInvalidCatalogSlot || record->replacement_id != 0 ||
                   result.capacity_preparation_committed) {
            throw std::logic_error("private capture has shared publication state");
        }
        if (!published) {
            if (result.shared) {
                throw std::logic_error("aborted active capture published a shared prefix");
            }
        } else {
            const ActiveEntry& active = active_[record->lane.value];
            if (record->publishes_private) {
                if (!valid_continuation_summary(result.active_summary)) {
                    throw std::logic_error("active capture returned an invalid private summary");
                }
                const CatalogEntry& publication = catalog_.at(active.publication_slot);
                if (publication.state != CatalogState::ReservedForActive ||
                    publication.id != active.continuation_id) {
                    throw std::logic_error("active private publication changed during capture");
                }
            }
            if (record->publishes_shared) {
                if (!result.shared ||
                    active.shared_sources.size() == active.shared_sources.capacity() ||
                    !valid_shared_prefix_summary(result.shared->summary) ||
                    result.shared->summary.active_references != 1) {
                    throw std::logic_error("active capture returned an invalid shared publication");
                }
            } else if (result.shared) {
                throw std::logic_error("private capture returned an unexpected shared publication");
            }
        }
        for (const OwnerClaim& claim : record->private_claims) {
            apply_private_action(claim, private_result_for(claim));
        }
        for (const OwnerClaim& claim : record->shared_claims) {
            apply_shared_action(claim, shared_result_for(claim));
        }
        if (result.status == ContextTransactionStatus::Aborted) {
            if (record->publication_slot != kInvalidCatalogSlot) {
                SharedCatalogEntry& publication = shared_catalog_[record->publication_slot];
                if (record->replacement_id != 0 && result.capacity_preparation_committed) {
                    clear_shared_entry(publication);
                } else if (record->replacement_id != 0) {
                    publication.state = SharedCatalogState::Catalogued;
                } else {
                    clear_shared_entry(publication);
                }
            }
            observe_transfers(result);
            observe_operations(result);
            transaction_.template emplace<std::monostate>();
            program.finalize_context_transaction();
            return {.status = ContextTransactionStatus::Aborted};
        }
        ActiveEntry& active = active_[record->lane.value];
        if (record->publishes_private) {
            CatalogEntry& publication = catalog_[active.publication_slot];
            assign_continuation_summary(publication.summary, result.active_summary);
            migrate_observations(publication, result.active_summary, active.retention,
                                 &active.inherited);
            advance_revision(publication.revision);
        }
        if (record->publishes_shared) {
            SharedCatalogEntry& publication = shared_catalog_[record->publication_slot];
            publication.handle.reset();
            publication.state = SharedCatalogState::Catalogued;
            publication.id    = next_shared_prefix_id_++;
            if (publication.id == 0) { publication.id = next_shared_prefix_id_++; }
            publication.pace                      = catalog_[active.publication_slot].pace;
            publication.summary                   = result.shared->summary;
            publication.summary.active_references = 0;
            publication.handle.emplace(std::move(result.shared->handle));
            publication.observation =
                RetentionObservation{.retention_class = RetentionClass::SharedStable};
            publication.transaction_pins = 0;
            publication.explicit_credit =
                has_shared_candidate_evidence(record->shared_evidence,
                                              SharedCandidateEvidence::ExplicitBoundary) ||
                has_shared_candidate_evidence(record->shared_evidence,
                                              SharedCandidateEvidence::RequestedAutomatic);
            publication.credit_expiry_epoch =
                publication.explicit_credit
                    ? (demand_epoch_ >
                               std::numeric_limits<std::uint64_t>::max() - kDemandWindowCapacity
                           ? std::numeric_limits<std::uint64_t>::max()
                           : demand_epoch_ + kDemandWindowCapacity)
                    : 0;
            advance_revision(publication.revision);
            active.shared_sources.push_back(
                active_edge(shared_capability(record->publication_slot)));
        }
        observe_transfers(result);
        observe_operations(result);
        transaction_.template emplace<std::monostate>();
        program.finalize_context_transaction();
        return {.status = ContextTransactionStatus::Published};
    }

    void release_active_references(LaneId lane) {
        ActiveEntry& active = active_[lane.value];
        if (active.retained_private_source) {
            const ActiveOwnerEdge& edge = *active.retained_private_source;
            if (edge.owner.kind != LogicalOwnerKind::PrivateContinuation ||
                edge.slot >= catalog_count_) {
                throw std::logic_error("retained private source edge is malformed");
            }
            const CatalogEntry& source = catalog_[edge.slot];
            if (source.state != CatalogState::Catalogued || !source.handle ||
                source.id != edge.owner.id) {
                throw std::logic_error("retained private source edge is stale");
            }
        }
        for (std::size_t index = 0; index < active.shared_sources.size(); ++index) {
            const ActiveOwnerEdge& edge = active.shared_sources[index];
            if (edge.owner.kind != LogicalOwnerKind::SharedPrefix ||
                edge.slot >= shared_catalog_count_ ||
                std::find(active.shared_sources.begin(), active.shared_sources.begin() + index,
                          edge) != active.shared_sources.begin() + index) {
                throw std::logic_error("shared source edge is malformed");
            }
            const SharedCatalogEntry& source = shared_catalog_[edge.slot];
            if (source.state != SharedCatalogState::Catalogued || !source.handle ||
                source.id != edge.owner.id) {
                throw std::logic_error("shared source edge is stale");
            }
        }
        active.retained_private_source.reset();
        active.shared_sources.clear();
    }

    void release_cancelled_lane(LaneId lane) {
        if (lane.value >= lane_count_ || !active_[lane.value].occupied ||
            (lanes_[lane.value] != LogicalLaneState::Active &&
             lanes_[lane.value] != LogicalLaneState::TerminalPending)) {
            throw std::logic_error("cancelled lane has no logical active owner");
        }
        release_active_references(lane);
        clear_catalog_entry(catalog_.at(active_[lane.value].publication_slot));
        reset_active_entry(active_[lane.value]);
        lanes_[lane.value] = LogicalLaneState::Free;
    }

    [[nodiscard]] bool release_private_for_lease(Program& program, std::uint32_t slot) {
        CatalogEntry& entry             = catalog_[slot];
        const std::uint32_t checkpoints = continuation_checkpoint_count(entry.summary);
        const std::uint64_t id          = entry.id;
        if (program.release_continuation(std::move(*entry.handle)).status !=
            ConsumeStatus::Consumed) {
            return false;
        }
        erase_session_if_owner(id);
        clear_catalog_entry(entry);
        rebuild_prefix_index();
        saturating_increment(context_stats_.pressure_private_owners_evicted);
        record_checkpoint_drops(context_stats_, checkpoints);
        return true;
    }

    [[nodiscard]] bool release_shared_for_lease(Program& program, std::uint32_t slot) {
        SharedCatalogEntry& entry = shared_catalog_[slot];
        if (program.release_shared_prefix(std::move(*entry.handle)).status !=
            ConsumeStatus::Consumed) {
            return false;
        }
        clear_shared_entry(entry);
        rebuild_prefix_index();
        saturating_increment(context_stats_.pressure_shared_owners_evicted);
        record_checkpoint_drops(context_stats_, 1U);
        return true;
    }

    [[nodiscard]] static std::uint64_t session_hash(const CacheSessionKey& key) noexcept {
        std::uint64_t hash = fnv::kOffset;
        for (const unsigned char value : key.view()) { hash = fnv::mix(hash, value); }
        return hash;
    }

    [[nodiscard]] std::optional<std::size_t>
    find_session_cell(const CacheSessionKey& key) const noexcept {
        if (session_index_.empty()) { return std::nullopt; }
        const std::size_t begin = session_hash(key) % session_index_.size();
        for (std::size_t probe = 0; probe < session_index_.size(); ++probe) {
            const std::size_t cell         = (begin + probe) % session_index_.size();
            const SessionIndexEntry& entry = session_index_[cell];
            if (entry.state == SessionIndexState::Empty) { return std::nullopt; }
            if (entry.state == SessionIndexState::Occupied && entry.key == key) { return cell; }
        }
        return std::nullopt;
    }

    [[nodiscard]] std::size_t session_insert_cell(const CacheSessionKey& key) const {
        if (session_index_.empty()) {
            throw std::logic_error("session publication has no index capacity");
        }
        const std::size_t begin = session_hash(key) % session_index_.size();
        std::optional<std::size_t> deleted;
        for (std::size_t probe = 0; probe < session_index_.size(); ++probe) {
            const std::size_t cell         = (begin + probe) % session_index_.size();
            const SessionIndexEntry& entry = session_index_[cell];
            if (entry.state == SessionIndexState::Occupied && entry.key == key) { return cell; }
            if (entry.state == SessionIndexState::Deleted && !deleted) { deleted = cell; }
            if (entry.state == SessionIndexState::Empty) { return deleted.value_or(cell); }
        }
        if (deleted) { return *deleted; }
        throw std::logic_error("session index is full");
    }

    void erase_session_if_owner(std::uint64_t owner_id) noexcept {
        if (owner_id == 0) { return; }
        for (SessionIndexEntry& entry : session_index_) {
            if (entry.state == SessionIndexState::Occupied && entry.owner_id == owner_id) {
                entry.state             = SessionIndexState::Deleted;
                entry.slot              = kInvalidCatalogSlot;
                entry.owner_id          = 0;
                entry.revision          = 0;
                entry.publication_order = 0;
            }
        }
    }

    void refresh_session_owner_revision(std::uint64_t owner_id, std::uint32_t slot,
                                        std::uint64_t revision) noexcept {
        if (owner_id == 0 || slot >= catalog_count_) { return; }
        for (SessionIndexEntry& entry : session_index_) {
            if (entry.state == SessionIndexState::Occupied && entry.owner_id == owner_id &&
                entry.slot == slot) {
                entry.revision = revision;
                return;
            }
        }
    }

    [[nodiscard]] bool publish_session(const CacheSessionKey& key, std::uint32_t slot,
                                       std::uint64_t owner_id, std::uint64_t revision,
                                       std::uint64_t publication_order) {
        const std::size_t cell   = session_insert_cell(key);
        SessionIndexEntry& entry = session_index_[cell];
        std::optional<SessionIndexEntry> previous;
        if (entry.state == SessionIndexState::Occupied) {
            if (entry.publication_order > publication_order) { return false; }
            // One request publishes twice where it left its lane for want of pages and resumed from
            // another checkpoint than its own: what it published last is the conversation.
            if (entry.publication_order == publication_order && entry.slot == slot &&
                entry.owner_id == owner_id) {
                entry.revision = revision;
                return true;
            }
            previous = entry;
        }
        entry = SessionIndexEntry{
            .state             = SessionIndexState::Occupied,
            .key               = key,
            .slot              = slot,
            .owner_id          = owner_id,
            .revision          = revision,
            .publication_order = publication_order,
        };
        if (previous && (previous->slot != slot || previous->owner_id != owner_id)) {
            demote_replaced_session(*previous, slot, owner_id);
        }
        return true;
    }

    void demote_replaced_session(const SessionIndexEntry& previous, std::uint32_t replacement_slot,
                                 std::uint64_t replacement_id) noexcept {
        if (previous.slot >= catalog_count_ ||
            (previous.slot == replacement_slot && previous.owner_id == replacement_id)) {
            return;
        }
        CatalogEntry& prior = catalog_[previous.slot];
        if (prior.state != CatalogState::Catalogued || !prior.handle ||
            prior.id != previous.owner_id || prior.revision != previous.revision) {
            return;
        }
        prior.session.reset();
        demote_to_private(prior);
        prior.pace = left_branch_pace(prior.pace);
    }

    // A private entry's retention falls to RecentPrivate (a replaced session, a released or
    // over-budget keep), its checkpoints' observations with it.
    static void demote_to_private(CatalogEntry& entry) noexcept {
        entry.retention = RetentionClass::RecentPrivate;
        entry.kept      = false;
        for (CheckpointObservation& observation : entry.observations) {
            observation.observation.retention_class = RetentionClass::RecentPrivate;
        }
    }

    // The context tokens a kept entry holds: its endpoint's frontier.
    [[nodiscard]] static std::uint64_t kept_entry_tokens(const CatalogEntry& entry) noexcept {
        return entry.summary.endpoint ? entry.summary.endpoint->ref.frontier : 0;
    }

    // The kept entries together hold at most kept_tokens_: past it the oldest kept (the lowest
    // continuation id) falls to the private weight first, then the next.
    void enforce_kept_budget() noexcept {
        std::uint64_t held = 0;
        for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
            const CatalogEntry& entry = catalog_[slot];
            if (entry.state == CatalogState::Catalogued && entry.kept) {
                held += kept_entry_tokens(entry);
            }
        }
        while (held > kept_tokens_) {
            CatalogEntry* oldest = nullptr;
            for (std::uint32_t slot = 0; slot < catalog_count_; ++slot) {
                CatalogEntry& entry = catalog_[slot];
                if (entry.state == CatalogState::Catalogued && entry.kept &&
                    (oldest == nullptr || entry.id < oldest->id)) {
                    oldest = &entry;
                }
            }
            if (oldest == nullptr) { return; }
            held -= kept_entry_tokens(*oldest);
            demote_to_private(*oldest);
        }
    }

    void observe_transfer(const ContextTransferObservation& observation) noexcept {
        const double seconds = static_cast<double>(observation.elapsed_ns) * 1.0e-9;
        context_stats_.actual_context_transfer_seconds += seconds;
        // State units count images, whereas KV units count bytes. Telemetry must
        // use the physical payload for both resources, independent of cost units.
        const std::uint64_t bytes = observation.work.payload_bytes;
        switch (observation.resource) {
        case ContextResourceClass::State:
            switch (observation.direction) {
            case ContextTransferDirection::DeviceToHost:
                ++context_stats_.state_d2h_count;
                context_stats_.state_d2h_bytes += bytes;
                context_stats_.state_d2h_seconds += seconds;
                break;
            case ContextTransferDirection::HostToDevice:
                ++context_stats_.state_h2d_count;
                context_stats_.state_h2d_bytes += bytes;
                context_stats_.state_h2d_seconds += seconds;
                break;
            case ContextTransferDirection::DeviceToDevice:
                ++context_stats_.state_d2d_count;
                context_stats_.state_d2d_bytes += bytes;
                context_stats_.state_d2d_seconds += seconds;
                break;
            }
            break;
        case ContextResourceClass::MainKV:
            observe_kv_transfer(
                observation, context_stats_.main_kv_d2h_pages, context_stats_.main_kv_h2d_pages,
                context_stats_.main_kv_d2d_pages, context_stats_.main_kv_d2h_bytes,
                context_stats_.main_kv_h2d_bytes, context_stats_.main_kv_d2d_bytes,
                context_stats_.main_kv_d2h_seconds, context_stats_.main_kv_h2d_seconds,
                context_stats_.main_kv_d2d_seconds);
            break;
        case ContextResourceClass::BackendKV:
            observe_kv_transfer(
                observation, context_stats_.backend_kv_d2h_pages,
                context_stats_.backend_kv_h2d_pages, context_stats_.backend_kv_d2d_pages,
                context_stats_.backend_kv_d2h_bytes, context_stats_.backend_kv_h2d_bytes,
                context_stats_.backend_kv_d2d_bytes, context_stats_.backend_kv_d2h_seconds,
                context_stats_.backend_kv_h2d_seconds, context_stats_.backend_kv_d2d_seconds);
            break;
        }
    }

    static void observe_kv_transfer(const ContextTransferObservation& observation,
                                    std::uint64_t& d2h_pages, std::uint64_t& h2d_pages,
                                    std::uint64_t& d2d_pages, std::uint64_t& d2h_bytes,
                                    std::uint64_t& h2d_bytes, std::uint64_t& d2d_bytes,
                                    double& d2h_seconds, double& h2d_seconds,
                                    double& d2d_seconds) noexcept {
        const double seconds = static_cast<double>(observation.elapsed_ns) * 1.0e-9;
        switch (observation.direction) {
        case ContextTransferDirection::DeviceToHost:
            d2h_pages += observation.page_count;
            d2h_bytes += observation.units;
            d2h_seconds += seconds;
            break;
        case ContextTransferDirection::HostToDevice:
            h2d_pages += observation.page_count;
            h2d_bytes += observation.units;
            h2d_seconds += seconds;
            break;
        case ContextTransferDirection::DeviceToDevice:
            d2d_pages += observation.page_count;
            d2d_bytes += observation.units;
            d2d_seconds += seconds;
            break;
        }
    }

    template <class Result>
    void observe_transfers(const Result& result) noexcept {
        for (const ContextTransferObservation& observation : result.transfer_observations) {
            observe_transfer(observation);
        }
    }

    template <class Result>
    void observe_operations(const Result& result) noexcept {
        context_stats_.state_moves += result.operations.state_moves;
        context_stats_.state_forks += result.operations.state_forks;
        context_stats_.state_restores += result.operations.state_restores;
        context_stats_.pressure_spill_pages += result.operations.pressure_spill_pages;
        context_stats_.partial_tail_cow_pages += result.operations.partial_tail_cow_pages;
        context_stats_.historical_fork_hits += result.operations.historical_fork_hits;
        context_stats_.truncated_source_aborts += result.operations.truncated_source_aborts;
    }

    std::uint32_t lane_count_           = 0;
    std::uint32_t catalog_count_        = 0;
    std::uint32_t shared_catalog_count_ = 0;
    bool cache_enabled_                 = true;
    std::array<LogicalLaneState, kMaximumConcurrency> lanes_{};
    std::vector<CatalogEntry> catalog_;
    std::vector<SharedCatalogEntry> shared_catalog_;
    std::vector<SessionIndexEntry> session_index_;
    std::vector<PrefixIndexEntry> prefix_index_;
    std::vector<CheckpointObservation> observation_scratch_;
    std::vector<PrefixDemandRecord> demand_window_;
    std::uint32_t max_long_anchors_ = 0;
    std::uint32_t kept_tokens_      = 0; // ContextCacheOptions::kept_tokens
    std::array<ActiveEntry, kMaximumConcurrency> active_{};
    using ContextTransaction =
        std::variant<std::monostate, MaterializationRecord, ActiveCaptureRecord>;
    ContextTransaction transaction_;
    ContextMachineCostModel cost_model_;
    Planner planner_;
    CapturePlanner capture_planner_;
    // Targets the last reserve_active_capture() assessed over all its scenarios (telemetry).
    std::uint32_t last_capture_targets_ = 0;
    RuntimeStats context_stats_;
    std::uint64_t next_continuation_id_ = 1; // counts the requests admitted
    UsualPace usual_pace_;
    TurnPoints turn_points_;
    std::uint64_t next_shared_prefix_id_ = 1;
    std::uint64_t retention_epoch_       = 0;
    std::uint64_t demand_epoch_          = 0;
};

} // namespace ninferno::runtime
