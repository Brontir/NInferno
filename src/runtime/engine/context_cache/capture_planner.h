#pragma once

#include "ninferno/types.h"
#include "runtime/contract/request.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/context_cost.h"
#include "runtime/engine/context_cache/context_portfolio_value.h"
#include "runtime/engine/context_cache/materialization_planner.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace ninferno::runtime {

// Capture publication is optional: without a post-state of strictly positive net value its
// baseline stands (the private-only publication a shared capture falls back to, or Skip). One rule
// prices every capture: the candidate's new checkpoint is an owner of the portfolio like any other,
// with the explicit shared credit of a shared publication and the uses expected of the private
// continuation it joins, and the victims of its pressure lose their saving by the same rule.
//
// Which victims is an admission's question, and its search answers it (materialization_planner.h):
// the capture is a request with nothing to compute that needs the place of its checkpoint. What
// the checkpoint saves does not depend on them, so the cheapest target has the highest net value.
// Where lanes wait, plan() counts the copies once more for each of them and the search does not: on
// random caches with 1 to 7 lanes waiting it still found the best target 97 times of a hundred or
// more, and lost at most 0.11 % of the gain in the others.
template <class ModelContract>
class CapturePublicationPlanner {
public:
    using Program             = typename ModelContract::Program;
    using CaptureAssessment   = typename ModelContract::CaptureAssessment;
    using CapturePressurePlan = typename ModelContract::CapturePressurePlan;
    using ContinuationHandle  = typename ModelContract::ContinuationHandle;
    using SharedPrefixHandle  = typename ModelContract::SharedPrefixHandle;
    using OwnerPolicy         = MaterializationOwnerPolicy;
    using CheckpointPolicy    = MaterializationCheckpointPolicy;

    // The work of one capture decision, every scenario and the private fallback together: as much
    // as a busy admission boundary may spend, about 10 ms on the slowest host.
    static constexpr std::uint64_t kDecisionWork = PlanningWork::kBusyBoundary;

    struct Input {
        const CaptureAssessment* capture = nullptr;
        std::span<const ContinuationHandle* const> private_owners;
        std::span<const PlanningOwnerId> private_owner_ids;
        std::span<const SharedPrefixHandle* const> shared_owners;
        std::span<const PlanningOwnerId> shared_owner_ids;
        std::span<const OwnerPolicy> owner_policies;
        std::span<const CheckpointPolicy> checkpoint_policies;
        std::optional<PlanningOwnerId> direct_shared_victim;
        PortfolioDemandUses demand_uses;
        PortfolioDemandMask candidate_demand_mask = 0;
        // The running request itself: it asks for the shared prefix it publishes.
        PortfolioDemandMask candidate_request       = 0;
        // A request waits that begins with the shared prefix: a use as sure as a declared one's.
        bool candidate_waited_for                   = false;
        std::uint64_t candidate_rebuild_ns          = 0;
        // The uses the candidate's checkpoint is valued with: those expected of the private
        // continuation it is published into when the baseline does not already publish it, 0 when
        // the baseline publishes it too (the private part is then no gain).
        std::uint32_t candidate_expected_uses       = 0;
        // What a turn that goes on from the checkpoint computes up to it without the capture: all,
        // or the way from the last checkpoint below it that the continuation keeps.
        std::uint64_t candidate_recompute_ns        = 0;
        std::uint32_t candidate_use_share           = kPaceUnit; // OwnerPolicy's uses that do so
        std::uint64_t private_baseline_immediate_ns = 0;
        std::uint32_t blocked_runnable_requests     = 0;
        std::uint32_t stable_scenario_ordinal       = 0;
        std::uint64_t work_budget = kDecisionWork; // units (materialization_budget.h)
    };

    struct Result {
        std::optional<CapturePressurePlan> pressure;
        std::vector<PressureOwnerOutcome> owner_outcomes;
        std::vector<PressureCheckpointOutcome> checkpoint_outcomes;
        std::uint64_t immediate_ns            = 0;
        std::uint64_t net_gain                = 0;
        std::uint32_t stable_scenario_ordinal = 0;
    };

    // Of the last plan(), whether or not it found one: the targets assessed and the work done.
    [[nodiscard]] std::uint32_t last_targets_evaluated() const noexcept {
        return targets_evaluated_;
    }

    [[nodiscard]] std::uint64_t last_work() const noexcept { return work_; }

    [[nodiscard]] std::optional<Result>
    plan(Program& program, const ContextMachineCostModel& machine_cost, const Input& input) {
        validate(input);
        targets_evaluated_       = 0;
        work_                    = 0;
        const std::uint64_t gain = begin_portfolio(machine_cost, input);
        if (gain == 0) { return std::nullopt; }

        CaptureProgram captures{.program = program, .input = input, .assessed = targets_evaluated_};
        CaptureCandidate candidate = candidate_of(*input.capture);
        const std::array candidates{
            typename Search::CandidateInput{.candidate = &candidate, .id = kCapture}};
        PlanningLedger ledger;
        std::optional<typename Search::Result> found = search_.plan(
            captures, NoPrompt{}, machine_cost, candidates, 0,
            [&] {
                return typename Search::PressureInputs{.private_owners    = input.private_owners,
                                                       .private_owner_ids = input.private_owner_ids,
                                                       .shared_owners     = input.shared_owners,
                                                       .shared_owner_ids  = input.shared_owner_ids,
                                                       .owner_policy      = owners_,
                                                       .checkpoint_policy = checkpoints_,
                                                       .demand_uses       = input.demand_uses};
            },
            [](PlanningCandidateId, PrivateSourceMode, std::span<const PressureOwnerOutcome>) {
                return std::optional(typename Search::LogicalGoal{.publication_slot = 0});
            },
            PlanningAllowance{.limit             = input.work_budget,
                              .affected_requests = 1U + input.blocked_runnable_requests,
                              .ledger            = &ledger});
        work_ = ledger.spent;
        if (!found) { return std::nullopt; }

        // The lanes wait for its copies, beyond those that the baseline makes as well.
        const std::uint64_t now       = found->diagnostics.predicted_now_ns;
        const std::uint64_t baseline  = input.private_baseline_immediate_ns;
        const std::uint64_t immediate = saturating_multiply(now > baseline ? now - baseline : 0U,
                                                            1ULL + input.blocked_runnable_requests);
        std::uint64_t cost = saturating_add(immediate, found->diagnostics.predicted_future_loss_ns);
        for (const OwnerPolicy& policy : input.owner_policies) {
            if (input.direct_shared_victim == policy.owner) {
                cost = saturating_add(cost, policy.giving_up_ns);
            }
        }
        if (gain <= cost) { return std::nullopt; }
        return Result{
            .pressure                = std::move(found->plan),
            .owner_outcomes          = std::move(found->owner_outcomes),
            .checkpoint_outcomes     = std::move(found->checkpoint_outcomes),
            .immediate_ns            = immediate,
            .net_gain                = gain - cost,
            .stable_scenario_ordinal = input.stable_scenario_ordinal,
        };
    }

private:
    static constexpr PlanningCandidateId kCapture{.value = 0}; // begin_capture_pressure_planning's

    struct NoPrompt {};

    // The capture as an admission's search sees it.
    struct CaptureCandidate {
        RequestPlanSummary request;
        IdentityMaterializationAssessment identity;

        [[nodiscard]] const RequestPlanSummary& summary() const noexcept { return request; }

        [[nodiscard]] const IdentityMaterializationAssessment&
        identity_assessment() const noexcept {
            return identity;
        }
    };

    struct CaptureProgram;

    struct CaptureContract {
        using Program                = CaptureProgram;
        using PreparedPrompt         = NoPrompt;
        using AdmissionCandidate     = CaptureCandidate;
        using ResourcePlan           = CapturePressurePlan;
        using ContinuationHandle     = typename ModelContract::ContinuationHandle;
        using SharedPrefixHandle     = typename ModelContract::SharedPrefixHandle;
        using PressureTargetHandle   = typename ModelContract::PressureTargetHandle;
        using AssessedPressureTarget = typename ModelContract::AssessedPressureTarget;
    };

    using Search                 = MaterializationPlanner<CaptureContract>;
    using AssessedPressureTarget = typename ModelContract::AssessedPressureTarget;

    // The Program's planning session over the capture, sealed as one.
    template <class PlanningSession>
    struct CaptureSession : PlanningSession {
        CaptureSession(PlanningSession&& session, std::uint32_t& assessed)
            : PlanningSession(std::move(session)), assessed_(&assessed) {}

        [[nodiscard]] auto assess(typename ModelContract::PressureTargetHandle target) {
            ++*assessed_;
            return PlanningSession::assess(target);
        }

        [[nodiscard]] PrefillWork
        shared_capture_split_prefill_work(const AssessedPressureTarget&, const NoPrompt&,
                                          std::span<const std::uint32_t>) const {
            return {};
        }

        [[nodiscard]] std::optional<CapturePressurePlan>
        seal(AssessedPressureTarget&& assessed, const NoPrompt&, const FinalScheduleIntent&) {
            return PlanningSession::seal_capture(std::move(assessed));
        }

    private:
        std::uint32_t* assessed_;
    };

    struct CaptureProgram {
        Program& program;
        const Input& input;
        std::uint32_t& assessed;

        [[nodiscard]] auto
        begin_pressure_planning(std::span<const CaptureCandidate* const>,
                                std::span<const PlanningCandidateId>,
                                std::span<const ContinuationHandle* const> private_owners,
                                std::span<const PlanningOwnerId> private_owner_ids,
                                std::span<const SharedPrefixHandle* const> shared_owners,
                                std::span<const PlanningOwnerId> shared_owner_ids) {
            return CaptureSession(program.begin_capture_pressure_planning(
                                      *input.capture, private_owners, private_owner_ids,
                                      shared_owners, shared_owner_ids),
                                  assessed);
        }

        [[nodiscard]] PrefillWork
        shared_capture_split_prefill_work(const CaptureCandidate&, const NoPrompt&,
                                          std::span<const std::uint32_t>) const {
            return {};
        }

        [[nodiscard]] std::optional<CapturePressurePlan>
        seal_identity(const CaptureCandidate&, const NoPrompt& prompt,
                      const FinalScheduleIntent& intent) {
            auto session =
                begin_pressure_planning({}, {}, input.private_owners, input.private_owner_ids,
                                        input.shared_owners, input.shared_owner_ids);
            return session.seal(session.assess(session.identity_target(kCapture)), prompt, intent);
        }
    };

    static void validate(const Input& input) {
        if (input.capture == nullptr ||
            (!input.capture->publishes_shared && !input.capture->publishes_private) ||
            (input.candidate_expected_uses != 0 && !input.capture->publishes_private) ||
            input.private_owners.size() != input.private_owner_ids.size() ||
            input.shared_owners.size() != input.shared_owner_ids.size()) {
            throw std::invalid_argument("capture planning input is malformed");
        }
    }

    [[nodiscard]] static CaptureCandidate candidate_of(const CaptureAssessment& capture) {
        CaptureCandidate candidate;
        IdentityMaterializationAssessment& identity = candidate.identity;
        identity.physical_status                    = capture.physically_feasible
                                                          ? MaterializationPhysicalStatus::Feasible
                                                          : MaterializationPhysicalStatus::Infeasible;
        identity.expandable                         = !capture.physically_feasible;
        for (const ContextTransferRequirement& copy : capture.transfer_requirements) {
            TransferWork& work =
                identity.machine_work.candidate_transfers[static_cast<std::size_t>(copy.direction)];
            work.payload_bytes += copy.work.payload_bytes;
            work.copy_operations += copy.work.copy_operations;
        }
        identity.machine_work.optimistic_candidate_transfers =
            identity.machine_work.candidate_transfers;
        return candidate;
    }

    // The owners beside the capture's own checkpoint, as the search prices what they lose, and what
    // that checkpoint is worth beyond the baseline while nobody but the shared prefix it replaces
    // gives way: 0 where it is worth nothing.
    [[nodiscard]] std::uint64_t begin_portfolio(const ContextMachineCostModel& machine_cost,
                                                const Input& input) {
        owners_.assign(input.owner_policies.begin(), input.owner_policies.end());
        checkpoints_.assign(input.checkpoint_policies.begin(), input.checkpoint_policies.end());
        std::vector<std::uint64_t> baseline;
        for (CheckpointPolicy& checkpoint : checkpoints_) {
            baseline.push_back(checkpoint.baseline_recovery_ns);
            if (input.direct_shared_victim == checkpoint.owner) {
                checkpoint.baseline_recovery_ns = checkpoint.rebuild_ns;
            }
        }
        // The capture's checkpoint is up to two owners': the running continuation's, which goes on
        // from another of its own without it, and a shared prefix, which nobody has without it.
        PlanningOwnerId next = next_candidate_owner(input.owner_policies);
        const std::uint64_t captured_ns =
            price_checkpoint_recovery_work(machine_cost, input.capture->projected_recovery_work);
        const auto add = [&](OwnerPolicy owner, CheckpointPolicy checkpoint,
                             std::uint64_t without_ns) {
            owner.owner = checkpoint.owner  = next;
            checkpoint.rebuild_ns           = input.candidate_rebuild_ns;
            checkpoint.baseline_recovery_ns = std::min(without_ns, captured_ns);
            owners_.push_back(owner);
            checkpoints_.push_back(checkpoint);
            baseline.push_back(without_ns);
            ++next.value;
        };
        if (input.capture->publishes_shared) {
            const SharedCandidateEvidence evidence = input.capture->shared_evidence;
            add({.explicit_shared_credit =
                     input.candidate_waited_for ||
                     has_shared_candidate_evidence(evidence,
                                                   SharedCandidateEvidence::ExplicitBoundary) ||
                     has_shared_candidate_evidence(evidence,
                                                   SharedCandidateEvidence::RequestedAutomatic)},
                {.demand_mask = input.candidate_demand_mask | input.candidate_request},
                input.candidate_rebuild_ns);
        }
        if (input.capture->publishes_private) {
            add({.expected_uses = input.candidate_expected_uses},
                {.demand_mask = input.candidate_demand_mask,
                 .use_share   = input.candidate_use_share},
                input.candidate_recompute_ns);
        }

        std::vector<ContextPortfolioOwnerPolicy> owners;
        for (const OwnerPolicy& policy : owners_) {
            owners.push_back({.owner                  = policy.owner,
                              .expected_uses          = policy.expected_uses,
                              .explicit_shared_credit = policy.explicit_shared_credit});
        }
        std::vector<ContextPortfolioCheckpointValue> values;
        for (std::size_t index = 0; index < checkpoints_.size(); ++index) {
            const CheckpointPolicy& policy = checkpoints_[index];
            values.push_back({.owner                = policy.owner,
                              .demand_mask          = policy.demand_mask,
                              .own_demand           = policy.own_demand,
                              .use_share            = policy.use_share,
                              .rebuild_ns           = policy.rebuild_ns,
                              .baseline_recovery_ns = baseline[index],
                              .target_recovery_ns   = policy.baseline_recovery_ns});
        }
        const ContextPortfolioValueResult value =
            ContextPortfolioValue{}.fold(owners, values, input.demand_uses);
        const std::uint64_t gained =
            saturating_add(value.target_public_value, value.private_transition_gain);
        const std::uint64_t lost =
            saturating_add(value.baseline_public_value, value.private_transition_loss);
        return !value.saturated && gained > lost ? gained - lost : 0U;
    }

    [[nodiscard]] static std::uint64_t saturating_multiply(std::uint64_t value,
                                                           std::uint64_t multiplier) noexcept {
        return multiplier != 0 && value > std::numeric_limits<std::uint64_t>::max() / multiplier
                   ? std::numeric_limits<std::uint64_t>::max()
                   : value * multiplier;
    }

    [[nodiscard]] static PlanningOwnerId
    next_candidate_owner(std::span<const OwnerPolicy> policies) {
        std::uint32_t value = 0;
        for (const OwnerPolicy& policy : policies) {
            if (policy.owner.value >= std::numeric_limits<std::uint32_t>::max() - 1U) {
                throw std::overflow_error("capture portfolio owner ID overflow");
            }
            value = std::max(value, policy.owner.value + 1U);
        }
        return PlanningOwnerId{.value = value};
    }

    Search search_;
    std::vector<OwnerPolicy> owners_;
    std::vector<CheckpointPolicy> checkpoints_;
    std::uint32_t targets_evaluated_ = 0;
    std::uint64_t work_              = 0;
};

} // namespace ninferno::runtime
