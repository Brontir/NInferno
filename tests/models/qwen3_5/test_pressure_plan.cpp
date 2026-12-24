// How good the pressure planner's plans are. A request that lacks StateImages or KV pages takes
// them from the checkpoints of idle conversations, and the planner picks what to give up by a
// bounded search. Here a small model of the context cache's memory offers it the targets a Program
// would, from the Program's own rules (planning/pressure_successors.h), and every plan is held
// against the best one there is, found by trying them all. No GPU.
#include "models/qwen3_5/program/planning/pressure_planner.h"
#include "models/qwen3_5/program/planning/pressure_successors.h"
#include "runtime/engine/context_cache/materialization_planner.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace {

namespace rt = ninferno::runtime;
namespace qw = ninferno::models::qwen3_5;
namespace qd = ninferno::models::qwen3_5::detail;
using ninferno::TransferWork;
using qd::PhysicalResources;
using qd::PressureDecision;
using qd::PressureKVDecision;

constexpr std::uint32_t kPageTokens   = 64;
constexpr std::uint32_t kPrefillChunk = 1024;

int failures = 0;

void expect(bool condition, const std::string& message) {
    if (condition) { return; }
    ++failures;
    std::cerr << "FAIL: " << message << '\n';
}

std::uint32_t pages_of(std::uint32_t tokens) { return (tokens + kPageTokens - 1) / kPageTokens; }

struct Checkpoint {
    rt::CheckpointRef ref;
    rt::PrefillWork rebuild; // from the root
    std::uint32_t image    = 0;
    std::uint32_t demanded = 0; // MaterializationCheckpointPolicy::demand_mask
};

// An idle conversation, or a shared prefix: its checkpoints in ContinuationSummary's order (the
// endpoint, the turn closure, the anchors) and the pages of its address space. Owners may hold the
// same images and pages.
struct Owner {
    std::uint32_t weight = 1; // private_retention_weight
    bool shared          = false;
    std::vector<Checkpoint> checkpoints;
    std::vector<std::uint32_t> pages;
};

struct Memory {
    std::vector<Owner> owners;
    std::uint32_t images = 0, pages = 0; // in use, all by the owners
    std::uint32_t image_capacity = 0, page_capacity = 0;
    std::uint32_t needed_images = 0, needed_pages = 0;
    rt::PrefillWork request;
    TransferWork page; // one KV page's copy; its operations are per contiguous run
    bool host                        = true;
    rt::ContextMachineCostModel cost = rt::generic_context_machine_cost_model();
};

// What a target does to one owner.
struct Outcome {
    bool evicted = false;
    std::vector<rt::CheckpointRef> dropped;
    std::vector<PressureKVDecision> moves;
};

Outcome outcome_of(const PressureDecision* decision) {
    if (decision == nullptr) { return {}; }
    return {.evicted = decision->evicts_continuation,
            .dropped = decision->dropped_checkpoints,
            .moves   = decision->main_kv_changes};
}

bool contains(const std::vector<rt::CheckpointRef>& refs, rt::CheckpointRef ref) {
    return std::find(refs.begin(), refs.end(), ref) != refs.end();
}

std::uint32_t retained_pages(const Owner& owner, const Outcome& outcome) {
    std::uint32_t pages = 0;
    for (const Checkpoint& checkpoint : owner.checkpoints) {
        if (!outcome.evicted && !contains(outcome.dropped, checkpoint.ref)) {
            pages = std::max(pages, pages_of(checkpoint.ref.frontier));
        }
    }
    return pages;
}

TransferWork move_work(const Memory& memory, std::uint32_t pages, std::uint32_t runs) {
    return {.payload_bytes   = memory.page.payload_bytes * pages,
            .copy_operations = memory.page.copy_operations * runs};
}

struct Impact {
    std::uint32_t owner = 0;
    rt::CheckpointRef checkpoint;
    bool survives = true;
    std::vector<rt::CheckpointRecoveryAlternativeWork> alternatives;
};

// The state a target leaves, exactly: ProgramImpl::evaluate_pressure_target and
// pressure_checkpoint_recovery_impacts over the model's memory.
struct Evaluation {
    bool valid = true;
    PhysicalResources residual;
    rt::MaterializationMachineWork work;
    std::vector<Impact> impacts;
    std::uint64_t projection_work = 1;
};

Evaluation evaluate(const Memory& memory, std::span<const Outcome> outcomes) {
    Evaluation out;
    std::vector<bool> page_held(memory.pages), page_moved(memory.pages), image_held(memory.images);
    std::uint32_t moved = 0, runs = 0;
    for (std::size_t index = 0; index < memory.owners.size(); ++index) {
        const Owner& owner           = memory.owners[index];
        const Outcome& outcome       = outcomes[index];
        const std::uint32_t retained = retained_pages(owner, outcome);
        for (std::uint32_t page = 0; page < retained; ++page) {
            page_held[owner.pages[page]] = true;
        }
        for (const Checkpoint& checkpoint : owner.checkpoints) {
            if (!outcome.evicted && !contains(outcome.dropped, checkpoint.ref)) {
                image_held[checkpoint.image] = true;
            }
        }
        for (const PressureKVDecision& move : outcome.moves) {
            ++runs;
            for (std::uint32_t page = 0; page < move.page_count; ++page) {
                const std::uint32_t offset = move.begin_page + page;
                // A page a target drops cannot move, nor a page move twice.
                if (offset >= retained || page_moved[owner.pages[offset]]) {
                    out.valid = false;
                    return out;
                }
                page_moved[owner.pages[offset]] = true;
                ++moved;
            }
        }
    }
    const auto left = [](const std::vector<bool>& held) {
        return static_cast<std::uint32_t>(std::count(held.begin(), held.end(), true));
    };
    const auto short_of = [](std::uint32_t used, std::uint32_t needed, std::uint32_t capacity) {
        return used + needed > capacity ? used + needed - capacity : 0U;
    };
    out.residual.device.state_slots =
        short_of(left(image_held), memory.needed_images, memory.image_capacity);
    out.residual.device.main_kv_pages =
        short_of(left(page_held) - moved, memory.needed_pages, memory.page_capacity);
    out.work.remaining_prefill_work = memory.request;
    out.work.pressure_transfers[0]  = move_work(memory, moved, runs);

    for (std::size_t index = 0; index < memory.owners.size(); ++index) {
        const Owner& owner     = memory.owners[index];
        const Outcome& outcome = outcomes[index];
        out.projection_work +=
            outcome.evicted || !outcome.dropped.empty() || !outcome.moves.empty();
        std::vector<const Checkpoint*> ordered;
        for (const Checkpoint& checkpoint : owner.checkpoints) { ordered.push_back(&checkpoint); }
        std::sort(ordered.begin(), ordered.end(), [](const Checkpoint* a, const Checkpoint* b) {
            return qd::checkpoint_precedes(a->ref, b->ref);
        });
        std::vector<std::pair<const Checkpoint*, rt::CoalescedTransferWork>> kept;
        for (const Checkpoint* checkpoint : ordered) {
            Impact impact{.owner      = static_cast<std::uint32_t>(index),
                          .checkpoint = checkpoint->ref,
                          .survives =
                              !outcome.evicted && !contains(outcome.dropped, checkpoint->ref)};
            impact.alternatives.push_back({.prefill = checkpoint->rebuild});
            out.projection_work += 2;
            if (impact.survives) {
                std::uint32_t missing = 0, missing_runs = 0;
                bool previous = false;
                for (std::uint32_t page = 0; page < pages_of(checkpoint->ref.frontier); ++page) {
                    const bool away = page_moved[owner.pages[page]];
                    missing += away;
                    missing_runs += away && !previous;
                    previous = away;
                    ++out.projection_work;
                }
                rt::CoalescedTransferWork restore{};
                restore[1] = move_work(memory, missing, missing_runs);
                impact.alternatives.push_back({.transfers = restore});
                kept.emplace_back(checkpoint, restore);
            }
            for (const auto& [below, restore] : kept) {
                if (below == checkpoint) { continue; }
                impact.alternatives.push_back(
                    {.transfers = restore,
                     .prefill   = rt::make_prefill_work(
                         below->ref.frontier, checkpoint->ref.frontier - below->ref.frontier, 0, 0,
                         kPrefillChunk)});
            }
            out.impacts.push_back(std::move(impact));
        }
    }
    return out;
}

std::vector<rt::MaterializationOwnerPolicy> owner_policies(const Memory& memory) {
    std::vector<rt::MaterializationOwnerPolicy> out;
    for (std::uint32_t index = 0; index < memory.owners.size(); ++index) {
        const Owner& owner = memory.owners[index];
        out.push_back({.owner                    = {.value = index},
                       .private_retention_weight = owner.shared ? 0U : owner.weight,
                       .explicit_shared_credit   = owner.shared});
    }
    return out;
}

std::vector<rt::MaterializationCheckpointPolicy> checkpoint_policies(const Memory& memory) {
    std::vector<rt::MaterializationCheckpointPolicy> out;
    for (std::uint32_t index = 0; index < memory.owners.size(); ++index) {
        for (const Checkpoint& checkpoint : memory.owners[index].checkpoints) {
            out.push_back({.owner       = {.value = index},
                           .checkpoint  = checkpoint.ref,
                           .demand_mask = checkpoint.demanded,
                           .rebuild_ns  = memory.cost.prefill_ns(checkpoint.rebuild)});
        }
    }
    return out;
}

// The planner's own price of a target (MaterializationPlanner::fold_assessment).
std::uint64_t price(const Memory& memory, const Evaluation& target) {
    std::vector<rt::ContextPortfolioOwnerPolicy> owners;
    for (const auto& policy : owner_policies(memory)) {
        owners.push_back({.owner                    = policy.owner,
                          .private_retention_weight = policy.private_retention_weight,
                          .explicit_shared_credit   = policy.explicit_shared_credit});
    }
    std::vector<rt::ContextPortfolioCheckpointValue> checkpoints;
    for (const auto& policy : checkpoint_policies(memory)) {
        const auto impact =
            std::find_if(target.impacts.begin(), target.impacts.end(), [&](const Impact& item) {
                return item.owner == policy.owner.value && item.checkpoint == policy.checkpoint;
            });
        checkpoints.push_back({.owner              = policy.owner,
                               .demand_mask        = policy.demand_mask,
                               .rebuild_ns         = policy.rebuild_ns,
                               .target_recovery_ns = rt::price_checkpoint_recovery_work(
                                   memory.cost, impact->alternatives)});
    }
    const auto value = rt::ContextPortfolioValue{}.fold(owners, checkpoints);
    return rt::price_materialization_machine_work(memory.cost, target.work).immediate_ns +
           value.baseline_public_value - value.target_public_value + value.private_transition_loss;
}

// The cheapest target that leaves room, over every one there is: each owner evicted, or with any of
// its checkpoints dropped but the last and any number of the pages at its end moved to Host.
std::uint64_t best_price(const Memory& memory) {
    // Per owner and set of dropped checkpoints, by the pages that move.
    std::vector<std::vector<std::vector<Outcome>>> choices(memory.owners.size());
    for (std::size_t index = 0; index < memory.owners.size(); ++index) {
        const Owner& owner = memory.owners[index];
        choices[index].push_back({{.evicted = true}});
        const std::uint32_t sets = 1U << owner.checkpoints.size();
        for (std::uint32_t set = 0; set + 1U < sets; ++set) {
            Outcome outcome;
            for (std::size_t bit = 0; bit < owner.checkpoints.size(); ++bit) {
                if ((set >> bit) & 1U) { outcome.dropped.push_back(owner.checkpoints[bit].ref); }
            }
            std::vector<Outcome>& targets = choices[index].emplace_back(1, outcome);
            const std::uint32_t retained  = retained_pages(owner, outcome);
            for (std::uint32_t moved = 1; memory.host && moved <= retained; ++moved) {
                outcome.moves = {{.begin_page = retained - moved,
                                  .page_count = moved,
                                  .kind       = qd::PressureKVDecisionKind::DemoteToHost}};
                targets.push_back(outcome);
            }
        }
    }
    std::uint64_t best = std::numeric_limits<std::uint64_t>::max();
    std::vector<Outcome> outcomes(memory.owners.size());
    const auto visit = [&](const auto& self, std::size_t index) -> void {
        for (const std::vector<Outcome>& targets : choices[index]) {
            for (const Outcome& outcome : targets) {
                outcomes[index] = outcome;
                if (index + 1U < choices.size()) {
                    self(self, index + 1U);
                    continue;
                }
                const Evaluation target = evaluate(memory, outcomes);
                if (!target.valid) { break; }
                if (target.residual == PhysicalResources{}) {
                    best = std::min(best, price(memory, target));
                    break; // more pages of the same owner only add to the price
                }
            }
        }
    };
    visit(visit, 0);
    return best;
}

// The Program side of the planner over the model: a planning session as
// PressurePlanningSessionImpl runs one, for one request that resumes nothing.
struct Prompt {};

struct Handle {};

struct Plan {
    std::vector<Outcome> outcomes;
};

struct Candidate {
    rt::RequestPlanSummary value;
    rt::IdentityMaterializationAssessment identity;

    [[nodiscard]] const rt::RequestPlanSummary& summary() const noexcept { return value; }

    [[nodiscard]] const rt::IdentityMaterializationAssessment&
    identity_assessment() const noexcept {
        return identity;
    }
};

struct Target {
    std::uint32_t index = 0;
};

struct Assessed {
    struct Storage {
        std::vector<rt::PressureOwnerOutcome> owners;
        std::vector<Impact> impacts;
        std::vector<rt::PressureCheckpointRecoveryImpact> views;
        rt::PressureTargetAssessment assessment;
        std::uint32_t target = 0;
    };

    std::unique_ptr<Storage> storage = std::make_unique<Storage>();

    [[nodiscard]] const rt::PressureTargetAssessment& assessment() const noexcept {
        return storage->assessment;
    }
};

class Session {
public:
    using Choices = std::vector<std::uint16_t>; // per owner: 0 untouched, else a decision

    struct Cursor {
        Choices choices;
        PhysicalResources residual;
        std::vector<std::pair<std::size_t, std::optional<PressureDecision>>> options;
        std::size_t next_owner = 0, next_option = 0;
        std::uint32_t scan = 1;
        bool restore       = false;
    };

    struct Expansion {
        std::uint32_t parent = 0, owner_end = 0, fresh = 0;
        std::vector<Choices> children;

        [[nodiscard]] std::uint32_t new_canonical_count() const noexcept { return fresh; }
    };

    struct View {
        std::span<const Target> children;
        std::uint32_t new_canonical_count = 0;
        bool complete                     = true;
    };

    explicit Session(const Memory& memory) : memory_(&memory), decisions_(memory.owners.size()) {
        for (std::size_t owner = 0; owner < memory.owners.size(); ++owner) {
            decisions_[owner].push_back(eviction(owner));
        }
        (void)intern(Choices(memory.owners.size(), 0));
    }

    [[nodiscard]] Target identity_target(rt::PlanningCandidateId) const { return {0}; }

    [[nodiscard]] Target maximal_target(rt::PlanningCandidateId) {
        return {intern(Choices(memory_->owners.size(), 1))};
    }

    [[nodiscard]] Target root_maximal_target(rt::PlanningCandidateId id) {
        const Target target          = maximal_target(id);
        nodes_[target.index].maximal = true;
        return target;
    }

    [[nodiscard]] rt::PressureTargetGuidance guidance(Target target) {
        auto out                  = guidance_of(nodes_[target.index].choices, {}, nullptr);
        out.stable_target_ordinal = target.index;
        return out;
    }

    [[nodiscard]] Assessed assess(Target target) {
        ++assessments;
        const Evaluation evaluation = evaluate(*memory_, outcomes(nodes_[target.index].choices));
        Assessed out;
        Assessed::Storage& storage         = *out.storage;
        storage.target                     = target.index;
        storage.impacts                    = evaluation.impacts;
        rt::PressureTargetAssessment& view = storage.assessment;
        for (std::size_t owner = 0; owner < memory_->owners.size(); ++owner) {
            const PressureDecision* decision = decision_of(nodes_[target.index].choices, owner);
            if (decision == nullptr) { continue; }
            storage.owners.push_back(owner_outcome(owner, *decision));
            view.degradation_units += storage.owners.back().degradation_units;
            view.dropped_checkpoints += decision->checkpoint_drops;
        }
        for (const Impact& impact : storage.impacts) {
            storage.views.push_back({.owner                = {.value = impact.owner},
                                     .checkpoint           = impact.checkpoint,
                                     .target_recovery_work = impact.alternatives,
                                     .survives             = impact.survives});
        }
        view.physical_status       = !evaluation.valid
                                         ? rt::MaterializationPhysicalStatus::StructuralInvalid
                                     : evaluation.residual == PhysicalResources{}
                                         ? rt::MaterializationPhysicalStatus::Feasible
                                         : rt::MaterializationPhysicalStatus::Infeasible;
        view.machine_work          = evaluation.work;
        view.owner_outcomes        = storage.owners;
        view.checkpoint_impacts    = storage.views;
        view.stable_target_ordinal = target.index;
        view.projection_work       = evaluation.projection_work;
        view.root_maximal          = nodes_[target.index].maximal;
        view.expandable =
            evaluation.valid &&
            std::any_of(nodes_[target.index].choices.begin(), nodes_[target.index].choices.end(),
                        [](std::uint16_t choice) { return choice != 1; });
        nodes_[target.index].residual = evaluation.residual;
        return out;
    }

    [[nodiscard]] Expansion prepare_expansion(Target parent, std::uint32_t maximum_owners) {
        const Node node = nodes_[parent.index];
        Expansion out{.parent    = parent.index,
                      .owner_end = static_cast<std::uint32_t>(std::min<std::size_t>(
                          node.choices.size(), node.next_owner + maximum_owners))};
        for (std::size_t owner = node.next_owner; owner < out.owner_end; ++owner) {
            if (node.choices[owner] == 1) { continue; }
            for (PressureDecision& decision :
                 successors(owner, node.residual, decision_of(node.choices, owner), node.choices)) {
                Choices child = node.choices;
                child[owner]  = intern_decision(owner, std::move(decision));
                if (child == node.choices || std::find(out.children.begin(), out.children.end(),
                                                       child) != out.children.end()) {
                    continue;
                }
                out.fresh += find(child) == nodes_.size();
                out.children.push_back(std::move(child));
            }
        }
        return out;
    }

    [[nodiscard]] View commit_expansion(Expansion&& prepared) {
        children_.clear();
        for (const Choices& child : prepared.children) { children_.push_back({intern(child)}); }
        Node& node      = nodes_[prepared.parent];
        node.next_owner = prepared.owner_end;
        return {.children            = children_,
                .new_canonical_count = prepared.fresh,
                .complete            = node.next_owner == node.choices.size()};
    }

    void discard_expansion(Expansion&&) noexcept {}

    [[nodiscard]] Cursor begin_construction(Target target, bool restore = false) {
        const Node& node = nodes_[target.index];
        return {.choices  = node.choices,
                .residual = evaluate(*memory_, outcomes(node.choices)).residual,
                .restore  = restore};
    }

    [[nodiscard]] rt::PressureConstructionStep next_construction_option(Cursor& cursor) {
        if (cursor.next_option < cursor.options.size()) {
            const auto index              = static_cast<std::uint32_t>(cursor.next_option++);
            const auto& [owner, decision] = cursor.options[index];
            return {.guidance = guidance_of(cursor.choices, owner, decision ? &*decision : nullptr),
                    .option   = {.scan_generation = cursor.scan, .index = index}};
        }
        if (cursor.next_owner == memory_->owners.size()) { return {.exhausted = true}; }
        const std::size_t owner         = cursor.next_owner++;
        const PressureDecision* current = decision_of(cursor.choices, owner);
        if (cursor.restore) {
            if (current == nullptr) { return {}; }
            cursor.options.emplace_back(owner, std::nullopt);
            for (PressureDecision& decision :
                 successors(owner, nodes_[0].residual, nullptr, cursor.choices)) {
                if (decision != *current && !decision.evicts_continuation) {
                    cursor.options.emplace_back(owner, std::move(decision));
                }
            }
        } else if (current == nullptr || !current->evicts_continuation) {
            for (PressureDecision& decision :
                 successors(owner, cursor.residual, current, cursor.choices)) {
                cursor.options.emplace_back(owner, std::move(decision));
            }
        }
        return {};
    }

    void choose_construction(Cursor& cursor, rt::PressureConstructionOptionId option) {
        auto& [owner, decision] = cursor.options.at(option.index);
        cursor.choices[owner] =
            decision ? intern_decision(owner, std::move(*decision)) : std::uint16_t{0};
        cursor.residual   = guided_residual(cursor.choices, {}, nullptr);
        cursor.next_owner = cursor.next_option = 0;
        cursor.options.clear();
        ++cursor.scan;
    }

    [[nodiscard]] std::optional<Target> construction_target(const Cursor& cursor) {
        return Target{intern(cursor.choices)};
    }

    [[nodiscard]] rt::PrefillWork
    shared_capture_split_prefill_work(const Assessed&, const Prompt&,
                                      std::span<const std::uint32_t>) const {
        return memory_->request;
    }

    [[nodiscard]] std::optional<Plan> seal(Assessed&& assessed, const Prompt&,
                                           rt::FinalScheduleIntent) const {
        return Plan{.outcomes = outcomes(nodes_[assessed.storage->target].choices)};
    }

    static inline std::uint32_t assessments = 0;

private:
    struct Node {
        Choices choices;
        PhysicalResources residual;
        std::uint32_t next_owner = 0;
        bool maximal             = false;
    };

    [[nodiscard]] std::size_t find(const Choices& choices) const {
        return static_cast<std::size_t>(
            std::find_if(nodes_.begin(), nodes_.end(),
                         [&](const Node& node) { return node.choices == choices; }) -
            nodes_.begin());
    }

    std::uint32_t intern(const Choices& choices) {
        const std::size_t found = find(choices);
        if (found == nodes_.size()) {
            nodes_.push_back(
                {.choices = choices, .residual = guided_residual(choices, {}, nullptr)});
        }
        return static_cast<std::uint32_t>(found);
    }

    std::uint16_t intern_decision(std::size_t owner, PressureDecision decision) {
        auto& known      = decisions_[owner];
        const auto found = std::find(known.begin(), known.end(), decision);
        const auto index = found - known.begin();
        if (found == known.end()) { known.push_back(std::move(decision)); }
        return static_cast<std::uint16_t>(index + 1);
    }

    [[nodiscard]] const PressureDecision* decision_of(const Choices& choices,
                                                      std::size_t owner) const {
        return choices[owner] == 0 ? nullptr : &decisions_[owner][choices[owner] - 1U];
    }

    [[nodiscard]] std::vector<Outcome> outcomes(const Choices& choices) const {
        std::vector<Outcome> out;
        for (std::size_t owner = 0; owner < choices.size(); ++owner) {
            out.push_back(outcome_of(decision_of(choices, owner)));
        }
        return out;
    }

    [[nodiscard]] static rt::PressureOwnerOutcome owner_outcome(std::size_t owner,
                                                                const PressureDecision& decision) {
        return {.owner               = {.value = static_cast<std::uint32_t>(owner)},
                .disposition         = decision.evicts_continuation ? rt::VictimDisposition::Evicted
                                                                    : rt::VictimDisposition::Retained,
                .degradation_units   = qd::degradation_units(decision),
                .dropped_checkpoints = decision.checkpoint_drops};
    }

    // How many owners hold each image and page: what one of them alone gives up is freed only
    // where it is the last.
    [[nodiscard]] bool only_holder(std::size_t owner, bool image, std::uint32_t object) const {
        for (std::size_t other = 0; other < memory_->owners.size(); ++other) {
            if (other == owner) { continue; }
            const Owner& holder = memory_->owners[other];
            if (image ? std::any_of(holder.checkpoints.begin(), holder.checkpoints.end(),
                                    [&](const Checkpoint& c) { return c.image == object; })
                      : std::find(holder.pages.begin(), holder.pages.end(), object) !=
                            holder.pages.end()) {
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] PhysicalResources freed(std::size_t index, const Outcome& outcome) const {
        const Owner& owner = memory_->owners[index];
        PhysicalResources out;
        std::vector<std::uint32_t> kept, lost;
        for (const Checkpoint& checkpoint : owner.checkpoints) {
            const bool survives = !outcome.evicted && !contains(outcome.dropped, checkpoint.ref);
            (survives ? kept : lost).push_back(checkpoint.image);
        }
        std::sort(lost.begin(), lost.end());
        lost.erase(std::unique(lost.begin(), lost.end()), lost.end());
        for (const std::uint32_t image : lost) {
            out.device.state_slots += std::find(kept.begin(), kept.end(), image) == kept.end() &&
                                      only_holder(index, true, image);
        }
        for (std::size_t page = retained_pages(owner, outcome); page < owner.pages.size(); ++page) {
            out.device.main_kv_pages += only_holder(index, false, owner.pages[page]);
        }
        return out;
    }

    [[nodiscard]] PressureDecision eviction(std::size_t owner) const {
        PressureDecision out;
        out.id             = std::numeric_limits<std::uint64_t>::max();
        out.effect.removed = freed(owner, {.evicted = true});
        out.checkpoint_drops =
            static_cast<std::uint32_t>(memory_->owners[owner].checkpoints.size());
        out.evicts_continuation = true;
        out.shared_owner        = memory_->owners[owner].shared;
        return out;
    }

    [[nodiscard]] std::optional<PressureDecision>
    drop_option(std::size_t owner, const qw::ContinuationSummary& summary,
                std::span<const rt::CheckpointRef> dropped) const {
        if (dropped.empty() || dropped.size() >= memory_->owners[owner].checkpoints.size()) {
            return std::nullopt;
        }
        PressureDecision out;
        out.dropped_checkpoints.assign(dropped.begin(), dropped.end());
        std::sort(out.dropped_checkpoints.begin(), out.dropped_checkpoints.end(),
                  [](rt::CheckpointRef a, rt::CheckpointRef b) {
                      return std::tuple{a.kind, a.frontier, a.ordinal} <
                             std::tuple{b.kind, b.frontier, b.ordinal};
                  });
        out.checkpoint_drops = static_cast<std::uint32_t>(dropped.size());
        out.dropped_rebuilds =
            qd::checkpoint_rebuilds(summary, out.dropped_checkpoints, kPrefillChunk);
        out.effect.removed         = freed(owner, {.dropped = out.dropped_checkpoints});
        out.checkpoint_drop_effect = out.effect;
        out.id                     = 1;
        for (const rt::CheckpointRef ref : out.dropped_checkpoints) {
            out.id = ninferno::fnv::mix(out.id, static_cast<std::uint64_t>(ref.kind));
            out.id = ninferno::fnv::mix(out.id, ref.frontier);
        }
        return out;
    }

    [[nodiscard]] PressureDecision replica_changes(PressureDecision out) const {
        for (const PressureKVDecision& move : out.main_kv_changes) {
            out.effect.removed.device.main_kv_pages += move.page_count;
            out.transfer_requirements.push_back(
                {.resource   = rt::ContextResourceClass::MainKV,
                 .direction  = rt::ContextTransferDirection::DeviceToHost,
                 .units      = move.page_count,
                 .page_count = move.page_count,
                 .work       = move_work(*memory_, move.page_count, 1)});
        }
        out.id = qd::explicit_pressure_identity(out);
        return out;
    }

    // `current` and `requested` more pages from the end of what `retained` leaves of the owner.
    [[nodiscard]] std::optional<PressureDecision>
    replica_option(std::size_t index, PhysicalResources requested, std::uint32_t retained,
                   const PressureDecision* current, const Choices& choices) const {
        const Owner& owner = memory_->owners[index];
        if (!memory_->host || requested.device.main_kv_pages == 0) { return std::nullopt; }
        PressureDecision out;
        if (current != nullptr) { out.main_kv_changes = current->main_kv_changes; }
        out.shared_owner = owner.shared;
        std::vector<bool> taken(retained);
        for (const PressureKVDecision& move : out.main_kv_changes) {
            for (std::uint32_t page = 0; page < move.page_count; ++page) {
                taken.at(move.begin_page + page) = true;
            }
        }
        // A page that another owner of the target moves already is not this one's to move.
        for (std::size_t other = 0; other < choices.size(); ++other) {
            const PressureDecision* decision = decision_of(choices, other);
            if (other == index || decision == nullptr) { continue; }
            for (const PressureKVDecision& move : decision->main_kv_changes) {
                for (std::uint32_t page = 0; page < move.page_count; ++page) {
                    const std::uint32_t moved =
                        memory_->owners[other].pages[move.begin_page + page];
                    for (std::uint32_t own = 0; own < retained; ++own) {
                        if (owner.pages[own] == moved) { taken[own] = true; }
                    }
                }
            }
        }
        std::uint32_t wanted = requested.device.main_kv_pages;
        bool grew            = false;
        for (std::uint32_t end = retained; end != 0 && wanted != 0;) {
            if (taken[end - 1U]) {
                --end;
                continue;
            }
            std::uint32_t begin = end;
            while (begin != 0 && !taken[begin - 1U] && end - begin < wanted) { --begin; }
            const std::uint32_t pages = end - begin;
            out.main_kv_changes.push_back({.begin_page = begin,
                                           .page_count = pages,
                                           .kind       = qd::PressureKVDecisionKind::DemoteToHost});
            wanted -= pages;
            end  = begin;
            grew = true;
        }
        if (!grew) { return std::nullopt; }
        return replica_changes(std::move(out));
    }

    [[nodiscard]] std::vector<PressureDecision> successors(std::size_t index,
                                                           PhysicalResources residual,
                                                           const PressureDecision* current,
                                                           const Choices& choices) const {
        const Owner& owner                    = memory_->owners[index];
        const qw::ContinuationSummary summary = summary_of(owner);
        std::vector<PressureDecision> out     = qd::private_pressure_successors(
            summary, residual, current,
            [&](std::span<const rt::CheckpointRef> dropped) {
                return drop_option(index, summary, dropped);
            },
            [&](PhysicalResources requested, const qw::TargetKVRequirement* retained,
                std::span<const rt::CheckpointRef>) {
                return replica_option(index, requested,
                                      retained != nullptr
                                              ? retained->main_pages
                                              : static_cast<std::uint32_t>(owner.pages.size()),
                                          current, choices);
            },
            [&](PressureDecision changes) { return replica_changes(std::move(changes)); });
        out.push_back(decisions_[index].front());
        return out;
    }

    [[nodiscard]] static qw::ContinuationSummary summary_of(const Owner& owner) {
        qw::ContinuationSummary summary;
        for (const Checkpoint& checkpoint : owner.checkpoints) {
            const std::uint32_t frontier = checkpoint.ref.frontier;
            const qw::CheckpointSummary item{
                .ref          = checkpoint.ref,
                .required_kv  = {.main_frontier = frontier, .main_pages = pages_of(frontier)},
                .rebuild_work = checkpoint.rebuild};
            switch (checkpoint.ref.kind) {
            case rt::CheckpointKind::SessionEndpoint:
                summary.endpoint = item;
                break;
            case rt::CheckpointKind::LongAnchor:
                summary.long_anchors.push_back(item);
                break;
            default:
                summary.rewrite = item;
            }
        }
        return summary;
    }

    [[nodiscard]] PhysicalResources guided_residual(const Choices& choices,
                                                    std::optional<std::size_t> changed,
                                                    const PressureDecision* change) const {
        std::uint32_t images = 0, pages = 0;
        for (std::size_t owner = 0; owner < choices.size(); ++owner) {
            const PressureDecision* decision =
                changed == owner ? change : decision_of(choices, owner);
            if (decision == nullptr) { continue; }
            images += decision->effect.removed.device.state_slots;
            pages += decision->effect.removed.device.main_kv_pages;
        }
        // What several owners hold comes free when the last of them lets go.
        const auto let_go = [&](bool image, std::uint32_t object) {
            std::uint32_t holders = 0;
            for (std::size_t owner = 0; owner < choices.size(); ++owner) {
                const Owner& holder = memory_->owners[owner];
                const PressureDecision* decision =
                    changed == owner ? change : decision_of(choices, owner);
                const bool evicted = decision != nullptr && decision->evicts_continuation;
                if (!image) {
                    if (std::find(holder.pages.begin(), holder.pages.end(), object) ==
                        holder.pages.end()) {
                        continue;
                    }
                    if (!evicted) { return false; }
                    ++holders;
                    continue;
                }
                for (const Checkpoint& checkpoint : holder.checkpoints) {
                    if (checkpoint.image != object) { continue; }
                    if (!evicted && (decision == nullptr ||
                                     !contains(decision->dropped_checkpoints, checkpoint.ref))) {
                        return false;
                    }
                    ++holders;
                }
            }
            return holders > 1;
        };
        for (std::uint32_t image = 0; image < memory_->images; ++image) {
            images += let_go(true, image);
        }
        for (std::uint32_t page = 0; page < memory_->pages; ++page) {
            pages += let_go(false, page);
        }
        const auto short_of = [](std::uint32_t needed, std::uint32_t free) {
            return needed > free ? needed - free : 0U;
        };
        PhysicalResources out;
        out.device.state_slots =
            short_of(memory_->images + memory_->needed_images, memory_->image_capacity + images);
        out.device.main_kv_pages =
            short_of(memory_->pages + memory_->needed_pages, memory_->page_capacity + pages);
        return out;
    }

    // PressurePlanningSessionImpl::guidance_choices.
    [[nodiscard]] rt::PressureTargetGuidance guidance_of(const Choices& choices,
                                                         std::optional<std::size_t> changed,
                                                         const PressureDecision* change) {
        guided_owners_.clear();
        guided_losses_.clear();
        guided_restores_.clear();
        rt::PressureTargetGuidance out;
        out.estimated_machine_work.remaining_prefill_work = memory_->request;
        std::array<std::uint64_t, 2> relief{};
        for (std::size_t owner = 0; owner < choices.size(); ++owner) {
            const PressureDecision* decision =
                changed == owner ? change : decision_of(choices, owner);
            if (choices[owner] != 1) {
                const PressureDecision* before = decision_of(choices, owner);
                const auto& all                = decisions_[owner].front().effect.removed.device;
                const auto& done               = before != nullptr ? before->effect.removed.device
                                                                   : qd::PhysicalDeviceResources{};
                relief[0]                      = std::max<std::uint64_t>(
                    relief[0],
                    all.state_slots > done.state_slots ? all.state_slots - done.state_slots : 0U);
                relief[1] =
                    std::max<std::uint64_t>(relief[1], all.main_kv_pages > done.main_kv_pages
                                                           ? all.main_kv_pages - done.main_kv_pages
                                                           : 0U);
            }
            if (decision == nullptr) { continue; }
            const rt::PlanningOwnerId id{.value = static_cast<std::uint32_t>(owner)};
            for (std::size_t drop = 0; drop < decision->dropped_checkpoints.size(); ++drop) {
                guided_losses_.push_back({.owner      = id,
                                          .checkpoint = decision->dropped_checkpoints[drop],
                                          .kept       = decision->dropped_rebuilds[drop].kept,
                                          .rebuild    = decision->dropped_rebuilds[drop].work});
            }
            rt::PressureOwnerRecoveryGuidance restore{.owner = id};
            for (const rt::ContextTransferRequirement& move : decision->transfer_requirements) {
                for (TransferWork* sum : {&restore.additional_restore[1],
                                          &out.estimated_machine_work.pressure_transfers[0]}) {
                    sum->payload_bytes += move.work.payload_bytes;
                    sum->copy_operations += move.work.copy_operations;
                }
            }
            guided_restores_.push_back(restore);
            guided_owners_.push_back(owner_outcome(owner, *decision));
            out.degradation_units += guided_owners_.back().degradation_units;
            out.dropped_checkpoints += decision->checkpoint_drops;
        }
        const PhysicalResources residual = guided_residual(choices, changed, change);
        const auto append = [&](std::uint64_t value, std::uint64_t capacity, std::uint64_t most) {
            if (value == 0) { return; }
            ++out.physical.unsatisfied_constraints;
            out.physical.normalized_residual_q20 +=
                value >= capacity ? 1U << 20U : ((value << 20U) + capacity - 1U) / capacity;
            out.physical.estimated_remaining_steps = std::max<std::uint32_t>(
                out.physical.estimated_remaining_steps,
                most == 0 ? std::numeric_limits<std::uint32_t>::max()
                          : static_cast<std::uint32_t>(1U + (value - 1U) / most));
        };
        append(residual.device.state_slots, memory_->image_capacity, relief[0]);
        append(residual.device.main_kv_pages, memory_->page_capacity, relief[1]);
        out.owner_outcomes             = guided_owners_;
        out.checkpoint_losses          = guided_losses_;
        out.recovery_estimates         = guided_restores_;
        out.recovery_estimate_complete = true;
        return out;
    }

    const Memory* memory_;
    std::vector<std::vector<PressureDecision>> decisions_; // per owner, the eviction first
    std::vector<Node> nodes_;
    std::vector<Target> children_;
    std::vector<rt::PressureOwnerOutcome> guided_owners_;
    std::vector<rt::PressureCheckpointLoss> guided_losses_;
    std::vector<rt::PressureOwnerRecoveryGuidance> guided_restores_;
};

struct Program {
    const Memory* memory = nullptr;

    [[nodiscard]] Session begin_pressure_planning(std::span<const Candidate* const>,
                                                  std::span<const rt::PlanningCandidateId>,
                                                  std::span<const Handle* const>,
                                                  std::span<const rt::PlanningOwnerId>,
                                                  std::span<const Handle* const>,
                                                  std::span<const rt::PlanningOwnerId>) const {
        return Session(*memory);
    }

    [[nodiscard]] std::optional<Plan> seal_identity(const Candidate&, const Prompt&,
                                                    rt::FinalScheduleIntent) const {
        return Plan{.outcomes = std::vector<Outcome>(memory->owners.size())};
    }

    [[nodiscard]] rt::PrefillWork
    shared_capture_split_prefill_work(const Candidate&, const Prompt&,
                                      std::span<const std::uint32_t>) const {
        return memory->request;
    }
};

struct Contract {
    using Program                = ::Program;
    using PreparedPrompt         = Prompt;
    using AdmissionCandidate     = Candidate;
    using ResourcePlan           = Plan;
    using ContinuationHandle     = Handle;
    using SharedPrefixHandle     = Handle;
    using PressureTargetHandle   = Target;
    using AssessedPressureTarget = Assessed;
};

using Planner = rt::MaterializationPlanner<Contract>;

Planner::Result plan(const Memory& memory) {
    const std::vector<Outcome> untouched(memory.owners.size());
    const Evaluation identity = evaluate(memory, untouched);
    Candidate candidate;
    candidate.identity = {.physical_status = identity.residual == PhysicalResources{}
                                                 ? rt::MaterializationPhysicalStatus::Feasible
                                                 : rt::MaterializationPhysicalStatus::Infeasible,
                          .machine_work    = identity.work,
                          .expandable      = identity.residual != PhysicalResources{},
                          .projection_work = 1};
    const std::array inputs{Planner::CandidateInput{.candidate = &candidate}};
    const auto owners      = owner_policies(memory);
    const auto checkpoints = checkpoint_policies(memory);
    Program program{.memory = &memory};
    Planner planner;
    auto result = planner.plan(
        program, Prompt{}, memory.cost, inputs, 0,
        [&] {
            return Planner::PressureInputs{.owner_policy      = owners,
                                           .checkpoint_policy = checkpoints};
        },
        [](rt::PlanningCandidateId, rt::PrivateSourceMode,
           std::span<const rt::PressureOwnerOutcome>) {
            return std::optional<Planner::LogicalGoal>(Planner::LogicalGoal{.publication_slot = 0});
        });
    if (!result || !result->plan) { throw std::logic_error("no plan"); }
    const Evaluation target = evaluate(memory, result->plan->outcomes);
    if (!target.valid || target.residual != PhysicalResources{} ||
        price(memory, target) != result->diagnostics.predicted_total_ns) {
        throw std::logic_error("the model and the planner price the chosen plan differently");
    }
    return std::move(*result);
}

// An owner with an image for each checkpoint, and pages of its own past those of `prefix`.
Owner conversation(Memory& memory, std::uint32_t weight,
                   std::initializer_list<std::pair<rt::CheckpointKind, std::uint32_t>> checkpoints,
                   const Owner* prefix = nullptr) {
    Owner owner{.weight = weight};
    if (prefix != nullptr) {
        // The last page of the prefix is written on: the conversation has its own copy of it.
        const std::uint32_t whole = prefix->checkpoints[0].ref.frontier / kPageTokens;
        owner.pages.assign(prefix->pages.begin(), prefix->pages.begin() + whole);
    }
    std::uint32_t longest = 0;
    for (const auto& [kind, frontier] : checkpoints) {
        owner.checkpoints.push_back(
            {.ref     = {.kind     = kind,
                         .frontier = frontier,
                         .ordinal  = kind == rt::CheckpointKind::LongAnchor ? 1U : 0U},
             .rebuild = rt::make_prefill_work(0, frontier, 0, 0, kPrefillChunk),
             .image   = memory.images++});
        longest = std::max(longest, frontier);
    }
    while (owner.pages.size() < pages_of(longest)) { owner.pages.push_back(memory.pages++); }
    return owner;
}

constexpr auto kEndpoint = rt::CheckpointKind::SessionEndpoint;
constexpr auto kClosure  = rt::CheckpointKind::TurnClosure;
constexpr auto kAnchor   = rt::CheckpointKind::LongAnchor;

// The pressure-resume scenario of test_engine_prefix_real.cpp as Qwen3.5 4B met it: a request lacks
// one StateImage and five of 128 pages; a one-time request of 7,713 tokens and a live session of
// 350 are idle. The cheapest is the endpoint of the one-time request, 37 tokens past its own turn
// closure, and four of its pages. Priced from the root it looked like 2.5 s, and the session lost
// its turn closure instead.
void test_scenario() {
    Memory memory;
    memory.page = {.payload_bytes = 1U << 20U, .copy_operations = 32};
    memory.owners.push_back(conversation(memory, 1, {{kEndpoint, 7713}, {kClosure, 7676}}));
    memory.owners.push_back(conversation(memory, 16, {{kEndpoint, 350}, {kClosure, 343}}));
    memory.owners[0].checkpoints[0].rebuild.chunks = 11;
    memory.owners[1].checkpoints[0].rebuild.chunks = 3;
    memory.owners[1].checkpoints[0].demanded       = 1; // the session's next turn
    memory.image_capacity                          = 4;
    memory.page_capacity                           = 128;
    memory.needed_images                           = 1;
    memory.needed_pages                            = 6;
    memory.request        = rt::make_prefill_work(0, 350, 0, 0, kPrefillChunk);
    memory.request.chunks = 3;

    const auto result                    = plan(memory);
    const std::vector<Outcome>& outcomes = result.plan->outcomes;
    std::printf("scenario: plan %.3f ms, best %.3f ms, %u targets\n",
                static_cast<double>(result.diagnostics.predicted_total_ns) / 1e6,
                static_cast<double>(best_price(memory)) / 1e6,
                result.diagnostics.targets_evaluated);
    expect(outcomes[0].dropped == std::vector{memory.owners[0].checkpoints[0].ref} &&
               outcomes[0].moves.size() == 1 && outcomes[0].moves[0].begin_page == 116 &&
               outcomes[0].moves[0].page_count == 4,
           "the one-time request gives its endpoint and four pages");
    expect(!outcomes[1].evicted && outcomes[1].dropped.empty() && outcomes[1].moves.empty(),
           "the live session keeps everything");
}

// From where a dropped checkpoint comes back, and by how much prefill.
void test_checkpoint_rebuilds() {
    const auto summary_at = [](std::uint32_t frontier, rt::CheckpointKind kind) {
        return qw::CheckpointSummary{
            .ref = {.kind = kind, .frontier = frontier, .ordinal = kind == kAnchor ? 1U : 0U},
            .rebuild_work = rt::make_prefill_work(0, frontier, 0, 0, kPrefillChunk)};
    };
    qw::ContinuationSummary summary;
    summary.endpoint = summary_at(3000, kEndpoint);
    summary.rewrite  = summary_at(2900, kClosure);
    summary.long_anchors.push_back(summary_at(500, kAnchor));
    const rt::CheckpointRef endpoint = summary.endpoint->ref, closure = summary.rewrite->ref,
                            anchor = summary.long_anchors[0].ref;
    const auto between             = [](std::uint32_t from, std::uint32_t to) {
        return rt::make_prefill_work(from, to - from, 0, 0, kPrefillChunk);
    };
    using Rebuilds      = std::vector<qd::CheckpointRebuild>;
    const auto rebuilds = [&](std::vector<rt::CheckpointRef> dropped) {
        return qd::checkpoint_rebuilds(summary, dropped, kPrefillChunk);
    };
    expect(rebuilds({endpoint}) == Rebuilds{{.kept = closure, .work = between(2900, 3000)}},
           "a dropped endpoint comes back from the turn closure below it");
    expect(rebuilds({endpoint, closure}) == Rebuilds{{.kept = anchor, .work = between(500, 3000)},
                                                     {.kept = anchor, .work = between(500, 2900)}},
           "two dropped checkpoints each come back from the one that is left");
    expect(rebuilds({anchor}) == Rebuilds{{.work = between(0, 500)}},
           "a checkpoint above does not bring back the one below");
    expect(rebuilds({closure, anchor}) ==
               Rebuilds{{.work = between(0, 2900)}, {.work = between(0, 500)}},
           "with none left below the way is from the root");
    summary.long_anchors[0] = summary_at(2900, kAnchor);
    expect(rebuilds({summary.long_anchors[0].ref}) ==
                   Rebuilds{{.kept = closure, .work = between(2900, 2900)}} &&
               rebuilds({closure}) == Rebuilds{{.work = between(0, 2900)}},
           "of two at one frontier the later in the order comes back from the earlier");
}

// A checkpoint two owners hold frees nothing until both let go, and each of them pays for it.
void test_shared_checkpoint() {
    Memory memory;
    memory.page = {.payload_bytes = 1U << 20U, .copy_operations = 32};
    memory.owners.push_back(conversation(memory, 4, {{kEndpoint, 400}, {kClosure, 300}}));
    Owner prefix{.shared = true, .checkpoints = {memory.owners[0].checkpoints[1]}};
    prefix.checkpoints[0].ref.kind = rt::CheckpointKind::SharedStablePrefix;
    prefix.pages.assign(memory.owners[0].pages.begin(),
                        memory.owners[0].pages.begin() + pages_of(300));
    memory.owners.push_back(prefix);
    memory.image_capacity = memory.images;
    memory.page_capacity  = memory.pages;
    memory.request        = rt::make_prefill_work(0, 100, 0, 0, kPrefillChunk);
    memory.needed_images  = 1;
    const auto one        = plan(memory);
    expect(one.plan->outcomes[0].dropped == std::vector{memory.owners[0].checkpoints[0].ref} &&
               !one.plan->outcomes[1].evicted,
           "one image comes from the checkpoint a single owner holds");
    memory.needed_images = 2;
    const auto two       = plan(memory);
    expect(two.plan->outcomes[0].evicted && two.plan->outcomes[1].evicted &&
               two.diagnostics.predicted_total_ns == best_price(memory),
           "the second image takes both owners of the shared checkpoint");
}

// The drop of a checkpoint beside pages already on their way to Host: a page is never both.
void test_drop_beside_moves() {
    Memory memory;
    memory.owners.push_back(conversation(memory, 1, {{kEndpoint, 640}, {kClosure, 512}}));
    const Owner& owner = memory.owners[0];
    qw::ContinuationSummary summary;
    summary.endpoint = qw::CheckpointSummary{
        .ref = owner.checkpoints[0].ref, .required_kv = {.main_frontier = 640, .main_pages = 10}};
    summary.rewrite        = qw::CheckpointSummary{.ref         = owner.checkpoints[1].ref,
                                                   .required_kv = {.main_frontier = 512, .main_pages = 8}};
    const auto drop_option = [&](std::span<const rt::CheckpointRef> dropped) {
        PressureDecision out;
        out.id = 7;
        out.dropped_checkpoints.assign(dropped.begin(), dropped.end());
        out.checkpoint_drops                    = static_cast<std::uint32_t>(dropped.size());
        out.effect.removed.device.state_slots   = 1;
        out.effect.removed.device.main_kv_pages = dropped.front().kind == kEndpoint ? 2 : 0;
        out.checkpoint_drop_effect              = out.effect;
        return std::optional(out);
    };
    const auto no_replicas = [](PhysicalResources, const qw::TargetKVRequirement*,
                                std::span<const rt::CheckpointRef>) {
        return std::optional<PressureDecision>();
    };
    const auto changes = [](PressureDecision out) {
        out.id = 5;
        for (const PressureKVDecision& move : out.main_kv_changes) {
            out.effect.removed.device.main_kv_pages += move.page_count;
        }
        return out;
    };
    const auto beside = [&](std::uint32_t begin, std::uint32_t pages) {
        PressureDecision moving;
        moving.id                                  = 3;
        moving.main_kv_changes                     = {{.begin_page = begin,
                                                       .page_count = pages,
                                                       .kind       = qd::PressureKVDecisionKind::DemoteToHost}};
        moving.effect.removed.device.main_kv_pages = pages;
        PhysicalResources residual;
        residual.device.state_slots = 1;
        return qd::private_pressure_successors(summary, residual, &moving, drop_option, no_replicas,
                                               changes);
    };
    // Pages 7 to 9 move, the endpoint alone holds 8 and 9.
    const auto overlapping = beside(7, 3);
    expect(overlapping.size() == 2 &&
               overlapping[0].dropped_checkpoints.front().kind == kEndpoint &&
               overlapping[0].main_kv_changes.size() == 1 &&
               overlapping[0].main_kv_changes[0].begin_page == 7 &&
               overlapping[0].main_kv_changes[0].page_count == 1 &&
               overlapping[0].effect.removed.device.main_kv_pages == 3,
           "beside the endpoint's drop only the page it leaves moves");
    expect(overlapping.size() == 2 && overlapping[1].main_kv_changes.size() == 1 &&
               overlapping[1].effect.removed.device.main_kv_pages == 3,
           "the turn closure is offered beside the pages the endpoint keeps");
    const auto beyond = beside(8, 2);
    expect(beyond.size() == 2 && beyond[0].main_kv_changes.empty() &&
               beyond[0].effect.removed.device.main_kv_pages == 2,
           "nothing moves where the drop takes every page that would");
    const auto apart = beside(5, 3);
    expect(apart.size() == 2 && apart[0].main_kv_changes.size() == 1 &&
               apart[0].effect.removed.device.main_kv_pages == 5,
           "pages below what the endpoint alone holds move beside its drop");
}

// Random small caches: two or three idle conversations with one to three checkpoints each, which
// may begin with a system prompt that is a shared prefix, and a request that lacks images, pages or
// both.
Memory random_memory(std::mt19937& random, bool prefix) {
    // The same numbers from every standard library.
    const auto draw = [&](std::uint32_t low, std::uint32_t high) {
        return low + static_cast<std::uint32_t>(random() % (high - low + 1U));
    };
    Memory memory;
    memory.page = {.payload_bytes = 1U << 20U, .copy_operations = 32};
    memory.host = draw(0, 4) != 0;
    Owner system;
    if (prefix) {
        system = conversation(memory, 0, {{rt::CheckpointKind::SharedStablePrefix, draw(30, 300)}});
        system.shared                  = true;
        system.checkpoints[0].demanded = draw(0, 1);
    }
    constexpr std::array weights{1U, 4U, 16U};
    for (std::uint32_t count = draw(2, 3); count != 0; --count) {
        const bool begins         = prefix && draw(0, 3) != 0;
        const std::uint32_t start = begins ? system.checkpoints[0].ref.frontier : 0U;
        // An answer of a few tokens or a few hundred behind the turn closure.
        const std::uint32_t closure  = start + draw(20, prefix ? 260 : 420);
        const std::uint32_t endpoint = closure + (draw(0, 1) != 0 ? draw(1, 40) : draw(41, 220));
        const std::uint32_t weight   = weights[draw(0, 2)];
        const Owner* head            = begins ? &system : nullptr;
        switch (draw(0, 3)) {
        case 0:
            memory.owners.push_back(conversation(memory, weight, {{kEndpoint, endpoint}}, head));
            break;
        case 1:
            memory.owners.push_back(conversation(memory, weight,
                                                 {{kEndpoint, endpoint},
                                                  {kClosure, closure},
                                                  {kAnchor, draw(start + 1U, closure - 1U)}},
                                                 head));
            break;
        default:
            memory.owners.push_back(
                conversation(memory, weight, {{kEndpoint, endpoint}, {kClosure, closure}}, head));
        }
        memory.owners.back().checkpoints[0].demanded = draw(0, 2) == 0 ? 2U << count : 0U;
    }
    if (prefix) { memory.owners.push_back(system); }
    memory.image_capacity = memory.images + draw(0, 1);
    memory.page_capacity  = memory.pages + draw(0, 3);
    memory.needed_images  = draw(0, std::min(memory.images, 3U));
    memory.needed_pages   = draw(1, std::min(memory.pages, 12U));
    memory.request =
        rt::make_prefill_work(0, memory.needed_pages * kPageTokens, 0, 0, kPrefillChunk);
    return memory;
}

// Taking away any one of the rules breaks a bound: the price of a lost checkpoint from the nearest
// one kept, moves trimmed to what a drop leaves, a page changed once a target, joint releases, and
// targets short of room completed before they are assessed. With none of them the plans were 23 %
// over the best on average where a system prompt is shared, and 21 times its price at worst.
void test_random(std::uint32_t problems, bool prefix) {
    std::mt19937 random(20261224U);
    std::vector<double> regret;
    std::uint64_t assessments = 0, most = 0, exact = 0;
    std::array<std::uint32_t, 16> stops{};
    while (regret.size() < problems) {
        const Memory memory       = random_memory(random, prefix);
        const Evaluation identity = evaluate(memory, std::vector<Outcome>(memory.owners.size()));
        const std::uint64_t best  = best_price(memory);
        if (identity.residual == PhysicalResources{} ||
            best == std::numeric_limits<std::uint64_t>::max()) {
            continue; // nothing to give up, or nothing that helps
        }
        Session::assessments    = 0;
        const auto result       = plan(memory);
        const std::uint64_t got = result.diagnostics.predicted_total_ns;
        if (got < best) { throw std::logic_error("a plan beat the exhaustive search"); }
        regret.push_back(static_cast<double>(got) / static_cast<double>(best) - 1.0);
        exact += got == best;
        assessments += Session::assessments;
        most = std::max<std::uint64_t>(most, Session::assessments);
        ++stops[static_cast<std::size_t>(result.diagnostics.stop_reason)];
    }
    std::sort(regret.begin(), regret.end());
    double mean = 0.0;
    for (const double value : regret) { mean += value / static_cast<double>(regret.size()); }
    const auto quantile = [&](double at) {
        return regret[static_cast<std::size_t>(at * static_cast<double>(regret.size() - 1))];
    };
    std::printf("%s: %u problems, best plan in %.1f %%, over the best by mean %.2f %%, 95 %% "
                "under %.1f %%, 99 %% under %.1f %%, worst %.0f %%; assessments mean %.1f, most "
                "%llu\n",
                prefix ? "random with a shared prefix" : "random", problems,
                100.0 * static_cast<double>(exact) / problems, 100.0 * mean, 100.0 * quantile(0.95),
                100.0 * quantile(0.99), 100.0 * regret.back(),
                static_cast<double>(assessments) / problems, static_cast<unsigned long long>(most));
    for (std::size_t reason = 0; reason < stops.size(); ++reason) {
        if (stops[reason] == 0) { continue; }
        std::cout << "  stopped by "
                  << ninferno::materialization_stop_reason_name(
                         static_cast<ninferno::MaterializationStopReason>(reason))
                  << ": " << stops[reason] << '\n';
    }
    expect(mean <= 0.005 && regret.back() <= 0.15,
           "plans stay within 0.5 % of the best on average and within 15 % at worst");
}

} // namespace

// Argument: how many random problems of each kind to solve.
int main(int argc, char** argv) {
    try {
        const std::uint32_t problems =
            argc > 1 ? static_cast<std::uint32_t>(std::stoul(argv[1])) : 200U;
        test_checkpoint_rebuilds();
        test_drop_beside_moves();
        test_scenario();
        test_shared_checkpoint();
        test_random(problems, false);
        test_random(problems, true);
    } catch (const std::exception& error) {
        std::cerr << "pressure plan: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK" : "FAIL") << " pressure plans\n";
    return failures == 0 ? 0 : 1;
}
