#pragma once

#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/conversation_pace.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace ninferno::runtime {

struct ContextPortfolioOwnerPolicy {
    PlanningOwnerId owner;
    std::uint32_t expected_uses = 0; // of a private owner (conversation_pace.h)
    bool explicit_shared_credit = false;
};

struct ContextPortfolioCheckpointValue {
    PlanningOwnerId owner;
    std::uint32_t demand_mask          = 0;
    std::uint32_t own_demand           = 0; // of it, the last turn of the owner's own conversation
    std::uint64_t rebuild_ns           = 0;
    std::uint64_t baseline_recovery_ns = 0;
    std::uint64_t target_recovery_ns   = 0;
};

struct ContextPortfolioValueResult {
    std::uint64_t baseline_public_value   = 0;
    std::uint64_t target_public_value     = 0;
    std::uint64_t private_transition_loss = 0;
    std::uint64_t private_transition_gain = 0;
    bool saturated                        = false;
};

[[nodiscard]] constexpr std::uint64_t portfolio_saving(std::uint64_t rebuild_ns,
                                                       std::uint64_t recovery_ns) noexcept {
    return rebuild_ns > recovery_ns ? rebuild_ns - recovery_ns : 0;
}

constexpr void portfolio_add(std::uint64_t& value, std::uint64_t increment,
                             bool& saturated) noexcept {
    if (increment > std::numeric_limits<std::uint64_t>::max() - value) {
        value     = std::numeric_limits<std::uint64_t>::max();
        saturated = true;
    } else {
        value += increment;
    }
}

// `uses` in 1/kPaceUnit, the product rounded down.
constexpr void portfolio_add_uses(std::uint64_t& value, std::uint64_t increment, std::uint32_t uses,
                                  bool& saturated) noexcept {
    const std::uint64_t whole = increment / kPaceUnit, part = increment % kPaceUnit;
    if (uses != 0 && whole > std::numeric_limits<std::uint64_t>::max() / uses) {
        value     = std::numeric_limits<std::uint64_t>::max();
        saturated = true;
        return;
    }
    portfolio_add(value, whole * uses, saturated);
    portfolio_add(value, part * uses / kPaceUnit, saturated);
}

// Folds one complete inactive checkpoint portfolio. Empirical demands and explicit shared credit
// form public portfolio values. A private owner contributes the largest loss of one concrete
// checkpoint capability, so a surviving later checkpoint cannot mask damage to an earlier one.
// The same rule read in the other direction is the private gain: an owner whose checkpoint saves
// more in the target than in the baseline (a checkpoint being published) contributes its largest
// gain. Pressure only ever lowers an existing owner's saving, so gains come from new publications
// and losses from their victims. Both count once for every use expected of the owner, as a public
// value counts once for every request that asked for it. The last turn of an owner's conversation
// asked for its checkpoints too, but the next turn is expected already: there they only stand in
// for the prefixes of others that the turn asked for, and save no more than those did.
class ContextPortfolioValue {
public:
    ContextPortfolioValue() { owner_scratch_.reserve(32U); }

    [[nodiscard]] ContextPortfolioValueResult
    fold(std::span<const ContextPortfolioOwnerPolicy> owners,
         std::span<const ContextPortfolioCheckpointValue> checkpoints) {
        std::array<std::uint64_t, 32> baseline_demand{};
        std::array<std::uint64_t, 32> target_demand{};
        std::array<std::uint64_t, 32> target_own{};
        owner_scratch_.clear();
        for (const ContextPortfolioOwnerPolicy& policy : owners) {
            if (std::find_if(owner_scratch_.begin(), owner_scratch_.end(), [&](const auto& item) {
                    return item.owner == policy.owner;
                }) != owner_scratch_.end()) {
                throw std::logic_error("portfolio owner policy ID is duplicated");
            }
            owner_scratch_.push_back(
                OwnerValue{.owner                  = policy.owner,
                           .expected_uses          = policy.expected_uses,
                           .explicit_shared_credit = policy.explicit_shared_credit});
        }

        for (const ContextPortfolioCheckpointValue& checkpoint : checkpoints) {
            const auto owner = std::find_if(
                owner_scratch_.begin(), owner_scratch_.end(),
                [&](const OwnerValue& item) { return item.owner == checkpoint.owner; });
            if (owner == owner_scratch_.end()) {
                throw std::logic_error("portfolio checkpoint has no owner policy");
            }
            const std::uint64_t baseline_saving =
                portfolio_saving(checkpoint.rebuild_ns, checkpoint.baseline_recovery_ns);
            const std::uint64_t target_saving =
                portfolio_saving(checkpoint.rebuild_ns, checkpoint.target_recovery_ns);
            owner->baseline_best = std::max(owner->baseline_best, baseline_saving);
            owner->target_best   = std::max(owner->target_best, target_saving);
            owner->private_transition_loss =
                std::max(owner->private_transition_loss,
                         baseline_saving > target_saving ? baseline_saving - target_saving : 0);
            owner->private_transition_gain =
                std::max(owner->private_transition_gain,
                         target_saving > baseline_saving ? target_saving - baseline_saving : 0);
            for (std::uint32_t bit = 0; bit < 32U; ++bit) {
                if ((checkpoint.demand_mask & (1U << bit)) == 0) { continue; }
                if ((checkpoint.own_demand & (1U << bit)) != 0) {
                    target_own[bit] = std::max(target_own[bit], target_saving);
                    continue;
                }
                baseline_demand[bit] = std::max(baseline_demand[bit], baseline_saving);
                target_demand[bit]   = std::max(target_demand[bit], target_saving);
            }
        }

        ContextPortfolioValueResult result;
        for (std::size_t bit = 0; bit < baseline_demand.size(); ++bit) {
            portfolio_add(result.baseline_public_value, baseline_demand[bit], result.saturated);
            portfolio_add(
                result.target_public_value,
                std::max(target_demand[bit], std::min(target_own[bit], baseline_demand[bit])),
                result.saturated);
        }
        for (const OwnerValue& owner : owner_scratch_) {
            if (owner.expected_uses != 0) {
                portfolio_add_uses(result.private_transition_loss, owner.private_transition_loss,
                                   owner.expected_uses, result.saturated);
                portfolio_add_uses(result.private_transition_gain, owner.private_transition_gain,
                                   owner.expected_uses, result.saturated);
            }
            if (owner.explicit_shared_credit) {
                portfolio_add(result.baseline_public_value, owner.baseline_best, result.saturated);
                portfolio_add(result.target_public_value, owner.target_best, result.saturated);
            }
        }
        return result;
    }

private:
    struct OwnerValue {
        PlanningOwnerId owner;
        std::uint32_t expected_uses           = 0;
        bool explicit_shared_credit           = false;
        std::uint64_t baseline_best           = 0;
        std::uint64_t target_best             = 0;
        std::uint64_t private_transition_loss = 0;
        std::uint64_t private_transition_gain = 0;
    };

    std::vector<OwnerValue> owner_scratch_;
};

// What a target of a search loses against the state it began in: the public loss and the private
// one that ContextPortfolioValue::fold finds, for hundreds of targets of one portfolio. Only the
// owners a target changes are looked at, and the checkpoints that share a request with theirs.
class ContextPortfolioLoss {
public:
    // The checkpoints of an owner are side by side; their `target_recovery_ns` is not read.
    void begin(std::span<const ContextPortfolioOwnerPolicy> owners,
               std::span<const ContextPortfolioCheckpointValue> checkpoints) {
        owners_.clear();
        for (const ContextPortfolioOwnerPolicy& policy : owners) {
            owners_.push_back({.policy = policy});
        }
        checkpoints_.clear();
        changed_.clear();
        for (Demand& demand : demands_) {
            demand.baseline = 0;
            demand.checkpoints.clear();
        }
        for (const ContextPortfolioCheckpointValue& value : checkpoints) {
            const auto index        = static_cast<std::uint32_t>(checkpoints_.size());
            const std::size_t place = place_of(value.owner);
            if (place == owners_.size()) {
                throw std::logic_error("portfolio checkpoint has no owner policy");
            }
            Owner& owner = owners_[place];
            if (owner.begin == owner.end) { owner.begin = owner.end = index; }
            if (owner.end++ != index) {
                throw std::logic_error("the portfolio checkpoints of an owner are apart");
            }
            const std::uint64_t saving =
                portfolio_saving(value.rebuild_ns, value.baseline_recovery_ns);
            owner.baseline = std::max(owner.baseline, saving);
            checkpoints_.push_back({.value = value, .baseline = saving, .target = saving});
            for (std::uint32_t mask = value.demand_mask; mask != 0; mask &= mask - 1U) {
                const int bit  = std::countr_zero(mask);
                Demand& demand = demands_[static_cast<std::size_t>(bit)];
                demand.checkpoints.push_back(index);
                if ((value.own_demand >> bit & 1U) == 0) {
                    demand.baseline = std::max(demand.baseline, saving);
                }
            }
        }
    }

    // The place of `owner` among those of begin(): that of its ID, as the ResourceManager numbers
    // them, or wherever it is; their count where it is not among them.
    [[nodiscard]] std::size_t place_of(PlanningOwnerId owner) const noexcept {
        if (owner.value < owners_.size() && owners_[owner.value].policy.owner == owner) {
            return owner.value;
        }
        const auto found = std::find_if(owners_.begin(), owners_.end(), [&](const Owner& item) {
            return item.policy.owner == owner;
        });
        return static_cast<std::size_t>(found - owners_.begin());
    }

    // The next target changes the owner at `place`, once: `recovery_ns(index)` of each of its
    // checkpoints, by their index in begin().
    template <class RecoveryNs>
    void change(std::size_t place, RecoveryNs&& recovery_ns) {
        const Owner& owner = owners_.at(place);
        for (std::uint32_t index = owner.begin; index < owner.end; ++index) {
            Checkpoint& checkpoint = checkpoints_[index];
            checkpoint.target = portfolio_saving(checkpoint.value.rebuild_ns, recovery_ns(index));
        }
        changed_.push_back(place);
    }

    struct Loss {
        std::uint64_t ns = 0;
        bool saturated   = false;
    };

    // Of the target made of the changes since the last call; the next one begins as the baseline.
    [[nodiscard]] Loss take() {
        Loss loss;
        std::uint64_t baseline = 0, target = 0;
        std::uint32_t demands = 0;
        for (const std::size_t place : changed_) {
            const Owner& owner    = owners_[place];
            std::uint64_t largest = 0, best = 0;
            for (std::uint32_t index = owner.begin; index < owner.end; ++index) {
                const Checkpoint& checkpoint = checkpoints_[index];
                best                         = std::max(best, checkpoint.target);
                if (checkpoint.target == checkpoint.baseline) { continue; }
                demands |= checkpoint.value.demand_mask;
                largest = std::max(largest, checkpoint.baseline > checkpoint.target
                                                ? checkpoint.baseline - checkpoint.target
                                                : 0);
            }
            portfolio_add_uses(loss.ns, largest, owner.policy.expected_uses, loss.saturated);
            if (owner.policy.explicit_shared_credit) {
                portfolio_add(baseline, owner.baseline, loss.saturated);
                portfolio_add(target, best, loss.saturated);
            }
        }
        for (; demands != 0; demands &= demands - 1U) {
            const int bit        = std::countr_zero(demands);
            const Demand& demand = demands_[static_cast<std::size_t>(bit)];
            std::uint64_t others = 0, own = 0;
            for (const std::uint32_t index : demand.checkpoints) {
                const Checkpoint& checkpoint = checkpoints_[index];
                std::uint64_t& saving =
                    (checkpoint.value.own_demand >> bit & 1U) != 0 ? own : others;
                saving = std::max(saving, checkpoint.target);
            }
            portfolio_add(baseline, demand.baseline, loss.saturated);
            portfolio_add(target, std::max(others, std::min(own, demand.baseline)), loss.saturated);
        }
        portfolio_add(loss.ns, baseline > target ? baseline - target : 0, loss.saturated);
        for (const std::size_t place : changed_) {
            for (std::uint32_t index = owners_[place].begin; index < owners_[place].end; ++index) {
                checkpoints_[index].target = checkpoints_[index].baseline;
            }
        }
        changed_.clear();
        return loss;
    }

private:
    struct Owner {
        ContextPortfolioOwnerPolicy policy;
        std::uint32_t begin = 0, end = 0; // its checkpoints
        std::uint64_t baseline = 0;       // the largest saving of them
    };

    struct Checkpoint {
        ContextPortfolioCheckpointValue value;
        std::uint64_t baseline = 0, target = 0; // what it saves
    };

    struct Demand {
        std::uint64_t baseline = 0;
        std::vector<std::uint32_t> checkpoints;
    };

    std::vector<Owner> owners_;
    std::vector<Checkpoint> checkpoints_;
    std::array<Demand, 32> demands_;
    std::vector<std::size_t> changed_;
};

} // namespace ninferno::runtime
