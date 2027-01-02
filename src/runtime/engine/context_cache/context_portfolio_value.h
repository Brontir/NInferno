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

// The requests to come that checkpoints are kept for, each a bit of a mask, and how often each is
// expected, in 1/kPaceUnit: once unless told otherwise.
using PortfolioDemandMask                      = std::uint64_t;
inline constexpr std::size_t kPortfolioDemands = 64;

struct PortfolioDemandUses {
    std::array<std::uint32_t, kPortfolioDemands> of;

    constexpr PortfolioDemandUses() noexcept { of.fill(kPaceUnit); }
};

struct ContextPortfolioOwnerPolicy {
    PlanningOwnerId owner;
    std::uint32_t expected_uses = 0; // of a private owner (conversation_pace.h)
    bool explicit_shared_credit = false;
};

struct ContextPortfolioCheckpointValue {
    PlanningOwnerId owner;
    PortfolioDemandMask demand_mask = 0;
    PortfolioDemandMask own_demand  = 0; // of it, the next turns of the owner's own conversation
    // Of the private owner's uses, those that would go on from this checkpoint, in 1/kPaceUnit.
    std::uint32_t use_share            = kPaceUnit;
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

// `share` in 1/kPaceUnit, at most one; the product rounded down.
[[nodiscard]] constexpr std::uint64_t portfolio_share(std::uint64_t value,
                                                      std::uint32_t share) noexcept {
    return value / kPaceUnit * share + value % kPaceUnit * share / kPaceUnit;
}

// What one of the requests to come saves before and after a transition: by the prefixes of others,
// and by the checkpoints of its own conversation, each as often as a turn goes on from it. Those
// stand in for the prefixes, and count for no more than the best of them would save. What they save
// their owner is its private loss or gain, and that counts whole.
struct PortfolioDemandSavings {
    struct Best {
        std::uint64_t others = 0, own = 0;

        constexpr void add(std::uint64_t saving, bool is_own) noexcept {
            std::uint64_t& best = is_own ? own : others;
            best                = std::max(best, saving);
        }
    };

    Best baseline, target;

    [[nodiscard]] constexpr std::uint64_t baseline_value() const noexcept {
        return value(baseline);
    }

    [[nodiscard]] constexpr std::uint64_t target_value() const noexcept { return value(target); }

private:
    [[nodiscard]] constexpr std::uint64_t value(const Best& best) const noexcept {
        return std::max(best.others, std::min(best.own, std::max(baseline.others, target.others)));
    }
};

// Folds one complete inactive checkpoint portfolio. Empirical demands and explicit shared credit
// form public portfolio values. A private owner contributes the largest loss of one concrete
// checkpoint capability, so a surviving later checkpoint cannot mask damage to an earlier one.
// The same rule read in the other direction is the private gain: an owner whose checkpoint saves
// more in the target than in the baseline (a checkpoint being published) contributes its largest
// gain. Pressure only ever lowers an existing owner's saving, so gains come from new publications
// and losses from their victims. Both count once for every use expected of the owner. The next
// turns of its conversation may go on from the prefixes of others too: there the owner's own
// checkpoints stand in for them, and count for no more than those would save, beside the private
// loss and gain. Those count whole: with only what the prefixes of others do not save, a mix of
// sessions and one-time requests computed 2 to 8 % more tokens (DECISIONS 528).
class ContextPortfolioValue {
public:
    ContextPortfolioValue() { owner_scratch_.reserve(32U); }

    [[nodiscard]] ContextPortfolioValueResult
    fold(std::span<const ContextPortfolioOwnerPolicy> owners,
         std::span<const ContextPortfolioCheckpointValue> checkpoints,
         const PortfolioDemandUses& uses = {}) {
        std::array<PortfolioDemandSavings, kPortfolioDemands> demands{};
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
                         portfolio_share(
                             baseline_saving > target_saving ? baseline_saving - target_saving : 0,
                             checkpoint.use_share));
            owner->private_transition_gain =
                std::max(owner->private_transition_gain,
                         portfolio_share(
                             target_saving > baseline_saving ? target_saving - baseline_saving : 0,
                             checkpoint.use_share));
            for (PortfolioDemandMask mask = checkpoint.demand_mask; mask != 0; mask &= mask - 1U) {
                const auto bit            = static_cast<std::size_t>(std::countr_zero(mask));
                const bool own            = (checkpoint.own_demand >> bit & 1U) != 0;
                const std::uint32_t share = own ? checkpoint.use_share : kPaceUnit;
                demands[bit].baseline.add(portfolio_share(baseline_saving, share), own);
                demands[bit].target.add(portfolio_share(target_saving, share), own);
            }
        }

        ContextPortfolioValueResult result;
        for (std::size_t bit = 0; bit < kPortfolioDemands; ++bit) {
            portfolio_add_uses(result.baseline_public_value, demands[bit].baseline_value(),
                               uses.of[bit], result.saturated);
            portfolio_add_uses(result.target_public_value, demands[bit].target_value(),
                               uses.of[bit], result.saturated);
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
               std::span<const ContextPortfolioCheckpointValue> checkpoints,
               const PortfolioDemandUses& uses = {}) {
        uses_ = uses;
        owners_.clear();
        for (const ContextPortfolioOwnerPolicy& policy : owners) {
            owners_.push_back({.policy = policy});
        }
        checkpoints_.clear();
        changed_.clear();
        for (std::vector<std::uint32_t>& demand : demands_) { demand.clear(); }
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
            for (PortfolioDemandMask mask = value.demand_mask; mask != 0; mask &= mask - 1U) {
                demands_[static_cast<std::size_t>(std::countr_zero(mask))].push_back(index);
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
        PortfolioDemandMask demands = 0;
        for (const std::size_t place : changed_) {
            const Owner& owner    = owners_[place];
            std::uint64_t largest = 0, best = 0;
            for (std::uint32_t index = owner.begin; index < owner.end; ++index) {
                const Checkpoint& checkpoint = checkpoints_[index];
                best                         = std::max(best, checkpoint.target);
                if (checkpoint.target == checkpoint.baseline) { continue; }
                demands |= checkpoint.value.demand_mask;
                largest =
                    std::max(largest, portfolio_share(checkpoint.baseline > checkpoint.target
                                                          ? checkpoint.baseline - checkpoint.target
                                                          : 0,
                                                      checkpoint.value.use_share));
            }
            portfolio_add_uses(loss.ns, largest, owner.policy.expected_uses, loss.saturated);
            if (owner.policy.explicit_shared_credit) {
                portfolio_add(baseline, owner.baseline, loss.saturated);
                portfolio_add(target, best, loss.saturated);
            }
        }
        for (; demands != 0; demands &= demands - 1U) {
            const auto bit = static_cast<std::size_t>(std::countr_zero(demands));
            PortfolioDemandSavings demand;
            for (const std::uint32_t index : demands_[bit]) {
                const Checkpoint& checkpoint = checkpoints_[index];
                const bool own               = (checkpoint.value.own_demand >> bit & 1U) != 0;
                const std::uint32_t share    = own ? checkpoint.value.use_share : kPaceUnit;
                demand.baseline.add(portfolio_share(checkpoint.baseline, share), own);
                demand.target.add(portfolio_share(checkpoint.target, share), own);
            }
            portfolio_add_uses(baseline, demand.baseline_value(), uses_.of[bit], loss.saturated);
            portfolio_add_uses(target, demand.target_value(), uses_.of[bit], loss.saturated);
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

    std::vector<Owner> owners_;
    std::vector<Checkpoint> checkpoints_;
    std::array<std::vector<std::uint32_t>, kPortfolioDemands> demands_; // the checkpoints of each
    PortfolioDemandUses uses_;
    std::vector<std::size_t> changed_;
};

} // namespace ninferno::runtime
