#pragma once

#include "runtime/contract/resources.h"
#include "runtime/engine/context_cache/conversation_pace.h"

#include <algorithm>
#include <array>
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
                checkpoint.rebuild_ns > checkpoint.baseline_recovery_ns
                    ? checkpoint.rebuild_ns - checkpoint.baseline_recovery_ns
                    : 0;
            const std::uint64_t target_saving =
                checkpoint.rebuild_ns > checkpoint.target_recovery_ns
                    ? checkpoint.rebuild_ns - checkpoint.target_recovery_ns
                    : 0;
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
            add(result.baseline_public_value, baseline_demand[bit], result.saturated);
            add(result.target_public_value,
                std::max(target_demand[bit], std::min(target_own[bit], baseline_demand[bit])),
                result.saturated);
        }
        for (const OwnerValue& owner : owner_scratch_) {
            if (owner.expected_uses != 0) {
                add_uses(result.private_transition_loss, owner.private_transition_loss,
                         owner.expected_uses, result.saturated);
                add_uses(result.private_transition_gain, owner.private_transition_gain,
                         owner.expected_uses, result.saturated);
            }
            if (owner.explicit_shared_credit) {
                add(result.baseline_public_value, owner.baseline_best, result.saturated);
                add(result.target_public_value, owner.target_best, result.saturated);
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

    static void add(std::uint64_t& value, std::uint64_t increment, bool& saturated) noexcept {
        if (increment > std::numeric_limits<std::uint64_t>::max() - value) {
            value     = std::numeric_limits<std::uint64_t>::max();
            saturated = true;
        } else {
            value += increment;
        }
    }

    // `uses` in 1/kPaceUnit, the product rounded down.
    static void add_uses(std::uint64_t& value, std::uint64_t increment, std::uint32_t uses,
                         bool& saturated) noexcept {
        const std::uint64_t whole = increment / kPaceUnit, part = increment % kPaceUnit;
        if (uses != 0 && whole > std::numeric_limits<std::uint64_t>::max() / uses) {
            add(value, std::numeric_limits<std::uint64_t>::max(), saturated);
            saturated = true;
            return;
        }
        add(value, whole * uses, saturated);
        add(value, part * uses / kPaceUnit, saturated);
    }

    std::vector<OwnerValue> owner_scratch_;
};

} // namespace ninferno::runtime
