#include "runtime/engine/quant_rule.h"

#include "runtime/engine/plan_dry_run.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninferno::runtime {

double quant_rank_bits(const QuantCandidate& q) noexcept {
    return q.bits_per_weight > 0 ? q.bits_per_weight : static_cast<double>(q.label_bits);
}

std::string_view quant_fit_state_name(QuantFitState state) noexcept {
    switch (state) {
    case QuantFitState::Own:
        return "own";
    case QuantFitState::Shared:
        return "shared";
    case QuantFitState::Desktop:
        return "desktop";
    case QuantFitState::No:
        return "no";
    case QuantFitState::Unknown:
        return "unknown";
    case QuantFitState::Unsupported:
        return "unsupported";
    }
    return "no";
}

std::string_view quant_pick_tier_name(QuantPickTier tier) noexcept {
    switch (tier) {
    case QuantPickTier::Own:
        return "own";
    case QuantPickTier::OwnStepped:
        return "own_stepped";
    case QuantPickTier::Shared:
        return "shared";
    case QuantPickTier::OwnBelowFloor:
        return "own_below_floor";
    case QuantPickTier::SharedBelowFloor:
        return "shared_below_floor";
    case QuantPickTier::Desktop:
        return "desktop";
    }
    return "own";
}

std::vector<std::uint32_t> quant_own_targets(const QuantAsk& ask) {
    std::vector<std::uint32_t> out;
    if (!ask.automatic) {
        out.push_back(ask.context);
        return out;
    }
    const std::uint32_t native = ask.native == 0 ? kPlanUsefulContext : ask.native;
    for (const std::uint32_t step : {kPlanUsefulContext, kPlanSteppedContext, kPlanFloorContext}) {
        const std::uint32_t target = std::min(native, step);
        if (out.empty() || target < out.back()) { out.push_back(target); }
    }
    return out;
}

QuantFit quant_fit_of(const DryRunPlan& plan, std::uint32_t own_context, const QuantAsk& ask) {
    QuantFit out;
    if (!plan.planned) {
        out.state = QuantFitState::Unknown;
        return out;
    }
    const DryRunRung* chosen                 = plan.chosen();
    out.context                              = chosen != nullptr ? chosen->rung.max_context : 0;
    out.own_context                          = own_context;
    const std::vector<std::uint32_t> targets = quant_own_targets(ask);
    if (own_context != 0 && own_context >= targets.back()) {
        out.state = QuantFitState::Own;
    } else if (chosen != nullptr && !chosen->rung.survival) {
        // One stream holds its context on its own whatever its length.
        out.state = plan.private_contexts() ? QuantFitState::Own : QuantFitState::Shared;
    } else if (chosen != nullptr) {
        out.state = QuantFitState::Desktop;
    } else {
        out.state = QuantFitState::No;
    }
    return out;
}

bool below_quality_floor(const QuantCandidate& q) noexcept {
    const double bits = quant_rank_bits(q);
    return bits > 0 && bits < kPlanQualityFloorBits;
}

bool within_drafting_drop(const QuantCandidate& larger, const QuantCandidate& smaller) noexcept {
    if (larger.bits_per_weight <= 0 || smaller.bits_per_weight < kPlanLowQualityBits) {
        return false;
    }
    return std::min(larger.bits_per_weight, kPlanDraftingBitsSaturation) -
               std::min(smaller.bits_per_weight, kPlanDraftingBitsSaturation) <=
           kPlanDraftingBitsDrop;
}

bool within_drafting_step(const QuantCandidate& larger, const QuantCandidate& smaller) noexcept {
    if (quant_rank_bits(larger) >= kPlanLowQualityBits &&
        quant_rank_bits(smaller) < kPlanLowQualityBits) {
        return false;
    }
    if (larger.label_bits > 0 && smaller.label_bits > 0) {
        return larger.label_bits - smaller.label_bits <= (larger.label_bits == 8 ? 2 : 1);
    }
    return within_drafting_drop(larger, smaller);
}

bool quant_ranks_above(const QuantCandidate& a, const QuantCandidate& b) noexcept {
    const double x = quant_rank_bits(a), y = quant_rank_bits(b);
    if (x != y) { return x > y; }
    if (a.bytes != b.bytes) { return a.bytes > b.bytes; }
    return a.label < b.label;
}

std::optional<QuantPick> largest_fitting_quant(const std::vector<QuantCandidate>& candidates,
                                               const std::vector<QuantFit>& fits,
                                               const QuantAsk& ask) {
    if (fits.size() != candidates.size()) {
        throw std::invalid_argument("largest_fitting_quant: a fit for every candidate");
    }
    const auto above_floor = [&](std::size_t i) { return !below_quality_floor(candidates[i]); };
    const auto largest     = [&](auto&& admits) -> std::optional<std::size_t> {
        std::optional<std::size_t> best;
        for (std::size_t i = 0; i < candidates.size(); ++i) {
            if (!candidates[i].supported || !admits(i)) { continue; }
            if (!best || quant_ranks_above(candidates[i], candidates[*best])) { best = i; }
        }
        return best;
    };
    const auto best_of = [&](auto&& admits) -> std::optional<std::size_t> {
        std::optional<std::size_t> best = largest(admits);
        while (best) {
            const QuantFit& rough                  = fits[*best];
            const std::optional<std::size_t> finer = largest([&](std::size_t i) {
                return admits(i) && fits[i].kld > 0 && fits[i].kld <= rough.kld &&
                       fits[i].storages_kld < rough.storages_kld;
            });
            if (!finer) { break; }
            best = finer;
        }
        // At the same error the smaller file: a step reads its every byte. Above Q8_0, the accuracy
        // curve's reference, 16-bit tensors count as no gain; the 0.0002 they gain is what exact
        // keeps them for.
        for (std::size_t i = 0; best && !ask.exact && fits[*best].kld > 0 && i < candidates.size();
             ++i) {
            if (candidates[i].supported && admits(i) &&
                std::abs(fits[i].kld - fits[*best].kld) <= 1e-9 &&
                candidates[i].bytes < candidates[*best].bytes) {
                best = i;
            }
        }
        return best;
    };
    const auto runs = [&](std::size_t i) {
        return fits[i].state == QuantFitState::Own || fits[i].state == QuantFitState::Shared;
    };
    const auto pick = [&](std::size_t i, QuantPickTier tier, std::uint32_t target) {
        const double bits = quant_rank_bits(candidates[i]);
        return QuantPick{.index          = i,
                         .tier           = tier,
                         .target_context = target,
                         .below_floor    = bits != 0 && bits < kPlanQualityFloorBits,
                         .low_quality    = bits != 0 && bits < kPlanLowQualityBits};
    };
    const std::vector<std::uint32_t> targets = quant_own_targets(ask);
    // The largest `admits` takes at the longest step its longest request holds, and the step.
    const auto best_at_steps =
        [&](auto&& admits) -> std::optional<std::pair<std::size_t, std::uint32_t>> {
        std::vector<std::uint32_t> steps = targets;
        while (steps.back() > 1) { steps.push_back(steps.back() / 2); }
        for (const std::uint32_t step : steps) {
            const auto best = best_of([&](std::size_t i) {
                return admits(i) && std::max(fits[i].context, fits[i].own_context) >= step;
            });
            if (best) { return std::pair{*best, step}; }
        }
        return std::nullopt;
    };
    const auto own_at = [&](std::size_t i, std::uint32_t target) {
        return fits[i].state == QuantFitState::Own && fits[i].own_context >= target;
    };
    // Whether one below the floor holds the first target without what is taken for room.
    const bool below =
        largest([&](std::size_t i) {
            return !above_floor(i) && !fits[i].for_room && own_at(i, targets.front());
        }).has_value();
    // One side of the floor.
    const auto tiers = [&](bool floor) -> std::optional<QuantPick> {
        const auto admitted = [&](std::size_t i) {
            return above_floor(i) == floor && !(floor && below && fits[i].for_room);
        };
        for (std::size_t t = 0; t < targets.size(); ++t) {
            const std::uint32_t target = targets[t];
            if (const auto best = best_of([&](std::size_t i) {
                    return (t == 0 ? above_floor(i) == floor : admitted(i)) && own_at(i, target);
                })) {
                const QuantPickTier tier = !floor   ? QuantPickTier::OwnBelowFloor
                                           : t == 0 ? QuantPickTier::Own
                                                    : QuantPickTier::OwnStepped;
                return pick(*best, tier, target);
            }
        }
        if (const auto best =
                best_at_steps([&](std::size_t i) { return admitted(i) && runs(i); })) {
            const auto [i, step] = *best;
            // A plan whose streams each hold a context of their own, shorter than the targets.
            if (fits[i].state == QuantFitState::Own) {
                return pick(i, floor ? QuantPickTier::OwnStepped : QuantPickTier::OwnBelowFloor,
                            fits[i].own_context != 0 ? fits[i].own_context : fits[i].context);
            }
            return pick(i, floor ? QuantPickTier::Shared : QuantPickTier::SharedBelowFloor, step);
        }
        return std::nullopt;
    };
    for (const bool floor : {true, false}) {
        if (const auto best = tiers(floor)) { return best; }
    }
    if (const auto best =
            best_at_steps([&](std::size_t i) { return fits[i].state == QuantFitState::Desktop; })) {
        return pick(best->first, QuantPickTier::Desktop, best->second);
    }
    return std::nullopt;
}

std::optional<QuantPick> drafting_stand_in(const std::vector<QuantCandidate>& candidates,
                                           const std::vector<QuantFit>& started, std::size_t pick,
                                           const QuantAsk& ask) {
    const auto longest = [](const QuantFit& fit) { return std::max(fit.context, fit.own_context); };
    const std::uint32_t request = drafter_keeps(longest(started.at(pick)));
    std::vector<QuantFit> kept  = started;
    for (std::size_t i = 0; i < kept.size(); ++i) {
        if (kept[i].drafter != QuantDrafter::Kept || kept[i].state == QuantFitState::Desktop ||
            longest(kept[i]) < request || !within_drafting_step(candidates[pick], candidates[i])) {
            kept[i].state = QuantFitState::No;
        }
    }
    const std::optional<QuantPick> out = largest_fitting_quant(candidates, kept, ask);
    if (!out || out->target_context < quant_own_targets(ask).back()) { return std::nullopt; }
    return out;
}

} // namespace ninferno::runtime
