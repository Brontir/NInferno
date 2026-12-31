#pragma once

// The quant rule (G3): the largest quantization of a model that fits a card at an asked context x
// streams, from each quantization's plan without the weights (plan_dry_run.h). One rule for
// ninferno-serve's fetch without --quant, ninferno-serve --plan --no-load, and ninferno-ui's
// /api/plan, /api/quants and catalog.
//
// What "fits" means (the owner's flow: the user asks for a context, we show the largest quant that
// fits it):
//   - each stream holds the target context of its own: an asked --max-context, or under an
//     automatic context min(the model's own, kPlanUsefulContext); only when no quantization at or
//     above kPlanQualityFloorBits reaches it does Auto step the target down (16K, then 8K own)
//     before any shared pool;
//   - a shared pool (fewer whole contexts than streams) comes next, and is said in plain words: the
//     largest whose longest request still holds 32K, then 16K, 8K and halves of that, so that a
//     larger file never wins with a pool too short to use;
//   - below kPlanQualityFloorBits only when nothing at or above the floor fits at all;
//   - last, a quantization that fits only by giving up the class reserve kept for the desktop
//     (a survival rung: the server starts it with a warning), by the same steps.
// Declared constants, no measurement.

#include "runtime/engine/kv_capacity.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::runtime {

struct DryRunPlan;

// Auto's target: each stream gets at least this much context of its own (or the model's own when
// shorter), and the shortest step Auto goes down to before a shared pool.
inline constexpr std::uint32_t kPlanUsefulContext  = 32768;
inline constexpr std::uint32_t kPlanSteppedContext = 16384;
inline constexpr std::uint32_t kPlanFloorContext   = 8192;
// The automatic pick goes below this many bits per weight only when nothing at or above it fits;
// below kPlanLowQualityBits the pick is marked low quality.
inline constexpr double kPlanQualityFloorBits = 3.5;
inline constexpr double kPlanLowQualityBits   = 3.0;
// Under --spec auto the pick trades at most this many bits per weight (measured: the weights'
// bytes over the parameters) for a drafter: a quantization that drafts may replace the largest
// that fits only without one when it is no further below it (#1437, DECISIONS 113). Never one below
// kPlanLowQualityBits: there half a bit doubles what is lost (Muse Glimmer 30B, KLD against Q8_0:
// 0.18 at 3.2 bits, 0.51 at 2.6, 1.39 at 2.1), and no speed pays for it (DECISIONS 253).
inline constexpr double kPlanDraftingBitsDrop = 1.0;
// The drop counts bits per weight above this (Q8_0's) as this: past 8 bits the quality is
// saturated (Q8_0 against BF16 KLD ~0.001), so 16-bit tensors kept beside Q8_0 add no precision.
inline constexpr double kPlanDraftingBitsSaturation = 8.5;
// A drafter's memory is taken from the longest request. It stays while that request keeps this many
// tokens, or half of what it has without the drafter where that is shorter (DECISIONS 188): half in
// whole KV pages, as the plan's ladder has it. The rung that halves 125,504 tokens is 62,720; to
// the token the half is 62,752, which no rung but the next longer one keeps (#2324).
inline constexpr std::uint32_t kDrafterKeepsRequest = 65536;

[[nodiscard]] constexpr std::uint32_t drafter_keeps(std::uint32_t plain_request) noexcept {
    return std::min(kDrafterKeepsRequest,
                    plain_request / 2 / kAutomaticContextGrain * kAutomaticContextGrain);
}

struct QuantCandidate {
    std::string label;             // as --quant takes it
    std::uint64_t bytes    = 0;    // its weights
    int label_bits         = 0;    // from the label (Q4_K_M: 4), 0 when it says none
    double bits_per_weight = 0;    // bytes * 8 / params (0: params unknown)
    bool supported         = true; // the engine serves it here
};

// The bits the rule ranks by: bits per weight, else the label's.
[[nodiscard]] double quant_rank_bits(const QuantCandidate& q) noexcept;
// Whether `smaller` lies at most kPlanDraftingBitsDrop below `larger` (both measured) and not below
// kPlanLowQualityBits, so that a drafter is worth the bits.
[[nodiscard]] bool within_drafting_drop(const QuantCandidate& larger,
                                        const QuantCandidate& smaller) noexcept;
// Whether `smaller` may stand in for a `larger` without room for its drafter: at most one bit down
// by their labels (Q4 to Q3, not to Q2; Q8 to Q6, there is no Q7; within_drafting_drop where a
// label names none), and never from kPlanLowQualityBits or more to less.
[[nodiscard]] bool within_drafting_step(const QuantCandidate& larger,
                                        const QuantCandidate& smaller) noexcept;

// Below kPlanQualityFloorBits: known bits under the floor (unknown bits rank at or above it).
[[nodiscard]] bool below_quality_floor(const QuantCandidate& q) noexcept;

enum class QuantFitState : std::uint8_t {
    Own,         // every stream holds the target context of its own
    Shared,      // only as one pool the streams share (a non-survival rung)
    Desktop,     // only on a survival rung: the reserve kept for the desktop given up
    No,          // nothing fits
    Unknown,     // not planned: the shape could not be read
    Unsupported, // the engine does not serve it
};

[[nodiscard]] std::string_view quant_fit_state_name(QuantFitState state) noexcept;

// What becomes of the model's drafter under a candidate's plan.
enum class QuantDrafter : std::uint8_t {
    None,   // it has none, or plain decode pays at least as much at these streams
    Kept,   // it drafts
    NoRoom, // left out: a request would have less than half of what it has without it
};

struct QuantFit {
    QuantFitState state       = QuantFitState::No;
    std::uint32_t context     = 0; // the served plan's context at the ask (0: none)
    std::uint32_t own_context = 0; // the longest context each stream holds on its own (0: none)
    QuantDrafter drafter      = QuantDrafter::None;
    // It holds its context only by what is taken for room (choice::Choice::for_room: a KV codec
    // past those the choice weighs, a narrower prompt chunk).
    bool for_room = false;
    // What the quantization and its storages cost together in KL divergence, and the storages alone
    // (0: unknown).
    double kld          = 0;
    double storages_kld = 0;
};

// What the rule is asked: the context (automatic or pinned), the streams, the model's own context.
struct QuantAsk {
    bool automatic            = true;
    std::uint32_t context     = 0; // the pinned context (automatic: 0)
    std::uint32_t concurrency = 1;
    std::uint32_t native      = 0;
    // --activations exact: of two files at the same error the one with more bits stays.
    bool exact = false;
};

// The own-context targets in order: pinned {X}; automatic {min(native, 32K), min(native, 16K),
// min(native, 8K)} without repeats.
[[nodiscard]] std::vector<std::uint32_t> quant_own_targets(const QuantAsk& ask);

// A plan's fit state at the ask, and the own context given (the caller probes it: see
// plan_quants.cpp). `own_context` >= the lowest target makes it Own.
[[nodiscard]] QuantFit quant_fit_of(const DryRunPlan& plan, std::uint32_t own_context,
                                    const QuantAsk& ask);

enum class QuantPickTier : std::uint8_t {
    Own,              // at or above the floor bits, each stream its own target context
    OwnStepped,       // automatic only: the same at a shorter target (16K, then 8K own)
    Shared,           // at or above the floor, one pool the streams share
    OwnBelowFloor,    // below the floor bits, own
    SharedBelowFloor, // below the floor bits, shared
    Desktop,          // only by giving up the reserve kept for the desktop
};

[[nodiscard]] std::string_view quant_pick_tier_name(QuantPickTier tier) noexcept;

// Whether each stream of the tier holds a context of its own.
[[nodiscard]] constexpr bool own_tier(QuantPickTier tier) noexcept {
    return tier == QuantPickTier::Own || tier == QuantPickTier::OwnStepped ||
           tier == QuantPickTier::OwnBelowFloor;
}

struct QuantPick {
    std::size_t index            = 0;
    QuantPickTier tier           = QuantPickTier::Own;
    // The step the tier reached: of each stream's own context, or, where they share a pool or the
    // desktop's reserve is given up, of the longest request.
    std::uint32_t target_context = 0;
    bool below_floor             = false;
    bool low_quality             = false;
};

// The rule's pick (nullopt: nothing fits). Tiers in order: Own at the first target, OwnStepped at
// the later ones (automatic), Shared, OwnBelowFloor at the targets, SharedBelowFloor, Desktop; the
// shared ones and Desktop at the longest step their longest request holds: the targets, then halves
// of the last. Within a step the order of quant_ranks_above, but a candidate there over rougher
// storages gives way to a smaller one over finer ones that is no less exact in all, and any to a
// smaller one of the same error, but under `exact` (DECISIONS 364). One that holds a target past
// the first only by what is taken for room does not outrank for the floor's sake: OwnBelowFloor at
// the first target, held without that, comes before it. `fits[i]` is candidate i's.
[[nodiscard]] std::optional<QuantPick>
largest_fitting_quant(const std::vector<QuantCandidate>& candidates,
                      const std::vector<QuantFit>& fits, const QuantAsk& ask);

// What stands in for `pick`, whose start has no room for its drafter, or only beside a shorter step
// or over rougher storages (DECISIONS 216; speculation is the default): the first by the same order
// of those within_drafting_step (itself too) whose starts keep theirs beside the last target or
// more, not on a survival rung, and drafter_keeps() tokens for the longest request. `started[i]` is
// candidate i's fit at its start's own choice. nullopt: none does.
[[nodiscard]] std::optional<QuantPick>
drafting_stand_in(const std::vector<QuantCandidate>& candidates,
                  const std::vector<QuantFit>& started, std::size_t pick, const QuantAsk& ask);

// The rule's order within a tier, and the quant table's: more bits per weight, then more bytes,
// then the label. A strict weak order. (No quality tie-break: no published KLD is wired in.)
[[nodiscard]] bool quant_ranks_above(const QuantCandidate& a, const QuantCandidate& b) noexcept;

} // namespace ninferno::runtime
