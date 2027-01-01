#pragma once

// The expert offload's price on speculation (#1570): what a round's misses cost where the Device
// cache does not hold every routed expert, and the profile priced with them at a start.

#include "spec/profile.h"
#include "spec/round_cost.h"

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>

namespace ninferno::spec {

// How a model's misses fall as the cache holds more of its experts (offload_miss_share): how much
// its layers have favourites.
struct OffloadMisses {
    double share = 0, power = 0; // share (-ln c)^power, c the part of its experts the cache holds
    // The growth with the requests: C^growth. Texts whose experts differ take the cache from each
    // other, and models differ in how far theirs do.
    double growth = 0;
    // A drafter's own block of experts (an MTP block): its calls miss this many times the target's
    // first row. The draft it goes on from is wrong more often than the text. 0: the block is a
    // file of its own and its experts stay on the board, outside the cache.
    double drafter = 1;
    // Of the experts that a copy round's rows (kCopyRoundDrafts) add to the chain's, those missed:
    // C^growth copy_share (1 - c)^copy_power, at most 1. Where a model mostly copies
    // what it goes on to write they are held like any other; where its copies break, they are
    // another text's.
    double copy_share = 0, copy_power = 0;
};

// Of a model that nobody counted: the medians of those counted, and the dearest copies.
inline constexpr OffloadMisses kOffloadMisses{0.12, 1.71, 0.48, 2.27, 1.112, 1.627};
// The further rows of a request: drafts, half of which are not what the target answers. Beside one
// request they miss a little more often than its first row, beside several more: kOffloadMissAdded
// C^kOffloadMissAddedGrowth times.
inline constexpr double kOffloadMissAdded       = 1.411;
inline constexpr double kOffloadMissAddedGrowth = 0.216;
// A side draft is a token the target seldom takes, and the experts that it alone routes to are
// seldom in the cache: they miss this many times the first row's. Counted on Gemma 4 26B, one
// request, one and three side drafts beside chains of three
// (tests/fixtures/round_cost/expert_side_misses.json, DECISIONS 355).
inline constexpr double kOffloadMissSide = 2.98;

// The model's own, counted for its model type on any board; kOffloadMisses for another.
[[nodiscard]] OffloadMisses offload_misses(std::string_view model_type) noexcept;

// The expert offload (EngineOptions::expert_offload, #1570): a round's routed experts that the
// Device cache does not hold are copied over PCIe first, at the link's rate, not read at DRAM's.
// A start prices that copy into every measured configuration of the profile and selects again,
// so the depth it drafts at is the one that pays where misses do.
struct OffloadPrice {
    double cache_fraction   = 0; // the Device cache's slots over the routed experts (0..1)
    double link_bytes_per_s = 0; // core::pcie_copy_bytes_per_s of the board's link
    OffloadMisses misses    = kOffloadMisses; // the model's (offload_misses)
    // The same share of a start without the drafter, whose weights and experts leave the cache that
    // much more room; 0: not weighed.
    double plain_fraction = 0;
    std::int32_t streams  = 1; // the requests the server takes at once
    // The share where it depends on the drafter, by its mode's name: an MTP block brings experts of
    // its own into the cache, a DFlash drafter none, and their weights leave it different room. A
    // round of another drafter, and a plain step, has cache_fraction's.
    std::map<std::string, double> drafter_fraction;
};

// The miss law (DECISIONS 326, 355): one decode call of `streams` requests of `rows` rows each
// misses expert_bytes * u * moe_call_spread(u, rows, streams) * offload_miss_share bytes, u =
// experts_used / experts (spec/moe_spread.h). The share is fitted to the misses a server's decode
// counters show, one, two, four and eight chats in turn
// (tests/fixtures/round_cost/expert_misses.json, examined by tests/test_spec_step_exam.cpp): six
// model types, 14 to 75 % of the experts held, no draft to three, under the eviction of DECISIONS
// 344, whose cache this is a law of. A drafter's own block is counted apart and misses
// OffloadMisses::drafter times the target's first row.
//
// The share of those the cache misses at a cache holding `cache_fraction` of the experts, where
// `added` of them are routed to by the further rows of the requests alone: 1 - exp(-x) at x =
// times C^growth share (-ln c)^power ((1 - added) + added kOffloadMissAdded
// C^kOffloadMissAddedGrowth). `times`: how much more often a drafter's own block misses.
[[nodiscard]] double offload_miss_share(double cache_fraction,
                                        const OffloadMisses& misses = kOffloadMisses,
                                        std::int32_t streams = 1, double added = 0,
                                        double times = 1) noexcept;
// The seconds a round of `config` over `streams` requests spends on this card's PCIe link copying
// its misses (0 for no offload): the target's verify of 1 + `drafted` rows (config.k where
// negative: the rows a round drafts on average, which an adaptive drafter keeps under k) and each
// drafter pass, each call reading moe_call_spread of its experts and missing
// offload_miss_share of them; `sides` side drafts beside the verify's rows add experts of their own
// (moe_chain_rows), which miss kOffloadMissSide times the first row's share. Plain decode's is
// config {} (one row, no drafter).
[[nodiscard]] double offload_round_seconds(const RoundFacts& facts, const SpecConfig& config,
                                           const OffloadPrice& price, std::int32_t streams = 1,
                                           double drafted = -1, std::int32_t sides = 0);
// The seconds the copy round of the same requests spends on it beyond that: kCopyRoundDrafts copied
// tokens a row in place of its `drafted` ones.
[[nodiscard]] double offload_copy_seconds(const RoundFacts& facts, const SpecConfig& config,
                                          const OffloadPrice& price, std::int32_t streams,
                                          double drafted);
// Adds each measurement's misses (offload_round_seconds of each round, or of each token of a
// plain decode) in the profile's seconds (its plain step over this card's by the price: 1 of a
// profile priced here, and where nothing prices the step), prices
// them into the joint verify's scale at every stream count it holds (joint_scale,
// round_price_one: the load table facts_load derives) and selects again with `options`. A
// drafter whose start serves one to eight requests slower on their mean than one without it is not
// chosen (OffloadPrice::plain_fraction): what it adds at one request, the smaller cache takes from
// every plain round under load. A profile
// without a plain decode measurement, facts without routed experts or a price with no link are
// left as they are (false).
bool price_expert_offload(Profile& profile, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options = {});

// The decode rate of a start at the load asked for (OffloadPrice::streams) over that of plain
// decode with every expert on the board: two starts of one model on one card, with and without the
// offload, compare by it. `profile` has no misses in it yet; `price` holds what the start's cache
// does (every expert: cache_fraction 1). `drafts`: whether the start has its drafter. nullopt where
// nothing prices a plain step.
[[nodiscard]] std::optional<double> start_rate(Profile profile, const RoundFacts& facts,
                                               const CardRates& card, OffloadPrice price,
                                               bool drafts, const SelectOptions& options = {});

// The part of a prompt's time that the copies of its missed experts run beside: the attention and
// the recurrences. Served prompts of 30,000 tokens on an RTX 3060, 3090 and 4070 Ti: of the time
// expected without the offload 0.4 hides what they hid (DECISIONS 340).
inline constexpr double kPromptBesideCopies = 0.4;

// The seconds a prefill call waits for `copied_bytes` at the link's rate beyond what its own
// `seconds` hide.
[[nodiscard]] constexpr double prompt_copy_wait(double copied_bytes, double link_bytes_per_s,
                                                double seconds) noexcept {
    const double copies = link_bytes_per_s > 0 ? copied_bytes / link_bytes_per_s : 0;
    const double over   = copies - kPromptBesideCopies * seconds;
    return over > 0 ? over : 0;
}

} // namespace ninferno::spec
