#pragma once

// The expert offload's price on speculation (#1570): what a round's misses cost where the Device
// cache does not hold every routed expert, and the profile priced with them at a start.

#include "spec/profile.h"
#include "spec/round_cost.h"

#include <cstdint>
#include <string_view>

namespace ninferno::spec {

// The miss law's constants (offload_miss_share).
inline constexpr double kOffloadMiss        = 0.485;
inline constexpr double kOffloadMissPower   = 2.47; // of a model never counted
inline constexpr double kOffloadMissStreams = 0.287;
inline constexpr double kOffloadMissRows    = 0.187;

// How fast a model's misses fall as the cache holds more of its experts: how much its layers have
// favourites. The model's own, counted once for its model type on any board; kOffloadMissPower for
// another.
[[nodiscard]] double offload_miss_power(std::string_view model_type) noexcept;

// The expert offload (EngineOptions::expert_offload, #1570): a round's routed experts that the
// Device cache does not hold are copied over PCIe first, at the link's rate, not read at DRAM's.
// A start prices that copy into every measured configuration of the profile and selects again,
// so the depth it drafts at is the one that pays where misses do.
struct OffloadPrice {
    double cache_fraction   = 0; // the Device cache's slots over the routed experts (0..1)
    double link_bytes_per_s = 0; // core::pcie_copy_bytes_per_s of the board's link
    double miss_power       = kOffloadMissPower; // the model's (offload_miss_power)
    // The same share of a start without the drafter, whose weights and experts leave the cache that
    // much more room; 0: not weighed.
    double plain_fraction = 0;
    std::int32_t streams  = 1; // the requests the server takes at once
};

// The miss law (DECISIONS 326): one decode call of `streams` requests of `rows` rows each misses
// expert_bytes * u * offload_call_spread * offload_miss_share bytes, u = experts_used / experts.
// The share is fitted to the misses a server's decode counters show, one, two, four and eight chats
// in turn (tests/fixtures/round_cost/expert_misses.json, examined by
// tests/test_spec_step_exam.cpp): six model types on five boards, 17 to 90 % of the experts held,
// no draft to three. The one before it was fitted to two models at 21 to 45 % and put the misses of
// the others 1.3 to 6 times too low.
//
// The distinct routed experts a call of a server reads, over experts_used, as the misses were
// fitted with it (the share below is of these): drawn from a pool of equals smaller than the layer,
// 1 / (0.719 routed^0.577) experts' worth of one token's, each further row of a request drawing
// 0.649 of its first's. The counters it was fitted to are of a server whose requests come and go,
// so it reads fewer than a step of `streams` requests that all answer (moe_call_spread,
// spec/moe_spread.h, which the round's price takes).
[[nodiscard]] double offload_call_spread(const PassFacts& pass, double rows,
                                         std::int32_t streams) noexcept;
// The share of those the cache misses at a cache holding `cache_fraction` of the experts:
// kOffloadMiss (1 - c)^power C^kOffloadMissStreams rows^kOffloadMissRows, at most 1.
[[nodiscard]] double offload_miss_share(double cache_fraction, double power = kOffloadMissPower,
                                        std::int32_t streams = 1, double rows = 1) noexcept;
// The seconds a round of `config` over `streams` requests spends on this card's PCIe link copying
// its misses (0 for no offload): the target's verify of 1 + `drafted` rows (config.k where
// negative: the rows a round drafts on average, which an adaptive drafter keeps under k) and each
// drafter pass, each call reading offload_call_spread of its experts and missing
// offload_miss_share of them. Plain decode's is config {} (one row, no drafter).
[[nodiscard]] double offload_round_seconds(const RoundFacts& facts, const SpecConfig& config,
                                           const OffloadPrice& price, std::int32_t streams = 1,
                                           double drafted = -1);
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

} // namespace ninferno::spec
