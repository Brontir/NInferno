#pragma once

// The expert offload's price on speculation (#1570): what a round's misses cost where the Device
// cache does not hold every routed expert, and the profile priced with them at a start.

#include "spec/profile.h"
#include "spec/round_cost.h"

#include <cstdint>

namespace ninferno::spec {

// The expert offload (EngineOptions::expert_offload, #1570): a round's routed experts that the
// Device cache does not hold are copied over PCIe first, at the link's rate, not read at DRAM's.
// A start prices that copy into every measured configuration of the profile and selects again,
// so the depth it drafts at is the one that pays where misses do.
struct OffloadPrice {
    double cache_fraction   = 0; // the Device cache's slots over the routed experts (0..1)
    double link_bytes_per_s = 0; // core::pcie_copy_bytes_per_s of the board's link
};

// The distinct routed experts one call of `pass` reads, over its experts_used: `rows` rows of each
// of `streams` requests. One request's rows share experts (consecutive tokens), requests nearly
// do not, and C requests decode fewer than C rows at a time on average: g(C^0.8 (1 + 0.6 (rows -
// 1))), g(n) = (1 - (1 - u)^n) / u, u = experts_used / experts. Qwen4-35B-A3B under the offload,
// RTX 5090, decode counters (#1584), 16.12: plain 1 / 1.84 / 3.16 / 4.33 at C = 1, 2, 4, 8; MTP
// d1 1.61 / 2.90 / 4.54 / 5.63; d3 2.41 / 4.12 / 6.13 / 6.92.
[[nodiscard]] double offload_call_spread(const PassFacts& pass, double rows,
                                         std::int32_t streams) noexcept;
// The share of a decode call's distinct routed experts the cache misses, at a cache holding
// `cache_fraction` of them, a call reading `spread` times experts_used and a token routing to
// `routed` = experts_used / experts of them: 0.317 (1 - c)^2.53 spread^0.515 (32 routed)^0.449,
// at most 1. Fitted to the decode counters (#1584), CLOCK admission, 16.12: Qwen4-35B-A3B (8 of
// 256) UD-Q4_K_M and UD-IQ3_XXS on RTX 5090, 4090, 5070 Ti, 4070 Ti SUPER, 3090, 3060 and Quadro
// GV100, Gemma 4 26B-A4B (8 of 128) on RTX 5090 and 2080 Ti; c 0.21 to 0.60, plain, d1 and d3 at
// C = 1 to 8: 102 cells, rms 10.2 %, worst 33 % (GV100 at c 0.6, misses 3-11 %).
[[nodiscard]] double offload_miss_share(double cache_fraction, double spread = 1,
                                        double routed = 1.0 / 32) noexcept;
// The seconds a round of `config` over `streams` requests spends on this card's PCIe link copying
// its misses (0 for no offload): the target's verify of 1 + `drafted` rows (config.k where
// negative: the rows a round drafts on average, which an adaptive drafter keeps under k) and each
// drafter pass, each call reading offload_call_spread of its experts and missing
// offload_miss_share of them. Plain decode's is config {} (one row, no drafter).
[[nodiscard]] double offload_round_seconds(const RoundFacts& facts, const SpecConfig& config,
                                           const OffloadPrice& price, std::int32_t streams = 1,
                                           double drafted = -1);
// Adds each measurement's misses (offload_round_seconds of each round, or of each token of a
// plain decode) in the profile's seconds (its lab board's plain pass over this card's, both priced
// from the facts: what the price leaves out of either cancels; 1 for the card's own tune), prices
// them into the joint verify's scale at every stream count it holds (joint_scale,
// round_price_one: the load table facts_load derives) and selects again with `options`. A profile
// without a plain decode measurement, facts without routed experts or a price with no link are
// left as they are (false).
bool price_expert_offload(Profile& profile, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options = {});

} // namespace ninferno::spec
