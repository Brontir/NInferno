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

// The miss law (#1570): one decode call of `streams` requests of `rows` rows each misses
// expert_bytes * u * offload_call_spread * offload_miss_share bytes, u = experts_used / experts.
// Both parts were fitted to the misses a call copies as a server sees them (the decode counters
// after each stream count of one server taking C = 1, 2, 4, 8 in turn, #1584, CLOCK admission;
// 16.12): Qwen4-35B-A3B (8 of 256) UD-Q4_K_M and UD-IQ3_XXS on RTX 5090, 4090, 5070 Ti, 4070 Ti
// SUPER, 3090 and 3060, Gemma 4 26B-A4B (8 of 128) on RTX 5090, 4090, 5070 Ti and 3060; c 0.21 to
// 0.45, depths 0-3: 150 cells, the spread (distinct experts a call) rms 4.1 %, the misses rms
// 6.7 %, worst 18 %, a deep call's over a plain one's rms 7.7 %. (The previous fit, to a fresh
// server per stream count, put that ratio 15-30 % low as a server sees it. Quadro GV100, whose
// cache at 4-8 GiB holds nearly every expert a call reads, is left out.)
//
// The distinct routed experts a call of a server reads, over experts_used, as the misses were
// fitted with it (the share below is of these): drawn from a pool of equals smaller than the layer,
// 1 / (0.719 routed^0.577) experts' worth of one token's, each further row of a request drawing
// 0.649 of its first's. The counters it was fitted to are of a server whose requests come and go,
// so it reads fewer than a step of `streams` requests that all answer (moe_call_spread,
// spec/moe_spread.h, which the round's price takes).
[[nodiscard]] double offload_call_spread(const PassFacts& pass, double rows,
                                         std::int32_t streams) noexcept;
// The share of those the cache misses at a cache holding `cache_fraction` of the experts, a token
// routing to `routed` of them: 0.377 (1 - c)^2.883 (32 routed)^0.477 C^0.336 rows^0.148, at most 1;
// 1.177x that where the round's drafter reads routed experts of its own (Qwen4's MTP layer): its
// experts take slots of the same cache, which a plain step leaves to the trunk's (a plain call's
// share to a d1 call's: x1.34-1.49 measured with the MTP drafter, x1.16 with Gemma 4's dense
// assistant; without the factor a Qwen4 d/d0 ratio was 10-25 % low, with it 7.7 % rms over all).
[[nodiscard]] double offload_miss_share(double cache_fraction, double routed = 1.0 / 32,
                                        std::int32_t streams = 1, double rows = 1,
                                        bool drafter_experts = false) noexcept;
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
// round_price_one: the load table facts_load derives) and selects again with `options`. A profile
// without a plain decode measurement, facts without routed experts or a price with no link are
// left as they are (false).
bool price_expert_offload(Profile& profile, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options = {});

} // namespace ninferno::spec
