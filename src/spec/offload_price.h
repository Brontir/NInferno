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
// `cache_fraction` of them and a call reading `spread` times experts_used:
// 0.36 (1 - c)^2.89 spread^0.52, at most 1. Fitted to the decode counters (#1584) of Qwen4-35B-A3B,
// UD-Q4_K_M and UD-IQ3_XXS, CLOCK admission, on RTX 5090, 4090, 5070 Ti, 4070 Ti SUPER, 3090,
// 3060 and Quadro GV100 (c 0.21 to 0.60; plain, MTP d1 and d3 at C = 1 to 8; 36 cells, rms 6.7 %,
// worst 13 %), 16.12.
[[nodiscard]] double offload_miss_share(double cache_fraction, double spread = 1) noexcept;
// The plain-step equivalents a round of `config` adds under `price` on `card` (0 for no offload):
// the target's verify of 1 + `drafted` rows (config.k where negative: the rows a round drafts on
// average, which an adaptive drafter keeps under k) and each drafter pass read
// offload_call_bytes of their experts over PCIe at the link's rate; over the plain step on `card`:
// its weights at the DRAM rate it reaches (eta_dram), its operations (kappa) and its
// `plain_kernels` launches (a plain measurement's graph kernels a step; RTX 5090, Qwen4: the bytes
// alone 1.3 ms of a 3.7 ms step). Plain decode's share is config {} (one row, no drafter).
[[nodiscard]] double offload_round_steps(const RoundFacts& facts, const SpecConfig& config,
                                         const CardRates& card, const OffloadPrice& price,
                                         double plain_kernels, double drafted = -1);
// Adds each measurement's misses (its rounds, or a plain decode's tokens, times
// offload_round_steps in its own plain-step seconds), prices them into the joint verify's scale
// at every stream count it holds (joint_scale, round_price_one: the load table facts_load derives)
// and selects again with `options`. A profile
// without a plain decode measurement, facts without routed experts or a price with no link are
// left as they are (false).
bool price_expert_offload(Profile& profile, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options = {});

} // namespace ninferno::spec
