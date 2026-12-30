#pragma once

// The distinct routed experts one decode call reads and the rows each of them gets, for the price
// of a decode step (spec/round_cost.cpp moe_read_fraction, experts).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace ninferno::spec {

// Routing is skewed: a layer has its favourites, which every call reads, and many experts few
// tokens ask for. The share q of the tokens that route to an expert is taken as drawn from a beta
// distribution of mean `pick` (the experts a token routes to over the layer's) and shape
// kMoePopularity; and the rows of one request route alike: `rows` of them read as many experts as
// rows^kMoeRowPower rows of so many requests would. A call then reads of a layer's experts
//
//     1 - E[(1 - q)^n] = 1 - B(a, b + n) / B(a, b),    n = streams x rows^p,  b = a (1 / pick - 1)
//
// Fitted on the experts that calls of one to eight requests and one to eight rows each route to in
// six models (tests/fixtures/round_cost/expert_spread.json, tests/test_spec_step_exam.cpp). How
// even the favourites are is the model's own: Nemotron 3.5 Lightning's calls read a tenth to a
// fifth more experts than the law says, the others' come within a tenth. No fact of a file tells it
// (a router's load-balancing bias does not: Inkling 2 Mini has one and spreads the least), and a
// constant for each model picked the same drafts on every board measured, so the law keeps one.
//
// The law before it drew them from a pool of equals smaller than the layer, fitted on what a server
// reads as its requests come and go (offload_call_spread, spec/offload_price.h): with eight
// requests answering at once it read 24 to 36 % too few of them (DECISIONS 193).
inline constexpr double kMoePopularity = 0.82;
inline constexpr double kMoeRowPower   = 0.77;

// The distinct experts a call of `rows` rows of each of `streams` requests reads, over those one
// token routes to (1 for one row of one request). `popularity` and `row_power`: the fit's own.
[[nodiscard]] inline double moe_call_spread(double pick, double rows, std::int32_t streams = 1,
                                            double popularity = kMoePopularity,
                                            double row_power  = kMoeRowPower) noexcept {
    if (pick <= 0) { return 0; }
    if (pick >= 1) { return 1; }
    const double n = double(std::max(1, streams)) * std::pow(std::max(1.0, rows), row_power);
    const double a = popularity, b = a * (1 / pick - 1);
    const double unread =
        std::exp(std::lgamma(b + n) - std::lgamma(b) + std::lgamma(a + b) - std::lgamma(a + b + n));
    return (1 - unread) / pick;
}

// A side draft stands at the place of a draft of its chain, and routes much as that one does: it
// reads as many new experts as this share of a row of the chain. Fitted on the experts that verify
// calls selected beside chains of one and three drafts in Gemma 4 26B and Qwen3.6 35B
// (tests/fixtures/round_cost/expert_sides.json, tests/test_spec_step_exam.cpp).
inline constexpr double kMoeSideRow = 0.53;

// The rows of the chain that read as many experts as `rows` of a request, `sides` of them side
// drafts.
[[nodiscard]] inline double moe_chain_rows(double rows, double sides) noexcept {
    return rows - (1 - kMoeSideRow) * sides;
}

// The rows a tile of an expert's grouped kernel takes at most.
inline constexpr std::int32_t kMoeTileRows = 8;

// The tiles an expert read runs, by their rows ([r]: of r rows), on the average over the experts of
// a call that gives each `mean` rows. The rows fall on the experts as chance spreads them:
// Poisson's counts of one and more with that mean, a count past eight in whole tiles of eight and
// the rest. The mean alone, rounded, priced a round of three drafts a tenth above one of two or
// four: a call has experts of one row and of eight, not all of the same three.
[[nodiscard]] inline std::array<double, kMoeTileRows + 1> moe_expert_tiles(double mean) noexcept {
    std::array<double, kMoeTileRows + 1> tiles{};
    if (!(mean > 1)) {
        tiles[1] = 1;
        return tiles;
    }
    // The rate r of the counts whose mean above zero is `mean`: r = mean x (1 - e^-r).
    double rate = mean;
    for (int i = 0; i < 200; ++i) { rate = mean * -std::expm1(-rate); }
    const auto most = static_cast<std::int32_t>(std::ceil(mean + 10 * std::sqrt(mean) + 10));
    double share    = 1 / std::expm1(rate); // of a count of `rows`, among the counts above zero
    for (std::int32_t rows = 1; rows <= most; ++rows) {
        share *= rate / rows;
        tiles[kMoeTileRows] += share * (rows / kMoeTileRows);
        if (const auto rest = rows % kMoeTileRows; rest > 0) {
            tiles[static_cast<std::size_t>(rest)] += share;
        }
    }
    return tiles;
}

} // namespace ninferno::spec
