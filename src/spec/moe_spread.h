#pragma once

// The distinct routed experts one decode call reads, for the price of a decode step
// (spec/round_cost.cpp moe_read_fraction).

#include <algorithm>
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

} // namespace ninferno::spec
