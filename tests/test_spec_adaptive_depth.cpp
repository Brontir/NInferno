// Adaptive draft depth (spec/adaptive_depth.h): the evidence a request's rounds leave and the depth
// it then verifies. A drafter whose drafts survive at a steady rate is simulated round by round (a
// round of k drafts accepts the leading drafts that survive); the policy must settle on the depth
// the true E(k) / R(k) ranks best, move when the text changes, stay put between near-equal depths
// and never pick a depth without a price. Prices are the RTX 5090 Qwen4-35B-A3B MTP rounds of
// 14.12 (plain decode steps a round, from the measured tok/s and tokens per round). No GPU.

#include "spec/adaptive_depth.h"

#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {

using ninferno::spec::AdaptiveDepthPolicy;
using ninferno::spec::choose_depth;
using ninferno::spec::DraftDepthEvidence;

int failures = 0;

void require(bool condition, const std::string& what) {
    if (!condition) {
        std::cerr << "FAIL: " << what << '\n';
        ++failures;
    }
}

// R(k), k = 1..5 (index 0 unused).
const std::vector<double> kPrices        = {0, 1.27, 1.47, 1.64, 1.93, 2.18};
const std::vector<std::uint32_t> kDepths = {1, 2, 3, 4, 5};

double true_value(double p, std::uint32_t k) {
    double tokens = 1, s = 1;
    for (std::uint32_t j = 0; j < k; ++j) {
        s *= p;
        tokens += s;
    }
    return tokens / kPrices[k];
}

std::uint32_t true_best(double p) {
    std::uint32_t best = 1;
    for (const std::uint32_t k : kDepths) {
        if (true_value(p, k) > true_value(p, best)) { best = k; }
    }
    return best;
}

struct Realized {
    double tokens = 0, price = 0;
};

// Runs `rounds` rounds of a drafter with survival p, the policy choosing each round's depth as the
// engine does: a round verifies the drafts the round before drafted (its depth), at the price of
// its own depth, and drafts its own depth for the next. Returns the depth it settled on (the last
// round's); `realized` sums what the rounds emitted and paid.
std::uint32_t run(DraftDepthEvidence& evidence, std::uint32_t depth, double p, int rounds,
                  std::mt19937& rng, const AdaptiveDepthPolicy& policy,
                  Realized* realized = nullptr) {
    std::bernoulli_distribution survive(p);
    std::uint32_t drafted = depth;
    for (int r = 0; r < rounds; ++r) {
        depth                      = choose_depth(evidence, kPrices, kDepths, depth, policy);
        const std::uint32_t extent = std::min(depth, drafted);
        std::uint32_t accepted     = 0;
        while (accepted < extent && survive(rng)) { ++accepted; }
        evidence.observe(extent, accepted, policy);
        drafted = depth;
        if (realized != nullptr) {
            realized->tokens += 1 + accepted;
            realized->price += kPrices[depth];
        }
    }
    return choose_depth(evidence, kPrices, kDepths, depth, policy);
}

} // namespace

int main() {
    const AdaptiveDepthPolicy policy;
    std::mt19937 rng(11);

    // The fresh prior (q = 0.7) starts where the corpus did: depth 3 on these prices.
    {
        const DraftDepthEvidence fresh;
        require(choose_depth(fresh, kPrices, kDepths, 0, policy) == true_best(0.7),
                "a fresh request starts at the prior's best depth");
        require(std::abs(fresh.expected_tokens(3, policy) - (1 + 0.7 + 0.49 + 0.343)) < 1e-6,
                "E(3) of the prior");
    }

    // Steady drafters: the depth settles at (or next to, where two are within the margin) the
    // true best, from either end, and what the rounds realize (the lag of a deeper depth paid)
    // stays within 4 % of the best fixed depth's value.
    for (const double p : {0.35, 0.6, 0.75, 0.95}) {
        for (const std::uint32_t start : {1U, 3U, 5U}) {
            DraftDepthEvidence evidence;
            Realized realized;
            const std::uint32_t settled = run(evidence, start, p, 400, rng, policy, &realized);
            const std::uint32_t best    = true_best(p);
            const double loss           = 1 - true_value(p, settled) / true_value(p, best);
            const double realized_loss = 1 - realized.tokens / realized.price / true_value(p, best);
            require(loss < 0.03, "survival " + std::to_string(p) + " from depth " +
                                     std::to_string(start) + ": settled at " +
                                     std::to_string(settled) + ", best " + std::to_string(best));
            require(realized_loss < 0.04, "survival " + std::to_string(p) + " from depth " +
                                              std::to_string(start) + ": realized loss " +
                                              std::to_string(realized_loss));
        }
    }
    // A request at the profile's depth keeps it for its first rounds.
    {
        DraftDepthEvidence evidence;
        require(run(evidence, 3, 0.2, 4, rng, policy) == 3, "no move before min_rounds");
    }

    // The text changes mid-request: a long summary (p 0.95) then a chat (p 0.45); the depth follows
    // within a few dozen rounds each way (min_rounds and the margins hold it a while).
    {
        DraftDepthEvidence evidence;
        std::uint32_t depth = run(evidence, 3, 0.95, 200, rng, policy);
        require(depth >= 4, "a summary goes deep");
        depth = run(evidence, depth, 0.45, 60, rng, policy);
        require(depth <= 2,
                "a chat after it comes back shallow within 60 rounds: " + std::to_string(depth));
        depth = run(evidence, depth, 0.95, 80, rng, policy);
        require(depth >= 4, "and deep again within 80: " + std::to_string(depth));
    }

    // Near-equal depths do not flap: at the crossover of two depths, few switches over many rounds.
    {
        DraftDepthEvidence evidence;
        std::bernoulli_distribution survive(0.66);
        std::uint32_t depth = 3, switches = 0;
        for (int r = 0; r < 2000; ++r) {
            const std::uint32_t next = choose_depth(evidence, kPrices, kDepths, depth, policy);
            switches += next != depth ? 1U : 0U;
            depth                  = next;
            std::uint32_t accepted = 0;
            while (accepted < depth && survive(rng)) { ++accepted; }
            evidence.observe(depth, accepted, policy);
        }
        require(switches < 60, "few switches at a crossover: " + std::to_string(switches));
    }

    // A depth without a price is never chosen; none priced: 0.
    {
        const DraftDepthEvidence fresh;
        const std::vector<double> partial       = {0, 1.21, 0, 1.56};
        const std::vector<std::uint32_t> depths = {1, 2, 3};
        require(choose_depth(fresh, partial, depths, 2, policy) != 2,
                "an unpriced depth is skipped");
        const std::vector<double> none = {0, 0, 0, 0};
        require(choose_depth(fresh, none, depths, 2, policy) == 0, "no priced depth: 0");
    }

    if (failures) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "adaptive depth: ok\n";
    return 0;
}
