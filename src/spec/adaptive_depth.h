#pragma once

// Adaptive draft depth: each request verifies the number of drafts that pays most on its own text.
//
// A profile picks one depth per card from a corpus, but the depth that pays depends on the text:
// Qwen4-35B-A3B MTP on an RTX 5090 (14.12) decoded short chats fastest at 3 drafts (536 tok/s; 4:
// 498) and a summary of a 21K-token prompt at 4 (648 tok/s against 562 at 3, +15 %). A request
// therefore keeps the evidence of its own rounds and, before each round, takes the depth whose
// expected tokens per round over the round's price is highest:
//
//     value(k) = E(k) / R(k),   E(k) = 1 + sum_{i=1..k} prod_{j<i} p_j
//
// R(k) the round's price at k drafts in plain decode steps (the profile's priced rounds on this
// card, Profile::round_price_one: deterministic, never a timing, so the same requests decode alike
// on every run); p_j the request's conditional survival of draft j (accepted given drafts 0..j-1
// were), estimated from its rounds with an exponential decay (recent text weighs most) and a Beta
// prior: p_j = (accepts_j + m * q_j) / (attempts_j + m), q_0 the prior mean and q_j for a deeper
// draft p_{j-1} pulled towards q_0 by a twelfth on the logit scale (an untested depth inherits
// the evidence above it: capped at q_0, a request whose drafts all survived would never try a
// depth past the one it started at). A round of extent e that accepted a drafts tested positions
// 0..min(a, e-1) and accepted 0..a-1 (ninfer's controller keeps the same counts with a decay of
// 0.92 and a Beta(2.4, 1) prior; here 0.95 and a prior of 1.5 rounds: at 12 rounds of memory their
// prior pulls a survival of 0.95 to 0.89, enough to hold depth 3 where 5 pays). A request starts at
// the profile's depth and keeps it for its first min_rounds rounds; after them the current depth
// stays unless another beats it by a margin (switch_down to a shallower one, switch_up to a deeper
// one). A deeper depth than the drafts at hand costs one round of the wider verify with the old
// drafts (the drafter then drafts at the new depth), and the priced rounds err cheap at depth
// (served on the RTX 5090 at KV int8 a round of 5 drafts cost 1.71 rounds of 1, priced 1.48): 14.12
// a 2 % margin, a start at the prior's best depth and no warm-up lost 4 % on short chats, their
// rounds widening before their drafts existed. A wider margin one way only makes a move the other
// way stick (a survival of 0.75 held at 2 drafts, 6 % below 3).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::spec {

inline constexpr std::size_t kAdaptiveDepthPositions = 16;

struct AdaptiveDepthPolicy {
    double decay         = 0.95; // a round's weight against the one after it (20 rounds of memory)
    double prior_mean    = 0.7;  // q: the first draft's survival before any round
    double prior_mass    = 1.5;  // m: the prior's weight in rounds
    double switch_down   = 0.04; // a shallower depth's value must exceed the current one's by this
    double switch_up     = 0.04; // a deeper depth's
    double min_rounds    = 6;    // rounds of evidence (decayed) before the first move
    double inherit       = 0.92; // the share of a draft's logit evidence the next draft inherits
};

class DraftDepthEvidence {
public:
    // A verified round: `extent` drafts verified, `accepted` of them accepted (<= extent).
    void observe(std::uint32_t extent, std::uint32_t accepted,
                 const AdaptiveDepthPolicy& policy) noexcept {
        const auto decay = static_cast<float>(policy.decay);
        for (std::size_t j = 0; j < kAdaptiveDepthPositions; ++j) {
            attempts_[j] *= decay;
            accepts_[j] *= decay;
        }
        const std::uint32_t tested =
            std::min<std::uint32_t>({extent, accepted + 1, kAdaptiveDepthPositions});
        for (std::uint32_t j = 0; j < tested; ++j) {
            attempts_[j] += 1.0F;
            accepts_[j] += j < accepted ? 1.0F : 0.0F;
        }
    }

    // E(k): the tokens a round of k drafts is expected to emit (the target's own one included).
    [[nodiscard]] double expected_tokens(std::uint32_t k,
                                         const AdaptiveDepthPolicy& policy) const noexcept {
        const auto logit    = [](double p) { return std::log(p / (1.0 - p)); };
        const auto logistic = [](double x) { return 1.0 / (1.0 + std::exp(-x)); };
        const double base   = logit(policy.prior_mean);
        double tokens       = 1.0;
        double survival     = 1.0;
        double prior        = policy.prior_mean;
        const auto n        = std::min<std::size_t>(k, kAdaptiveDepthPositions);
        for (std::size_t j = 0; j < n; ++j) {
            const double p =
                (accepts_[j] + policy.prior_mass * prior) / (attempts_[j] + policy.prior_mass);
            survival *= p;
            tokens += survival;
            prior = logistic(base + policy.inherit * (logit(std::clamp(p, 0.02, 0.98)) - base));
        }
        return tokens;
    }

    // The rounds observed, decayed (the first draft is tested every round).
    [[nodiscard]] double rounds() const noexcept { return attempts_[0]; }

    void reset() noexcept {
        attempts_.fill(0.0F);
        accepts_.fill(0.0F);
    }

private:
    std::array<float, kAdaptiveDepthPositions> attempts_{};
    std::array<float, kAdaptiveDepthPositions> accepts_{};
};

// The depth of the next round among `depths` (ascending, each >= 1, a captured launch window):
// the one of the highest E(k) / prices[k], `current` kept before min_rounds of evidence and unless
// that beats it by switch_down (shallower) or switch_up (deeper). prices[k]: a round's price at k
// drafts in plain decode steps (index 0 unused); a depth without a positive price is not a
// candidate. `current` 0 or not a candidate: the best outright. Returns 0 when no depth is a
// candidate.
[[nodiscard]] inline std::uint32_t choose_depth(const DraftDepthEvidence& evidence,
                                                std::span<const double> prices,
                                                std::span<const std::uint32_t> depths,
                                                std::uint32_t current,
                                                const AdaptiveDepthPolicy& policy) noexcept {
    const auto value = [&](std::uint32_t k) -> double {
        if (k == 0 || k >= prices.size() || !(prices[k] > 0)) { return -1.0; }
        return evidence.expected_tokens(k, policy) / prices[k];
    };
    std::uint32_t best = 0;
    double best_value  = -1.0;
    for (const std::uint32_t k : depths) {
        if (const double v = value(k); v > best_value) {
            best       = k;
            best_value = v;
        }
    }
    const double kept =
        std::find(depths.begin(), depths.end(), current) != depths.end() ? value(current) : -1.0;
    if (kept <= 0) { return best; }
    if (evidence.rounds() < policy.min_rounds) { return current; }
    const double margin = best > current ? policy.switch_up : policy.switch_down;
    return best_value > kept * (1.0 + margin) ? best : current;
}

} // namespace ninferno::spec
