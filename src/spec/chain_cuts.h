#pragma once

// What chains that stop themselves (SpeculativeOptions::sure_chains) give at each floor, from the
// rounds of one tune.
//
// Where such a chain ends is the card's choice: the floor comes from what another draft costs there
// (priced_chain_floor). So a tune does not keep how long the chains were on its own board. It lets
// them go on as long as they can (kTuneChainFloor), keeps the chance the drafter gave every draft,
// and replays the same text cut at the floors of kChainFloors: how many rounds of each length it
// takes, and how many drafts they hold. A price takes its own floor from these.

#include "ninferno/types.h"

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace ninferno::spec {

// The drafts a chain that stops itself goes to at most (product::kDeepestSureChain).
inline constexpr std::int32_t kMostStoppedDrafts = 9;

// The floors the replay cuts at. A row ends its chain below the first of them whatever its launch's
// floor is (draft_chain.h kRowChainFloor).
inline constexpr std::array<double, 9> kChainFloors{0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95};

// The floor of the tune's own launches: any that lies under a row's.
inline constexpr float kTuneChainFloor = 0.01F;

// A text decoded by chains cut at `floor`: rounds[k - 1] rounds drafted k tokens, and `accepted` of
// all of them held.
struct ChainCut {
    double floor = 0;
    std::array<std::int64_t, kMostStoppedDrafts> rounds{};
    std::int64_t accepted = 0;

    friend bool operator==(const ChainCut&, const ChainCut&) = default;
};

// The rounds of one request cut at each floor of kChainFloors, chains of up to `most` drafts.
//
// The rounds of a request follow one another over its text: a round's accepted drafts, then the
// token the target drew itself. A shorter chain that held to its cut starts the next one inside the
// recorded round, whose chances then stand for those of a drafter that starts there; the token
// after a chain that held whole has no chance recorded and ends a chain that reaches it. Against
// the served rounds of Qwen4 35B on an RTX 4070 Ti SUPER, floor 0.62: 2.615 tokens a round for
// 2.607, each length's share within 0.01.
[[nodiscard]] std::vector<ChainCut> chain_cuts(std::span<const ChainRound> rounds,
                                               std::int32_t most);

// Adds the counts of `more` to `cuts`, floor by floor (an empty `cuts` becomes `more`).
void add_cuts(std::vector<ChainCut>& cuts, const std::vector<ChainCut>& more);

// The rounds at a floor between two of `cuts`, by their shares.
struct ChainsAt {
    std::array<double, kMostStoppedDrafts> share{}; // of the rounds, those of k drafts at k - 1
    double tokens = 0;                              // a round yields
};

[[nodiscard]] std::optional<ChainsAt> chains_at(const std::vector<ChainCut>& cuts, double floor);

} // namespace ninferno::spec
