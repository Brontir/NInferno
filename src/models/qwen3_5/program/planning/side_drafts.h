#pragma once

// Side drafts (SpeculativeOptions::side_draft_tokens) on the host: which of a drafter's next best
// tokens the free columns of a row's verify hold. Free of device types, so CPU tests check it
// directly.

#include "ninferno/types.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5::detail {

// The tokens a drafter's step reports (ops::kDraftChoices): its draft and the next best.
inline constexpr std::size_t kDraftStepChoices = 8;
// The drafts a row verifies at most, side drafts among them (kMtpDecodeMaximumDrafts).
inline constexpr std::size_t kMaximumRowDrafts = 15;

// What a drafter's step might have drafted, most probable first: tokens[0] is its draft.
struct DraftStepChoices {
    std::array<TokenId, kDraftStepChoices> tokens{};
    std::array<float, kDraftStepChoices> probabilities{};
};

// A side draft: another token for the place after column `parent` of a row's verify (column 0 is
// the pending token, column i the chain's draft i).
struct SideDraft {
    TokenId token        = 0;
    std::uint32_t parent = 0;

    friend bool operator==(const SideDraft&, const SideDraft&) = default;
};

// The side drafts a row has room for: the columns its launch of `drafts` leaves free past a chain
// of `extent` drafts, each of which writes the next place of the row's KV cache. The row has
// `places` of them: the context's, or those of the pages the request may map, which its output
// budget sets and which end inside its last rounds.
[[nodiscard]] constexpr std::uint32_t side_draft_room(std::uint32_t drafts, std::uint32_t extent,
                                                      std::uint32_t frontier,
                                                      std::uint32_t places) noexcept {
    const std::uint32_t used = frontier + 1 + extent; // the pending token's place and the chain's
    return places > used ? std::min(drafts - extent, places - used) : 0U;
}

// Fills `out` with the side drafts of a chain whose steps are `steps`, likeliest to be needed
// first, and returns how many there are (fewer than `out` where the steps have no more). A side
// draft is needed when the chain holds up to its parent and the target then takes that token: the
// product of the drafter's own probabilities of both. Equal products: the earlier place.
//
// A drafter overrates its chain (Gemma 4 12B: a draft it gives 0.85 holds in 48 % of the rounds
// that get to it), so a draft of the chain counts with the cube of its probability: five side
// drafts beside five drafts then mend 46.4 % of the breaks, 45.1 % with the probabilities as they
// are, and as many as with the measured shares in their place (3,636 rounds of greedy chats).
[[nodiscard]] inline std::size_t choose_side_drafts(std::span<const DraftStepChoices> steps,
                                                    std::span<SideDraft> out) {
    std::array<std::size_t, kMaximumRowDrafts> next{}; // the best rank not taken, by step
    std::array<float, kMaximumRowDrafts> held{};       // the chance the chain holds up to it
    const std::size_t count = std::min(steps.size(), next.size());
    float chain             = 1.0F;
    for (std::size_t step = 0; step < count; ++step) {
        next[step]        = 1;
        held[step]        = chain;
        const float draft = steps[step].probabilities[0];
        chain *= draft * draft * draft;
    }
    std::size_t taken = 0;
    for (; taken < out.size(); ++taken) {
        std::size_t best = count;
        float likeliest  = 0.0F;
        for (std::size_t step = 0; step < count; ++step) {
            if (next[step] == kDraftStepChoices) { continue; }
            const float p = held[step] * steps[step].probabilities[next[step]];
            if (p > likeliest) { // no NaN, nothing impossible
                likeliest = p;
                best      = step;
            }
        }
        if (best == count) { break; }
        out[taken] = {steps[best].tokens[next[best]++], static_cast<std::uint32_t>(best)};
    }
    return taken;
}

} // namespace ninferno::models::qwen3_5::detail
