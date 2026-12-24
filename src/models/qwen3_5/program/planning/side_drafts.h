#pragma once

// The columns of a speculative verify on the host: which places of a row's draft tree they hold
// (SpeculativeOptions::side_draft_tokens). Free of device types, so CPU tests check it directly;
// a round that chooses on the device (ops::speculative_prepare_side_draft_inputs, DFlash2) takes
// its law from here.

#include "ninferno/types.h"

#include <algorithm>
#include <array>
#include <cmath>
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

// What a drafter's shares say of the target. A drafter overrates its favourite: Gemma 4 12B's
// assistant gives a token 0.85 where the target takes it in 48 rounds of 100. The chance that the
// target takes choice c at a place its round reaches is
//
//     t(c) = kChoiceCover x p(c)^kChoiceSharpness / (the sum of p^kChoiceSharpness over the step's
//            choices),
//
// the shares p of the drafter at a higher temperature, and what is left goes to the tokens the step
// does not name. Fitted by likelihood on half the rounds of greedy chats, it says on the other half
// what is so: 0.24 is 0.24, 0.39 is 0.39, 0.60 is 0.59 and 0.82 is 0.84 (Gemma 4 12B Q4_K_M,
// 11,954 rounds of mtp:5: exponent 0.50, cover 0.92). The other drafters' own exponents and covers:
// 1.00 and 0.89 (Qwen3.5 9B, mtp:4, 13,790 rounds), 0.65 and 0.91 (Qwen3.8 27B, mtp:5, 12,105),
// 0.75 and 0.94 (Qwen3.8 27B with DFlash2, 7 drafts and 16 choices, 24,479). One pair serves them
// all: its columns bring as many tokens as each one's own pair within 0.8 %, at any number of them.
inline constexpr float kChoiceSharpness = 0.7F;
inline constexpr float kChoiceCover     = 0.93F;

// The columns a row has room for past its pending token's: `drafts`, those of its launch, but each
// writes the next place of the row's KV cache, and the row has `places` of them: the context's, or
// those of the pages the request may map, which its output budget sets and which end inside its
// last rounds.
[[nodiscard]] constexpr std::uint32_t
draft_columns_room(std::uint32_t drafts, std::uint32_t frontier, std::uint32_t places) noexcept {
    const std::uint32_t used = frontier + 1; // the pending token's place
    return places > used ? std::min(drafts, places - used) : 0U;
}

// What a row verifies: the first `chain` drafts of its drafter's chain, then `sides` side drafts.
struct DraftColumns {
    std::uint32_t chain = 0;
    std::uint32_t sides = 0;
};

// The `columns` places of a row's draft tree most likely to bring a token, `steps` its drafter's
// steps along the chain. The chain's draft i brings one when the target takes it and every draft
// before it, a side draft when the target takes the drafts up to its parent and then the side
// draft: the product of the chances of those choices (kChoiceSharpness). A place is never likelier
// than the one it stands on, so the chain's are its first ones, and a round's tokens are one more
// than the places it verified and the target took: the sum of their chances is what a round brings,
// and no other `columns` places have a larger one. The side drafts go to `out`, likeliest first.
// Equal chances: the earlier place, and there the chain's own draft (the most probable one of its
// step: tokens[0]). Steps that name no chance at all leave the chain whole.
//
// Tokens a round, against the chain alone as the round's columns (greedy chats, 200 each): with
// the chain's own number of columns Qwen3.5 9B +4.6 % (mtp:4), Qwen3.8 27B +5.8 % (mtp:5) and
// +8.9 % (DFlash2, 7 drafts), Gemma 4 12B +4.3 % (mtp:5); with four more +15, +14, +15 and +13 %;
// with 15 columns +21, +18, +18.5 and +18 %.
[[nodiscard]] inline DraftColumns
choose_draft_columns(std::span<const DraftStepChoices> steps, std::uint32_t columns,
                     std::array<SideDraft, kMaximumRowDrafts>& out) {
    const auto count = static_cast<std::uint32_t>(std::min(steps.size(), kMaximumRowDrafts));
    std::array<std::array<float, kDraftStepChoices>, kMaximumRowDrafts> chance{};
    float held = 1.0F; // the chance the chain holds up to the step
    for (std::uint32_t step = 0; step < count; ++step) {
        std::array<float, kDraftStepChoices> weight{};
        float sum = 0.0F;
        for (std::size_t rank = 0; rank < kDraftStepChoices; ++rank) {
            const float p = steps[step].probabilities[rank];
            weight[rank]  = p > 0.0F ? std::pow(p, kChoiceSharpness) : 0.0F; // no NaN
            sum += weight[rank];
        }
        if (!(sum > 0.0F)) { sum = 1.0F; }
        const float reached = held * kChoiceCover / sum;
        held                = reached * weight[0];
        for (std::size_t rank = 0; rank < kDraftStepChoices; ++rank) {
            chance[step][rank] = std::min(reached * weight[rank], held);
        }
    }
    columns = std::min(columns, static_cast<std::uint32_t>(kMaximumRowDrafts));
    DraftColumns taken;
    while (taken.chain + taken.sides < columns) {
        std::uint32_t at_step = count;
        std::size_t at_rank   = 0;
        float likeliest       = 0.0F;
        for (std::uint32_t step = 0; step < count; ++step) {
            for (std::size_t rank = 0; rank < kDraftStepChoices; ++rank) {
                if (chance[step][rank] > likeliest) {
                    likeliest = chance[step][rank];
                    at_step   = step;
                    at_rank   = rank;
                }
            }
        }
        if (at_step == count) { break; } // nothing possible is left
        chance[at_step][at_rank] = 0.0F;
        if (at_rank == 0) {
            taken.chain += 1;
        } else {
            out[taken.sides++] = {steps[at_step].tokens[at_rank], at_step};
        }
    }
    if (taken.chain == 0) { taken.chain = std::min(count, columns); }
    return taken;
}

} // namespace ninferno::models::qwen3_5::detail
