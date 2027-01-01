#pragma once

// The columns of a speculative verify on the host: which places of a row's draft tree they hold
// (SpeculativeOptions::side_draft_tokens). Free of device types, so CPU tests check it directly;
// a round that chooses on the device (ops::speculative_prepare_draft_columns, DFlash2) takes its
// law from here.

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
// Those of one row's copy alone at most (LaunchWindowShape::alone): a verify of 64 columns.
inline constexpr std::size_t kMaximumCopyDrafts = 63;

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

// In a sampled row a choice's p is weighed with the noise the target draws with (sampling.h), by
// the factor E^(-kDraftNoise x temperature), E the token's noise: the drafter knows the noise but
// the target's probabilities only by its own guess, so the noise counts for less than it does in
// the draw, where the factor of p^(1 / temperature) is 1 / E. Tokens a round over recorded places
// of Qwen3.8 27B (mtp:5) at temperature 1: +2.5 % at 0.3, +3.4 at 0.45 and 0.6, +2.2 at 1.
inline constexpr float kDraftNoise = 0.5F;

// The columns a row has room for past its pending token's: `drafts`, those of its launch, but each
// writes the next place of the row's KV cache, and the row has `places` of them: the context's, or
// those of the pages the request may map, which its output budget sets and which end inside its
// last rounds.
[[nodiscard]] constexpr std::uint32_t
draft_columns_room(std::uint32_t drafts, std::uint32_t frontier, std::uint32_t places) noexcept {
    const std::uint32_t used = frontier + 1; // the pending token's place
    return places > used ? std::min(drafts, places - used) : 0U;
}

// The tokens that followed an earlier occurrence of the text a row's context ends in
// (copy_proposal.h): one more drafter of its tree, whose drafts cost nothing. `match` tokens before
// its first one equal the text's last ones.
//
// The chance that a copied token misses, given the copy held up to it, is
//
//     h = miss / (equal tokens behind it + kCopyBase),
//
// `miss` what the request's own copies did (CopyRecord). Where the drafter names the same token
// both have to miss. Where it names another, with the chance s, the odds decide: the copy's
// kCopyOdds (1 - h) / h against the draft's s / (1 - s) and 1 for neither. Fitted by likelihood on
// 39,203 copied tokens of 5,612 rounds (Qwen3.8 27B, mtp:5; 20 requests to change a file of code
// and 28 chats, greedy), and as good on 47,250 of 7,795 rounds of Qwen3.5 9B, mtp:4.
//
// The first copies of a request count as doubtful (kCopyMiss): 0.42 behind three equal tokens, 0.17
// behind ten, 0.06 behind thirty. The likeliest value over all requests is 0.61, but a chat's
// copies miss three times as often as that, and with it chats lost up to 0.9 % at two requests;
// with 2.0 they lose nothing at one, two or four, and the requests that change a file keep all but
// 0.9 %.
struct CopyDrafts {
    std::span<const TokenId> tokens;
    std::uint32_t match = 0;
    float miss          = 0.0F;
};

// A chain that a constraint dictates (RequestControl::dictated) counts as a copy behind this many
// equal tokens: a dictated token of it misses in 6 rounds of 100, for the guesses between the names
// and the tokenizer's other ways to cut a text.
inline constexpr std::uint32_t kDictatedMatch = 32;
inline constexpr float kCopyMiss = 2.0F;
inline constexpr float kCopyBase = 1.79F;
inline constexpr float kCopyOdds = 0.112F;

[[nodiscard]] inline float copy_miss_chance(float miss, std::uint32_t behind) noexcept {
    return std::clamp(miss / (static_cast<float>(behind) + kCopyBase), 1e-4F, 0.98F);
}

// What the copies of a request did: the tokens that missed, and the sum of 1 / (equal tokens behind
// + kCopyBase) over the copied tokens its text has reached. kCopyMiss weighs as much as a sum of 1.
struct CopyRecord {
    float missed  = 0.0F;
    float reached = 0.0F;

    [[nodiscard]] float miss() const noexcept { return (missed + kCopyMiss) / (reached + 1.0F); }

    // The text went on with `text` where the copy said `copied`, `match` equal tokens behind it.
    void learn(std::span<const TokenId> copied, std::uint32_t match,
               std::span<const TokenId> text) noexcept {
        for (std::size_t i = 0; i < std::min(copied.size(), text.size()); ++i) {
            reached += 1.0F / (static_cast<float>(match + i) + kCopyBase);
            if (copied[i] != text[i]) {
                missed += 1.0F;
                return;
            }
        }
    }
};

// The tokens a round is expected to bring that verifies the copy's first `drafts` tokens and
// nothing else: those that hold, and the one the target adds.
[[nodiscard]] inline float copy_tokens(const CopyDrafts& copy, std::uint32_t drafts) noexcept {
    float held = 1.0F, tokens = 1.0F;
    for (std::uint32_t i = 0; i < std::min<std::size_t>(copy.tokens.size(), drafts); ++i) {
        held *= 1.0F - copy_miss_chance(copy.miss, copy.match + i);
        tokens += held;
    }
    return tokens;
}

// The chance that a request's own draft holds where the round reaches it, by its rounds so far: each
// ends at one miss at most. Before them 0.8, which counts as five drafts.
[[nodiscard]] inline float draft_hold_chance(std::uint64_t accepted,
                                             std::uint64_t rounds) noexcept {
    return (static_cast<float>(accepted) + 4.0F) / (static_cast<float>(accepted + rounds) + 5.0F);
}

// copy_tokens of a chain that a constraint completes (RequestControl::dictated): its tokens before
// place `from` are the drafter's, which hold with the chance `drafted`.
[[nodiscard]] inline float dictated_tokens(const CopyDrafts& chain, std::uint32_t from,
                                           float drafted, std::uint32_t drafts) noexcept {
    float held = 1.0F, tokens = 1.0F;
    for (std::uint32_t i = 0; i < std::min<std::size_t>(chain.tokens.size(), drafts); ++i) {
        held *= i < from ? drafted : 1.0F - copy_miss_chance(chain.miss, chain.match + i);
        tokens += held;
    }
    return tokens;
}

// Whether one row's copy goes alone (LaunchWindowShape::alone), `drafts` of its tokens and no
// drafter, rather than into a tree of `tree` drafts. It has to promise 1 + 1.5 T / 64 times the
// tokens for its T columns, and as many times what a round with a drafter brings anyway.
//
// Over a round of the drafter's own, 64 columns alone took 1.3 to 1.6 times as long on Ada, 1.9 to
// 2.1 on Blackwell and 2.3 on Ampere (Qwen3.8 27B, Qwen3.5 9B, Gemma 4 12B), 2.6 a MoE's (Gemma 4
// 26B-A4B on an RTX 4090; 5.1 Qwen4 35B-A3B on a 3090). A tree round took 1.04 to 1.15 times as
// long, 1.4 to 1.6 the MoEs'. Walked over the recorded rounds at the prices of eleven such pairs,
// the one factor is within 0.6 % of each one's best (2.0 for 64 columns loses 1.9 % on the last),
// and a rule by the price or a second window of 32 columns is worth under 0.5 %.
inline constexpr float kDrafterRoundTokens = 5.0F;

[[nodiscard]] inline bool copy_alone_pays(const CopyDrafts& copy, std::uint32_t tree,
                                          std::uint32_t drafts) noexcept {
    const float dearer = 1.0F + 1.5F * static_cast<float>(drafts + 1U) / 64.0F;
    return copy_tokens(copy, drafts) >=
           dearer * std::max(copy_tokens(copy, tree), kDrafterRoundTokens);
}

// What a row verifies: a chain of `chain` drafts, the last `copied` of them a copy's alone, then
// `sides` side drafts.
struct DraftColumns {
    std::uint32_t chain  = 0;
    std::uint32_t sides  = 0;
    std::uint32_t copied = 0;
};

// The `columns` places of a row's draft tree most likely to bring a token, `steps` its drafter's
// steps along the chain. The chain's draft i brings one when the target takes it and every draft
// before it, a side draft when the target takes the drafts up to its parent and then the side
// draft: the product of the chances of those choices (kChoiceSharpness). A place is never likelier
// than the one it stands on, so the chain's are its first ones, and a round's tokens are one more
// than the places it verified and the target took: the sum of their chances is what a round brings,
// and no other `columns` places have a larger one. The side drafts go to `out`, likeliest first,
// the chain's to `chain`. Equal chances: the earlier place, and there the chain's own draft (the
// most probable one of its step: tokens[0]). Steps that name no chance at all leave the chain
// whole. A row that verifies no side drafts (`beside` false) takes a chain alone.
//
// Tokens a round, against the chain alone as the round's columns (greedy chats, 200 each): with
// the chain's own number of columns Qwen3.5 9B +4.6 % (mtp:4), Qwen3.8 27B +5.8 % (mtp:5) and
// +8.9 % (DFlash2, 7 drafts), Gemma 4 12B +4.3 % (mtp:5); with four more +15, +14, +15 and +13 %;
// with 15 columns +21, +18, +18.5 and +18 %.
//
// A copy adds a second chain, its own from the first place where the drafter names another token
// (`fork`), and the drafter's goes on with the copy past its last step where they never differ. The
// verify holds the one whose `columns` best places bring more, and the other's token at the fork
// may be a side draft. Tokens a round of the drafter's tree and of both (Qwen3.8 27B, mtp:5), with
// 7 columns and with 15: a file written again with a name changed 5.5 against 8.0 and 16.0, with
// comments added 5.4 against 7.7 and 14.8, one function of it 4.7 against 5.4 and 7.8, a diff 5.1
// against 5.5 and 6.5, a chat 3.33 against 3.33 and, with 15 columns either way, 3.54 and 3.56.
[[nodiscard]] inline DraftColumns
choose_draft_columns(std::span<const DraftStepChoices> steps, const CopyDrafts& copy,
                     std::uint32_t columns, bool beside,
                     std::array<SideDraft, kMaximumRowDrafts>& out,
                     std::array<TokenId, kMaximumRowDrafts>& chain) {
    columns           = std::min(columns, static_cast<std::uint32_t>(kMaximumRowDrafts));
    const auto count = static_cast<std::uint32_t>(std::min(steps.size(), kMaximumRowDrafts));
    const auto copied = static_cast<std::uint32_t>(std::min(copy.tokens.size(), kMaximumRowDrafts));
    std::uint32_t fork = 0;
    while (fork < std::min(count, copied) && steps[fork].tokens[0] == copy.tokens[fork]) { ++fork; }
    const bool forks = fork < std::min(count, copied);

    // One of the two chains with its side drafts. A place's slots stand in the order equal chances
    // are taken: the chain's own draft, the drafter's others by rank, at the fork the other
    // chain's token.
    constexpr std::size_t kSlots = kDraftStepChoices + 1;

    struct Tree {
        std::array<std::array<float, kSlots>, kMaximumRowDrafts> chance{};
        std::array<std::array<TokenId, kSlots>, kMaximumRowDrafts> token{};
        std::array<SideDraft, kMaximumRowDrafts> sides{};
        DraftColumns taken;
        float tokens = 0.0F; // what its columns bring
    };

    const auto grow = [&](bool copies) {
        Tree tree;
        const std::uint32_t places = copies ? copied : forks ? count : std::max(count, copied);
        float held                 = 1.0F; // the chance the chain holds up to the place
        for (std::uint32_t place = 0; place < places; ++place) {
            auto& chance = tree.chance[place];
            auto& token  = tree.token[place];
            const float miss =
                place < copied ? copy_miss_chance(copy.miss, copy.match + place) : 1.0F;
            if (place >= count || (copies && place > fork)) { // the copy's alone
                held *= 1.0F - miss;
                chance[0] = held;
                token[0]  = copy.tokens[place];
                continue;
            }
            const DraftStepChoices& step = steps[place];
            std::array<float, kDraftStepChoices> weight{};
            float sum = 0.0F;
            for (std::size_t rank = 0; rank < kDraftStepChoices; ++rank) {
                const float p = step.probabilities[rank];
                weight[rank]  = p > 0.0F ? std::pow(p, kChoiceSharpness) : 0.0F; // no NaN
                sum += weight[rank];
            }
            if (!(sum > 0.0F)) { sum = 1.0F; }
            // What the copy leaves (`rest`) of the chances the drafter gives its choices. All of
            // them come out of one expression, so that equal ones stay equal.
            const float draft   = kChoiceCover * (weight[0] / sum);
            const float reached = held;
            const bool here     = forks && place == fork;
            float rest = 1.0F, copys = 0.0F; // the chance of the copy's token at the fork
            if (place < fork) {
                rest = miss;
            } else if (here) {
                const float odds  = kCopyOdds * (1.0F - miss) / miss;
                const float whole = 1.0F + odds + draft / (1.0F - draft);
                copys             = reached * (odds / whole);
                rest              = 1.0F / (whole * (1.0F - draft));
            }
            const auto share = [&](std::size_t rank) {
                return reached * (kChoiceCover * (weight[rank] / sum)) * rest;
            };
            held      = place < fork     ? reached * (1.0F - (1.0F - draft) * miss)
                        : here && copies ? copys
                                         : share(0);
            chance[0] = held;
            token[0]  = here && copies ? copy.tokens[place] : step.tokens[0];
            for (std::size_t rank = 1; rank < kDraftStepChoices; ++rank) {
                token[rank]        = step.tokens[rank];
                const bool of_copy = here && step.tokens[rank] == copy.tokens[place];
                chance[rank] = of_copy ? 0.0F : here ? share(rank) : std::min(share(rank), held);
            }
            if (here) { // the other chain's token
                chance[kSlots - 1] = copies ? share(0) : copys;
                token[kSlots - 1]  = copies ? step.tokens[0] : copy.tokens[place];
            }
        }
        while (tree.taken.chain + tree.taken.sides < columns) {
            std::uint32_t at_place = places;
            std::size_t at_slot    = 0;
            float likeliest        = 0.0F;
            for (std::uint32_t place = 0; place < places; ++place) {
                for (std::size_t slot = 0; slot < (beside ? kSlots : 1U); ++slot) {
                    if (tree.chance[place][slot] > likeliest) {
                        likeliest = tree.chance[place][slot];
                        at_place  = place;
                        at_slot   = slot;
                    }
                }
            }
            if (at_place == places) { break; } // nothing possible is left
            tree.chance[at_place][at_slot] = 0.0F;
            tree.tokens += likeliest;
            if (at_slot == 0) {
                tree.taken.chain += 1;
            } else {
                tree.sides[tree.taken.sides++] = {tree.token[at_place][at_slot], at_place};
            }
        }
        const std::uint32_t drafted = copies ? fork : count;
        tree.taken.copied           = tree.taken.chain > drafted ? tree.taken.chain - drafted : 0U;
        return tree;
    };
    // Two trees of the same places: that with the longer chain, so that no side draft stands past
    // the end of its chain.
    Tree best = grow(false);
    if (forks) {
        const Tree copying = grow(true);
        if (copying.tokens > best.tokens ||
            (copying.tokens == best.tokens && copying.taken.chain > best.taken.chain)) {
            best = copying;
        }
    }
    if (best.taken.chain == 0) { best.taken = {.chain = std::min(count, columns)}; }
    for (std::uint32_t place = 0; place < best.taken.chain; ++place) {
        chain[place] = best.token[place][0];
    }
    out = best.sides;
    return best.taken;
}

} // namespace ninferno::models::qwen3_5::detail
