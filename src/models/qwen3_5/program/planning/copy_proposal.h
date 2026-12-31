#pragma once

// Copy rounds' proposal (SpeculativeOptions::ngram_draft_tokens), host-only so CPU tests check it.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

#include "ninferno/types.h"

namespace ninferno::models::qwen3_5::detail {

// The tokens that followed an earlier occurrence of a history's last `match` tokens.
struct CopyProposal {
    std::size_t tokens = 0;
    std::size_t match  = 0;
};

inline constexpr std::size_t kLongestCopyMatch = 32;

// The tokens before `end` (past the last one) of `source` that equal the text's last ones.
[[nodiscard]] inline std::size_t copy_match(std::span<const std::int32_t> source, std::size_t end,
                                            std::span<const std::int32_t> text) noexcept {
    const std::size_t most = std::min({kLongestCopyMatch, end, text.size()});
    std::size_t n          = 0;
    while (n < most && source[end - 1 - n] == text[text.size() - 1 - n]) { ++n; }
    return n;
}

// Where in `source` the longest suffix of `text` recurs, at least `min_match` and at most
// kLongestCopyMatch tokens long, the last such place: the token after it, one of the first `last`
// + 1 of `source`. A negative token ends a part of the source: nothing follows there.
struct CopyPlace {
    std::size_t next  = 0;
    std::size_t match = 0;
};

[[nodiscard]] inline CopyPlace copy_place(std::span<const std::int32_t> source, std::size_t last,
                                          std::span<const std::int32_t> text,
                                          std::size_t min_match) noexcept {
    CopyPlace best;
    if (min_match == 0 || text.size() < min_match) { return best; }
    const std::int32_t* s     = source.data();
    const std::int32_t ending = text.back();
    const auto look           = [&](std::size_t next) {
        if (s[next - 1] != ending) { return; }
        const std::size_t n = copy_match(source, next, text);
        if (n >= min_match && n > best.match && s[next] >= 0) { best = {.next = next, .match = n}; }
    };
    std::size_t next = last + 1; // the places from here on are done
    // One pass from the end, by blocks: most hold no place behind the text's last two tokens, and a
    // compiler tests a block at once (200,000 tokens in 15 us for 54 one by one).
    constexpr std::size_t kBlock = 32;
    if (min_match >= 2) {
        const std::int32_t before = text[text.size() - 2];
        while (next >= kBlock + 2 && best.match < kLongestCopyMatch) {
            const std::int32_t* block = s + (next - kBlock - 2);
            std::int32_t any          = 0;
            for (std::size_t i = 0; i < kBlock; ++i) {
                any |= -static_cast<std::int32_t>(block[i + 1] == ending) &
                       -static_cast<std::int32_t>(block[i] == before);
            }
            const std::size_t done = next - kBlock;
            for (; any != 0 && next > done && best.match < kLongestCopyMatch; --next) {
                look(next - 1);
            }
            next = done;
        }
    }
    while (next > min_match && best.match < kLongestCopyMatch) { look(--next); }
    return best;
}

// A copy proposal (SpeculativeOptions::ngram_draft_tokens) of a history alone: what followed that
// place of it, at most `limit` tokens, written to `out`.
inline CopyProposal copy_proposal(std::span<const std::int32_t> history, std::size_t min_match,
                                  std::size_t limit, std::int32_t* out) {
    const std::size_t size = history.size();
    if (limit == 0 || size <= min_match) { return {}; }
    const CopyPlace place = copy_place(history, size - 1, history, min_match);
    if (place.match == 0) { return {}; }
    const std::size_t take = std::min(limit, size - place.next);
    std::copy_n(history.data() + place.next, take, out);
    return {.tokens = take, .match = place.match};
}

// The tokens the copies of a launch of `rows` rows must promise in all past its own window's drafts
// before it takes the copy window (copy_tokens at both widths): `costs`' entry for its rows and the
// `depth` of its chains, or for the deepest chain below it that has one (chains that stop
// themselves go deeper than the depths priced; the shallower round is the cheaper one and asks for
// more).
//
// Where nobody priced the round (no entry), a fixed rule. Every row verifies at
// that window's width, so the round is dearer for each: by 4 to 15 % of the own window's at one
// request (a mixture of experts' by 44 to 61 %), by some 30 % at two and 50 % at four, of rounds
// that bring about four tokens a row. One row's copy has to promise a token and a half: over the
// prices of eleven pairs of a board and a model that loses 1.9 % at most against each one's own
// best threshold, one token 3.9 %. Several rows have to promise rows^2 / 2: a file written again
// beside three chats does not take the window, two of them beside two chats do. Tokens a second
// against the drafter alone, launches drawn from the rounds of Qwen3.8 27B at one, two and four
// rows: files written again 2.68, 2.18 and 1.88, parts of one and diffs 1.32, 1.21 and 1.11, chats
// 1.003, 1.001 and 1.001.
[[nodiscard]] inline const CopyCosts*
copy_costs_at(std::span<const CopyCosts> costs, std::uint32_t depth, std::size_t rows) noexcept {
    const CopyCosts* found = nullptr;
    for (const CopyCosts& entry : costs) {
        if (entry.rows == rows && entry.draft_tokens <= depth &&
            (found == nullptr || entry.draft_tokens > found->draft_tokens)) {
            found = &entry;
        }
    }
    return found;
}

[[nodiscard]] inline float copy_window_cost(std::span<const CopyCosts> costs, std::uint32_t depth,
                                            std::size_t rows) noexcept {
    if (const CopyCosts* found = copy_costs_at(costs, depth, rows)) { return found->tokens; }
    const auto n = static_cast<float>(rows);
    return std::max(1.5F, n * n / 2.0F);
}

} // namespace ninferno::models::qwen3_5::detail
