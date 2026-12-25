#pragma once

// Copy rounds' proposal (SpeculativeOptions::ngram_draft_tokens), host-only so CPU tests check it.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>

namespace ninferno::models::qwen3_5::detail {

// The tokens that followed an earlier occurrence of a history's last `match` tokens.
struct CopyProposal {
    std::size_t tokens = 0;
    std::size_t match  = 0;
};

// A copy proposal (SpeculativeOptions::ngram_draft_tokens): what followed the most recent earlier
// occurrence of the longest suffix of `history` that recurs, at least `min_match` and at most
// kLongestCopyMatch tokens long; at most `limit` of its tokens, written to `out`. One pass from the
// end: a candidate must end in the history's last token.
inline constexpr std::size_t kLongestCopyMatch = 32;

inline CopyProposal copy_proposal(std::span<const std::int32_t> history, std::size_t min_match,
                                  std::size_t limit, std::int32_t* out) {
    const std::size_t size = history.size();
    if (limit == 0 || min_match == 0 || size <= min_match) { return {}; }
    const std::int32_t* h   = history.data();
    const std::int32_t last = h[size - 1];
    std::size_t best        = 0;
    std::size_t best_end    = 0;
    // `end`: the last token of a candidate occurrence, before the suffix itself.
    for (std::size_t end = size - 1; end-- > min_match - 1;) {
        if (h[end] != last) { continue; }
        std::size_t n = 1;
        while (n < kLongestCopyMatch && n <= end && h[end - n] == h[size - 1 - n]) { ++n; }
        if (n >= min_match && n > best) {
            best     = n;
            best_end = end;
            if (n == kLongestCopyMatch) { break; }
        }
    }
    if (best == 0) { return {}; }
    const std::size_t from = best_end + 1;
    const std::size_t take = std::min(limit, size - from);
    std::copy_n(h + from, take, out);
    return {.tokens = take, .match = best};
}

// Whether a launch of `rows` rows takes the copy window, whose copies promise `gain` tokens in all
// past the drafts of the launch's own window (copy_tokens at both widths). Every row verifies at
// that window's width, so the round is dearer for each: by 4 to 15 % of the own window's at one
// request (a mixture of experts' by 44 to 61 %), by some 30 % at two and 50 % at four, of rounds
// that bring about four tokens a row. One row's copy has to promise a token and a half: over the
// prices of eleven pairs of a board and a model that loses 1.9 % at most against each one's own
// best threshold, one token 3.9 %. Several rows have to promise rows^2 / 2: a file written again
// beside three chats does not take the window, two of them beside two chats do. Tokens a second
// against the drafter alone, launches drawn from the rounds of Qwen3.8 27B at one, two and four
// rows: files written again 2.68, 2.18 and 1.88, parts of one and diffs 1.32, 1.21 and 1.11, chats
// 1.003, 1.001 and 1.001.
[[nodiscard]] constexpr bool copy_window_pays(float gain, std::size_t rows) noexcept {
    const auto n = static_cast<float>(rows);
    return gain >= std::max(1.5F, n * n / 2.0F);
}

} // namespace ninferno::models::qwen3_5::detail
