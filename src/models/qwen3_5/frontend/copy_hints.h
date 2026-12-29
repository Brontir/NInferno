#pragma once

#include "ninferno/types.h"
#include "text/encoded_runs.h"
#include "text/token_codec.h"

#include <array>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::models::qwen3_5 {

// What a prompt's text says to the copies of its answer beyond its tokens (program/planning/
// copy_finder.h).
struct CopyHints {
    // The numbered listings of the prompt without their numbers, each before a -1: a text that
    // copies a file out of a listing leaves the numbers out, and the tokens at a line's start are
    // others without them.
    std::vector<TokenId> listings;
    // The tokens of the digits 0 to 9; none where a number is not written digit by digit.
    std::optional<std::array<TokenId, 10>> digits;
};

namespace frontend {

// The runs of three lines and more of `text` that begin with numbers going up by one ("  12\t",
// "12→", "12: ", "00012| "), as tools show files to a model, without the numbers.
[[nodiscard]] std::vector<std::string> numberless_listings(std::string_view text);

[[nodiscard]] std::optional<std::array<TokenId, 10>>
digit_tokens(const text::TokenCodec& tokenizer);

// The tokens of numberless_listings(text), each before a -1.
[[nodiscard]] std::vector<TokenId> listing_tokens(const text::TokenCodec& tokenizer,
                                                  std::string_view text, text::EncodedRuns* kept);

} // namespace frontend
} // namespace ninferno::models::qwen3_5
