#include "models/qwen3_5/frontend/copy_hints.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninferno::models::qwen3_5::frontend {
namespace {

constexpr std::size_t kShortestListing = 3;

struct NumberedLine {
    std::uint64_t number = 0;
    std::string_view separator;
    std::string_view rest;
};

std::optional<NumberedLine> numbered_line(std::string_view line) {
    std::size_t at = std::min(line.find_first_not_of(' '), line.size());
    NumberedLine out;
    const std::size_t digits = at;
    for (; at < line.size() && line[at] >= '0' && line[at] <= '9'; ++at) {
        out.number = out.number * 10 + static_cast<std::uint64_t>(line[at] - '0');
    }
    if (at == digits || at - digits > 9) { return std::nullopt; }
    for (const std::string_view separator : {"\t", "\u2192", "|", ":"}) {
        if (line.substr(at).starts_with(separator)) {
            out.separator = separator;
            out.rest      = line.substr(at + separator.size());
            return out;
        }
    }
    return std::nullopt;
}

} // namespace

std::vector<std::string> numberless_listings(std::string_view text) {
    std::vector<std::string> out;
    std::vector<std::string_view> lines;
    NumberedLine last;
    const auto close = [&] {
        if (lines.size() >= kShortestListing) {
            // "12: text" and "12| text": the space belongs to the number.
            const bool spaced = (last.separator == "|" || last.separator == ":") &&
                                std::ranges::all_of(lines, [](std::string_view line) {
                                    return line.empty() || line.starts_with(' ');
                                });
            std::string& listing = out.emplace_back();
            for (const std::string_view line : lines) {
                listing += spaced && !line.empty() ? line.substr(1) : line;
                listing += '\n';
            }
        }
        lines.clear();
    };
    for (std::size_t begin = 0; begin < text.size();) {
        const std::size_t end = std::min(text.find('\n', begin), text.size());
        const auto line       = numbered_line(text.substr(begin, end - begin));
        begin                 = end + 1;
        if (!line || (!lines.empty() &&
                      (line->number != last.number + 1 || line->separator != last.separator))) {
            close();
        }
        if (line) {
            lines.push_back(line->rest);
            last = *line;
        }
    }
    close();
    return out;
}

std::optional<std::array<TokenId, 10>> digit_tokens(const text::TokenCodec& tokenizer) {
    const std::vector<int> ids = tokenizer.encode("0123456789");
    std::array<TokenId, 10> out{};
    if (ids.size() != out.size()) { return std::nullopt; }
    std::ranges::copy(ids, out.begin());
    return out;
}

std::vector<TokenId> listing_tokens(const text::TokenCodec& tokenizer, std::string_view text,
                                    text::EncodedRuns* kept) {
    std::vector<TokenId> out;
    for (const std::string& listing : numberless_listings(text)) {
        const std::vector<int> ids = tokenizer.encode(listing, {.kept = kept});
        out.insert(out.end(), ids.begin(), ids.end());
        out.push_back(-1);
    }
    return out;
}

} // namespace ninferno::models::qwen3_5::frontend
