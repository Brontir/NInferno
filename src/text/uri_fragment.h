#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>

namespace ninferno::text {

// The text a URI fragment stands for (without its '#'): a reference in a JSON Schema is a URI,
// which percent-encodes what a URI cannot hold. Pydantic names a generic's definition "Id<string>"
// and refers to it as "#/$defs/Id%3Cstring%3E". Nothing for a '%' without two hex digits.
[[nodiscard]] inline std::optional<std::string> decode_uri_fragment(std::string_view text) {
    const auto digit = [](char byte) {
        if (byte >= '0' && byte <= '9') { return byte - '0'; }
        if (byte >= 'A' && byte <= 'F') { return byte - 'A' + 10; }
        if (byte >= 'a' && byte <= 'f') { return byte - 'a' + 10; }
        return -1;
    };
    std::string decoded;
    for (std::size_t at = 0; at < text.size(); ++at) {
        if (text[at] != '%') {
            decoded.push_back(text[at]);
            continue;
        }
        if (text.size() - at < 3) { return std::nullopt; }
        const int high = digit(text[at + 1]);
        const int low  = digit(text[at + 2]);
        if (high < 0 || low < 0) { return std::nullopt; }
        decoded.push_back(static_cast<char>(high * 16 + low));
        at += 2;
    }
    return decoded;
}

} // namespace ninferno::text
