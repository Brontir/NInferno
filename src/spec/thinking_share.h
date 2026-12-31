#pragma once

#include <array>
#include <string_view>

namespace ninferno::spec {

// The part of a chat's tokens that is thinking, where the model thinks unless it is told not to:
// the weight of the corpus's thinking section in a start's choices (section_weight, DECISIONS 346).
// Measured by tools/bench/thinking_share.py: 48 questions as a chat client sends them, no limit on
// the answer, the model's own sampling. A family nobody measured has the share of the nearest
// measured one, and `measured_on` says whose.
struct ThinkingShare {
    std::string_view engine; // the registry's engine family (engine_family_of)
    double share = 0;
    std::string_view measured_on;
    bool own = true; // measured on the family itself
};

inline constexpr std::array kThinkingShares{
    ThinkingShare{"qwen3_5", 0.65, "Qwen3.5 9B"},
};

[[nodiscard]] constexpr const ThinkingShare* thinking_share_of(std::string_view engine) noexcept {
    for (const ThinkingShare& s : kThinkingShares) {
        if (s.engine == engine) { return &s; }
    }
    return nullptr;
}

} // namespace ninferno::spec
