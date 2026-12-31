#pragma once

#include "spec/engine_support.h"

#include <array>
#include <string_view>

namespace ninferno::spec {

// The part of a chat's tokens that is thinking, where the chat thinks: the weight of the corpus's
// thinking section in a start's choices (section_weight, DECISIONS 346). Measured by
// tools/bench/thinking_share.py: 48 questions as a chat client sends them, no limit on the answer,
// the model's own sampling. A model nobody measured has the share of the nearest one measured whose
// template thinks as its own does: `own` false, and `measured_on` says whose.
struct ThinkingShare {
    std::string_view model_type;
    double share = 0;
    std::string_view measured_on;
    bool own = true;
};

inline constexpr std::array kThinkingShares{
    ThinkingShare{"qwen3_5_text", 0.65, "Qwen3.5 4B and 9B, Qwen3.8 27B"}, // 0.68, 0.65, 0.62
    ThinkingShare{"qwen3_5_moe_text", 0.69, "Qwen3.6 35B"},
    ThinkingShare{"qwen4_moe_text", 0.62, "Qwen4 35B"},
    ThinkingShare{"nemotron_h", 0.65, "Nemotron 3.5 30B"},
    ThinkingShare{"nemochonk", 0.65, "Nemotron 3.5 30B", false},
    ThinkingShare{"moe_decoder", 0.37, "gpt-oss 20B"},
    ThinkingShare{"dense_decoder", 0.65, "Muse Glimmer 1.5 30B"},
    // Its template thinks only where a chat asks for it, a start where --chat-template does.
    ThinkingShare{"gemma4_text", 0.52, "Gemma 4 12B and 26B"}, // 0.50, 0.53
    ThinkingShare{"inkling2_text", 0.65, "Qwen3.5 4B and 9B, Qwen3.8 27B", false},
};

// The share of `model_type`; of the first model `engine` runs where the type is not known ("").
[[nodiscard]] constexpr const ThinkingShare* thinking_share_of(std::string_view model_type,
                                                               std::string_view engine) noexcept {
    for (const ThinkingShare& s : kThinkingShares) {
        if (model_type.empty() ? engine_family_of(s.model_type) == engine
                               : s.model_type == model_type) {
            return &s;
        }
    }
    return nullptr;
}

} // namespace ninferno::spec
