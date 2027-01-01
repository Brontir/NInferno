#pragma once

// LoadSummary::prompt_activations: what a model's prompts do with the matrices its publisher marked
// for 16-bit activations, and by which measurement (models/common/prompt_activations.h).

#include "models/common/prompt_activations.h"

#include <cstdio>
#include <optional>
#include <string>

namespace ninferno::runtime {

// `family` the checkpoint's text model_type; `whose` the matrices ("the attention's").
[[nodiscard]] inline std::string prompt_activations_note(std::optional<models::PromptInt8> rule,
                                                         const std::string& family,
                                                         const std::string& whose) {
    if (!rule) { return {}; }
    if (*rule == models::PromptInt8::Unmeasured) {
        return "prompts keep the publisher's 16 bits on " + whose +
               " matrices: what fewer cost has not been measured for " +
               (family.empty() ? std::string("this family") : family);
    }
    std::string measured;
    for (const auto& m : models::kPromptInt8Measurements) {
        if (m.source_model_type != family) { continue; }
        char numbers[96];
        std::snprintf(numbers, sizeof numbers,
                      ": mean KLD from exact %.5f for %.5f, %.0f %% less time", m.kld_8, m.kld_16,
                      100 * m.time_saved);
        measured += (measured.empty() ? "" : "; ") + std::string(m.board) + numbers;
    }
    return (*rule == models::PromptInt8::Taken
                ? "prompts run " + whose +
                      " 16-bit matrices on short activations, rounds on 16 bits (--activations "
                      "exact: 16 everywhere)"
                : "prompts keep the publisher's 16 bits on " + whose +
                      " matrices: fewer cost more accuracy than their time is worth") +
           " | measured on " + family + ": " + measured;
}

} // namespace ninferno::runtime
