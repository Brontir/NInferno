#pragma once

// Which activations a prompt's calls give an NVFP4 matrix whose publisher marked it for 16 bits
// (ModelOpt's W4A16, recorded A16Only).
//
// The mark says what the publisher validated, not what eight bits cost. Where that cost has been
// measured, --activations fast goes by the measurement: a prompt takes int8 activations if the
// accuracy it loses is worth less than the time it saves. Without a measurement the mark stands.
// Only a prompt's calls read this. The rounds keep the recorded policy, and --activations exact
// keeps 16 bits everywhere.

#include "core/format_facts.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string_view>

namespace ninferno::models {

// One board's measurement of a family's marked matrices, everything else of the prompt as it is
// served: the mean KL divergence of a prompt's calls from --activations exact with them on 16-bit
// and on the short activations of their kernels (int8; experts of NVFP4, two FP4 terms, decision
// 421), and the share of a prompt's time the short ones save.
struct PromptInt8Measurement {
    std::string_view source_model_type; // the checkpoint's text model_type
    QType format;
    std::string_view board;
    double kld_16;
    double kld_8;
    double time_saved;
};

inline constexpr PromptInt8Measurement kPromptInt8Measurements[] = {
    // Muse Glimmer 1.5 30B NVFP4 (decision 297).
    {"muse_glimmer_text", QType::NVFP4, "RTX 4090", 0.00103, 0.00123, 0.17},
    {"muse_glimmer_text", QType::NVFP4, "RTX 5090", 0.01684, 0.01724, 0.29},
    // Inkling 2 Mini NVFP4, the experts (decision 421).
    {"inkling2_text", QType::NVFP4, "RTX 5090", 0.00284, 0.00303, 0.20},
    // Nemotron 3.5 Lightning 30B NVFP4, the experts (decision 421).
    {"nemotron_h", QType::NVFP4, "RTX 5090", 0.00253, 0.00269, 0.13},
};

// A unit of KL divergence in shares of a request's time, as the configuration choice weighs the
// two (product/choice/choice_constants.h, kAccuracyWeight).
inline constexpr double kPromptKldWeight = 25.0;

[[nodiscard]] constexpr bool prompt_int8_pays(const PromptInt8Measurement& m) noexcept {
    return kPromptKldWeight * (m.kld_8 - m.kld_16) < m.time_saved;
}

enum class PromptInt8 : std::uint8_t { Unmeasured, Refused, Taken };

// The rule: every board that measured the family has to agree.
[[nodiscard]] constexpr PromptInt8 prompt_int8_rule(std::string_view source_model_type,
                                                    QType format) noexcept {
    const auto of = [&](const PromptInt8Measurement& m) {
        return m.source_model_type == source_model_type && m.format == format;
    };
    const auto first = std::begin(kPromptInt8Measurements),
               last  = std::end(kPromptInt8Measurements);
    if (std::none_of(first, last, of)) { return PromptInt8::Unmeasured; }
    return std::all_of(first, last, [&](const auto& m) { return !of(m) || prompt_int8_pays(m); })
               ? PromptInt8::Taken
               : PromptInt8::Refused;
}

} // namespace ninferno::models
