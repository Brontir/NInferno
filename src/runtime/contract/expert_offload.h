#pragma once

// --expert-offload (EngineOptions::expert_offload): the families whose loader binds the routed
// experts in mapped host memory, by the model_type an artifact declares. One list: a start and a
// plan refuse the option by it, a model that does not fit the GPU is advised it by it, and a
// refusal names the families from it.

#include <algorithm>
#include <array>
#include <cstddef>
#include <string>
#include <string_view>

namespace ninferno::runtime {

struct ExpertOffloadFamily {
    std::string_view model_type;
    std::string_view name; // as a refusal writes it
};

inline constexpr std::array kExpertOffloadFamilies{
    ExpertOffloadFamily{"qwen4_moe_text", "Qwen4"},
    ExpertOffloadFamily{"gemma4_text", "Gemma 4 MoE"},
    ExpertOffloadFamily{"nemochonk", "Mistral 5 Nano"},
};

[[nodiscard]] constexpr bool expert_offload_family(std::string_view model_type) noexcept {
    return std::ranges::any_of(kExpertOffloadFamilies, [&](const ExpertOffloadFamily& family) {
        return family.model_type == model_type;
    });
}

// What refuses a model of those families that routes no experts: Gemma 4 has both kinds.
inline constexpr std::string_view kNoRoutedExperts =
    "--expert-offload: this model has no routed experts: drop it";

// What refuses a file whose experts' gate and up matrices have two formats
// (PlanExpertLayers::up_format): the cache moves an expert as one gate/up piece and one down.
inline constexpr std::string_view kExpertsOfTwoFormats =
    "--expert-offload: this file keeps its experts' gate and up matrices in two formats, which the "
    "expert cache does not hold yet: drop it, or take a quantization that keeps them in one";

// What refuses `model` (a model_type or an architecture), whose loader puts every weight on the
// GPU, into the memory the plan would leave to the experts' cache.
[[nodiscard]] inline std::string expert_offload_refusal(std::string_view model) {
    std::string names;
    for (std::size_t i = 0; i < kExpertOffloadFamilies.size(); ++i) {
        if (i != 0) { names += i + 1 == kExpertOffloadFamilies.size() ? " and " : ", "; }
        names += kExpertOffloadFamilies[i].name;
    }
    return "--expert-offload is for " + names + " models; this one (" + std::string(model) +
           ") runs whole on the GPU: drop it";
}

} // namespace ninferno::runtime
