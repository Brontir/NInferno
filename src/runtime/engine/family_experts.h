#pragma once

// The routed experts of a family's MoE layers and how many each token selects (0: dense), from the
// family's own config: one function a family, which the start (FamilyLoad) and the test that holds
// them to the dry run's facts (plan_facts: the widest automatic chunk, the decode-round price)
// both read.

#include "models/dense/config.h"
#include "models/gemma4/config.h"
#include "models/inkling2/config.h"
#include "models/nemotron_h/config.h"
#include "models/qwen3_5/config.h"

#include <cstdint>
#include <variant>

namespace ninferno::runtime {

struct ExpertFacts {
    std::uint32_t routed    = 0;
    std::uint32_t per_token = 0;

    friend bool operator==(const ExpertFacts&, const ExpertFacts&) = default;
};

[[nodiscard]] inline ExpertFacts expert_facts(const models::qwen3_5::Config& c) {
    if (const auto* moe = std::get_if<models::qwen3_5::MoeConfig>(&c.text.ffn)) {
        return {moe->num_experts, moe->num_experts_per_tok};
    }
    return {};
}

[[nodiscard]] inline ExpertFacts expert_facts(const models::dense::Config& c) {
    if (!c.moe) { return {}; }
    return {static_cast<std::uint32_t>(c.moe->experts),
            static_cast<std::uint32_t>(c.moe->op.top_k)};
}

[[nodiscard]] inline ExpertFacts expert_facts(const models::gemma4::Config& c) {
    if (c.experts <= 0) { return {}; }
    return {static_cast<std::uint32_t>(c.experts), static_cast<std::uint32_t>(c.experts_per_token)};
}

[[nodiscard]] inline ExpertFacts expert_facts(const models::nemotron_h::Config& c) {
    if (c.moe.experts <= 0) { return {}; }
    return {static_cast<std::uint32_t>(c.moe.experts), static_cast<std::uint32_t>(c.moe.op.top_k)};
}

[[nodiscard]] inline ExpertFacts expert_facts(const models::inkling2::Config& c) {
    if (c.experts <= 0) { return {}; }
    return {static_cast<std::uint32_t>(c.experts), static_cast<std::uint32_t>(c.experts_per_tok)};
}

} // namespace ninferno::runtime
