#pragma once

#include <cstdint>

namespace ninferno::runtime {

// What a model's own frontend says of the prompts a start gets, read before the weights
// (prompt_tail.h).
struct PromptShape {
    // The whole-model calls a prefill runs after a prompt's own chunks.
    std::uint32_t tail_calls = 0;
    // Whether a chat that does not say so thinks (PromptSummary::thinking of a prompt without
    // enable_thinking): Qwen's templates and gpt-oss's do, Gemma 4's does not.
    bool thinks = true;
};

} // namespace ninferno::runtime
