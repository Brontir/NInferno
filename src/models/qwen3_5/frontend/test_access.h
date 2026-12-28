#pragma once

#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"

namespace ninferno::models::qwen3_5 {

class FrontendTestAccess {
public:
    [[nodiscard]] static const PreparedPromptData& inspect(const PreparedPrompt& prompt);
    [[nodiscard]] static PreparedPrompt make(PreparedPromptData data);
    // What the frontend keeps of the prompts it encoded (text::EncodedRuns).
    [[nodiscard]] static std::size_t kept_bytes(const Frontend& frontend);
};

} // namespace ninferno::models::qwen3_5
