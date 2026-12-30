#pragma once

#include "models/qwen3_5/config.h"
#include "models/qwen3_5/frontend/tokenizer.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace ninferno::models::qwen3_5 {

// Byte views borrow the model's Host backing. Tokenizer owns its decoded vocabulary and tables;
// loading and request preparation share this one immutable interpretation.
struct FrontendResources {
    std::string_view tokenizer_json;
    std::string_view tokenizer_config_json;
    std::string_view chat_template_jinja;
    std::string_view generation_config_json;
    std::string_view preprocessor_config_json;
    std::string_view video_preprocessor_config_json;
    std::shared_ptr<const text::TokenCodec> tokenizer;
    std::uint32_t public_token_count = 0;
    // The public tokens the model may never generate (suppressed_tokens below).
    std::vector<TokenId> suppressed_tokens;
};

// generation_config.json's suppress_tokens: the ids the model may never generate, those within the
// public tokens. Google's Gemma 4 12B names its two audio markers, which it writes into answers
// otherwise (#2279).
[[nodiscard]] std::vector<TokenId> suppressed_tokens(std::string_view generation_config_json,
                                                     std::int32_t public_tokens);

// The Qwen 3.5 family's tokenizer over the resources' tokenizer files: sets resources.tokenizer
// and resources.public_token_count (its whole vocabulary). parse_resources calls it, then checks
// the vocabulary against the model; the chat-template parity test calls it alone. The last one
// built is shared by a call over the same file bytes (#839: the plan's count, then the load).
void attach_qwen3_5_tokenizer(FrontendResources& resources);

void parse_resources(FrontendResources& resources, const Config& config);
// parse_resources without the tokenizer, for a load that reads its weights before it needs one:
// sets public_token_count from the files' ids (text/tokenizer_ids.h) and checks the rest. false,
// and nothing set, where the files do not tell: the tokenizer has to.
[[nodiscard]] bool parse_resources_without_tokenizer(FrontendResources& resources,
                                                     const Config& config);

} // namespace ninferno::models::qwen3_5
