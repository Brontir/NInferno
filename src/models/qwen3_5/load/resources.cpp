#include "models/qwen3_5/load/bindings.h"
#include "models/qwen3_5/frontend/resources.h"

namespace ninferno::models::qwen3_5::loading {

FrontendResources bind_resources(artifact::Binder& binder, const Config& config, bool tokenizer) {
    const auto resource = [&](std::string_view component, std::string_view role) {
        const auto bytes = binder.host_object(binder.resource(component, role));
        return std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    FrontendResources out;
    out.tokenizer_json         = resource("text", "tokenizer.json");
    out.tokenizer_config_json  = resource("text", "tokenizer_config.json");
    out.chat_template_jinja    = resource("text", "chat_template.jinja");
    out.generation_config_json = resource("text", "generation_config.json");
    if (config.vision) {
        out.preprocessor_config_json       = resource("vision", "preprocessor_config.json");
        out.video_preprocessor_config_json = resource("vision", "video_preprocessor_config.json");
    }
    if (tokenizer || !parse_resources_without_tokenizer(out, config)) {
        parse_resources(out, config);
    }
    out.suppressed_tokens = suppressed_tokens(out.generation_config_json,
                                              static_cast<std::int32_t>(out.public_token_count));
    return out;
}

} // namespace ninferno::models::qwen3_5::loading
