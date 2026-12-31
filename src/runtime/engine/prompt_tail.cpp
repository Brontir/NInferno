#include "runtime/engine/prompt_tail.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/frontend/frontend.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/load/bindings.h"
#include "models/qwen3_5/program/planning/neutral_frontier.h"
#include "runtime/engine/artifact_model_type.h"
#include "runtime/engine/hf_text_frontend.h"

#include <ninferno/types.h>

#include <algorithm>
#include <exception>
#include <iostream>
#include <set>
#include <span>
#include <string>
#include <vector>

namespace ninferno::runtime {
namespace {

// A one-message prompt of `words` words, as ninferno-serve prepares an OpenAI chat request's: its
// default automatic cache boundary after the message's last part (serve/openai_common.cpp).
struct Probe {
    // The rewrite execution frontiers as distances from the prompt's end (0 left out: a frontier
    // at the end splits nothing).
    std::set<std::uint32_t> tail;
    // A cache capture the program places off the prompt's static frontiers (on the 64-token grid
    // below the message's end, neutral_frontier.h).
    bool off_grid_capture = false;
    bool thinks           = true;
};

Probe probe(const models::qwen3_5::Frontend& frontend, int words) {
    std::string text;
    for (int i = 0; i < words; ++i) { text += i == 0 ? "word" : " word"; }
    PromptInput input;
    ChatMessage message;
    message.role = ChatRole::User;
    message.parts.push_back(MessagePart{.kind = MessagePartKind::Text, .text = std::move(text)});
    input.messages.push_back(std::move(message));
    input.context_cache.allow_engine_automatic_shared_prefixes = false;
    input.context_cache.markers.push_back(PromptCacheMarker{
        .after_message_count      = 1,
        .kind                     = PromptCacheMarkerKind::SharedStablePrefix,
        .evidence                 = SharedCandidateEvidence::DefaultAutomatic,
        .location                 = PromptCacheMarkerLocation::MessagePartBoundary,
        .after_message_part_count = 1,
    });
    const models::qwen3_5::PreparedPrompt prepared = frontend.prepare(std::move(input));
    const models::qwen3_5::PreparedPromptData& prompt =
        models::qwen3_5::PreparedPromptAccess::view(prepared);
    const auto tokens = static_cast<std::uint32_t>(prompt.token_ids.size());
    const std::span<const std::uint32_t> frontiers(prompt.identity.rewrite_execution_frontiers);
    Probe out;
    out.thinks = prepared.summary().thinking();
    for (const std::uint32_t f : frontiers) {
        if (f < tokens) { out.tail.insert(tokens - f); }
    }
    // Where the program places the captures (request_plan.cpp): a frontier that is neither a static
    // one nor the prompt's end splits the prefill.
    for (const auto& opportunity :
         models::qwen3_5::runtime_support::neutral_cache_opportunities(
             std::span<const models::qwen3_5::PreparedCacheOpportunity>(
                 prompt.context_cache.opportunities),
             tokens, frontiers)) {
        out.off_grid_capture =
            out.off_grid_capture ||
            (opportunity.frontier != tokens &&
             !std::binary_search(frontiers.begin(), frontiers.end(), opportunity.frontier));
    }
    return out;
}

PromptShape shape_of(const models::qwen3_5::Frontend& frontend, bool prefix_reuse) {
    // Two message lengths: a frontier inside the generation prompt keeps its distance from the end.
    const Probe a = probe(frontend, 300);
    const Probe b = probe(frontend, 701);
    std::vector<std::uint32_t> both;
    std::set_intersection(a.tail.begin(), a.tail.end(), b.tail.begin(), b.tail.end(),
                          std::back_inserter(both));
    // The automatic shared prefix at the last message's end (OpenAI's default automatic boundary
    // in ninferno-serve) is captured at the 64-token grid point below it, so the prompt's last
    // chunk stops there and the remainder, 17 to 80 tokens, is one more call: a weight read like
    // the tail's. At most one prompt in 64 ends on the grid; none is captured without prefix reuse.
    const bool split = prefix_reuse && (a.off_grid_capture || b.off_grid_capture);
    return {.tail_calls = static_cast<std::uint32_t>(both.size()) + (split ? 1U : 0U),
            .thinks     = a.thinks};
}

} // namespace

PromptShape prompt_shape(const std::filesystem::path& artifact,
                                const std::filesystem::path& chat_template, bool prefix_reuse) {
    const std::string type = artifact_model_type(artifact);
    if (type == "qwen3_5_text" || type == "qwen3_5_moe_text") {
        const artifact::Reader reader(artifact);
        // The config and the frontend's resources as plan_load binds them (load.cpp), without
        // the weights: binding those reaches the launch code a host program does not link
        // (ninferno-ui, #793). The binder owns the resource bytes the frontend's views read.
        const models::qwen3_5::Config config =
            models::qwen3_5::parse_config(reader.directory(), {});
        artifact::Binder binder(reader);
        const models::qwen3_5::FrontendResources resources =
            models::qwen3_5::loading::bind_resources(binder, config);
        // The text frontend the engine makes without --vision (model_instance.cpp load_qwen3_5).
        models::qwen3_5::FrontendOptions options;
        options.chat_template_path = chat_template;
        options.architecture       = config.text.architecture;
        options.vision_enabled     = false;
        options.vision_component   = reader.directory().components.contains("vision");
        options.max_context        = 4096;
        return shape_of(models::qwen3_5::make_frontend(resources, options), prefix_reuse);
    }
    return prompt_shape_of_files(read_hf_text_files(artifact), chat_template, prefix_reuse);
}

PromptShape prompt_shape_of_files(const HfTextFiles& files,
                                         const std::filesystem::path& chat_template, bool prefix_reuse) {
    models::qwen3_5::FrontendResources resources{
        .tokenizer_json         = files.tokenizer_json,
        .tokenizer_config_json  = files.tokenizer_config_json,
        .chat_template_jinja    = files.chat_template_jinja,
        .generation_config_json = files.generation_config_json,
    };
    models::qwen3_5::attach_hf_text_tokenizer(resources);
    models::qwen3_5::FrontendOptions options;
    options.chat_template_path = chat_template;
    models::qwen3_5::apply_hf_text_options(options);
    options.max_context = 4096;
    return shape_of(models::qwen3_5::make_frontend(resources, options), prefix_reuse);
}

std::optional<PromptShape> prompt_shape_or_warn(const std::filesystem::path& artifact,
                                                       const std::filesystem::path& chat_template,
                                                       bool prefix_reuse) {
    try {
        return prompt_shape(artifact, chat_template, prefix_reuse);
    } catch (const std::exception& error) {
        std::cerr << "ninferno: the prefill's tail calls of " << artifact.string()
                  << " are not counted (priced as none): " << error.what() << '\n';
        return std::nullopt;
    }
}

std::optional<PromptShape> prompt_shape_of_files_or_warn(const HfTextFiles& files,
                                                                std::string_view what,
                                                                const std::filesystem::path& chat_template,
                                                                bool prefix_reuse) {
    // No template of the files' own and none served in its place: nothing to count, and nothing
    // wrong to say (the conversion takes the base model's).
    if (files.chat_template_jinja.empty() && chat_template.empty()) { return std::nullopt; }
    try {
        return prompt_shape_of_files(files, chat_template, prefix_reuse);
    } catch (const std::exception& error) {
        std::cerr << "ninferno: the prefill's tail calls of " << what
                  << " are not counted (priced as none): " << error.what() << '\n';
        return std::nullopt;
    }
}

} // namespace ninferno::runtime
