#include "runtime/engine/hf_text_frontend.h"

#include "artifact/binder.h"
#include "artifact/reader.h"
#include "models/qwen3_5/frontend/resources.h"
#include "text/tokenizer_ids.h"

#include <limits>
#include <stdexcept>
#include <utility>

namespace ninferno::runtime {
namespace {

// The HF tokenizer over `files`, its public vocabulary checked to be a contiguous domain within
// `embedding_rows` (resources.public_token_count): what a start's frontend and the plan's count
// both read. `family` names the model in the error.
models::qwen3_5::FrontendResources
hf_text_resources(const HfTextFiles& files, std::size_t embedding_rows, std::string_view family) {
    models::qwen3_5::FrontendResources resources{
        .tokenizer_json         = files.tokenizer_json,
        .tokenizer_config_json  = files.tokenizer_config_json,
        .chat_template_jinja    = files.chat_template_jinja,
        .generation_config_json = files.generation_config_json,
    };
    models::qwen3_5::attach_hf_text_tokenizer(resources);
    const std::size_t vocabulary = resources.public_token_count;
    if (vocabulary == 0 || vocabulary > embedding_rows ||
        !resources.tokenizer->has_exact_token_domain(vocabulary)) {
        throw std::invalid_argument(std::string(family) +
                                    " tokenizer must expose a contiguous public domain within the "
                                    "embedding rows");
    }
    return resources;
}

} // namespace

void refuse_qwen_only_options(const EngineOptions& options, std::string_view family) {
    if (options.rope_yarn_factor != 1.0F) {
        throw std::invalid_argument("--rope-yarn-factor is for Qwen 3.5/3.6 models; " +
                                    std::string(family) + " keeps its checkpoint's RoPE");
    }
    if (options.activations == ActivationMode::Int8) {
        throw std::invalid_argument("--activations int8 is for Qwen 3.5/3.6 models; " +
                                    std::string(family) + " runs fast or exact");
    }
    // Only the Qwen Gated DeltaNet state has a narrower storage; Nemotron-H keeps its Mamba2
    // state in FP32 and the attention-only families have none.
    if (options.recurrent_state != RecurrentStateStorage::FP32) {
        throw std::invalid_argument("--state-dtype bf16|f16 is for the Qwen 3.5/3.6/3.8 Gated "
                                    "DeltaNet state; " +
                                    std::string(family) + " keeps no such state: drop it");
    }
}

void refuse_expert_offload(const EngineOptions& options, std::string_view family) {
    // Expert offload binds the routed experts in mapped host memory where a family's loader does
    // (Qwen4: models/qwen3_5/load/qwen4.cpp); another family would load them into the Device the
    // plan left to the cache.
    if (options.expert_offload != ExpertOffload::Off) {
        throw std::invalid_argument(
            "--expert-offload is for the Qwen 3.5/3.6/3.8 MoE, Qwen4 and Gemma 4 MoE models; " +
            std::string(family) + " keeps its experts in device memory: drop it");
    }
}

HfTextFiles read_hf_text_files(const std::filesystem::path& artifact) {
    const artifact::Reader reader(artifact);
    return read_hf_text_files(reader);
}

std::uint32_t hf_public_token_count(const artifact::Reader& reader) {
    const HfTextFiles files = read_hf_text_files(reader);
    if (const auto ids = text::tokenizer_id_count(files.tokenizer_json, {})) { return *ids; }
    // The embedding rows are the start's check (the plan's query refuses a wider count).
    return hf_text_resources(files, std::numeric_limits<std::size_t>::max(), "the artifact's")
        .public_token_count;
}

void build_hf_tokenizer(const artifact::Reader& reader) {
    (void)hf_text_resources(read_hf_text_files(reader), std::numeric_limits<std::size_t>::max(),
                            "the artifact's");
}

HfTextFiles read_hf_text_files(const artifact::Reader& reader) {
    artifact::Binder binder(reader);
    const auto resource = [&](std::string_view role) {
        const auto bytes = binder.host_object(binder.resource("text", role));
        return std::string(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    };
    HfTextFiles out;
    out.tokenizer_json         = resource("tokenizer.json");
    out.tokenizer_config_json  = resource("tokenizer_config.json");
    out.chat_template_jinja    = resource("chat_template.jinja");
    out.generation_config_json = resource("generation_config.json");
    return out;
}

std::int32_t attach_hf_text_frontend(FamilyLoad& out, const HfTextFiles& files,
                                     const EngineOptions& options, std::size_t embedding_rows,
                                     std::string_view family, bool gemma4_vision) {
    models::qwen3_5::FrontendResources resources = hf_text_resources(files, embedding_rows, family);
    const std::size_t vocabulary                 = resources.public_token_count;
    models::qwen3_5::FrontendOptions frontend_options{
        .chat_template_path = options.chat_template_path,
        .sampling           = models::qwen3_5::checkpoint_sampling(files.generation_config_json),
        .media_cache_bytes  = options.media_cache_bytes,
        .media_live_bytes   = options.media_live_bytes,
        .media_preprocess_threads = options.media_preprocess_threads};
    models::qwen3_5::apply_hf_text_options(frontend_options);
    if (gemma4_vision) {
        frontend_options.vision_enabled   = true;
        frontend_options.vision_component = true;
        frontend_options.vision_style     = models::qwen3_5::VisionStyle::Gemma4;
    }
    out.make_frontend = [resources = std::move(resources),
                         frontend_options](std::uint32_t max_context) {
        models::qwen3_5::FrontendOptions sized = frontend_options;
        sized.max_context                      = max_context;
        return models::qwen3_5::make_frontend(resources, std::move(sized));
    };
    return static_cast<std::int32_t>(vocabulary);
}

} // namespace ninferno::runtime
