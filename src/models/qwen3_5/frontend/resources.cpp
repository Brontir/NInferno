#include "models/qwen3_5/frontend/resources.h"

#include "artifact/schema.h"
#include "text/kept_build.h"
#include "text/tokenizer_ids.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>

namespace ninferno::models::qwen3_5 {
namespace {

// The load's tokenizer, shared with what a start built before it (#839): about 0.3 s each on a
// 12.8 MB tokenizer.json.
std::shared_ptr<const frontend::Tokenizer>
shared_tokenizer(const frontend::TokenizerResources& files) {
    static text::KeptBuild<frontend::Tokenizer> kept;
    return kept.of(files.tokenizer_json, files.tokenizer_config_json, files.generation_config_json,
                   [&] { return std::make_shared<const frontend::Tokenizer>(files); });
}

} // namespace

std::vector<TokenId> suppressed_tokens(std::string_view generation_config_json,
                                       std::int32_t public_tokens) {
    std::vector<TokenId> out;
    const auto config = nlohmann::json::parse(generation_config_json, nullptr, false);
    auto listed =
        config.is_object() ? config.value("suppress_tokens", nlohmann::json()) : nlohmann::json();
    if (const char* also = std::getenv("NINFERNO_DEBUG_SUPPRESS_TOKENS"); also != nullptr) {
        listed = nlohmann::json::parse(also, nullptr, false);
    }
    if (!listed.is_array()) { return out; }
    for (const auto& id : listed) {
        if (!id.is_number_integer()) { continue; }
        const auto token = id.get<std::int64_t>();
        if (token >= 0 && token < public_tokens &&
            std::find(out.begin(), out.end(), token) == out.end()) {
            out.push_back(static_cast<TokenId>(token));
        }
    }
    return out;
}

void attach_qwen3_5_tokenizer(FrontendResources& resources) {
    resources.tokenizer = shared_tokenizer(
        frontend::TokenizerResources{resources.tokenizer_json, resources.tokenizer_config_json,
                                     resources.generation_config_json});
    resources.public_token_count = static_cast<std::uint32_t>(resources.tokenizer->vocab_size());
}

namespace {

// What parse_resources checks beside the tokenizer, which has `ids` public ids.
void check_resources(const FrontendResources& resources, const Config& config, std::size_t ids) {
    if (config.vision) {
        for (const auto bytes :
             {resources.preprocessor_config_json, resources.video_preprocessor_config_json}) {
            const auto value = artifact::parse_json(bytes, "Vision processor");
            if (!value.is_object() || !value.contains("patch_size") ||
                !value.contains("temporal_patch_size") || !value.contains("merge_size")) {
                throw artifact::ArtifactError("Vision processor is missing patch geometry");
            }
            if (artifact::require_u64(value.at("patch_size"), "patch_size", true) !=
                    config.vision->patch_size ||
                artifact::require_u64(value.at("temporal_patch_size"), "temporal_patch_size",
                                      true) != config.vision->temporal_patch_size ||
                artifact::require_u64(value.at("merge_size"), "merge_size", true) !=
                    config.vision->spatial_merge_size) {
                throw artifact::ArtifactError(
                    "Vision processor geometry differs from component config");
            }
        }
    }
    if (config.draft && config.draft->dflash2 && config.draft->dflash2->selector_top_k > ids) {
        throw artifact::ArtifactError("DFlash2 selector_top_k exceeds public token domain");
    }
}

} // namespace

void parse_resources(FrontendResources& resources, const Config& config) {
    attach_qwen3_5_tokenizer(resources);
    const auto count = resources.tokenizer->vocab_size();
    if (!count || count > config.text.vocab_size ||
        !resources.tokenizer->has_exact_token_domain(count)) {
        throw artifact::ArtifactError(
            "tokenizer must expose a contiguous public domain within embedding rows");
    }
    resources.public_token_count = static_cast<std::uint32_t>(count);
    for (const auto token : resources.tokenizer->default_stop_token_ids()) {
        if (!resources.tokenizer->is_valid_token(token)) {
            throw artifact::ArtifactError("stop token is outside the public token domain");
        }
    }
    check_resources(resources, config, count);
}

bool parse_resources_without_tokenizer(FrontendResources& resources, const Config& config) {
    const auto ids =
        text::tokenizer_id_count(resources.tokenizer_json, resources.tokenizer_config_json);
    if (!ids || *ids > config.text.vocab_size) { return false; }
    check_resources(resources, config, *ids);
    resources.public_token_count = *ids;
    return true;
}

} // namespace ninferno::models::qwen3_5
