#include "convert/mtp_sidecar.h"

#include "convert/gguf_headers.h"
#include "convert/safetensors.h"

#include <cstdlib>
#include <exception>
#include <utility>

namespace ninferno::convert {
namespace {

std::string text_of(const nlohmann::json& metadata, const std::string& key) {
    const auto it = metadata.find(key);
    return it != metadata.end() && it->is_string() ? it->get<std::string>() : std::string();
}

std::int64_t number_of(const nlohmann::json& metadata, const std::string& key) {
    const auto it = metadata.find(key);
    return it != metadata.end() && it->is_number_integer() ? it->get<std::int64_t>() : -1;
}

} // namespace

bool converts_mtp_block(std::string_view architecture) {
    return architecture == "qwen35" || architecture == "qwen35moe" || architecture == "qwen4exp";
}

std::string mtp_sidecar_mismatch(const nlohmann::json& model, const nlohmann::json& sidecar) {
    const std::string arch = text_of(model, "general.architecture");
    const auto trunk       = number_of(model, arch + ".block_count");
    const auto nextn       = number_of(sidecar, arch + ".nextn_predict_layers");
    if (arch.empty() || text_of(sidecar, "general.architecture") != arch) {
        return "another architecture";
    }
    if (number_of(model, arch + ".nextn_predict_layers") > 0) {
        return "the model has its own MTP block";
    }
    if (nextn <= 0) { return "no MTP block"; }
    if (trunk <= 0 || number_of(sidecar, arch + ".block_count") != trunk + nextn) {
        return "not after the model's " + std::to_string(trunk) + " trunk blocks";
    }
    if (number_of(sidecar, arch + ".embedding_length") !=
        number_of(model, arch + ".embedding_length")) {
        return "another width";
    }
    return {};
}

bool mtp_block_tensor(const std::string& name, std::int64_t trunk) {
    return name.starts_with("blk.") && std::strtoll(name.c_str() + 4, nullptr, 10) >= trunk;
}

void join_mtp_metadata(GgufFile& model, const GgufFile& sidecar) {
    const std::string arch = text_of(model.metadata, "general.architecture");
    const auto trunk       = number_of(model.metadata, arch + ".block_count");
    const auto nextn       = number_of(sidecar.metadata, arch + ".nextn_predict_layers");
    // A per-block array the model's file gives for its trunk gains the sidecar's entries for the
    // MTP block (Qwen3.8-Flash-Next's attention.compress_ratios: 48 there, 49 here). The trunk's
    // own entries stay: a sidecar may hold placeholders for the blocks it does not carry
    // (Nemotron-H's zero head_count_kv / feed_forward_length, which would make every trunk layer
    // a Mamba layer).
    for (const auto& [key, value] : sidecar.metadata.items()) {
        const auto* own = model.find(key);
        if (value.is_array() && value.size() == static_cast<std::size_t>(trunk + nextn) && own &&
            own->is_array() && own->size() == static_cast<std::size_t>(trunk)) {
            auto joined = *own;
            for (std::size_t i = static_cast<std::size_t>(trunk); i < value.size(); ++i) {
                joined.push_back(value[i]);
            }
            model.metadata[key] = std::move(joined);
        }
    }
    const std::string layers              = arch + ".nextn_predict_layers";
    model.metadata[arch + ".block_count"] = trunk + nextn;
    model.metadata[layers]                = nextn;
    if (const auto it = sidecar.types.find(layers); it != sidecar.types.end()) {
        model.types[layers] = it->second;
    }
}

std::string join_mtp_sidecar(GgufFile& model, const GgufFile& sidecar) {
    if (auto why = mtp_sidecar_mismatch(model.metadata, sidecar.metadata); !why.empty()) {
        return why;
    }
    const auto trunk =
        number_of(model.metadata, text_of(model.metadata, "general.architecture") + ".block_count");
    for (const GgufTensor& tensor : sidecar.tensors) {
        if (!mtp_block_tensor(tensor.name, trunk)) { continue; }
        model.tensors.push_back(tensor);
        model.joined_bytes += tensor.bytes;
    }
    join_mtp_metadata(model, sidecar);
    return {};
}

GgufFile read_model_header(const std::filesystem::path& file, GgufArrays arrays) {
    GgufFile out = read_gguf_model_header(file, arrays);
    if (!converts_mtp_block(text_of(out.metadata, "general.architecture"))) { return out; }
    const auto sidecar = gguf_mtp_sidecar(file);
    if (!sidecar) { return out; }
    try {
        (void)join_mtp_sidecar(out, read_gguf_header(*sidecar, GgufArrays::Short));
    } catch (const std::exception&) {} // the conversion leaves out one that does not read, too
    return out;
}

} // namespace ninferno::convert
