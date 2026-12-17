#include "models/qwen3_5/qwen4_weights.h"

#include <stdexcept>
#include <string>

namespace ninferno::models::qwen3_5 {
namespace {

using Find = std::function<WeightId(const std::string&)>;
using Has  = std::function<bool(const std::string&)>;

// A sublayer's down holds its inject rows, or they are stored apart (Qwen3.8-Flash-Next).
HcMixerWeights mixer(const Find& find, const Has& has, const std::string& p, bool head) {
    if (head) { return {find(p + "norm"), find(p + "down"), find(p + "up"), std::nullopt}; }
    if (!has(p + "inject")) {
        return {find(p + "norm"), find(p + "down_inject"), find(p + "up"), std::nullopt};
    }
    return {find(p + "norm"), find(p + "down"), find(p + "up"), find(p + "inject")};
}

Qwen4BlockWeights block(const Find& find, const Has& has, const std::string& p, bool attends,
                        bool ple, std::uint32_t experts) {
    Qwen4BlockWeights out;
    out.hc_attention = mixer(find, has, p + "hc_attention/", false);
    out.hc_ffn       = mixer(find, has, p + "hc_ffn/", false);
    if (attends) {
        const auto a = p + "attention/";
        out.mixer    = AttentionWeights{
            find(a + "query"),      find(a + "key"),      find(a + "gate"),  find(a + "value"),
            find(a + "query_norm"), find(a + "key_norm"), find(a + "output")};
        const auto i = p + "indexer/";
        out.indexer  = IndexerWeights{find(i + "query"), find(i + "key"), find(i + "query_norm"),
                                     find(i + "key_norm")};
    } else {
        const auto g = p + "gdn/";
        out.mixer =
            GdnWeights{find(g + "query"), find(g + "key"),          find(g + "value"),
                       find(g + "z"),     find(g + "a_projection"), find(g + "b_projection"),
                       find(g + "a_log"), find(g + "dt_bias"),      find(g + "convolution"),
                       find(g + "norm"),  find(g + "output")};
    }
    if (ple) {
        const auto e = p + "ple/";
        out.ple =
            PleWeights{find(e + "key"),        find(e + "value"),     find(e + "norm_key"),
                       find(e + "norm_query"), find(e + "norm_conv"), find(e + "convolution")};
    }
    const auto m         = p + "moe/";
    out.moe.router       = find(m + "router");
    out.moe.shared_score = find(m + "shared_score");
    for (std::uint32_t e = 0; e < experts; ++e) {
        const auto x = m + "experts/" + std::to_string(e) + "/";
        out.moe.experts.push_back({find(x + "gate"), find(x + "up"), find(x + "down")});
    }
    out.moe.shared = {find(m + "shared/gate"), find(m + "shared/up"), find(m + "shared/down")};
    return out;
}

} // namespace

Qwen4Weights bind_qwen4_weights(const TextConfig& config, bool mtp, const Find& find,
                                const Has& has) {
    if (!config.qwen4) { throw std::invalid_argument("bind_qwen4_weights: not a Qwen4 config"); }
    const auto* moe = std::get_if<MoeConfig>(&config.ffn);
    if (moe == nullptr) { throw std::invalid_argument("bind_qwen4_weights: Qwen4 is an MoE"); }
    const Qwen4TextConfig& q = *config.qwen4;
    Qwen4Weights out;
    out.text.token_embedding = find("text/token_embedding");
    out.text.output_head     = find("text/output_head");
    out.text.hc_head         = mixer(find, has, "text/hc_head/", true);
    if (q.ple) {
        out.text.ple_table = find("text/ple_table");
        // an FP8 table's scale only
        if (has("text/ple_table_scale")) {
            out.text.ple_table_scale = find("text/ple_table_scale");
        }
    }
    for (std::uint32_t i = 0; i < config.num_hidden_layers; ++i) {
        out.text.layers.push_back(block(find, has, "text/layers/" + std::to_string(i) + "/",
                                        config.layer_types[i] == MixerKind::FullAttention,
                                        q.ple && q.ple->layer == i, moe->num_experts));
    }
    if (mtp) {
        if (q.mtp_layers != 1) {
            throw std::invalid_argument("bind_qwen4_weights: the MTP component needs one block");
        }
        out.mtp = Qwen4MtpWeights{find("mtp/input_projection"), find("mtp/embedding_norm"),
                                  find("mtp/hidden_norm"), mixer(find, has, "mtp/hc_head/", true),
                                  block(find, has, "mtp/layers/0/", true, false, moe->num_experts)};
    }
    return out;
}

} // namespace ninferno::models::qwen3_5
