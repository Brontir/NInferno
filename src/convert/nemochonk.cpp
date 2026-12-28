#include "convert/nemochonk.h"

#include "convert/checks.h"
#include "convert/formats.h"
#include "convert/sources.h"

#include <cmath>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ninferno::convert {
namespace {

[[noreturn]] void refuse(const std::string& what) {
    throw std::runtime_error("nemochonk: " + what);
}

std::uint64_t positive(const OJson& node, const char* key) {
    if (!node.contains(key) || !node[key].is_number_unsigned() ||
        node[key].get<std::uint64_t>() == 0) {
        refuse(std::string(key) + " must be a positive integer");
    }
    return node[key].get<std::uint64_t>();
}

double real(const OJson& node, const char* key) {
    if (!node.contains(key) || !node[key].is_number()) {
        refuse(std::string(key) + " must be a number");
    }
    return node[key].get<double>();
}

// The sublayer kinds by consolidated index, from hybrid_layer_pattern: M a GDP mixer, * an
// attention, - a dense relu2 MLP, E a MoE that follows its mixer in one shortcut block (stored
// at the mixer's index; its own index holds nothing).
OJson layer_kinds(const std::string& pattern) {
    OJson kinds = OJson::array();
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        const char c        = pattern[i];
        const bool shortcut = i + 1 < pattern.size() && pattern[i + 1] == 'E';
        switch (c) {
        case 'M':
            kinds.push_back(shortcut ? "gdp_moe" : "gdp");
            break;
        case '*':
            kinds.push_back(shortcut ? "attention_moe" : "attention");
            break;
        case '-':
            kinds.push_back("mlp");
            break;
        case 'E':
            if (i == 0 || (pattern[i - 1] != 'M' && pattern[i - 1] != '*')) {
                refuse("a MoE sublayer must follow a mixer (shortcut block)");
            }
            kinds.push_back("none");
            break;
        default:
            refuse(std::string("hybrid_layer_pattern letter ") + c + " is not implemented");
        }
    }
    return kinds;
}

class Builder {
public:
    Builder(Model& model, const Checkpoint& base) : model_(model), base_(base) {}

    void matrix(const std::string& name, const std::string& tensor, Shape shape,
                std::vector<std::string> inputs, std::string probe_leaf = {}) {
        auto factory = [tensor, shape](const Checkpoint& base, MatrixFormat format) -> SourcePtr {
            return matrix_source(base, tensor, shape, format);
        };
        add(name, shape, factory(base_, MatrixFormat::Auto), factory, std::move(inputs),
            QType::BF16, std::move(probe_leaf));
    }

    void vector(const std::string& name, const std::string& tensor, Shape shape,
                QType direct = QType::BF16) {
        auto factory = [name](const Checkpoint&, MatrixFormat) -> SourcePtr {
            throw std::runtime_error(name + ": no encoded form");
        };
        add(name, shape, tensor_source(base_, tensor, shape), factory, {}, direct, {});
    }

    // Tensors stacked by rows into one parameter (the GDP taps of q, k and v: [C, 4]).
    void stacked_vector(const std::string& name, const std::vector<std::string>& tensors,
                        const std::vector<Shape>& shapes, Shape shape) {
        std::vector<SourcePtr> parts;
        for (std::size_t i = 0; i < tensors.size(); ++i) {
            parts.push_back(tensor_source(base_, tensors[i], shapes[i]));
        }
        auto factory = [name](const Checkpoint&, MatrixFormat) -> SourcePtr {
            throw std::runtime_error(name + ": no encoded form");
        };
        add(name, shape, concat_source(std::move(parts), shape, name), factory, {}, QType::BF16,
            {});
    }

    std::size_t group(const std::vector<std::string>& names) {
        return model_.add_packing_group(names);
    }

private:
    void add(const std::string& name, Shape shape, SourcePtr source,
             std::function<SourcePtr(const Checkpoint&, MatrixFormat)> factory,
             std::vector<std::string> inputs, QType direct, std::string probe_leaf) {
        Parameter parameter;
        parameter.name           = name;
        parameter.shape          = std::move(shape);
        parameter.source         = std::move(source);
        parameter.encoded_source = std::move(factory);
        parameter.inputs         = std::move(inputs);
        parameter.direct         = direct;
        parameter.residency      = name.substr(0, name.find('/'));
        parameter.probe_leaf     = std::move(probe_leaf);
        model_.add(std::move(parameter));
    }

    Model& model_;
    const Checkpoint& base_;
};

// A wide-residual port: read (sigmoid weights of the streams), write and retention logits.
void port(Builder& b, const std::string& p, const std::string& s, bool retention) {
    b.vector(p + "/read", s + ".reader.read_logit", {3}, QType::FP32);
    b.vector(p + "/write", s + ".writer.write_logit", {3}, QType::FP32);
    if (retention) {
        b.vector(p + "/retention", s + ".writer.discount.retention_logit", {3}, QType::FP32);
    }
}

void gdp(Builder& b, const OJson& c, const std::string& p, const std::string& s) {
    const auto h  = c["hidden_size"].get<std::uint64_t>();
    const auto& g = c["gdp"];
    const auto hd = g["heads"].get<std::uint64_t>();
    const auto dk = g["key_head_dim"].get<std::uint64_t>();
    const auto dv = g["value_head_dim"].get<std::uint64_t>();
    const auto nh = g["householder"].get<std::uint64_t>();
    const auto in = p + "mixer_input";
    const auto x  = s + ".attention.";
    b.matrix(p + "gdp/query", x + "wq.weight", {hd * dk, h}, {in}, s + ".attention.wq");
    b.matrix(p + "gdp/key", x + "wk.weight", {nh * hd * dk, h}, {in}, s + ".attention.wk");
    b.matrix(p + "gdp/value", x + "wv.weight", {nh * hd * dv, h}, {in}, s + ".attention.wv");
    b.matrix(p + "gdp/beta", x + "w_beta.weight", {nh * hd, h}, {in}, s + ".attention.w_beta");
    b.matrix(p + "gdp/decay", x + "w_decay.weight", {hd, h}, {in}, s + ".attention.w_decay");
    b.matrix(p + "gdp/gate", x + "wo_gate.weight", {hd * dv, h}, {in}, s + ".attention.wo_gate");
    b.group({p + "gdp/query", p + "gdp/key", p + "gdp/value", p + "gdp/beta", p + "gdp/decay",
             p + "gdp/gate"});
    // The convolution over q, k and v as the packed projection lays them: one [C, 4] tensor.
    b.stacked_vector(p + "gdp/conv_weight",
                     {x + "q_conv1d.weight", x + "k_conv1d.weight", x + "v_conv1d.weight"},
                     {{hd * dk, 4}, {nh * hd * dk, 4}, {nh * hd * dv, 4}},
                     {hd * dk + nh * hd * dk + nh * hd * dv, 4});
    b.vector(p + "gdp/a_log", x + "decay.A_log", {hd}, QType::FP32);
    b.vector(p + "gdp/dt_bias", x + "decay.dt_bias", {hd}, QType::FP32);
    b.vector(p + "gdp/output_norm", x + "o_norm.weight", {hd * dv});
    b.matrix(p + "gdp/output", x + "wo.weight", {h, hd * dv}, {p + "gdp/gated"},
             s + ".attention.wo");
}

void attention(Builder& b, const OJson& c, const std::string& p, const std::string& s) {
    const auto h  = c["hidden_size"].get<std::uint64_t>();
    const auto d  = c["head_dim"].get<std::uint64_t>();
    const auto q  = c["num_attention_heads"].get<std::uint64_t>() * d;
    const auto kv = c["num_key_value_heads"].get<std::uint64_t>() * d;
    const auto in = p + "mixer_input";
    const auto x  = s + ".attention.";
    b.matrix(p + "attention/query", x + "wq.weight", {q, h}, {in}, s + ".attention.wq");
    b.matrix(p + "attention/key", x + "wk.weight", {kv, h}, {in}, s + ".attention.wk");
    b.matrix(p + "attention/value", x + "wv.weight", {kv, h}, {in}, s + ".attention.wv");
    b.group({p + "attention/query", p + "attention/key", p + "attention/value"});
    b.matrix(p + "attention/output", x + "wo.weight", {h, q}, {p + "attention/context"},
             s + ".attention.wo");
    // The DSA indexer (long contexts); the engine attends densely within its top-k.
    const auto& ix = c["indexer"];
    const auto ih  = ix["heads"].get<std::uint64_t>();
    const auto id  = ix["head_dim"].get<std::uint64_t>();
    const auto y   = x + "indexer.";
    b.matrix(p + "indexer/query", y + "wq_b.weight", {ih * id, h}, {in},
             s + ".attention.indexer.wq_b");
    b.matrix(p + "indexer/key", y + "wk.weight", {id, h}, {in}, s + ".attention.indexer.wk");
    b.matrix(p + "indexer/weights", y + "weights_proj.weight", {ih, h}, {in},
             s + ".attention.indexer.weights_proj");
    b.vector(p + "indexer/key_norm", y + "k_norm.weight", {id});
    b.vector(p + "indexer/key_norm_bias", y + "k_norm.bias", {id});
    b.vector(p + "indexer/query_input_norm", y + "q_input_norm.weight", {h});
    b.vector(p + "indexer/query_input_norm_bias", y + "q_input_norm.bias", {h});
}

// A shortcut MoE: `ports` (the trunk's) reads the routed input from the streams; the MTP head's
// block runs outside them and has no read logits.
void moe(Builder& b, Model& model, const OJson& c, const std::string& p, const std::string& s,
         bool ports = true) {
    const auto h   = c["hidden_size"].get<std::uint64_t>();
    const auto& m  = c["moe"];
    const auto e   = m["num_experts"].get<std::uint64_t>();
    const auto f   = m["moe_intermediate_size"].get<std::uint64_t>();
    const auto lat = m["latent_size"].get<std::uint64_t>();
    const auto fs  = m["shared_intermediate_size"].get<std::uint64_t>();
    if (ports) {
        b.vector(p + "shortcut_read", s + ".shortcut_moe_reader.read_logit", {3}, QType::FP32);
    }
    b.vector(p + "shortcut_norm", s + ".shortcut_moe_pre_norm.weight", {h});
    b.matrix(p + "moe/router", s + ".gate.weight", {e, h}, {p + "routed_input"}, s + ".gate");
    b.vector(p + "moe/selection_bias", s + ".router_biases", {e}, QType::FP32);
    b.matrix(p + "moe/latent_down", s + ".routed_expert_down_proj.weight", {lat, h},
             {p + "routed_input"}, s + ".routed_expert_down_proj");
    b.vector(p + "moe/latent_norm", s + ".routed_expert_norm.weight", {lat});
    b.matrix(p + "moe/latent_up", s + ".routed_expert_up_proj.weight", {h, lat},
             {p + "moe/latent_output"}, s + ".routed_expert_up_proj");
    std::vector<std::string> ups, downs;
    for (std::uint64_t x = 0; x < e; ++x) {
        const auto ep = p + "moe/experts/" + std::to_string(x) + "/";
        const auto es = s + ".experts." + std::to_string(x);
        b.matrix(ep + "up", es + ".w1.weight", {f, lat}, {p + "moe/latent"}, es + ".w1");
        b.matrix(ep + "down", es + ".w2.weight", {lat, f}, {p + "moe/expert_product"}, es + ".w2");
        ups.push_back(ep + "up");
        downs.push_back(ep + "down");
    }
    model.expert_banks.push_back(b.group(ups));
    model.expert_banks.push_back(b.group(downs));
    b.matrix(p + "moe/shared_up", s + ".shared_experts.w1.weight", {fs, h}, {p + "ffn_input"},
             s + ".shared_experts.w1");
    b.matrix(p + "moe/shared_down", s + ".shared_experts.w2.weight", {h, fs},
             {p + "moe/shared_product"}, s + ".shared_experts.w2");
}

} // namespace

bool is_nemochonk_architecture(std::string_view architecture) noexcept {
    return architecture == "NemoChonkForCausalLM";
}

OJson nemochonk_text_config(const OJson& source) {
    if (!source.contains("mistral_params") || !source["mistral_params"].is_object()) {
        refuse("config.json has no mistral_params (tools/convert/mistral_native.py writes it)");
    }
    const OJson& r = source["mistral_params"];
    for (const char* absent : {"q_lora_rank", "kv_lora_rank", "yarn", "kv_sharing",
                               "llama_4_scaling", "softmax_tanh_gating"}) {
        if (r.contains(absent) && !r[absent].is_null()) {
            refuse(std::string(absent) + " is not implemented");
        }
    }
    if (r.value("ffn_type", std::string()) != "squared_relu") {
        refuse("ffn_type must be squared_relu");
    }
    if (r.value("nope", std::string()) != "nope") { refuse("only NoPE attention is implemented"); }
    const auto& g  = r.at("gdp");
    const auto& m  = r.at("moe");
    const auto& wr = r.at("residual").at("wide_residual");
    if (g.value("output_gate", std::string()) != "mamba2" ||
        g.at("decay").value("activation", std::string()) != "softplus" ||
        positive(g, "conv_kernel_size") != 4 ||
        positive(g, "n_qk_heads") != positive(g, "n_v_heads")) {
        refuse("GDP: only the mamba2 output gate, softplus decay, conv 4 and qk heads == v heads");
    }
    if (m.value("renorm_strategy", std::string()) != "NORMALIZED_SIGMOID" ||
        m.value("router_bias_space", std::string()) != "score" ||
        positive(m, "num_expert_groups") != 1 || positive(m, "num_shared_experts") != 1 ||
        !m.value("expert_latent_rms_norm", false) || !m.value("shortcut_moe_pos1", false)) {
        refuse("MoE: only the normalized sigmoid router with a score bias, one group, one shared "
               "expert, the RMSNorm latent and the shortcut block");
    }
    if (positive(wr, "num_residuals") != 3 || wr.value("wide_embedding", false)) {
        refuse("wide residual: three streams from one embedding");
    }
    const auto pattern = r.at("hybrid_layer_pattern").get<std::string>();
    if (pattern.size() != positive(r, "n_layers")) { refuse("the pattern must cover n_layers"); }

    OJson c                      = OJson::object();
    c["model_type"]              = "nemochonk";
    c["hidden_size"]             = positive(r, "dim");
    c["vocab_size"]              = positive(r, "vocab_size");
    c["num_hidden_layers"]       = positive(r, "n_layers");
    c["max_position_embeddings"] = positive(r, "max_position_embeddings");
    c["rms_norm_eps"]            = real(r, "norm_eps");
    c["num_attention_heads"]     = positive(r, "n_heads");
    c["num_key_value_heads"]     = positive(r, "n_kv_heads");
    c["head_dim"]                = positive(r, "head_dim");
    c["attention_scale"]         = static_cast<double>(
        static_cast<float>(1.0 / std::sqrt(static_cast<double>(positive(r, "head_dim")))));
    c["intermediate_size"]   = positive(r, "hidden_dim");
    c["relu2_clamp"]         = r.value("squared_relu_tanh_clamp_scale", 0.0);
    c["layer_types"]         = layer_kinds(pattern);
    c["tie_word_embeddings"] = r.value("tied_embeddings", false);
    c["gdp"]                 = OJson{{"heads", positive(g, "n_qk_heads")},
                                     {"key_head_dim", positive(g, "qk_head_dim")},
                                     {"value_head_dim", positive(g, "v_head_dim")},
                                     {"householder", positive(g, "num_householder")},
                                     {"conv_kernel", 4}};
    c["moe"]                 = OJson{{"num_experts", positive(m, "num_experts")},
                                     {"num_experts_per_tok", positive(m, "num_experts_per_tok")},
                                     {"moe_intermediate_size", positive(m, "expert_hidden_dim")},
                                     {"latent_size", positive(m, "expert_latent_dim")},
                                     {"shared_intermediate_size", positive(m, "expert_hidden_dim")},
                                     {"routed_scaling_factor", real(m, "routed_scale")},
                                     {"scoring", "sigmoid"},
                                     {"renormalize", true},
                                     {"activation", "relu2"}};
    if (const auto mtp = r.find("mtp"); mtp != r.end() && mtp->is_object() &&
                                        mtp->value("n_layers", 0) == 1 &&
                                        mtp->value("shortcut_moe", false)) {
        c["mtp_depth"] = mtp->value("depth", 1);
    }
    const auto& dsa = r.at("dsa");
    c["indexer"]    = OJson{{"heads", positive(dsa, "n_heads")},
                            {"head_dim", positive(dsa, "head_dim")},
                            {"top_k", positive(dsa, "topk")},
                            {"norm_eps", real(dsa, "norm_eps")}};
    // The GDP layers' state images in the Mamba2 shape the plan reads (models/nemotron_h
    // parse_nemochonk): heads x 128 x 128 and a convolution of q, k and v.
    {
        const auto heads = positive(g, "n_qk_heads");
        const auto conv =
            heads * positive(g, "qk_head_dim") * (1 + positive(g, "num_householder")) +
            heads * positive(g, "num_householder") * positive(g, "v_head_dim");
        c["mamba"] = OJson{{"num_heads", heads},
                           {"head_dim", 128},
                           {"state_size", 128},
                           {"n_groups", (conv - heads * 128) / 256},
                           {"conv_kernel", 4}};
    }
    c["wide_residual"] =
        OJson{{"streams", 3}, {"max_forget", real(wr.at("retention"), "max_forget")}};
    return c;
}

Model build_nemochonk_model(const Checkpoint& base, const ResourceOverrides& overrides) {
    Model model;
    model.components["text"]["config"] = nemochonk_text_config(base.config());
    load_resources(model, base.root(), model.config()["vocab_size"].get<std::uint64_t>(), overrides,
                   nullptr, resource_fallbacks(base));
    const auto& c = model.config();
    Builder b(model, base);
    const auto h = c["hidden_size"].get<std::uint64_t>();
    const auto v = c["vocab_size"].get<std::uint64_t>();
    const auto f = c["intermediate_size"].get<std::uint64_t>();
    b.matrix("text/token_embedding", "tok_embeddings.weight", {v, h}, {});
    b.matrix("text/output_head", "output.weight", {v, h}, {"text/final_hidden"}, "output");
    b.vector("text/final_norm", "norm.weight", {h});
    b.vector("text/readout", "wide_residual_readout.read_logit", {3}, QType::FP32);
    const auto& kinds = c["layer_types"];
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        const auto kind = kinds[i].get<std::string>();
        if (kind == "none") { continue; }
        const auto p = "text/layers/" + std::to_string(i) + "/";
        const auto s = "layers." + std::to_string(i);
        if (kind == "mlp") {
            port(b, p + "ffn_port", s + ".ffn_connection", true);
            b.vector(p + "ffn_norm", s + ".ffn_norm.weight", {h});
            b.matrix(p + "mlp/up", s + ".ffn.ffn.w1.weight", {f, h}, {p + "ffn_input"},
                     s + ".ffn.ffn.w1");
            b.matrix(p + "mlp/down", s + ".ffn.ffn.w2.weight", {h, f}, {p + "mlp/product"},
                     s + ".ffn.ffn.w2");
            continue;
        }
        port(b, p + "mixer_port", s + ".attention_connection", true);
        b.vector(p + "mixer_norm", s + ".attention_norm.weight", {h});
        if (kind == "gdp" || kind == "gdp_moe") {
            gdp(b, c, p, s);
        } else {
            attention(b, c, p, s);
        }
        if (kind == "gdp_moe" || kind == "attention_moe") {
            port(b, p + "ffn_port", s + ".ffn_connection", true);
            b.vector(p + "ffn_norm", s + ".ffn_norm.weight", {h});
            moe(b, model, c, p, s);
        }
    }
    // The MTP head (mtp.py NemotronShortcutMTPLayer): [mtp_norm_e(e); mtp_norm_h(h)] through
    // mtp_linear, one shortcut MoE attention block outside the streams, mtp_norm. Its own "mtp"
    // component, as Qwen 3.5's: the product finds a built-in drafter by its component.
    if (c.contains("mtp_depth") && base.has("mtp_layers.0.attention.wq.weight")) {
        const std::string p = "mtp/";
        const std::string s = "mtp_layers.0";
        b.vector(p + "embedding_norm", "mtp_norm_e.weight", {h});
        b.vector(p + "hidden_norm", "mtp_norm_h.weight", {h});
        b.matrix(p + "eh_proj", "mtp_linear.weight", {h, 2 * h}, {p + "fused"}, "mtp_linear");
        b.vector(p + "final_norm", "mtp_norm.weight", {h});
        b.vector(p + "mixer_norm", s + ".attention_norm.weight", {h});
        attention(b, c, p, s);
        b.vector(p + "ffn_norm", s + ".ffn_norm.weight", {h});
        moe(b, model, c, p, s, false);
        // Last: c refers into model.components, which an insertion moves.
        model.components["mtp"] =
            OJson{{"config", OJson{{"architectures", OJson::array({"NemoChonkMTP"})}}},
                  {"target", "text"}};
    }
    return model;
}

bool is_nemochonk_recipe(std::string_view name) noexcept {
    return name == "nemochonk_published" || name == "nemochonk_q8" || name == "nemochonk_q6" ||
           name == "nemochonk_q4";
}

void apply_nemochonk_recipe(std::string_view name, Model& model, Recipe& recipe,
                            const Checkpoint& base) {
    if (!is_nemochonk_recipe(name) ||
        model.config().value("model_type", std::string()) != "nemochonk") {
        throw std::runtime_error(std::string(name) + " requires a NemoChonk text model");
    }
    // nemochonk_q8: every BF16 projection of the layers but the routers, and the output head, in
    // grouped Q8 (half the trunk's bytes a token; the BF16 head alone was 0.95 ms of an RTX
    // 5090's ~7 ms token at the link's rate); the embedding and vectors stay as published.
    // nemochonk_q6 / nemochonk_q4: the layers' (and the MTP head's) projections in grouped Q6 / Q4
    // instead, the output head in Q8: the trunk's linears run at the link's rate (route-tune on an
    // RTX 5090), so their bytes are their time.
    if (name != "nemochonk_published") {
        const QType layers = name == "nemochonk_q6"   ? QType::Q6_G64_FP16
                             : name == "nemochonk_q4" ? QType::Q4_G64_FP16
                                                      : QType::Q8_G32_FP16;
        std::vector<bool> expert(model.parameters.size(), false);
        for (const auto bank : model.expert_banks) {
            for (const auto index : model.packing_groups[bank]) { expert[index] = true; }
        }
        for (std::size_t i = 0; i < model.parameters.size(); ++i) {
            const auto& p = model.parameters[i];
            if (expert[i] || !p.projection() ||
                !(p.name.starts_with("text/layers/") || p.name.starts_with("mtp/") ||
                  p.name == "text/output_head") ||
                p.name.ends_with("/moe/router")) {
                continue;
            }
            recipe.assign(i, p.name == "text/output_head" ? QType::Q8_G32_FP16 : layers,
                          Method::GroupedAbsmax);
        }
    }
    for (const auto bank : model.expert_banks) {
        const auto& members = model.packing_groups[bank];
        for (const auto index : members) {
            const auto& parameter = model.parameters[index];
            // MXFP4 is a ggml block format, which kept_encoding leaves to the decoder
            // (kept_where_decoded); the encoded source says what it keeps (as dense.cpp's
            // moe_recipe reads gpt-oss).
            auto encoded = parameter.encoded_source(base, MatrixFormat::Mxfp4);
            std::optional<QType> kept;
            std::string why;
            try {
                kept = encoded->encoded_format();
            } catch (const std::exception& error) { why = std::string(": ") + error.what(); }
            if (kept != QType::MXFP4) {
                // A GGUF's bank in Q8_0 or a K- or IQ-quant: kept word for word by convert()
                // (keep_published), as every other matrix the file quantizes.
                const auto published = parameter.source->dequantizes()
                                           ? parameter.source->encoded_format()
                                           : std::nullopt;
                if (published && kept_where_decoded(*published)) { continue; }
                const auto& leaf = parameter.probe_leaf;
                const auto seen  = [&](const std::string& t) {
                    return base.has(t) ? t + " " + base.describe(t).dtype_name : t + " absent";
                };
                throw std::runtime_error(parameter.name + ": the expert is not MXFP4 as published" +
                                         why + " (" + seen(leaf + ".weight") + ", " +
                                         seen(leaf + ".weight_scale") + ")");
            }
            recipe.assign(index, QType::MXFP4, Method::ImportEncoded, std::move(encoded));
            recipe.set_policy(index, kept_block_policy(QType::MXFP4));
        }
        recipe.explicit_groups.push_back(members);
    }
}

// The trunk in grouped Q6, the head in Q8 (#1608, RTX 5090, quick corpus at 4096 against Q8: mean
// KLD 0.0062, top-1 96.7 %, perplexity x1.003; plain decode +6.5 % over Q8, which is ~+30 % over
// the published BF16 trunk). nemochonk_q4 is the faster choice (+22 %, KLD 0.047, top-1 90.7 %).
// A GGUF runs as its publisher quantized it, down to the matrices left in BF16.
std::string default_nemochonk_recipe(const OJson& config, bool gguf) {
    (void)nemochonk_text_config(config);
    return gguf ? "nemochonk_published" : "nemochonk_q6";
}

} // namespace ninferno::convert
