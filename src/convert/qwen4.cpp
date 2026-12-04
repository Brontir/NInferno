#include "convert/qwen4.h"

#include "convert/checks.h"
#include "convert/formats.h"
#include "convert/sources.h"

#include <algorithm>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace ninferno::convert {
namespace {

std::uint64_t count(const OJson& config, const char* key) {
    const auto* value = member(config, key);
    if (!value || !value->is_number_unsigned() || value->get<std::uint64_t>() == 0) {
        throw std::runtime_error(std::string("qwen4: ") + key + " must be a positive integer");
    }
    return value->get<std::uint64_t>();
}

// The mapped config (gguf_model.cpp map_qwen4exp), checked for the fields the parameters below
// read; models/qwen3_5/config.cpp checks the rest of the family's domain at load.
OJson text_config(const OJson& source) {
    if (source.value("model_type", std::string()) != "qwen4_moe_text") {
        throw std::runtime_error("qwen4: model_type must be qwen4_moe_text");
    }
    for (const char* key : {"hidden_size",
                            "vocab_size",
                            "num_hidden_layers",
                            "num_attention_heads",
                            "num_key_value_heads",
                            "head_dim",
                            "linear_num_key_heads",
                            "linear_key_head_dim",
                            "linear_num_value_heads",
                            "linear_value_head_dim",
                            "linear_conv_kernel_dim",
                            "num_experts",
                            "num_experts_per_tok",
                            "moe_intermediate_size",
                            "shared_expert_intermediate_size",
                            "hc_count",
                            "hc_low_rank",
                            "index_n_heads",
                            "index_head_dim",
                            "index_topk"}) {
        (void)count(source, key);
    }
    const auto* types = member(source, "layer_types");
    if (!types || !types->is_array() || types->size() != count(source, "num_hidden_layers")) {
        throw std::runtime_error("qwen4: layer_types must cover every layer");
    }
    return source;
}

using Spans = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

struct Site {
    std::vector<std::string> inputs;
    QType direct = QType::BF16;
    std::optional<Shape> source_shape;
    std::optional<Spans> rows;
    std::optional<std::vector<std::size_t>> transpose;
};

class Builder {
public:
    Builder(Model& model, const Checkpoint& base) : model_(model), base_(base) {}

    // `name` read from the mapped tensor `source` (a GGUF tensor kept as stored, or a row
    // selection of one); a projection is probed there for the encoding the file stores.
    void add(const std::string& name, const std::string& source, Shape shape, Site site = {}) {
        const auto original = site.source_shape ? *site.source_shape : shape;
        auto factory        = [=](const Checkpoint& selected, MatrixFormat format) -> SourcePtr {
            if (site.transpose) {
                if (format != MatrixFormat::Auto) {
                    throw std::runtime_error(name + ": transpose source requires value access");
                }
                return transpose_source(tensor_source(selected, source, original), *site.transpose,
                                               shape);
            }
            if (original.size() == 2) {
                auto ref = matrix_source(selected, source, original, format);
                return site.rows ? select_rows(std::move(ref), *site.rows) : ref;
            }
            if (format != MatrixFormat::Auto) {
                throw std::runtime_error(name + ": provide an explicit encoded source mapping");
            }
            return tensor_source(selected, source, shape);
        };
        Parameter parameter;
        parameter.name                    = name;
        parameter.shape                   = shape;
        parameter.source                  = factory(base_, MatrixFormat::Auto);
        parameter.encoded_source          = factory;
        parameter.inputs                  = site.inputs;
        parameter.direct                  = site.direct;
        parameter.residency               = name.substr(0, name.find('/'));
        constexpr std::string_view weight = ".weight";
        if (original.size() == 2 && !site.transpose && source.ends_with(weight)) {
            parameter.probe_leaf = source.substr(0, source.size() - weight.size());
            if (original != shape) { parameter.probe_shape = original; }
        }
        model_.add(std::move(parameter));
    }

    void vector(const std::string& name, const std::string& source, Shape shape) {
        add(name, source, std::move(shape), {.direct = QType::FP32});
    }

    std::size_t group(const std::vector<std::string>& names) {
        return model_.add_packing_group(names);
    }

private:
    Model& model_;
    const Checkpoint& base_;
};

// A hyper-connection mixer (`site`: hc_attention, hc_ffn, or the head's hc_head): its grouped
// RMSNorm gammas, the merged down/inject projection and the up projection.
void mixer(Builder& b, const std::string& p, const std::string& s, const OJson& c) {
    const auto hc   = count(c, "hc_count") * count(c, "hidden_size");
    const auto rank = count(c, "hc_low_rank");
    const bool head = p.ends_with("hc_head/");
    b.vector(p + "norm", s + "norm.weight", {hc});
    if (head) {
        b.add(p + "down", s + "down.weight", {rank, hc}, {.inputs = {p + "input"}});
    } else {
        b.add(p + "down_inject", s + "down_inject.weight", {rank + count(c, "hc_count"), hc},
              {.inputs = {p + "input"}});
    }
    b.add(p + "up", s + "up.weight", {hc, rank}, {.inputs = {p + "low_rank"}});
}

void attention(Builder& b, const std::string& p, const std::string& s, const OJson& c) {
    const auto h     = count(c, "hidden_size");
    const auto d     = count(c, "head_dim");
    const auto heads = count(c, "num_attention_heads");
    const auto q     = heads * d;
    const auto k     = count(c, "num_key_value_heads") * d;
    // q_proj holds [query | gate] interleaved per head (Qwen 3.5's gated attention).
    for (const auto& [role, gate] : {std::pair{"query", 0ULL}, std::pair{"gate", 1ULL}}) {
        Spans spans;
        for (std::uint64_t head = 0; head < heads; ++head) {
            spans.emplace_back(head * 2 * d + gate * d, head * 2 * d + (gate + 1) * d);
        }
        b.add(p + "attention/" + role, s + "self_attn.q_proj.weight", {q, h},
              {.inputs = {p + "mixer_input"}, .source_shape = Shape{2 * q, h}, .rows = spans});
    }
    b.add(p + "attention/key", s + "self_attn.k_proj.weight", {k, h},
          {.inputs = {p + "mixer_input"}});
    b.add(p + "attention/value", s + "self_attn.v_proj.weight", {k, h},
          {.inputs = {p + "mixer_input"}});
    b.vector(p + "attention/query_norm", s + "self_attn.q_norm.weight", {d});
    b.vector(p + "attention/key_norm", s + "self_attn.k_norm.weight", {d});
    b.add(p + "attention/output", s + "self_attn.o_proj.weight", {h, q},
          {.inputs = {p + "attention/gated_output"}});
    std::vector<std::string> roles;
    for (const char* role : {"query", "key", "gate", "value"}) {
        roles.push_back(p + "attention/" + role);
    }
    b.group(roles);
    b.group({roles[0], roles[1]});
    b.group({roles[2], roles[3]});
    // The QSA indexer: its query heads and its one key head, and their norms.
    const auto ik = count(c, "index_head_dim");
    const auto iq = count(c, "index_n_heads") * ik;
    b.add(p + "indexer/query", s + "self_attn.indexer.q_proj.weight", {iq, h},
          {.inputs = {p + "mixer_input"}});
    b.add(p + "indexer/key", s + "self_attn.indexer.k_proj.weight", {ik, h},
          {.inputs = {p + "mixer_input"}});
    b.vector(p + "indexer/query_norm", s + "self_attn.indexer.q_norm.weight", {ik});
    b.vector(p + "indexer/key_norm", s + "self_attn.indexer.k_norm.weight", {ik});
    b.group({p + "indexer/query", p + "indexer/key"});
}

void gdn(Builder& b, const std::string& p, const std::string& s, const OJson& c) {
    const auto h    = count(c, "hidden_size");
    const auto kg   = count(c, "linear_num_key_heads") * count(c, "linear_key_head_dim");
    const auto nv   = count(c, "linear_num_value_heads");
    const auto dv   = count(c, "linear_value_head_dim");
    const auto vg   = nv * dv;
    const auto taps = count(c, "linear_conv_kernel_dim");
    const auto ch   = 2 * kg + vg;
    const auto l    = s + "linear_attn.";
    // in_proj_qkvz: [query | key | value | z] rows, value and z regrouped by value heads.
    for (const auto& [role, start, rows] :
         {std::tuple{"query", std::uint64_t{0}, kg}, std::tuple{"key", kg, kg},
          std::tuple{"value", 2 * kg, vg}, std::tuple{"z", 2 * kg + vg, vg}}) {
        b.add(p + "gdn/" + role, l + "in_proj_qkvz.weight", {rows, h},
              {.inputs       = {p + "mixer_input"},
               .source_shape = Shape{ch + vg, h},
               .rows         = Spans{{start, start + rows}}});
    }
    // in_proj_ba: [beta | alpha] rows.
    for (const auto& [role, start] :
         {std::pair{"b_projection", std::uint64_t{0}}, std::pair{"a_projection", nv}}) {
        b.add(p + "gdn/" + role, l + "in_proj_ba.weight", {nv, h},
              {.inputs       = {p + "mixer_input"},
               .source_shape = Shape{2 * nv, h},
               .rows         = Spans{{start, start + nv}}});
    }
    b.add(p + "gdn/convolution", l + "conv1d.weight", {taps, ch},
          {.direct       = QType::FP32,
           .source_shape = Shape{ch, 1, taps},
           .transpose    = std::vector<std::size_t>{2, 0, 1}});
    // A = -exp(A_log) as llama.cpp stores it (not A_log), and dt_bias.
    b.vector(p + "gdn/a", l + "A", {nv});
    b.vector(p + "gdn/dt_bias", l + "dt_bias", {nv});
    b.vector(p + "gdn/norm", l + "norm.weight", {dv});
    b.add(p + "gdn/output", l + "out_proj.weight", {h, vg}, {.inputs = {p + "gdn/gated_output"}});
    std::vector<std::string> roles;
    for (const char* role : {"query", "key", "value", "z"}) { roles.push_back(p + "gdn/" + role); }
    b.group(roles);
    b.group({roles[0], roles[1]});
    b.group({roles[2], roles[3]});
    b.group({p + "gdn/b_projection", p + "gdn/a_projection"});
}

void ple(Builder& b, const std::string& p, const std::string& s, const OJson& c) {
    const auto h  = count(c, "hidden_size");
    const auto hc = count(c, "hc_count") * h;
    const auto e  = s + "ple.";
    b.add(p + "ple/key", e + "key.weight", {hc, h}, {.inputs = {p + "ple/gathered"}});
    b.add(p + "ple/value", e + "value.weight", {h, h}, {.inputs = {p + "ple/gathered"}});
    b.group({p + "ple/key", p + "ple/value"});
    for (const char* role : {"norm_key", "norm_query", "norm_conv"}) {
        b.vector(p + "ple/" + role, e + role + ".weight", {hc});
    }
    const auto taps = count(c, "ple_conv_kernel");
    b.add(p + "ple/convolution", e + "conv1d.weight", {taps, hc},
          {.direct       = QType::FP32,
           .source_shape = Shape{hc, 1, taps},
           .transpose    = std::vector<std::size_t>{2, 0, 1}});
}

void moe(Builder& b, Model& model, const std::string& p, const std::string& s, const OJson& c) {
    const auto h      = count(c, "hidden_size");
    const auto e      = count(c, "num_experts");
    const auto ir     = count(c, "moe_intermediate_size");
    const auto shared = count(c, "shared_expert_intermediate_size");
    const auto sp     = s + "mlp.";
    const auto m      = p + "moe/";
    b.add(m + "router", sp + "gate.weight", {e, h}, {.inputs = {p + "ffn_input"}});
    b.add(m + "shared_score", sp + "shared_expert_gate.weight", {1, h},
          {.inputs = {p + "ffn_input"}});
    b.group({m + "router", m + "shared_score"});
    std::vector<std::string> gate_up, downs;
    for (std::uint64_t expert = 0; expert < e; ++expert) {
        const auto ep = m + "experts/" + std::to_string(expert) + "/";
        const auto sx = sp + "experts." + std::to_string(expert) + ".";
        for (const char* role : {"gate", "up"}) {
            b.add(ep + role, sx + role + "_proj.weight", {ir, h}, {.inputs = {p + "ffn_input"}});
            gate_up.push_back(ep + role);
        }
        b.add(ep + "down", sx + "down_proj.weight", {h, ir}, {.inputs = {ep + "product"}});
        downs.push_back(ep + "down");
    }
    model.expert_banks.push_back(b.group(gate_up));
    model.expert_banks.push_back(b.group(downs));
    for (const char* role : {"gate", "up"}) {
        b.add(m + "shared/" + role, sp + "shared_expert." + role + "_proj.weight", {shared, h},
              {.inputs = {p + "ffn_input"}});
    }
    b.add(m + "shared/down", sp + "shared_expert.down_proj.weight", {h, shared},
          {.inputs = {m + "shared/product"}});
    b.group({m + "shared/gate", m + "shared/up"});
}

// One block: its two hyper-connection mixers (no input or post-attention norm), its token mixer,
// PLE on its one layer, its MoE.
void block(Builder& b, Model& model, const std::string& p, const std::string& s, const OJson& c,
           bool attends, bool ple_layer) {
    mixer(b, p + "hc_attention/", s + "hc_attn.", c);
    mixer(b, p + "hc_ffn/", s + "hc_ffn.", c);
    if (attends) {
        attention(b, p, s, c);
    } else {
        gdn(b, p, s, c);
    }
    if (ple_layer) { ple(b, p, s, c); }
    moe(b, model, p, s, c);
}

// The NVFP4 / FP8 / MXFP4 sites the checkpoint carries per projection, found by probe leaf (the
// GGUF's k-quant, i-quant and Q8_0 blocks are kept by keep_published).
std::map<std::size_t, KeptEncoding> encoded_sites(const Model& model, const Checkpoint& base) {
    std::map<std::size_t, KeptEncoding> found;
    for (std::size_t i = 0; i < model.parameters.size(); ++i) {
        const auto& parameter = model.parameters[i];
        if (parameter.probe_leaf.empty() || parameter.shape.size() != 2) { continue; }
        const auto& dims = parameter.probe_shape.empty() ? parameter.shape : parameter.probe_shape;
        if (const auto kept = kept_encoding(base, parameter.probe_leaf, dims[0], dims[1])) {
            found[i] = *kept;
        }
    }
    return found;
}

} // namespace

bool is_qwen4_architecture(std::string_view architecture) noexcept {
    return architecture == "Qwen4MoeForCausalLM";
}

void refuse_qwen4_safetensors(std::string_view architecture) {
    if (architecture == "Qwen4MoeForConditionalGeneration" ||
        architecture == "Qwen4ForConditionalGeneration" || architecture == "Qwen4ForCausalLM" ||
        architecture == "Qwen4ExpForConditionalGeneration" ||
        architecture == "Qwen4ExpForCausalLM") {
        throw std::runtime_error(
            std::string(architecture) +
            ": a Hugging Face Qwen4 checkpoint is not converted yet; convert the GGUF "
            "(unsloth/Qwen4-35B-A3B-GGUF, llama.cpp's qwen4exp)");
    }
}

Model build_qwen4_model(const Checkpoint& base, const std::vector<std::string>& components,
                        const ResourceOverrides& overrides) {
    const std::set<std::string> selected(components.begin(), components.end());
    if (!selected.contains("text") ||
        std::any_of(selected.begin(), selected.end(),
                    [](const std::string& c) { return c != "text" && c != "mtp"; })) {
        throw std::runtime_error("--components: a Qwen4 model has the text and mtp components");
    }
    Model model;
    model.components["text"]["config"] = text_config(base.config());
    const bool mtp                     = selected.contains("mtp");
    if (mtp && base.config().value("mtp_num_hidden_layers", 0) != 1) {
        throw std::runtime_error("qwen4: --components mtp needs the GGUF's one NextN block");
    }
    if (!mtp) { model.components["text"]["config"].erase("mtp_num_hidden_layers"); }
    if (mtp) {
        model.components["mtp"] =
            OJson{{"config", OJson{{"architectures", OJson::array({"Qwen4MoeMTP"})}}},
                  {"target", "text"}};
    }
    load_resources(model, base.root(), model.config()["vocab_size"].get<std::uint64_t>(), overrides,
                   nullptr, resource_fallbacks(base));
    const auto& c = model.config();
    if (!mtp && c.contains("compress_ratios")) {
        // The MTP block's ratio goes with the block.
        auto& ratios = model.components["text"]["config"]["compress_ratios"];
        ratios.erase(ratios.size() - 1);
    }
    Builder b(model, base);
    const auto h = count(c, "hidden_size");
    const auto r = count(c, "vocab_size");
    b.add("text/token_embedding", "model.embed_tokens.weight", {r, h});
    std::vector<std::string> head_inputs = {"text/final_hidden"};
    if (mtp) { head_inputs.push_back("mtp/final_hidden"); }
    b.add("text/output_head",
          c.value("tie_word_embeddings", false) ? "model.embed_tokens.weight" : "lm_head.weight",
          {r, h}, {.inputs = head_inputs});
    mixer(b, "text/hc_head/", "model.hc_head.", c);
    if (const auto* rows = member(c, "ple_table_rows")) {
        // The engram table: 160M rows the PLE layer gathers 16 of a token, kept as stored (a
        // table like the token embedding: keep_published keeps its blocks).
        b.add("text/ple_table", "model.ple.embed_tokens.weight",
              {rows->get<std::uint64_t>(), count(c, "ple_dim")});
        if (base.has("model.ple.embed_scale")) {
            b.vector("text/ple_table_scale", "model.ple.embed_scale", {1});
        }
    }
    const auto& types     = c["layer_types"];
    const auto ple_layers = c.value("ple_layers", OJson::array());
    for (std::size_t i = 0; i < types.size(); ++i) {
        const bool ple_layer =
            std::find(ple_layers.begin(), ple_layers.end(), OJson(i)) != ple_layers.end();
        block(b, model, "text/layers/" + std::to_string(i) + "/",
              "model.layers." + std::to_string(i) + ".", c, types[i] == "full_attention",
              ple_layer);
    }
    if (mtp) {
        b.add("mtp/input_projection", "mtp.fc.weight", {h, 2 * h}, {.inputs = {"mtp/stem_input"}});
        b.vector("mtp/embedding_norm", "mtp.pre_fc_norm_embedding.weight", {h});
        b.vector("mtp/hidden_norm", "mtp.pre_fc_norm_hidden.weight", {count(c, "hc_count") * h});
        mixer(b, "mtp/hc_head/", "mtp.hc_head.", c);
        block(b, model, "mtp/layers/0/", "mtp.layers.0.", c, true, false);
    }
    return model;
}

bool is_qwen4_recipe(std::string_view name) noexcept { return name == "qwen4_published"; }

void apply_qwen4_recipe(std::string_view name, Model& model, Recipe& recipe,
                        const Checkpoint& base) {
    if (name != "qwen4_published" ||
        model.config().value("model_type", std::string()) != "qwen4_moe_text") {
        throw std::runtime_error("qwen4_published requires a Qwen4 text model");
    }
    // The GGUF's k-quant, i-quant and Q8_0 blocks (the engram table's too) are kept word for word
    // by keep_published; an NVFP4 / FP8 / MXFP4 site keeps its words here, its divisors with it.
    const auto encoded = encoded_sites(model, base);
    for (const auto& [index, site] : encoded) {
        const auto& parameter = model.parameters[index];
        recipe.assign(index, site.format, Method::ImportEncoded,
                      parameter.encoded_source(base, encoded_matrix_format(site.format)));
        recipe.set_policy(index, kept_policy(site));
    }
    for (std::size_t i = 0; i < model.parameters.size(); ++i) {
        const auto& n = model.parameters[i].name;
        if (n.ends_with("/gdn/a_projection") || n.ends_with("/gdn/b_projection")) {
            recipe.separate_parameter(i);
        }
    }
}

std::string default_qwen4_recipe(const OJson& config) {
    (void)text_config(config);
    return "qwen4_published";
}

} // namespace ninferno::convert
