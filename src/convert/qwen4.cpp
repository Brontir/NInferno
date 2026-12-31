#include "convert/qwen4.h"

#include "convert/checks.h"
#include "convert/formats.h"
#include "convert/qwen3_5.h"
#include "convert/sources.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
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

// The model's own names: the GGUF mapping's (gguf_model.cpp map_qwen4exp, `model.` and merged
// tensors kept as stored, norms already 1 + w) or the Hugging Face checkpoint's
// (`model.language_model.`, separate down / inject and fc halves, zero-centred norms).
struct Names {
    bool hf = false;
    std::string text; // the text model's prefix
};

Names names_of(const OJson& source) {
    return source.value("model_type", std::string()) == "qwen4_moe_text"
               ? Names{false, "model."}
               : Names{true, "model.language_model."};
}

std::vector<std::int64_t> int64_tensor(const Checkpoint& base, const std::string& name,
                                       std::size_t size) {
    const auto& tensor = base.describe(name);
    if (tensor.dtype_name != "I64" || tensor.elements() != size) {
        throw std::runtime_error("qwen4: " + name + " must hold " + std::to_string(size) +
                                 " int64 values");
    }
    std::vector<std::int64_t> out(size);
    base.read(tensor, out.data());
    return out;
}

// The checkpoint's PLE layer prefix and its table shards in order.
struct HfPle {
    std::string prefix;
    std::vector<std::string> shards;
    std::uint64_t rows = 0, dim = 0;
};

HfPle hf_ple(const Checkpoint& base, const OJson& raw) {
    HfPle out;
    const auto* ids = member(raw, "ple_layer_ids");
    if (!ids || !ids->is_array() || ids->empty()) { return out; }
    if (ids->size() != 1) { throw std::runtime_error("qwen4: one PLE layer is supported"); }
    const auto layer = (*ids)[0].get<std::uint64_t>() - 1; // 1-based in the config
    out.prefix       = "model.language_model.layers." + std::to_string(layer) + ".ple.";
    const auto parts = count(raw, "split_ngram_parts");
    for (std::uint64_t i = 0; i < parts; ++i) {
        const auto name =
            out.prefix + "ple_embedding.ngram_embedding.shard_" + std::to_string(i) + ".weight";
        const auto& t = base.describe(name);
        if (t.shape.size() != 2 || (out.dim != 0 && t.shape[1] != out.dim)) {
            throw std::runtime_error("qwen4: " + name + " is not [rows, dim] like its peers");
        }
        out.dim = t.shape[1];
        out.rows += t.shape[0];
        out.shards.push_back(name);
    }
    return out;
}

// The text config the parameters read: the GGUF mapping's as it is, or the Hugging Face
// checkpoint's text_config in the same keys (llama.cpp conversion/qwen4exp.py's reading:
// ple_layer_ids 1-based, the EOS the hash cuts at the primary one, the int64 hash constants from
// the tensors). models/qwen3_5/config.cpp checks the family's domain at load.
OJson text_config(const Checkpoint& base) {
    const OJson& source = base.config();
    OJson out;
    if (!names_of(source).hf) {
        out = source;
    } else {
        const auto* text     = member(source, "text_config");
        const OJson& raw     = text ? *text : source;
        out                  = OJson::object();
        out["architectures"] = OJson::array({"Qwen4MoeForCausalLM"});
        out["model_type"]    = "qwen4_moe_text";
        for (const char* key : {"hidden_size",
                                "vocab_size",
                                "num_hidden_layers",
                                "max_position_embeddings",
                                "rms_norm_eps",
                                "layer_types",
                                "num_attention_heads",
                                "num_key_value_heads",
                                "head_dim",
                                "rope_parameters",
                                "linear_num_key_heads",
                                "linear_key_head_dim",
                                "linear_num_value_heads",
                                "linear_value_head_dim",
                                "linear_conv_kernel_dim",
                                "num_experts",
                                "num_experts_per_tok",
                                "moe_intermediate_size",
                                "shared_expert_intermediate_size",
                                "hc_count"}) {
            const auto* value = member(raw, key);
            if (!value) {
                throw std::runtime_error(std::string("qwen4: text_config lacks ") + key);
            }
            out[key] = *value;
        }
        auto rope = out["rope_parameters"];
        for (const char* key : {"rope_type", "mrope_interleaved", "mrope_section"}) {
            if (!rope.contains(key)) {
                throw std::runtime_error("qwen4: rope_parameters lack mrope");
            }
        }
        if (!rope.contains("partial_rotary_factor")) {
            rope["partial_rotary_factor"] = raw.value("partial_rotary_factor", 0.25);
        }
        out["rope_parameters"] = OJson{{"rope_type", rope["rope_type"]},
                                       {"rope_theta", rope["rope_theta"]},
                                       {"partial_rotary_factor", rope["partial_rotary_factor"]},
                                       {"mrope_section", rope["mrope_section"]},
                                       {"mrope_interleaved", rope["mrope_interleaved"]}};
        out["tie_word_embeddings"] =
            raw.value("tie_word_embeddings", source.value("tie_word_embeddings", false));
        out["linear_output_gate"] = raw.value("output_gate_type", std::string("sigmoid"));
        out["hidden_act"]         = "silu";
        out["attention_bias"]     = false;
        out["attn_output_gate"]   = true;
        out["mamba_ssm_dtype"]    = "float32";
        const auto mtp            = raw.value("mtp_num_hidden_layers", 0);
        if (mtp) { out["mtp_num_hidden_layers"] = mtp; }
        out["hc_low_rank"]    = count(raw, "hc_lowrank");
        out["index_n_heads"]  = count(raw, "indexer_n_heads");
        out["index_head_dim"] = count(raw, "indexer_head_dim");
        out["index_topk"]     = count(raw, "indexer_budget");
        const auto ratio      = count(raw, "indexer_compress_ratio");
        OJson ratios          = OJson::array();
        for (const auto& kind : raw["layer_types"]) {
            ratios.push_back(kind == "linear_attention" ? 0 : ratio);
        }
        for (int j = 0; j < mtp; ++j) { ratios.push_back(ratio); }
        out["compress_ratios"] = ratios;
        const HfPle ple        = hf_ple(base, raw);
        if (!ple.shards.empty()) {
            const auto ngram = count(raw, "ngram_size");
            const auto per   = count(raw, "heads_per_ngram");
            const auto heads = (ngram - 1) * per;
            const auto* eos  = member(raw, "eos_token_id");
            if (!eos) { throw std::runtime_error("qwen4: the PLE hash needs eos_token_id"); }
            out["ple_layers"] =
                OJson::array({(*member(raw, "ple_layer_ids"))[0].get<std::uint64_t>() - 1});
            out["ple_ngram_size"]      = ngram;
            out["ple_heads_per_ngram"] = per;
            out["ple_conv_kernel"]     = count(raw, "ple_conv_kernel_size");
            out["ple_eos_token_id"]    = eos->is_array() ? eos->back() : *eos;
            out["ple_image_token_id"]  = source.value("image_token_id", 0);
            out["ple_dim"]             = ple.dim;
            out["ple_table_rows"]      = ple.rows;
            const auto constants       = [&](const char* leaf, std::size_t size) {
                OJson array = OJson::array();
                for (const auto v :
                     int64_tensor(base, ple.prefix + "ple_embedding." + leaf, size)) {
                    if (v < 0) { throw std::runtime_error("qwen4: a negative PLE constant"); }
                    array.push_back(static_cast<std::uint64_t>(v));
                }
                return array;
            };
            out["ple_layer_multipliers"] = constants("layer_multipliers", ngram);
            out["ple_head_offsets"]      = constants("ngram_heads_offsets", heads);
            out["ple_head_vocab_sizes"]  = constants("ngram_heads_vocab_sizes", heads);
        }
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
        (void)count(out, key);
    }
    const auto* types = member(out, "layer_types");
    if (!types || !types->is_array() || types->size() != count(out, "num_hidden_layers")) {
        throw std::runtime_error("qwen4: layer_types must cover every layer");
    }
    return out;
}

using Spans = std::vector<std::pair<std::uint64_t, std::uint64_t>>;

struct Site {
    std::vector<std::string> inputs;
    QType direct = QType::BF16;
    std::optional<Shape> source_shape;
    std::optional<Spans> rows;
    std::optional<std::vector<std::size_t>> transpose;
    // A zero-centred norm's 1 + w (the Hugging Face checkpoint's; the GGUF stores it folded).
    float add = 0.0F;
    // A second matrix after the first: its rows (`below` rows of it), or its columns.
    std::optional<std::string> below;
    std::uint64_t below_rows = 0;
    std::optional<std::string> beside;
};

class Builder {
public:
    Builder(Model& model, const Checkpoint& base, Names names)
        : model_(model), base_(base), names_(std::move(names)) {}

    [[nodiscard]] const Names& names() const noexcept { return names_; }

    [[nodiscard]] bool has(const std::string& tensor) const { return base_.has(tensor); }

    // `name` read from the model's tensor `source` (a stored tensor, a row selection of one, or
    // two stacked by rows or by columns); a projection read whole or by rows is probed there for
    // the encoding the checkpoint stores.
    void add(const std::string& name, const std::string& source, Shape shape, Site site = {}) {
        const auto original = site.source_shape ? *site.source_shape : shape;
        auto factory        = [=](const Checkpoint& selected, MatrixFormat format) -> SourcePtr {
            const auto values_only = [&] {
                if (format != MatrixFormat::Auto) {
                    throw std::runtime_error(name + ": a derived source requires value access");
                }
            };
            if (site.below) {
                values_only();
                const Shape top{shape[0] - site.below_rows, shape[1]};
                return concat_source(
                    {matrix_source(selected, source, top, MatrixFormat::Auto),
                     matrix_source(selected, *site.below, {site.below_rows, shape[1]},
                                          MatrixFormat::Auto)},
                    shape, name);
            }
            if (site.beside) {
                values_only();
                const Shape half{shape[0], shape[1] / 2};
                const Shape flipped{shape[1] / 2, shape[0]};
                const auto t = [&](const std::string& tensor) {
                    return transpose_source(tensor_source(selected, tensor, half), {1, 0}, flipped);
                };
                return transpose_source(
                    concat_source({t(source), t(*site.beside)}, {shape[1], shape[0]}, name), {1, 0},
                    shape);
            }
            if (site.transpose) {
                values_only();
                return offset_source(transpose_source(tensor_source(selected, source, original),
                                                             *site.transpose, shape),
                                            site.add);
            }
            if (original.size() == 2 && site.add == 0.0F) {
                auto ref = matrix_source(selected, source, original, format);
                return site.rows ? select_rows(std::move(ref), *site.rows) : ref;
            }
            values_only();
            return offset_source(tensor_source(selected, source, shape), site.add);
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
        if (original.size() == 2 && !site.transpose && !site.below && !site.beside &&
            site.add == 0.0F && source.ends_with(weight)) {
            parameter.probe_leaf = source.substr(0, source.size() - weight.size());
            if (original != shape) { parameter.probe_shape = original; }
        }
        model_.add(std::move(parameter));
    }

    // A norm's gammas (FP32): 1 + w from a Hugging Face checkpoint's zero-centred w.
    void norm(const std::string& name, const std::string& source, Shape shape) {
        add(name, source, std::move(shape),
            {.direct = QType::FP32, .add = names_.hf ? 1.0F : 0.0F});
    }

    void vector(const std::string& name, const std::string& source, Shape shape) {
        add(name, source, std::move(shape), {.direct = QType::FP32});
    }

    // A parameter from a source the caller builds (the Hugging Face engram table's shards).
    void custom(const std::string& name, Shape shape,
                std::function<SourcePtr(const Checkpoint&)> make) {
        auto factory = [name, make](const Checkpoint& selected, MatrixFormat format) -> SourcePtr {
            if (format != MatrixFormat::Auto) {
                throw std::runtime_error(name + ": a derived source requires value access");
            }
            return make(selected);
        };
        Parameter parameter;
        parameter.name           = name;
        parameter.shape          = std::move(shape);
        parameter.source         = factory(base_, MatrixFormat::Auto);
        parameter.encoded_source = factory;
        parameter.residency      = name.substr(0, name.find('/'));
        model_.add(std::move(parameter));
    }

    std::size_t group(const std::vector<std::string>& names) {
        return model_.add_packing_group(names);
    }

private:
    Model& model_;
    const Checkpoint& base_;
    Names names_;
};

// A hyper-connection mixer (`p`: hc_attention, hc_ffn, or a head's hc_head; `s` the model's
// prefix of it): its grouped RMSNorm gammas, the down projection with one inject row a stream
// below it (none for a head; FP32 beside it when the GGUF stores the halves in two encodings,
// gguf_model.cpp map_qwen4exp), the up projection.
void mixer(Builder& b, const std::string& p, const std::string& s, const OJson& c) {
    const auto streams = count(c, "hc_count");
    const auto hc      = streams * count(c, "hidden_size");
    const auto rank    = count(c, "hc_low_rank");
    const bool head    = p.ends_with("hc_head/");
    const bool hf      = b.names().hf;
    b.norm(p + "norm", s + (hf ? "hc_norm.weight" : "norm.weight"), {hc});
    if (head) {
        b.add(p + "down", s + (hf ? "input_mix_weight_down.weight" : "down.weight"), {rank, hc},
              {.inputs = {p + "input"}});
    } else if (hf) {
        b.add(p + "down_inject", s + "input_mix_weight_down.weight", {rank + streams, hc},
              {.inputs     = {p + "input"},
               .below      = s + "block_inject_weight.weight",
               .below_rows = streams});
    } else if (b.has(s + "inject.weight")) {
        b.add(p + "down", s + "down.weight", {rank, hc}, {.inputs = {p + "input"}});
        b.vector(p + "inject", s + "inject.weight", {streams, hc});
    } else {
        b.add(p + "down_inject", s + "down_inject.weight", {rank + streams, hc},
              {.inputs = {p + "input"}});
    }
    b.add(p + "up", s + (hf ? "input_mix_weight_up.weight" : "up.weight"), {hc, rank},
          {.inputs = {p + "low_rank"}});
}

void attention(Builder& b, const std::string& p, const std::string& s, const OJson& c) {
    const auto h     = count(c, "hidden_size");
    const auto d     = count(c, "head_dim");
    const auto heads = count(c, "num_attention_heads");
    const auto q     = heads * d;
    const auto k     = count(c, "num_key_value_heads") * d;
    const bool hf    = b.names().hf;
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
    b.norm(p + "attention/query_norm", s + "self_attn.q_norm.weight", {d});
    b.norm(p + "attention/key_norm", s + "self_attn.k_norm.weight", {d});
    b.add(p + "attention/output", s + "self_attn.o_proj.weight", {h, q},
          {.inputs = {p + "attention/gated_output"}});
    std::vector<std::string> roles;
    for (const char* role : {"query", "key", "gate", "value"}) {
        roles.push_back(p + "attention/" + role);
    }
    b.group(roles);
    b.group({roles[0], roles[1]});
    b.group({roles[2], roles[3]});
    // The QSA indexer: its query heads and its one key head (one index_qk_proj in the Hugging
    // Face checkpoint, queries first), and their norms.
    const auto ik = count(c, "index_head_dim");
    const auto iq = count(c, "index_n_heads") * ik;
    const auto x  = s + "self_attn.indexer.";
    if (hf) {
        b.add(p + "indexer/query", x + "index_qk_proj.weight", {iq, h},
              {.inputs       = {p + "mixer_input"},
               .source_shape = Shape{iq + ik, h},
               .rows         = Spans{{0, iq}}});
        b.add(p + "indexer/key", x + "index_qk_proj.weight", {ik, h},
              {.inputs       = {p + "mixer_input"},
               .source_shape = Shape{iq + ik, h},
               .rows         = Spans{{iq, iq + ik}}});
    } else {
        b.add(p + "indexer/query", x + "q_proj.weight", {iq, h}, {.inputs = {p + "mixer_input"}});
        b.add(p + "indexer/key", x + "k_proj.weight", {ik, h}, {.inputs = {p + "mixer_input"}});
    }
    b.norm(p + "indexer/query_norm", x + (hf ? "q_layernorm.weight" : "q_norm.weight"), {ik});
    b.norm(p + "indexer/key_norm", x + (hf ? "k_layernorm.weight" : "k_norm.weight"), {ik});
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
    const bool hf   = b.names().hf;
    // [query | key | value | z] rows: the GGUF's merged in_proj_qkvz (value and z regrouped by
    // value heads), or in_proj_qkv and in_proj_z, the checkpoint's and those of a GGUF that stores
    // the two in two encodings (gguf_model.cpp map_qwen4exp).
    const bool apart = b.has(l + "in_proj_z.weight") || b.has(l + "in_proj_z.weight_packed");
    for (const auto& [role, start, rows] :
         {std::tuple{"query", std::uint64_t{0}, kg}, std::tuple{"key", kg, kg},
          std::tuple{"value", 2 * kg, vg}, std::tuple{"z", 2 * kg + vg, vg}}) {
        if (apart && std::string_view(role) == "z") {
            b.add(p + "gdn/z", l + "in_proj_z.weight", {vg, h}, {.inputs = {p + "mixer_input"}});
            continue;
        }
        b.add(p + "gdn/" + role, l + (apart ? "in_proj_qkv.weight" : "in_proj_qkvz.weight"),
              {rows, h},
              {.inputs       = {p + "mixer_input"},
               .source_shape = Shape{apart ? ch : ch + vg, h},
               .rows         = Spans{{start, start + rows}}});
    }
    // [beta | alpha]: the GGUF's in_proj_ba rows, or in_proj_b and in_proj_a.
    for (const auto& [role, start, leaf] :
         {std::tuple{"b_projection", std::uint64_t{0}, "in_proj_b.weight"},
          std::tuple{"a_projection", nv, "in_proj_a.weight"}}) {
        if (hf) {
            b.add(p + "gdn/" + role, l + leaf, {nv, h}, {.inputs = {p + "mixer_input"}});
            continue;
        }
        b.add(p + "gdn/" + role, l + "in_proj_ba.weight", {nv, h},
              {.inputs       = {p + "mixer_input"},
               .source_shape = Shape{2 * nv, h},
               .rows         = Spans{{start, start + nv}}});
    }
    b.add(p + "gdn/convolution", l + "conv1d.weight", {taps, ch},
          {.direct       = QType::FP32,
           .source_shape = Shape{ch, 1, taps},
           .transpose    = std::vector<std::size_t>{2, 0, 1}});
    b.vector(p + "gdn/a_log", l + "A_log", {nv});
    b.vector(p + "gdn/dt_bias", l + "dt_bias", {nv});
    b.vector(p + "gdn/norm", l + "norm.weight", {dv}); // a plain gamma in both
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
    const bool hf = b.names().hf;
    b.add(p + "ple/key", e + (hf ? "key_proj.weight" : "key.weight"), {hc, h},
          {.inputs = {p + "ple/gathered"}});
    b.add(p + "ple/value", e + (hf ? "value_proj.weight" : "value.weight"), {h, h},
          {.inputs = {p + "ple/gathered"}});
    b.group({p + "ple/key", p + "ple/value"});
    for (const char* role : {"norm_key", "norm_query", "norm_conv"}) {
        b.norm(p + "ple/" + role, e + role + ".weight", {hc});
    }
    const auto taps = count(c, "ple_conv_kernel");
    // Channel-major (conv[k + taps c]) as qwen4_ple_post reads it, unlike the taps-major GDN conv.
    b.add(p + "ple/convolution", e + "conv1d.weight", {hc, taps},
          {.direct       = QType::FP32,
           .source_shape = Shape{hc, 1, taps},
           .transpose    = std::vector<std::size_t>{0, 2, 1}});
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
    // An expert's matrices by themselves, or all of them stacked in one tensor a role, gate rows
    // above up rows, as an MTP block kept in BF16 beside NVFP4 layers has them.
    const bool fused = b.has(sp + "experts.gate_up_proj");
    for (std::uint64_t expert = 0; expert < e; ++expert) {
        const auto ep = m + "experts/" + std::to_string(expert) + "/";
        const auto sx = sp + "experts." + std::to_string(expert) + ".";
        for (const std::uint64_t up : {0, 1}) {
            const char* role = up == 0 ? "gate" : "up";
            const auto first = (2 * expert + up) * ir;
            if (fused) {
                b.add(ep + role, sp + "experts.gate_up_proj", {ir, h},
                      {.inputs       = {p + "ffn_input"},
                       .source_shape = Shape{e * 2 * ir, h},
                       .rows         = Spans{{first, first + ir}}});
            } else {
                b.add(ep + role, sx + role + "_proj.weight", {ir, h},
                      {.inputs = {p + "ffn_input"}});
            }
            gate_up.push_back(ep + role);
        }
        if (fused) {
            b.add(ep + "down", sp + "experts.down_proj", {h, ir},
                  {.inputs       = {ep + "product"},
                   .source_shape = Shape{e * h, ir},
                   .rows         = Spans{{expert * h, (expert + 1) * h}}});
        } else {
            b.add(ep + "down", sx + "down_proj.weight", {h, ir}, {.inputs = {ep + "product"}});
        }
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
    const bool hf = b.names().hf;
    mixer(b, p + "hc_attention/", s + (hf ? "attn_hyper_connection." : "hc_attn."), c);
    mixer(b, p + "hc_ffn/", s + (hf ? "mlp_hyper_connection." : "hc_ffn."), c);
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
    return architecture == "Qwen4MoeForCausalLM" ||
           architecture == "Qwen4MoeForConditionalGeneration" ||
           architecture == "Qwen4ForConditionalGeneration" || architecture == "Qwen4ForCausalLM" ||
           architecture == "Qwen4ExpForConditionalGeneration" ||
           architecture == "Qwen4ExpForCausalLM";
}

Model build_qwen4_model(const Checkpoint& base, const std::vector<std::string>& components,
                        const std::map<std::string, const Checkpoint*>& companions,
                        const ResourceOverrides& overrides) {
    const std::set<std::string> selected(components.begin(), components.end());
    if (!selected.contains("text") ||
        std::any_of(selected.begin(), selected.end(), [](const std::string& c) {
            return c != "text" && c != "mtp" && c != "dflash2";
        })) {
        throw std::runtime_error("--components: a Qwen4 model has text, mtp and dflash2");
    }
    if (selected.contains("dflash2") && !companions.contains("dflash2")) {
        throw std::runtime_error("selected dflash2 requires its source");
    }
    const Names names = names_of(base.config());
    Model model;
    model.components["text"]["config"] = text_config(base);
    const bool mtp                     = selected.contains("mtp");
    if (mtp && model.components["text"]["config"].value("mtp_num_hidden_layers", 0) != 1) {
        throw std::runtime_error("qwen4: --components mtp needs the checkpoint's one MTP block");
    }
    // The source's MTP blocks, before a text-only conversion drops the field: the compress ratios
    // below lose the MTP block's entry with it.
    const auto source_mtp =
        model.components["text"]["config"].value("mtp_num_hidden_layers", std::int64_t{0});
    if (!mtp) { model.components["text"]["config"].erase("mtp_num_hidden_layers"); }
    if (mtp) {
        model.components["mtp"] =
            OJson{{"config", OJson{{"architectures", OJson::array({"Qwen4MoeMTP"})}}},
                  {"target", "text"}};
    }
    // The Hugging Face checkpoint keeps its tiktoken tokenizer at the top and the
    // tokenizers-library files under tokenizer-compat/: those are the ones read.
    ResourceOverrides resources = overrides;
    const auto compat           = base.root() / "tokenizer-compat";
    if (names.hf && !std::filesystem::exists(base.root() / "tokenizer.json") &&
        std::filesystem::exists(compat / "tokenizer.json")) {
        for (const char* role :
             {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}) {
            const bool overridden = std::any_of(overrides.begin(), overrides.end(),
                                                [&](const auto& o) { return o.first == role; });
            if (!overridden && std::filesystem::exists(compat / role)) {
                resources.emplace_back(role, compat / role);
            }
        }
    }
    load_resources(model, base.root(), model.config()["vocab_size"].get<std::uint64_t>(), resources,
                   nullptr, resource_fallbacks(base));
    const auto& c = model.config();
    if (!mtp && source_mtp > 0 && c.contains("compress_ratios")) {
        // The MTP block's ratio goes with the block, here dropped by --components=text (a
        // checkpoint without one, such as Qwen3.8-Flash-Next's main GGUF alone, names its trunk's
        // only).
        auto& ratios = model.components["text"]["config"]["compress_ratios"];
        ratios.erase(ratios.size() - 1);
    }
    Builder b(model, base, names);
    const auto t = names.text;
    const auto h = count(c, "hidden_size");
    const auto r = count(c, "vocab_size");
    b.add("text/token_embedding", t + "embed_tokens.weight", {r, h});
    std::vector<std::string> head_inputs = {"text/final_hidden"};
    if (mtp) { head_inputs.push_back("mtp/final_hidden"); }
    if (selected.contains("dflash2")) { head_inputs.push_back("dflash2/final_hidden"); }
    b.add("text/output_head",
          c.value("tie_word_embeddings", false) ? t + "embed_tokens.weight" : "lm_head.weight",
          {r, h}, {.inputs = head_inputs});
    mixer(b, "text/hc_head/", t + (names.hf ? "hyper_connection_mixer." : "hc_head."), c);
    if (const auto* rows = member(c, "ple_table_rows")) {
        // The engram table: 160M rows the PLE layer gathers 16 of a token. The GGUF's is kept as
        // stored (a table like the token embedding: keep_published keeps its blocks); the
        // checkpoint's FP8 shards are read as one table times their scale (the recipe stores it
        // q8_g32_fp16).
        const Shape shape{rows->get<std::uint64_t>(), count(c, "ple_dim")};
        if (names.hf) {
            const auto* text      = member(base.config(), "text_config");
            const HfPle ple       = hf_ple(base, text ? *text : base.config());
            const auto scale_name = ple.prefix + "ple_embedding.ngram_embedding.weight_scale";
            b.custom("text/ple_table", shape, [ple, scale_name, shape](const Checkpoint& selected) {
                float scale = 1.0F;
                if (selected.has(scale_name)) {
                    tensor_source(selected, scale_name, {1})->values_f32(0, 1, &scale, nullptr);
                }
                return fp8_stacked_source(selected, ple.shards, scale, shape);
            });
        } else {
            b.add("text/ple_table", "model.ple.embed_tokens.weight", shape);
            if (base.has("model.ple.embed_scale")) {
                b.vector("text/ple_table_scale", "model.ple.embed_scale", {1});
            }
        }
    }
    const auto& types     = c["layer_types"];
    const auto ple_layers = c.value("ple_layers", OJson::array());
    for (std::size_t i = 0; i < types.size(); ++i) {
        const bool ple_layer =
            std::find(ple_layers.begin(), ple_layers.end(), OJson(i)) != ple_layers.end();
        block(b, model, "text/layers/" + std::to_string(i) + "/",
              t + "layers." + std::to_string(i) + ".", c, types[i] == "full_attention", ple_layer);
    }
    if (mtp) {
        if (names.hf) {
            // eh_proj = [fc_embedding | fc_hidden] by columns (llama.cpp's conversion).
            b.add("mtp/input_projection", "mtp.fc_embedding.weight", {h, 2 * h},
                  {.inputs = {"mtp/stem_input"}, .beside = "mtp.fc_hidden.weight"});
        } else {
            b.add("mtp/input_projection", "mtp.fc.weight", {h, 2 * h},
                  {.inputs = {"mtp/stem_input"}});
        }
        b.norm("mtp/embedding_norm", "mtp.pre_fc_norm_embedding.weight", {h});
        b.norm("mtp/hidden_norm", "mtp.pre_fc_norm_hidden.weight", {count(c, "hc_count") * h});
        mixer(b, "mtp/hc_head/", names.hf ? "mtp.hyper_connection_mixer." : "mtp.hc_head.", c);
        block(b, model, "mtp/layers/0/", "mtp.layers.0.", c, true, false);
    }
    // A DFlash2 drafter (nxtlvltech/DBlaze-FT-Qwen4-35B-A3B, RadixArk/Qwen4-35B-A3B-Dflash2):
    // Qwen 3.5's drafter component; its feature of a target layer is the row the next layer reads.
    if (selected.contains("dflash2")) {
        add_qwen_drafter(model, *companions.at("dflash2"), "dflash2");
    }
    return model;
}

bool is_qwen4_recipe(std::string_view name) noexcept {
    return name == "qwen4_published" || is_qwen4_own_quantization(name);
}

bool is_qwen4_own_quantization(std::string_view name) noexcept {
    return name == "qwen4_q4" || name == "qwen4_q4_q8" || name == "qwen4_nvfp4";
}

namespace {

// NInferno's own quantizations of the Hugging Face checkpoint (a ~60 GB BF16 / FP8 model) for a
// 24-32 GB card, as qwen3_6_35b_a3b quantizes Qwen3.6-35B-A3B. The routed experts (trunk and MTP)
// 4-bit: q4_g64_fp16, or round-to-nearest NVFP4 with one divisor a layer's bank and BF16
// activations. Every other projection (attention, GDN, shared experts, the indexer, PLE) at
// `rest`, the token embedding at `embedding`, the hyper-connection mixers Q8, the head Q6. The
// routers, the GDN a/b projections, the norms, the convolutions and the GDN vectors as published;
// the engram table q8_g32_fp16 (the plan keeps it in host memory where the card is short). The FP8
// experts are decoded on purpose (their decode is declared): the artifact is NInferno's own
// quantization, recorded so in its provenance (convert.cpp: as --maintainer-quantize).
//   qwen4_q4 (the checkpoint's default): Q4 experts, the rest Q6 - about 19.3 GB on the Device,
//     32K context on a 24 GB card that drives a display under Windows (its 3 GB reserve);
//   qwen4_q4_q8: Q4 experts, the rest Q8 (19.9 GB: 32K on a headless 24 GB or a 32 GB card);
//   qwen4_nvfp4: NVFP4 experts, the rest Q8 (20.8 GB; Blackwell's native FP4 path, 32 GB cards).
struct Consumer {
    bool nvfp4      = false;
    QType rest      = QType::Q6_G64_FP16;
    QType embedding = QType::Q6_G64_FP16; // the embedding gathers read Q6, Q8, BF16, FP8 rows
};

Consumer consumer_of(std::string_view name) {
    if (name == "qwen4_q4_q8") { return {false, QType::Q8_G32_FP16, QType::Q8_G32_FP16}; }
    if (name == "qwen4_nvfp4") { return {true, QType::Q8_G32_FP16, QType::Q8_G32_FP16}; }
    return {};
}

void consumer_recipe(std::string_view name, Model& model, Recipe& recipe, const Checkpoint& base) {
    if (base.gguf() != nullptr) {
        throw std::runtime_error("it quantizes the Hugging Face checkpoint; a GGUF runs as "
                                 "published (qwen4_published)");
    }
    const Consumer c         = consumer_of(name);
    const std::string reason = "requantized by " + std::string(name) +
                               " to fit a 24-32 GB card (NInferno's own quantization)";
    const auto declared = [&](std::size_t i) {
        const auto& p = model.parameters[i];
        return select_rows(p.source, {{0, p.shape[0]}}, reason);
    };
    // A 64-value grouped format where K is whole groups of 64, else Q8 (groups of 32).
    const auto grouped = [&](std::size_t i, QType format) {
        const auto& shape = model.parameters[i].shape;
        if (format != QType::Q8_G32_FP16 && shape.back() % 64 != 0) { format = QType::Q8_G32_FP16; }
        recipe.assign(i, format, Method::GroupedAbsmax);
    };
    const auto routed = [&](std::size_t i) {
        return model.parameters[i].name.find("/moe/experts/") != std::string::npos;
    };
    if (c.nvfp4) {
        for (const auto bank : model.expert_banks) {
            const auto& group = model.packing_groups[bank];
            std::vector<SourcePtr> sources;
            for (const auto i : group) { sources.push_back(declared(i)); }
            for (std::size_t m = 0; m < group.size(); ++m) {
                recipe.assign(group[m], QType::NVFP4, Method::ImportEncoded,
                              nvfp4_rounded_source(sources[m], sources));
                recipe.set_policy(group[m], ActivationPolicy::A16Only);
            }
        }
    }
    for (std::size_t i = 0; i < model.parameters.size(); ++i) {
        const auto& parameter = model.parameters[i];
        const auto& name      = parameter.name;
        if (name.starts_with("dflash2/")) { continue; } // qwen_drafter_recipe's
        if (name == "text/token_embedding") {
            grouped(i, c.embedding);
            continue;
        }
        if (name == "text/ple_table") {
            recipe.assign(i, QType::Q8_G32_FP16, Method::GroupedAbsmax);
            continue;
        }
        if (!parameter.projection()) { continue; }
        if (name.ends_with("/gdn/a_projection") || name.ends_with("/gdn/b_projection")) {
            recipe.separate_parameter(i);
            continue;
        }
        if (name.ends_with("/moe/router") || name.ends_with("/moe/shared_score")) { continue; }
        if (name == "text/output_head") {
            grouped(i, QType::Q6_G64_FP16);
            continue;
        }
        // The hyper-connection mixers: Q8, which the fused mixer kernels read (ops/qwen4_hc: Q8_0,
        // BF16 or ggml K-quants, not the 64-value groups).
        if (name.find("/hc_") != std::string::npos) {
            recipe.assign(i, QType::Q8_G32_FP16, Method::GroupedAbsmax);
            continue;
        }
        if (routed(i)) {
            if (!c.nvfp4) {
                recipe.assign(i, QType::Q4_G64_FP16, Method::GroupedAbsmax, declared(i));
            }
            continue;
        }
        grouped(i, c.rest);
    }
    qwen_drafter_recipe(model, recipe);
}

} // namespace

void apply_qwen4_recipe(std::string_view name, Model& model, Recipe& recipe,
                        const Checkpoint& base) {
    if (!is_qwen4_recipe(name) ||
        model.config().value("model_type", std::string()) != "qwen4_moe_text") {
        throw std::runtime_error(std::string(name) + " requires a Qwen4 text model");
    }
    if (is_qwen4_own_quantization(name)) {
        consumer_recipe(name, model, recipe, base);
        return;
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
    // The MoE op reads a bank, and the shared expert's gate over its up, as one stacked plane with
    // a divisor a matrix, which the automatic packing would keep apart.
    for (const auto& names : model.packing_groups) {
        if (std::all_of(names.begin(), names.end(), [&](std::size_t i) {
                const auto it = encoded.find(i);
                return it != encoded.end() && it->second.format == QType::NVFP4 &&
                       model.parameters[i].name.find("/moe/") != std::string::npos;
            })) {
            recipe.explicit_groups.push_back(names);
        }
    }
    // The MTP block a quantized checkpoint left in BF16 (kenwaylabs/Qwen4-35B-A3B-NVFP4) drafts in
    // Q8, half the bytes a draft step reads (DECISIONS 275); the target decides every token. Its
    // mixers, router and shared score stay as published, and so does all of a GGUF's.
    const bool left_wide = !encoded.empty() && names_of(base.config()).hf;
    for (std::size_t i = 0; i < model.parameters.size(); ++i) {
        const auto& parameter = model.parameters[i];
        const auto& n         = parameter.name;
        if (left_wide && n.starts_with("mtp/") && parameter.projection() && !encoded.contains(i) &&
            n.find("/hc_") == std::string::npos && !n.ends_with("/moe/router") &&
            !n.ends_with("/moe/shared_score")) {
            recipe.assign(i, QType::Q8_G32_FP16, Method::GroupedAbsmax);
        }
    }
    qwen_drafter_recipe(model, recipe);
    for (std::size_t i = 0; i < model.parameters.size(); ++i) {
        const auto& n = model.parameters[i].name;
        if (n.ends_with("/gdn/a_projection") || n.ends_with("/gdn/b_projection")) {
            recipe.separate_parameter(i);
        }
        // The Hugging Face checkpoint's FP8 engram table (a derived source, no stored words to
        // keep): 8 bits a value in groups of 32, its own scale folded in.
        if (n == "text/ple_table" && names_of(base.config()).hf) {
            recipe.assign(i, QType::Q8_G32_FP16, Method::GroupedAbsmax);
        }
    }
}

std::string default_qwen4_recipe(const OJson& config, bool nvfp4) {
    // The Hugging Face checkpoint (BF16 and FP8, ~60 GB) as NInferno's consumer quantization;
    // a GGUF, and a checkpoint its publisher has brought to four bits, as published.
    return names_of(config).hf && !nvfp4 ? "qwen4_q4" : "qwen4_published";
}

} // namespace ninferno::convert
