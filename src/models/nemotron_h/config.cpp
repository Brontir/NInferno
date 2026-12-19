#include "models/nemotron_h/config.h"

#include "models/common/config_json.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ninferno::models::nemotron_h {
namespace {

[[noreturn]] void fail(const std::string& what) {
    throw std::invalid_argument("nemotron_h config: " + what);
}

float number(const artifact::Json& c, const char* key, float fallback) {
    if (!c.contains(key)) { return fallback; }
    if (!c.at(key).is_number()) { fail(std::string(key) + " must be a number"); }
    const double v = c.at(key).get<double>();
    if (!std::isfinite(v) || v < 0) { fail(std::string(key) + " must be finite and >= 0"); }
    return static_cast<float>(v);
}

const artifact::Json& object(const artifact::Json& c, const char* key) {
    if (!c.contains(key) || !c.at(key).is_object()) { fail(std::string(key) + " must be an object"); }
    return c.at(key);
}

// The routed MoE of the trunk and of the MTP drafter (resolve_nemotron_h_moe in the converter).
MoeSpec parse_moe(const artifact::Json& e, std::int32_t hidden_size) {
    MoeSpec moe;
    moe.experts = json_dimension_i32(e, "num_experts");
    moe.inter   = json_dimension_i32(e, "moe_intermediate_size");
    moe.input   = e.contains("expert_input_size") ? json_dimension_i32(e, "expert_input_size") : hidden_size;
    if (moe.input < hidden_size && !e.contains("latent_size")) {
        fail("expert_input_size must be >= hidden_size");
    }
    moe.shared_inter    = json_dimension_i32(e, "shared_intermediate_size");
    moe.op.top_k        = json_dimension_i32(e, "num_experts_per_tok");
    moe.op.scoring      = ops::MoeScoring::Sigmoid;
    moe.op.renormalize  = e.value("renormalize", true);
    moe.op.routed_scale = number(e, "routed_scaling_factor", 1.0F);
    moe.op.activation   = ops::MoeActivation::Relu2;
    if (e.value("scoring", std::string("sigmoid")) != "sigmoid" ||
        e.value("activation", std::string("relu2")) != "relu2") {
        fail("the MoE must score by sigmoid and activate by relu2");
    }
    return moe;
}

} // namespace

std::uint32_t Config::count(Block kind) const noexcept {
    return static_cast<std::uint32_t>(std::count(blocks.begin(), blocks.end(), kind));
}

// Mistral 5 (NemoChonk, model_type "nemochonk", src/convert/nemochonk.cpp): GDP / attention mixers
// with a shortcut MoE beside some of them, dense relu^2 FFNs, a three-stream wide residual.
Config parse_nemochonk(const artifact::Json& c) {
    Config out;
    out.variant         = Variant::NemoChonk;
    out.hidden_size     = json_dimension_i32(c, "hidden_size");
    out.vocab_size      = json_dimension_i32(c, "vocab_size");
    out.layers          = json_dimension_i32(c, "num_hidden_layers");
    out.max_positions   = json_dimension_i32(c, "max_position_embeddings");
    out.rms_norm_eps    = json_positive_float(c, "rms_norm_eps");
    out.query_heads     = json_dimension_i32(c, "num_attention_heads");
    out.kv_heads        = json_dimension_i32(c, "num_key_value_heads");
    out.head_dim        = json_dimension_i32(c, "head_dim");
    out.attention_scale = json_positive_float(c, "attention_scale");
    out.mlp_inter       = json_dimension_i32(c, "intermediate_size");
    if (out.query_heads % out.kv_heads != 0) { fail("query heads must be a multiple of kv heads"); }
    const auto& types = c.at("layer_types");
    if (!types.is_array() || static_cast<std::int32_t>(types.size()) != out.layers) {
        fail("layer_types must name every layer");
    }
    for (const auto& t : types) {
        const auto kind = t.get<std::string>();
        const bool moe  = kind == "gdp_moe" || kind == "attention_moe";
        if (kind == "gdp" || kind == "gdp_moe") {
            out.blocks.push_back(Block::Gdp);
        } else if (kind == "attention" || kind == "attention_moe") {
            out.blocks.push_back(Block::Attention);
        } else if (kind == "mlp") {
            out.blocks.push_back(Block::Mlp);
        } else if (kind == "none") {
            out.blocks.push_back(Block::Moe); // the E half of a shortcut block: no weights
        } else {
            fail("unknown nemochonk layer type " + kind);
        }
        out.shortcut_moe.push_back(moe);
    }
    const auto& g       = object(c, "gdp");
    out.gdp.heads       = json_dimension_i32(g, "heads");
    out.gdp.key_dim     = json_dimension_i32(g, "key_head_dim");
    out.gdp.value_dim   = json_dimension_i32(g, "value_head_dim");
    out.gdp.householder = json_dimension_i32(g, "householder");
    if (out.gdp.key_dim != 128 || out.gdp.value_dim > 128 || out.gdp.value_dim % 8 != 0) {
        fail("GDP runs on the GDN Ops: key width 128, value width at most 128");
    }
    // The GDP layers' state images in the Mamba2 shape (state_shape): heads x 128 x 128 FP32 and a
    // convolution of q, k and v (inner + 2 groups x state channels).
    const std::int32_t rest = out.gdp.conv_channels() - out.gdp.heads * 128;
    if (rest <= 0 || rest % 256 != 0) {
        fail("GDP convolution channels outside the state image shape");
    }
    out.mamba.geometry.heads    = out.gdp.heads;
    out.mamba.geometry.head_dim = 128;
    out.mamba.geometry.state    = 128;
    out.mamba.geometry.groups   = rest / 256;
    out.mamba.conv_bias         = false;
    out.mtp_depth               = c.value("mtp_depth", 0);
    const auto& ix              = object(c, "indexer");
    out.indexer_heads           = json_dimension_i32(ix, "heads");
    out.indexer_dim             = json_dimension_i32(ix, "head_dim");
    out.indexer_top_k           = json_dimension_i32(ix, "top_k");
    // Dense attention is the DSA's exact form while a query sees at most top_k keys: until the
    // indexer runs (#1608), a request holds at most top_k tokens (plan_facts caps the plan's
    // context the same way).
    out.max_positions      = std::min(out.max_positions, out.indexer_top_k);
    const auto& w          = object(c, "wide_residual");
    out.wide.streams       = json_dimension_i32(w, "streams");
    out.wide.max_forget    = number(w, "max_forget", 0.0F);
    out.moe                = parse_moe(object(c, "moe"), out.hidden_size);
    out.moe.latent         = json_dimension_i32(object(c, "moe"), "latent_size");
    out.moe.input          = out.moe.latent;
    out.moe.op.relu2_clamp = number(c, "relu2_clamp", 0.0F);
    if (out.count(Block::Attention) == 0) {
        fail("the Program keeps a sequence's context in attention layers; this model has none");
    }
    return out;
}

Config parse_config(const artifact::Json& c) {
    if (c.is_object() && c.value("model_type", std::string()) == "nemochonk") {
        return parse_nemochonk(c);
    }
    if (!c.is_object() || c.value("model_type", std::string()) != "nemotron_h") {
        fail("model_type must be nemotron_h");
    }
    Config out;
    out.hidden_size     = json_dimension_i32(c, "hidden_size");
    out.vocab_size      = json_dimension_i32(c, "vocab_size");
    out.layers          = json_dimension_i32(c, "num_hidden_layers");
    out.max_positions   = json_dimension_i32(c, "max_position_embeddings");
    out.rms_norm_eps    = json_positive_float(c, "rms_norm_eps");
    out.query_heads     = json_dimension_i32(c, "num_attention_heads");
    out.kv_heads        = json_dimension_i32(c, "num_key_value_heads");
    out.head_dim        = json_dimension_i32(c, "head_dim");
    out.attention_scale = json_positive_float(c, "attention_scale");
    if (out.query_heads % out.kv_heads != 0) { fail("query heads must be a multiple of kv heads"); }

    const auto& types = c.at("layer_types");
    if (!types.is_array() || static_cast<std::int32_t>(types.size()) != out.layers) {
        fail("layer_types must name every layer");
    }
    for (const auto& t : types) {
        const auto kind = t.get<std::string>();
        if (kind == "mamba") {
            out.blocks.push_back(Block::Mamba);
        } else if (kind == "attention") {
            out.blocks.push_back(Block::Attention);
        } else if (kind == "moe") {
            out.blocks.push_back(Block::Moe);
        } else {
            fail("unknown block type " + kind);
        }
    }

    const auto& m          = object(c, "mamba");
    auto& g                = out.mamba.geometry;
    g.heads                = json_dimension_i32(m, "num_heads");
    g.head_dim             = json_dimension_i32(m, "head_dim");
    g.groups               = json_dimension_i32(m, "n_groups");
    g.state                = json_dimension_i32(m, "state_size");
    g.dt_min               = number(m, "dt_min", 0.0F);
    g.dt_max               = number(m, "dt_max", 0.0F);
    out.mamba.conv_bias    = m.value("conv_bias", true);
    if (json_dimension_i32(m, "conv_kernel") != 4) { fail("conv_kernel must be 4"); }
    if (g.heads % g.groups != 0) { fail("mamba heads must be a multiple of n_groups"); }

    out.moe = parse_moe(object(c, "moe"), out.hidden_size);
    if (out.count(Block::Attention) == 0) {
        fail("the Program keeps a sequence's context in attention layers; this model has none");
    }
    return out;
}

MtpConfig parse_mtp_config(const artifact::Json& c) {
    if (!c.is_object() || c.value("model_type", std::string()) != "nemotron_h_mtp") {
        fail("model_type must be nemotron_h_mtp");
    }
    MtpConfig out;
    out.hidden_size     = json_dimension_i32(c, "hidden_size");
    out.vocab_size      = json_dimension_i32(c, "vocab_size");
    out.max_positions   = json_dimension_i32(c, "max_position_embeddings");
    out.rms_norm_eps    = json_positive_float(c, "rms_norm_eps");
    out.layer_norm_eps  = json_positive_float(c, "layer_norm_eps");
    out.query_heads     = json_dimension_i32(c, "num_attention_heads");
    out.kv_heads        = json_dimension_i32(c, "num_key_value_heads");
    out.head_dim        = json_dimension_i32(c, "head_dim");
    if (out.query_heads % out.kv_heads != 0) {
        fail("query heads must be a multiple of kv heads");
    }

    out.moe = parse_moe(object(c, "moe"), out.hidden_size);
    return out;
}

} // namespace ninferno::models::nemotron_h
