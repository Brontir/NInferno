#include "ops/softmax_attention/common/causal_geometry.h"
#include "core/device_traits.h"
#include "product/plan/plan_facts.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "artifact/routed_experts.h"
#include "convert/dense.h"
#include "convert/drafters.h"
#include "convert/expert_layout.h"
#include "convert/formats.h"
#include "convert/ggml_quants.h"
#include "convert/gguf.h"
#include "convert/gguf_resources.h"
#include "core/device_class.h"
#include "core/dflash_ring.h"
#include "core/format_facts.h"
#include "core/host_memory.h"
#include "core/sha256.h"
#include "core/ggml_frag.h"
#include "core/machine_facts.h"
#include "core/moe_w4a8_blocks.h"
#include "core/weight_view.h"
#include "spec/artifact_round_facts.h"
#include "spec/manifest.h"
#include "spec/pairs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <array>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <functional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <system_error>
#include <vector>

namespace ninferno::product {
namespace {

using nlohmann::json;

// ---- JSON readers: a metadata or config value that is not a number reads as the fallback (a
// null sliding_window, a string where a count was expected), never as an error: these facts plan,
// the converter refuses.

double number(const json& j, const std::string& key, double fallback = 0) {
    const auto it = j.find(key);
    return it != j.end() && it->is_number() ? it->get<double>() : fallback;
}

// A count that may be a per-layer array (GGUF head_count_kv, feed_forward_length): the layer's
// value, the scalar for every layer, else the fallback.
double at_layer(const json& j, const std::string& key, std::size_t layer, double fallback = 0) {
    const auto it = j.find(key);
    if (it == j.end()) { return fallback; }
    if (it->is_array()) {
        return layer < it->size() && (*it)[layer].is_number() ? (*it)[layer].get<double>() : 0.0;
    }
    return it->is_number() ? it->get<double>() : fallback;
}

// The largest value of a per-layer count (the widest layer), or the scalar.
double widest(const json& j, const std::string& key, double fallback = 0) {
    const auto it = j.find(key);
    if (it == j.end()) { return fallback; }
    if (it->is_array()) {
        double out = 0;
        for (const auto& v : *it) { out = std::max(out, v.is_number() ? v.get<double>() : 0.0); }
        return out;
    }
    return it->is_number() ? it->get<double>() : fallback;
}

bool truthy(const json& v) {
    if (v.is_boolean()) { return v.get<bool>(); }
    if (v.is_number()) { return v.get<double>() != 0; }
    return false;
}

std::string lower(std::string_view text) {
    std::string out(text);
    std::transform(out.begin(), out.end(), out.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return out;
}

std::string trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) { return {}; }
    const auto last = text.find_last_not_of(" \t\r\n");
    return std::string(text.substr(first, last - first + 1));
}

bool starts_with(std::string_view text, std::string_view prefix) {
    return text.substr(0, prefix.size()) == prefix;
}

std::uint32_t u32(double value) { return value > 0 ? static_cast<std::uint32_t>(value) : 0; }

// ---- The shape every source reads into, then one arithmetic for all of them.

struct Geometry {
    std::string architecture, model_type;
    std::uint32_t context = 0, layers = 0, hidden = 0, vocab = 0;
    // The attention layers' projections, each at its own widths (add_attention): Gemma 4's
    // full layers are twice as wide as its sliding ones.
    double attention_params = 0;
    // What a token attends with: heads x (key + value) summed over the full layers and over the
    // sliding ones (PlanTargetShape).
    double full_attention_width = 0, sliding_attention_width = 0;
    std::uint32_t full_layers = 0, full_kv_total = 0, full_key = 0, full_value = 0;
    std::uint32_t sliding_layers = 0, sliding_kv_total = 0, sliding_key = 0, sliding_value = 0;
    // Every layer that attends, its own KV or an earlier layer's (num_kv_shared_layers).
    std::uint32_t full_attending = 0, sliding_attending = 0;
    // The projections and the feed-forward widths of the layers with keys and values of their own
    // (PlanTargetShape::prompt_params): Gemma 4 E2B's other layers are twice as wide.
    double own_attention_params = 0, own_ffn = 0;
    std::uint32_t window = 0;
    // Layers by kind for the parameter count: attention (a layer reading another's KV counts
    // here, with no KV of its own), recurrent mixers, feed-forward.
    std::uint32_t attention_layers = 0, recurrent_layers = 0, ffn_layers = 0;
    double ssm_inner = 0, ssm_state = 0, ssm_groups = 0, ssm_heads = 0, ssm_conv = 0;
    double ffn = 0, experts = 0, experts_used = 0, expert_ffn = 0, shared_ffn = 0;
    double ffn_matrices       = 3;     // gate, up, down; NemotronH's relu^2 experts have no gate
    // Each attention layer's projections (add_attention): queries, keys and values as one call,
    // the output as another.
    std::vector<runtime::PlanLinear> attention_linears;
    std::vector<double> attention_queries; // each qkv call's query width (heads x key)
    bool dense_beside_experts = false; // Gemma 4 MoE: every layer runs its MLP and its experts
    bool tied = false, mtp = false;
    // The first attention layer's query heads, and the per-layer input width (Gemma 4 PLE;
    // ple_known: the source says whether it has one).
    double query_heads = 0, ple_width = 0;
    bool ple_known = false;
    // Inkling 2: its convolution history's channels a visit slot (keys, values, the attention and
    // the expert outputs). Its full_layers / sliding_layers count visit slots, not layers.
    std::int32_t conv_channels = 0;
    // The layer visits a token makes beyond one a layer (Inkling 2's looped core: PlanTargetShape::
    // revisit_share over the layers), and the layers it makes them to.
    double revisits = 0;
    spec::LayerLoop loop;
    // Qwen4 (qwen4_extras): the hyper-connection streams and their mixers' rank, the QSA indexer's
    // query heads and key width, and the PLE convolution's history rows (0: no PLE layer).
    std::uint32_t hc_streams = 0, hc_low_rank = 0, indexer_heads = 0, indexer_key = 0;
    std::uint32_t indexer_ratio = 0; // cells a pooled key covers (compress ratio)
    std::uint32_t nemochonk_index_key = 0; // NemoChonk: the DSA indexer's key width a position
    std::uint32_t ple_conv_rows = 0;
    // The rest of Qwen4's geometry (runtime::PlanQwen4Geometry): the keys the indexer keeps, the
    // PLE n-gram, its heads a gram, a table row's width and the convolution's taps (0: no PLE).
    std::uint32_t indexer_top_k = 0, ple_ngram = 0, ple_heads_per_ngram = 0, ple_dim = 0;
    std::uint32_t ple_taps = 0;
    bool qwen4             = false; // qwen4_extras read the source
    // A text config's engram table elements (rows x row width; a Hugging Face config's rows
    // estimated as heads x ngram_vocab_size_base, the per-head ranges' sum within 0.01 %).
    double ple_table_elements = 0;
};

// Qwen4's mechanisms beside its Qwen 3.6 MoE geometry (models/qwen3_5/qwen4_config.h), from a GGUF
// header's qwen4exp.* keys (`gguf`) or a text config's (gguf_model.cpp map_qwen4exp writes them;
// Hugging Face's own spell hc_count and ple_layer_ids the same way).
void qwen4_extras(Geometry& g, const json& j, const std::string& p, bool gguf) {
    // A key: the GGUF's, else the artifact config's, else the Hugging Face config's spelling.
    const auto get = [&](const char* gguf_key, const char* config_key, const char* hf_key) {
        return gguf ? number(j, p + gguf_key) : number(j, config_key, number(j, hf_key));
    };
    g.hc_streams    = u32(get("hyper_connection.count", "hc_count", "hc_count"));
    g.hc_low_rank   = u32(get("hyper_connection.low_rank", "hc_low_rank", "hc_lowrank"));
    g.indexer_heads = u32(get("attention.indexer.head_count", "index_n_heads", "indexer_n_heads"));
    g.indexer_key = u32(get("attention.indexer.key_length", "index_head_dim", "indexer_head_dim"));
    // The compress ratio: one per block (the GGUF's array or scalar, the artifact's
    // compress_ratios, 0 on GDN blocks), or the checkpoint's indexer_compress_ratio.
    const auto ratios =
        j.find(gguf ? p + "attention.compress_ratios" : std::string("compress_ratios"));
    if (ratios != j.end() && ratios->is_array()) {
        for (const auto& r : *ratios) {
            if (r.is_number()) {
                g.indexer_ratio = std::max(g.indexer_ratio, u32(r.get<double>()));
            }
        }
    } else if (ratios != j.end() && ratios->is_number()) {
        g.indexer_ratio = u32(ratios->get<double>());
    } else if (!gguf) {
        g.indexer_ratio = u32(number(j, "indexer_compress_ratio"));
    }
    const auto layers = j.find(gguf ? p + "ple.layers" : std::string("ple_layers"));
    const auto hf     = j.find("ple_layer_ids");
    const bool ple    = (layers != j.end() && layers->is_array() && !layers->empty()) ||
                     (!gguf && hf != j.end() && hf->is_array() && !hf->empty());
    const double taps  = get("ple.conv_kernel", "ple_conv_kernel", "ple_conv_kernel_size");
    const double ngram = get("ple.ngram_size", "ple_ngram_size", "ngram_size");
    g.ple_conv_rows    = ple && taps > 1 && ngram > 0 ? u32((taps - 1) * ngram) : 0;
    g.qwen4            = true;
    g.indexer_top_k    = u32(get("attention.indexer.top_k", "index_topk", "indexer_budget"));
    // Heads a gram: the GGUF's ple.heads_per_ngram, the artifact's ple_heads_per_ngram (the
    // converters' spelling, convert/qwen4.cpp, gguf_model.cpp), the checkpoint's heads_per_ngram.
    const double per = get("ple.heads_per_ngram", "ple_heads_per_ngram", "heads_per_ngram");
    if (ple && ngram > 1 && per > 0) {
        g.ple_ngram           = u32(ngram);
        g.ple_heads_per_ngram = u32(per);
        g.ple_taps            = u32(taps);
        // A table row's width: the GGUF's embedding_length_per_layer_input, the artifact's
        // ple_dim, the checkpoint's ple_embed_dim over the heads (the gathered width).
        g.ple_dim =
            u32(gguf ? number(j, p + "embedding_length_per_layer_input")
                     : number(j, "ple_dim", number(j, "ple_embed_dim") / ((ngram - 1) * per)));
    }
    if (ple && !gguf) {
        const double heads   = (ngram - 1) * per;
        g.ple_table_elements = number(j, "ple_table_rows") > 0
                                   ? number(j, "ple_table_rows") * number(j, "ple_dim")
                                   : (heads > 0 ? heads * number(j, "ngram_vocab_size_base") *
                                                      (number(j, "ple_embed_dim") / heads)
                                                : 0);
    }
}

// One attention layer: its projections (queries and output at heads x key and heads x value; keys
// and values, one projection when the keys are the values, where it keeps its own) and its KV.
void add_attention(Geometry& g, bool sliding, bool own_kv, double heads, double kv_heads,
                   double key, double value, bool keys_are_values = false) {
    ++g.attention_layers;
    g.attention_params += g.hidden * heads * (key + value);
    const double kv = own_kv && kv_heads > 0 ? kv_heads * (keys_are_values ? key : key + value) : 0;
    g.attention_linears.push_back(
        {heads * key + kv, static_cast<double>(g.hidden), 1, false, false, runtime::LinearRole::AttentionIn});
    g.attention_queries.push_back(heads * key);
    g.attention_linears.push_back(
        {static_cast<double>(g.hidden), heads * value, 1, false, false, runtime::LinearRole::AttentionOut});
    (sliding ? g.sliding_attention_width : g.full_attention_width) += heads * (key + value);
    ++(sliding ? g.sliding_attending : g.full_attending);
    if (!own_kv || kv_heads <= 0) { return; } // reads an earlier layer's keys and values
    g.attention_params += g.hidden * kv_heads * (keys_are_values ? key : key + value);
    g.own_attention_params += g.hidden * (heads * (key + value) + kv);
    if (sliding) {
        ++g.sliding_layers;
        g.sliding_kv_total += u32(kv_heads);
        g.sliding_key   = u32(key);
        g.sliding_value = u32(value);
    } else {
        ++g.full_layers;
        g.full_kv_total += u32(kv_heads);
        g.full_key   = u32(key);
        g.full_value = u32(value);
    }
}

// The state the family's planner lays out (models::StateShape), from the geometry; an empty
// reason when the geometry names it whole.
std::string state_of(const Geometry& g, models::StateShape& s) {
    const auto per_layer = [](std::uint32_t total, std::uint32_t layers) -> std::int32_t {
        return layers != 0 && total % layers == 0 ? static_cast<std::int32_t>(total / layers) : 0;
    };
    const std::string& type = g.model_type;
    if (type == "qwen3_5_text" || type == "qwen3_5_moe_text") {
        s.family = models::StateFamily::Qwen35;
    } else if (type == "qwen4_moe_text") {
        s.family = models::StateFamily::Qwen4;
    } else if (type == "dense_decoder" || type == "moe_decoder") {
        s.family = models::StateFamily::DenseDecoder;
    } else if (type == "gemma4_text") {
        s.family = models::StateFamily::Gemma4;
    } else if (type == "nemotron_h" || type == "nemochonk") {
        s.family        = models::StateFamily::NemotronH;
        s.indexer_width = static_cast<std::int32_t>(g.nemochonk_index_key);
    } else if (type == "inkling2_text") {
        s.family = models::StateFamily::Inkling2;
    } else {
        return "no family serves the model";
    }
    if (g.hidden == 0 || g.vocab == 0) { return "the residual width or the vocabulary is unknown"; }
    s.hidden        = static_cast<std::int32_t>(g.hidden);
    s.output_rows   = static_cast<std::int32_t>(g.vocab);
    s.public_tokens = static_cast<std::int32_t>(g.vocab);
    s.layers        = g.layers;
    s.query_heads   = static_cast<std::int32_t>(g.query_heads);
    s.experts       = g.experts > 1 && g.experts_used > 0;
    s.layer_inputs  = g.ple_width > 0 && s.family == models::StateFamily::Gemma4;
    s.full_layers   = g.full_layers;
    s.kv_heads      = per_layer(g.full_kv_total, g.full_layers);
    s.head_dim      = static_cast<std::int32_t>(g.full_key);
    if (g.full_layers == 0 || s.kv_heads == 0 || s.head_dim == 0 || g.full_value != g.full_key) {
        return "the full-attention layers' geometry is unknown or not one for all of them";
    }
    if (g.sliding_layers != 0) {
        s.sliding_layers   = g.sliding_layers;
        s.sliding_kv_heads = per_layer(g.sliding_kv_total, g.sliding_layers);
        s.sliding_head_dim = static_cast<std::int32_t>(g.sliding_key);
        s.window           = g.window;
        if (s.sliding_kv_heads == 0 || s.sliding_head_dim == 0 ||
            g.sliding_value != g.sliding_key || g.window == 0) {
            return "the sliding layers' geometry is unknown or not one for all of them";
        }
    }
    switch (s.family) {
    case models::StateFamily::DenseDecoder:
        // One geometry for the pool and the rings.
        if (s.sliding_layers != 0 &&
            (s.sliding_kv_heads != s.kv_heads || s.sliding_head_dim != s.head_dim)) {
            return "the sliding layers' geometry differs from the full layers'";
        }
        break;
    case models::StateFamily::Gemma4:
        if (s.sliding_layers == 0) { return "a Gemma 4 model without sliding layers"; }
        // Without KV sharing the sliding rings are short (gemma4 Config::short_rings): every
        // attending layer owns its keys and values.
        if (g.full_attending == g.full_layers && g.sliding_attending == g.sliding_layers) {
            s.ring_call = models::kGemma4RingCallTokens;
        }
        break;
    case models::StateFamily::Qwen35:
    case models::StateFamily::Qwen4:
    case models::StateFamily::NemotronH:
        if (s.sliding_layers != 0) { return "sliding layers in a family without rings"; }
        break;
    case models::StateFamily::Inkling2:
        // A slot a visit: the full visits' pool, the sliding visits' rings, every visit's
        // convolution history (sequence_bytes.cpp inkling2_layout).
        if (s.sliding_layers == 0 || g.conv_channels <= 0) {
            return "an Inkling 2 model without sliding visits or convolution channels";
        }
        s.recurrent_layers = s.full_layers + s.sliding_layers;
        s.layers           = s.recurrent_layers;
        s.conv_channels    = g.conv_channels;
        return {};
    }
    const bool gdn =
        s.family == models::StateFamily::Qwen35 || s.family == models::StateFamily::Qwen4;
    if (s.family == models::StateFamily::Qwen4) {
        // The indexer's pooled keys in the pages (one key of indexer_key values a compress_ratio
        // cells: indexer_key / ratio values a cell; the open pool's raw keys sit in the runtime's
        // per-row tail), the PLE convolution's history (hc x hidden channels), the
        // hyper-connection streams.
        if (g.hc_streams < 2 || g.indexer_key == 0 || g.indexer_ratio == 0 ||
            g.indexer_key % g.indexer_ratio != 0) {
            return "the hyper-connection or QSA indexer geometry is unknown";
        }
        s.indexer_width = static_cast<std::int32_t>(g.indexer_key / g.indexer_ratio);
        if (s.head_dim == ops::detail::kCausalHeadDim &&
            ops::detail::causal_geometry_supported(s.query_heads, s.kv_heads)) {
            s.indexer_dense_keys = g.indexer_top_k + g.indexer_ratio - 1;
        }
        s.hc_streams    = static_cast<std::int32_t>(g.hc_streams);
        // The program's hidden is the whole residual (streams x hidden: the prefill and round
        // hidden buffers and the continuation hidden, which the MTP head reads), as the start's
        // state shape (program/planning/startup.cpp).
        s.hidden = static_cast<std::int32_t>(g.hc_streams * g.hidden);
        // The per-slot state plane: the PLE convolution history, then one aux row (the token
        // history and the QSA tails), as the start's (program/planning/startup.cpp).
        s.ple_conv_channels = static_cast<std::int32_t>(g.hc_streams * g.hidden);
        s.ple_conv_rows     = static_cast<std::int32_t>(g.ple_conv_rows + 1);
    }
    if (gdn || s.family == models::StateFamily::NemotronH) {
        const auto heads = static_cast<std::uint64_t>(g.ssm_heads);
        if (g.recurrent_layers == 0 || heads == 0 || g.ssm_state <= 0 || g.ssm_groups <= 0 ||
            static_cast<std::uint64_t>(g.ssm_inner) % heads != 0) {
            return "the recurrent mixers' geometry is unknown";
        }
        s.recurrent_layers = g.recurrent_layers;
        s.layers           = s.full_layers + s.recurrent_layers;
        if (g.nemochonk_index_key != 0) { s.indexer_dense_keys = g.indexer_top_k; }
        s.value_heads      = static_cast<std::int32_t>(heads);
        s.value_dim = static_cast<std::int32_t>(static_cast<std::uint64_t>(g.ssm_inner) / heads);
        s.key_heads = static_cast<std::int32_t>(g.ssm_groups);
        s.key_dim   = static_cast<std::int32_t>(g.ssm_state);
        // GatedDeltaNet's convolution kernel (Mamba2's layout keeps its own rows).
        s.conv_kernel = gdn ? static_cast<std::int32_t>(g.ssm_conv) : 0;
        if (gdn && s.conv_kernel < 2) {
            return "the recurrent mixers' convolution kernel is unknown";
        }
    } else if (g.recurrent_layers != 0) {
        return "recurrent layers in a family without them";
    }
    return {};
}

// count_params of ui/catalog.cpp, the same arithmetic (a CPU test of the UI checks its figures):
// attention, recurrent mixers (in-projection to x, z, B, C and the heads' gates, out) and
// feed-forward (dense or experts) each over the layers that have them, and the vocabulary tables.
PlanSourceFacts finish(const Geometry& g, std::uint64_t weight_bytes, runtime::WeightBasis basis) {
    PlanSourceFacts out;
    auto& m                  = out.model;
    m.model_type             = g.model_type;
    m.architecture           = g.architecture;
    m.native_context         = g.context;
    m.full_layers            = g.full_layers;
    m.full_kv_heads_total    = g.full_kv_total;
    m.full_key_dim           = g.full_key;
    m.full_value_dim         = g.full_value;
    m.sliding_layers         = g.sliding_layers;
    m.sliding_kv_heads_total = g.sliding_kv_total;
    m.sliding_key_dim        = g.sliding_key;
    m.sliding_value_dim      = g.sliding_value;
    m.window                 = g.sliding_layers != 0 ? g.window : 0;
    m.full_attending_layers    = g.full_attending;
    m.sliding_attending_layers = g.sliding_attending;
    m.recurrent_layers       = g.recurrent_layers;
    m.hidden                 = g.hidden;
    m.vocab                  = g.vocab;
    m.layers                 = g.layers;
    m.query_heads            = u32(g.query_heads);
    m.dense_ffn              = u32(g.ffn);
    m.experts                = u32(g.experts);
    m.experts_used           = u32(g.experts_used);
    m.ple_width              = u32(g.ple_width);
    m.ple_known              = g.ple_known;
    if (g.qwen4) {
        m.qwen4 = runtime::PlanQwen4Geometry{.hc_streams          = g.hc_streams,
                                             .hc_low_rank         = g.hc_low_rank,
                                             .indexer_heads       = g.indexer_heads,
                                             .indexer_key         = g.indexer_key,
                                             .indexer_top_k       = g.indexer_top_k,
                                             .compress_ratio      = g.indexer_ratio,
                                             .ple_ngram           = g.ple_ngram,
                                             .ple_heads_per_ngram = g.ple_heads_per_ngram,
                                             .ple_dim             = g.ple_dim,
                                             .ple_conv_kernel     = g.ple_taps,
                                             .mtp_layers          = g.mtp ? 1U : 0U};
    }
    m.weight_bytes           = weight_bytes;
    m.weight_basis           = basis;
    m.offline_reason         = state_of(g, m.state);
    m.offline_bytes          = m.offline_reason.empty();
    // One sequence's state: heads x key x value per layer (GatedDeltaNet v_heads * dk * dv, Mamba2
    // heads * head_dim * state: inner x state either way), and the BF16 convolution window over
    // x, B and C (inner + 2 * groups * state channels, conv_kernel - 1 rows).
    if (g.recurrent_layers != 0 && g.ssm_inner > 0 && g.ssm_state > 0) {
        const auto inner = static_cast<std::uint64_t>(g.ssm_inner);
        const auto state = static_cast<std::uint64_t>(g.ssm_state);
        const auto conv_rows =
            g.ssm_conv > 1 ? static_cast<std::uint64_t>(g.ssm_conv) - 1 : std::uint64_t{0};
        const auto channels        = inner + 2 * static_cast<std::uint64_t>(g.ssm_groups) * state;
        m.recurrent_state_elements = std::uint64_t{g.recurrent_layers} * inner * state;
        m.recurrent_conv_bytes     = std::uint64_t{g.recurrent_layers} * conv_rows * channels * 2;
    }
    // Inkling 2: every visit slot's ring of BF16 inputs (sequence_bytes.cpp), four of them
    // without a drafter.
    if (g.conv_channels > 0) {
        m.recurrent_conv_bytes = std::uint64_t{m.state.recurrent_layers} * 4 *
                                 static_cast<std::uint64_t>(g.conv_channels) * 2;
    }
    const bool moe           = g.experts > 1 && g.experts_used > 0 && g.expert_ffn > 0;
    const double dense_width = !moe || g.dense_beside_experts ? g.ffn : 0;
    m.ffn_active = u32(moe ? g.experts_used * g.expert_ffn + g.shared_ffn + dense_width : g.ffn);

    auto& s             = out.shape;
    s.hidden_size       = g.hidden;
    s.num_hidden_layers = g.layers;
    s.vocab_size        = g.vocab;
    s.experts           = moe ? static_cast<int>(g.experts) : 0;
    s.experts_per_token = moe ? static_cast<int>(g.experts_used) : 0;
    s.builtin_mtp       = g.mtp;
    s.tied_embeddings   = g.tied;
    s.full_attention_width    = g.full_attention_width;
    s.sliding_attention_width = g.sliding_attention_width;

    if (g.layers != 0 && g.hidden != 0) {
        const double hidden    = g.hidden;
        const double mixer =
            hidden * (2 * g.ssm_inner + 2 * g.ssm_groups * g.ssm_state + g.ssm_heads) +
            g.ssm_inner * hidden;
        const double gated  = g.ffn_matrices * hidden;
        const double shared = gated * g.shared_ffn;
        const double routed = moe ? g.experts * gated * g.expert_ffn : 0;
        const double taken  = moe ? g.experts_used * gated * g.expert_ffn : 0;
        const double dense  = gated * dense_width;
        const double vocab  = g.vocab > 0 ? g.vocab : 152064; // catalog.cpp's default
        const double table  = vocab * hidden;
        const double r      = g.recurrent_layers;
        const double f      = g.ffn_layers;
        const double a      = g.attention_params;
        m.params = a + r * mixer + f * (dense + shared + routed) + table * (g.tied ? 1 : 2);
        // The linears by shape (DECISIONS 66). Qwen 3.5's attention gates its output: its query
        // projection is twice the heads' width.
        const bool gate = g.model_type.rfind("qwen3_5", 0) == 0 || g.model_type == "qwen4_moe_text";
        for (std::size_t i = 0; i < g.attention_linears.size(); ++i) {
            runtime::PlanLinear l = g.attention_linears[i];
            if (gate && i % 2 == 0) { l.n += g.attention_queries[i / 2]; }
            m.linears.push_back(l);
        }
        if (r > 0 && g.ssm_inner > 0) {
            m.linears.push_back({2 * g.ssm_inner + 2 * g.ssm_groups * g.ssm_state, hidden, r, false, false,
                                 runtime::LinearRole::MixerIn});
            m.linears.push_back({hidden, g.ssm_inner, r, false, false, runtime::LinearRole::MixerOut});
        }
        const double up = g.ffn_matrices - 1; // gate and up, or up alone
        if (f > 0 && dense_width > 0) {
            m.linears.push_back({up * dense_width, hidden, f, false, up == 2, runtime::LinearRole::FfnUp});
            m.linears.push_back({hidden, dense_width, f, false, false, runtime::LinearRole::FfnDown});
        }
        if (f > 0 && g.shared_ffn > 0) {
            m.linears.push_back({up * g.shared_ffn, hidden, f, false, up == 2});
            m.linears.push_back({hidden, g.shared_ffn, f, false});
        }
        if (moe && f > 0) {
            m.linears.push_back({up * g.expert_ffn, hidden, f * g.experts_used, true, up == 2});
            m.linears.push_back({hidden, g.expert_ffn, f * g.experts_used, true});
        }
        // Qwen4: a hyper-connection mixer before every sublayer and the head (down/inject and up),
        // the QSA indexer's projections on every attention layer, PLE's key and value on its one
        // layer.
        double qwen4 = 0;
        if (g.hc_streams > 1 && g.hc_low_rank > 0) {
            const double hc        = static_cast<double>(g.hc_streams) * hidden;
            const double sublayers = 2.0 * g.layers + 1;
            const double rank      = g.hc_low_rank;
            m.linears.push_back({rank + g.hc_streams, hc, sublayers, false, false});
            m.linears.push_back({hc, rank, sublayers, false, false});
            qwen4 += sublayers * hc * (2 * rank + g.hc_streams);
            if (g.indexer_key > 0 && g.full_layers > 0) {
                const double width = (g.indexer_heads + 1.0) * g.indexer_key;
                m.linears.push_back(
                    {width, hidden, static_cast<double>(g.full_layers), false, false});
                qwen4 += g.full_layers * width * hidden;
            }
            if (g.ple_conv_rows != 0) {
                m.linears.push_back({hc + hidden, hidden, 1, false, false});
                qwen4 += (hc + hidden) * hidden;
            }
            // Its decode step: the Qwen 3.5 executor's graph (models/qwen3_5, config_.qwen4) and
            // its own ops' kernels beside it (models/qwen3_5/execution/text.cpp): the mixer's down
            // and up GEMMs before every sublayer and the head; on every attention layer the
            // indexer's query and key projections (two linears) and its prepare, and the QSA
            // commit once a step; PLE's key and value projection (one linear) beside its table
            // gather, post, token advance and slot move, once a step.
            s.decode_graph     = moe ? "qwen3_5_moe_text" : "qwen3_5_text";
            const bool indexed = g.indexer_key > 0 && g.full_layers > 0;
            const bool ple     = g.ple_conv_rows != 0;
            s.added_weight_kernels =
                2 * sublayers + (indexed ? 2.0 * g.full_layers : 0) + (ple ? 1 : 0);
            s.added_small_kernels = (indexed ? g.full_layers + 1.0 : 0) + (ple ? 4 : 0);
        }
        m.params += qwen4;
        s.active_params        = a + r * mixer + f * (dense + shared + taken) + table + qwen4;
        // Gemma 4 E2B and E4B, whose every layer attends.
        if (g.full_attending + g.sliding_attending > g.full_layers + g.sliding_layers && !moe) {
            s.prompt_params = g.own_attention_params + gated * g.own_ffn + table;
        }
        s.routed_expert_params = f * routed;
        // A looped schedule: a token runs each of its layers' linears once more a revisit (the
        // parameter counts above stay the weights', each once).
        s.revisit_share = g.revisits / g.layers;
        for (runtime::PlanLinear& l : m.linears) { l.per_token *= 1 + s.revisit_share; }
    }
    return out;
}

// ---- GGUF.

// The dense architectures of gguf_model.cpp's kDenseArchs (their GGUF names).
constexpr std::string_view kDenseGgufArchs[] = {"llama",   "qwen2",       "qwen3",   "qwen3vl",
                                                "granite", "olmo2",       "smollm3", "mistral3",
                                                "phi3",    "muse-glimmer"};

// Which layers slide, as llama.cpp's load_swa_pattern and gguf_model.cpp read it: one flag per
// layer, or a period n (every n-th layer full; 0: all sliding), else the period llama.cpp sets for
// the architecture (gpt-oss: every other layer from the first; Gemma 3: five of six; OLMo 3 and
// Muse Glimmer: three of four), else none. Only with a window.
std::vector<bool> gguf_sliding(const json& metadata, const std::string& arch, std::size_t layers,
                               double window) {
    std::vector<bool> out(layers, false);
    if (!(window > 0)) { return out; }
    const auto it = metadata.find(arch + ".attention.sliding_window_pattern");
    long period   = 0;
    if (it != metadata.end() && it->is_array()) {
        for (std::size_t i = 0; i < it->size() && i < layers; ++i) { out[i] = truthy((*it)[i]); }
        return out;
    }
    if (it != metadata.end() && it->is_number()) {
        period = it->get<long>();
        if (period == 0) { return std::vector<bool>(layers, true); }
    } else {
        period = arch == "gpt-oss"                           ? 2
                 : arch == "gemma3"                          ? 6
                 : arch == "olmo2" || arch == "muse-glimmer" ? 4
                                                             : 0;
    }
    for (std::size_t i = 0; period > 0 && i < layers; ++i) {
        out[i] = static_cast<long>(i) % period < period - 1;
    }
    return out;
}

// Inkling 2's state is a slot a visit of its looped schedule (models/inkling2/config.cpp
// visit_schedule): layers [0, core_start) once, the core `passes` times, the rest once. The state
// counts those visits by kind (8 full and 40 sliding for Inkling-2-Mini's 24 layers); the
// parameter counts keep the physical layers, and `revisits` says how many visits a token makes
// beyond one a layer (what a step runs, reads and computes more than the layers once: finish).
// `full[i]`: layer i attends over the whole context.
void inkling2_visits(const std::vector<bool>& full, std::uint32_t start, std::uint32_t end,
                     std::uint32_t passes, double heads, double kv, double dim, Geometry& g) {
    g.loop = {.first = start, .end = end, .passes = static_cast<std::int32_t>(passes)};
    std::uint32_t full_visits = 0, sliding_visits = 0;
    for (std::size_t i = 0; i < full.size(); ++i) {
        const std::uint32_t times = i >= start && i < end ? std::max<std::uint32_t>(1, passes) : 1;
        (full[i] ? full_visits : sliding_visits) += times;
        g.revisits += times - 1;
    }
    g.full_layers             = full_visits;
    g.sliding_layers          = sliding_visits;
    g.full_kv_total           = u32(kv * full_visits);
    g.sliding_kv_total        = u32(kv * sliding_visits);
    g.full_attending          = full_visits;
    g.sliding_attending       = sliding_visits;
    g.full_attention_width    = heads * 2 * dim * full_visits;
    g.sliding_attention_width = heads * 2 * dim * sliding_visits;
    g.conv_channels           = static_cast<std::int32_t>(2 * kv * dim + 2 * g.hidden);
}

// `has_tensor` (the file's tensor table, when read): a layer without its own value projection keeps
// its keys as its values (Gemma 4's full layers, attention_k_eq_v: gguf_model.cpp). `tokens`: how
// many the tokenizer has, where `md` leaves their list out.
Geometry geometry_of_gguf(const json& md,
                          const std::function<bool(const std::string&)>& has_tensor = nullptr,
                          std::uint64_t tokens                                      = 0) {
    Geometry g;
    g.architecture = md.value("general.architecture", std::string());
    if (g.architecture.empty()) { return g; }
    g.model_type            = plan_model_type_of_gguf(md);
    const std::string& arch = g.architecture;
    const std::string p     = arch + ".";
    // block_count counts the MTP (NextN) blocks after the trunk too (gguf_model.cpp trunk_blocks).
    const double blocks = number(md, p + "block_count");
    const double nextn  = number(md, p + "nextn_predict_layers");
    g.mtp               = nextn > 0;
    g.layers            = u32(nextn > 0 && nextn < blocks ? blocks - nextn : blocks);
    g.context           = u32(number(md, p + "context_length"));
    g.hidden            = u32(number(md, p + "embedding_length"));
    g.vocab             = u32(number(md, p + "vocab_size"));
    if (const auto it = md.find("tokenizer.ggml.tokens");
        g.vocab == 0 && it != md.end() && it->is_array()) {
        g.vocab = static_cast<std::uint32_t>(it->size());
    } else if (g.vocab == 0) {
        g.vocab = static_cast<std::uint32_t>(tokens);
    }
    const std::size_t layers = g.layers;
    const bool has_kv        = md.contains(p + "attention.head_count_kv");
    std::vector<double> heads(layers), kv(layers);
    double first_heads = 0;
    for (std::size_t i = 0; i < layers; ++i) {
        heads[i] = at_layer(md, p + "attention.head_count", i);
        kv[i]    = has_kv ? at_layer(md, p + "attention.head_count_kv", i) : heads[i];
        if (first_heads == 0) { first_heads = heads[i]; }
    }
    g.query_heads          = first_heads;
    if (arch == "gemma4") {
        g.ple_width = number(md, p + "embedding_length_per_layer_input");
        g.ple_known = true;
    }
    const double head_dim  = first_heads > 0 && g.hidden > 0 ? g.hidden / first_heads : 128.0;
    const double key       = number(md, p + "attention.key_length", head_dim);
    const double value     = number(md, p + "attention.value_length", key);
    const double key_swa   = number(md, p + "attention.key_length_swa", key);
    const double value_swa = number(md, p + "attention.value_length_swa", key_swa);
    g.window               = u32(number(md, p + "attention.sliding_window"));
    const auto sliding     = gguf_sliding(md, arch, layers, g.window);
    // Gemma 4 E2B/E4B: the last shared_kv_layers layers read an earlier layer's keys and values.
    const double shared_kv = number(md, p + "attention.shared_kv_layers");
    const std::size_t first_shared =
        shared_kv > 0 && shared_kv < layers ? layers - static_cast<std::size_t>(shared_kv) : layers;

    // Recurrent layers: Qwen3.5 by attention.recurrent_layers, else full_attention_interval (4 its
    // default); another hybrid by its interval; else a layer without attention is a recurrent
    // mixer when the model has a state and no feed-forward of its own there (NemotronH's MoE
    // layers have neither attention nor a state).
    const bool qwen35          = arch == "qwen35" || arch == "qwen35moe" || arch == "qwen4exp";
    const bool has_state       = number(md, p + "ssm.state_size") > 0;
    const auto ffn_it          = md.find(p + "feed_forward_length");
    const bool ffn_per_layer   = ffn_it != md.end() && ffn_it->is_array();
    const double interval      = number(md, p + "full_attention_interval", qwen35 ? 4 : 0);
    const auto recurrent_flags = md.find(p + "attention.recurrent_layers");
    for (std::size_t i = 0; i < layers; ++i) {
        const double ffn_i = at_layer(md, p + "feed_forward_length", i);
        const bool has_ffn = !ffn_per_layer || ffn_i > 0;
        bool recurrent     = false;
        if (qwen35 && recurrent_flags != md.end() && recurrent_flags->is_array()) {
            recurrent = i < recurrent_flags->size() && truthy((*recurrent_flags)[i]);
        } else if (interval > 1) {
            recurrent = (i + 1) % static_cast<std::size_t>(interval) != 0;
        } else {
            recurrent = kv[i] <= 0 && has_state && !has_ffn;
        }
        g.ffn_layers += has_ffn ? 1 : 0;
        if (recurrent) {
            ++g.recurrent_layers;
            continue;
        }
        if (kv[i] <= 0) { continue; } // a feed-forward-only layer (NemotronH MoE)
        const bool keys_are_values = has_tensor && has_tensor("blk." + std::to_string(i) + ".attn_k.weight") &&
                                     !has_tensor("blk." + std::to_string(i) + ".attn_v.weight");
        if (i < first_shared) { g.own_ffn += ffn_i; }
        add_attention(g, sliding[i], i < first_shared, heads[i], kv[i],
                      sliding[i] ? key_swa : key, sliding[i] ? value_swa : value, keys_are_values);
    }
    g.ssm_inner    = number(md, p + "ssm.inner_size");
    g.ssm_state    = number(md, p + "ssm.state_size");
    g.ssm_groups   = number(md, p + "ssm.group_count");
    g.ssm_heads    = number(md, p + "ssm.time_step_rank");
    g.ssm_conv     = number(md, p + "ssm.conv_kernel");
    g.ffn          = widest(md, p + "feed_forward_length");
    g.ffn_matrices = starts_with(arch, "nemotron_h") ? 2 : 3;
    g.experts      = number(md, p + "expert_count");
    g.experts_used = number(md, p + "expert_used_count");
    g.expert_ffn   = widest(md, p + "expert_feed_forward_length");
    g.shared_ffn   = number(md, p + "expert_shared_feed_forward_length") *
                   std::max(1.0, number(md, p + "expert_shared_count", 1));
    g.dense_beside_experts = arch == "gemma4";
    if (arch == "qwen4exp") { qwen4_extras(g, md, p, true); }
    if (g.model_type == "inkling2_text") {
        std::vector<bool> full(layers);
        for (std::size_t i = 0; i < layers; ++i) { full[i] = !sliding[i]; }
        inkling2_visits(full, u32(number(md, p + "loop.start")), u32(number(md, p + "loop.end")),
                        u32(number(md, p + "loop.count", 1)), first_heads, layers ? kv[0] : 0, key,
                        g);
    }
    return g;
}

// A ggml type as artifact::format_name spells what the converter keeps it as: the k-, i- and
// small block quants unchanged (ggml_*), Q8_0 as q8_g32_fp16 (the same words), MXFP4 and NVFP4 as
// the engine's, the float types as bf16 / fp32.
std::string format_of_ggml(std::uint32_t type) {
    namespace g = convert::ggml;
    if (type == g::F16) { return "bf16"; }
    if (const auto q = ggml_format(type)) { return std::string(format_facts(*q).name); }
    return "ggml_" + g::type_name(type);
}

// The activation policy a GGUF's routed bank runs at once converted, where its tensor table tells:
// the converter's recipes keep a ggml block bank and an MXFP4 bank as stored (kept_block_policy:
// qwen3_5_published, dense moe_recipe), an NVFP4 bank without an activation divisor
// (<stem>.input_scale) at BF16 inputs (kept_policy). Unknown (none) where the recipe or the data
// decide: an NVFP4 bank with a divisor (AllowA4 under the Qwen 3.5 and Gemma 4 published recipes,
// A16Only under moe_recipe), and Gemma 4's MXFP4 experts, which the GGUF decoder maps onto NVFP4
// only where their block exponents fit E4M3 (gguf_model.cpp probe_mx: the weights' bytes, not the
// header) and the recipe re-quantizes otherwise.
std::optional<artifact::ActivationPolicy>
gguf_expert_policy(const std::string& model_type, const std::string& format, bool input_scale) {
    try {
        const QType q = artifact::parse_format(format);
        if (q == QType::NVFP4) {
            return input_scale ? std::nullopt : std::optional(artifact::ActivationPolicy::A16Only);
        }
        if (q == QType::MXFP4 && model_type == "gemma4_text") { return std::nullopt; }
        return convert::kept_block_policy(q);
    } catch (const std::exception&) { return std::nullopt; }
}

// The routed banks' prefill GEMM (runtime::ExpertPrefill), as ops/moe w4a8_bank_refusal decides it,
// bank by bank (#311: a stage takes the grouped W4A8 where its own bank admits it): the grouped
// W4A8 reads a bank of a format with int8 codes (convert::kept_block_policy AllowA8) or NVFP4 (the
// formats generic::w4a8_supports names; NVFP4's kept policy is A16Only) whose K and activation are
// whole 32-value blocks
// (moe_w4a8_whole_blocks, the op's own rule: `x_width` is the router's width for a gate/up bank,
// which a zero-padded bank's K exceeds, and the bank's K for a down bank), in fragment order only
// the formats ggml_frag_w4a8 names, and prefills it on int8 activations, unless the layer's expert
// policy is A16 (ops/moe moe_policy: one A16-only bank makes it so); any other bank runs the
// 16-bit register MMA; a layer of MXFP4 banks is its own route for its banks in whole blocks (the
// same rule) where its policy allows A8, A16 for the others. The layer's policy is the one its
// banks run at, as the decode kind reads it (`policy`: an artifact's recorded Use,
// gguf_expert_policy for a GGUF; #769), and the formats' kept policy (convert::kept_block_policy)
// only where a bank has none. A bank kept as a format the header does not tell (`assumed`: Gemma
// 4's GGUF MXFP4 experts) makes the route an assumed one (assumed()); where the loader runs it at
// A16 whatever it keeps (`loader_a16`: those without an activation divisor) its layer is A16.
// Under --activations int8 (route(true)) the start runs every bank at AllowA8
// (models::effective_policy), so the formats alone decide. The trunk takes the route of the most of
// its banks' bytes. The banks' 16-bit and float tensors (biases) do not decide.
// It also keeps each layer's banks as stored (`layers`, #616 step 7): the gate/up bank's format,
// layout, K and activation policy, the down bank's, for the MoE op's route query
// (runtime::PlanExpertLayers).
class ExpertRoutes {
public:
    // `down`: the layer's down bank (else its gate, up or fused gate/up bank). `policy`: the
    // activation policy the bank runs at (an artifact's recorded Use, gguf_expert_policy for a
    // GGUF); none: unknown. `weight`: one of the layer's weight banks (else an auxiliary tensor:
    // a bias, a scale). A floating-point weight bank is one of the layer's kind (the op runs it
    // too: the route query is asked for it), not of the prefill route above; a floating-point
    // auxiliary tensor neither. `assumed`: the format the loader keeps the bank as is not the
    // header's (Gemma 4's GGUF MXFP4 experts: an NVFP4 site where probe_mx fits, else the
    // recipe's BF16 or Q8 site), so a route on it is assumed. `loader_a16`: whichever of those it
    // keeps, the bank runs at A16 under fast activations (no activation divisor: the NVFP4 site
    // A16Only, the recipe's sites at the Recipe default A16Only). With a divisor
    // (`<stem>.input_scale`) the NVFP4 site is AllowA4, so the policy is the probe's and not
    // known: `policy` (none) and the kept fallback stand, assumed. The decode kind keeps `policy`.
    // A layer's gate and up may come in two formats (a GGUF mixed tensor by tensor): the second one
    // met is its `up` bank (ops MoeWeights::up), and the first stage runs in two launches.
    void add(const std::string& layer, bool down, const std::string& format,
             const std::string& layout, std::uint64_t k, std::uint64_t x_width, std::uint64_t bytes,
             const std::optional<artifact::ActivationPolicy>& policy, bool weight,
             bool assumed = false, bool loader_a16 = false) {
        if (format == "bf16" || format == "fp32" || format == "int32") {
            if (!weight) { return; }
            Layer& l = layers_[layer];
            l.float_bytes += bytes;
            Bank& b = down ? l.down : l.gate_up;
            // An F32 bank as the converter keeps it: cast to bf16 (moe_published,
            // gemma4_published; FP32 has no weight codec).
            const std::string kept_format = format == "fp32" ? "bf16" : format;
            try {
                const QType q          = artifact::parse_format(kept_format);
                const QuantLayout kept = layout.empty() || format == "fp32"
                                             ? default_weight_layout(q)
                                             : artifact::parse_layout(layout);
                const std::string stored(artifact::layout_name(kept));
                note(down ? b : first_bank(l, kept_format), kept_format, stored, k, policy);
            } catch (const std::exception&) {
                // A bank not read: its layer's kind unknown, its prefill route untouched.
                b.seen  = true;
                b.whole = false;
            }
            return;
        }
        Layer& l = layers_[layer];
        l.bytes += bytes;
        l.assumed    = l.assumed || assumed;
        l.loader_a16 = l.loader_a16 || loader_a16;
        try {
            const QType q = artifact::parse_format(format);
            const QuantLayout at =
                layout.empty() ? convert::expert_bank_layout(q, k, convert::ExpertLayout::Auto,
                                                             ggml_published_layout(q))
                               : artifact::parse_layout(layout);
            // The bank as stored: a GGUF's ggml block bank in the layout above, any other format
            // in the converter's (MXFP4's block scales, Q8_0 as q8_g32_fp16); a gate and an up bank
            // of one layer are one gate/up bank only where they agree.
            Bank& b = down ? l.down : first_bank(l, format);
            const QuantLayout kept =
                !layout.empty() || is_ggml_block(q) ? at : default_weight_layout(q);
            note(b, format, std::string(artifact::layout_name(kept)), k, policy);
            const bool frag = at == QuantLayout::GgmlFrag;
            l.mxfp4 = l.mxfp4 && q == QType::MXFP4;
            // A format with int8 codes (the grouped W4A8 reads it), which the converter keeps at
            // AllowA8: the layer's policy where a bank records none (layer_allows_a8).
            const bool int8_codes =
                convert::kept_block_policy(q) == artifact::ActivationPolicy::AllowA8;
            l.kept_a8        = l.kept_a8 && int8_codes;
            const bool whole = moe_w4a8_whole_blocks(static_cast<std::int64_t>(k),
                                                     static_cast<std::int64_t>(x_width));
            // The op asks the A4 veto only of an NVFP4 bank in whole blocks (w4a8_bank_refusal
            // refuses another for its K group first, on every build).
            l.nvfp4 = l.nvfp4 || (q == QType::NVFP4 && whole);
            // A fused W4A4 layer (SparseMoe, Gemma4Moe) takes NVFP4 banks in whole blocks only:
            // a padded one is refused for its K group first, the generic op then runs it A16.
            l.all_nvfp4 = l.all_nvfp4 && q == QType::NVFP4 && whole;
            l.any_nvfp4 = l.any_nvfp4 || q == QType::NVFP4;
            // NVFP4 has a W4A8 tile on every build too (ops/generic compiled_codecs.h, W4A8_GGML32
            // X(Nvfp4)), run where the layer allows A8 and not the build's A4
            // (nvfp4_prefill_a8_policy; an A4 layer is the build's, build_decides below), though
            // the converter keeps it A16Only: its bytes are the int8 route's, not kept_a8 (#1090).
            const bool w4a8_codes = int8_codes || q == QType::NVFP4;
            if (whole && w4a8_codes && (!frag || ggml_frag_w4a8(q))) { l.int8_bytes += bytes; }
            // An MXFP4 bank takes its layer's MXFP4 route (the int8 tier or the block-scaled MMA)
            // only in whole blocks too: the op refuses it otherwise (KGroup) and runs it A16.
            if (whole && q == QType::MXFP4) { l.mxfp4_bytes += bytes; }
        } catch (const std::exception&) { l.known = false; }
    }

    // `int8`: under --activations int8 (every bank at AllowA8), else fast activations.
    // The route of the most bytes is asked of four starts (`by` below: a build with the W4A4
    // kernels or without, and a recipe that keeps a policy the facts do not hold at AllowA4 or
    // A16Only): a layer that depends on either adds to each start its own routes, every other
    // layer the same to all. All four agreeing, theirs is the route; else Unknown, so a dependent
    // layer too small to move the answer leaves it (codex on #1087 and #1094).
    [[nodiscard]] runtime::ExpertPrefill route(bool int8 = false) const {
        // The route asked of four starts (`by[s]`): a build with the W4A4 kernels or without
        // (s & 1: without), and a recipe that keeps a policy the facts do not hold at AllowA4 or at
        // A16Only (s & 2: A16Only; moe_recipe keeps such an NVFP4 site A16Only, the Qwen 3.5 and
        // Gemma 4 recipes AllowA4; codex on #1094). Every layer the starts agree on adds the same
        // to all four.
        std::array<std::array<std::uint64_t, 4>, 4> by{};
        const auto add = [&](runtime::ExpertPrefill r, std::uint64_t bytes) {
            for (auto& tally : by) { tally[static_cast<std::size_t>(r)] += bytes; }
        };
        for (const auto& [name, l] : layers_) {
            const bool a8 = int8 || (!l.loader_a16 && layer_allows_a8(l));
            // An NVFP4 bank under an A4 expert policy: the generic op on a build with the W4A4
            // kernels (sm_120a) keeps both of the layer's stages on the A16 register MMA, one
            // without them takes the grouped W4A8 (ops w4a8_bank_refusal Nvfp4A4,
            // nvfp4_prefill_a8_policy); on sm_120a the all-NVFP4 Qwen 3.5/3.6 A3B layers
            // (SparseMoe) and calibrated Gemma 4 layers (Gemma4Moe) run a fused W4A4 instead,
            // which no ExpertPrefill value prices. The facts name no build, so the layer's route
            // is the build's: Unknown (#796 item 1).
            // So is one whose policy the facts do not hold (a GGUF NVFP4 bank with an activation
            // divisor: the loader's probe and the model's recipe set it, AllowA4 for the Qwen 3.5
            // and Gemma 4 recipes), never A16 by the kept fallback (#1090). Under --activations
            // int8 every bank runs at AllowA8 and no A4 policy remains.
            const runtime::PlanExpertPolicy lp = layer_policy(first_banks(l), l.down);
            // A layer the loader runs at A16 (loader_a16: a Gemma 4 GGUF MXFP4 bank without a
            // divisor beside it) stays A16 whatever its policy (ops moe_policy).
            const bool build_decides = !int8 && !l.loader_a16 && l.nvfp4 && l.gate_up.seen &&
                                       l.down.seen &&
                                       (lp == runtime::PlanExpertPolicy::AllowA4 ||
                                        lp == runtime::PlanExpertPolicy::Unknown);
            if (!l.known) {
                add(runtime::ExpertPrefill::Unknown, l.bytes);
            } else if (build_decides) {
                // int8_bytes holds the whole NVFP4 banks too (their W4A8 tile, #1090).
                const std::uint64_t admitted = l.int8_bytes;
                for (std::size_t s = 0; s < by.size(); ++s) {
                    auto& tally = by[s];
                    if ((s & 2) != 0 && lp == runtime::PlanExpertPolicy::Unknown) {
                        // The recipe's A16Only: the op refuses the grouped W4A8 (Policy).
                        tally[static_cast<std::size_t>(runtime::ExpertPrefill::A16)] += l.bytes;
                    } else if ((s & 1) == 0) {
                        // With the W4A4 kernels the veto keeps both stages A16 (a layer of NVFP4
                        // banks alone may run a fused W4A4 instead: unpriced).
                        tally[static_cast<std::size_t>(
                            l.all_nvfp4 ? runtime::ExpertPrefill::Unknown
                                        : runtime::ExpertPrefill::A16)] += l.bytes;
                    } else {
                        // Without them the banks the op admits run the grouped W4A8, the rest A16.
                        tally[static_cast<std::size_t>(runtime::ExpertPrefill::Int8)] += admitted;
                        tally[static_cast<std::size_t>(runtime::ExpertPrefill::A16)] +=
                            l.bytes - admitted;
                    }
                }
            } else if (!int8 && !l.loader_a16 && l.any_nvfp4 && !l.nvfp4 &&
                       lp == runtime::PlanExpertPolicy::Unknown) {
                // An NVFP4 site whose policy the facts do not hold, none of its NVFP4 banks in
                // whole blocks (a whole one is build_decides, or the kept fallback where a bank is
                // unseen: the W4A4 build's A4 veto, #1100 review): the recipe's AllowA4 lets the op
                // run the layer's admitted banks (int8 codes in whole blocks) on the grouped W4A8
                // on both builds, a padded NVFP4 bank refused for its K group with no A4 veto; its
                // A16Only runs every bank A16 (#1097). The kept fallback would count A16 at every
                // start.
                for (std::size_t s = 0; s < by.size(); ++s) {
                    auto& tally                = by[s];
                    const std::uint64_t admits = (s & 2) == 0 ? l.int8_bytes : 0;
                    tally[static_cast<std::size_t>(runtime::ExpertPrefill::Int8)] += admits;
                    tally[static_cast<std::size_t>(runtime::ExpertPrefill::A16)] +=
                        l.bytes - admits;
                }
            } else if (l.mxfp4) {
                // A bank the op refuses for its blocks (w4a8_bank_refusal KGroup), or under an A16
                // policy (Policy), runs A16.
                const std::uint64_t mx = a8 ? l.mxfp4_bytes : 0;
                add(runtime::ExpertPrefill::Mxfp4, mx);
                add(runtime::ExpertPrefill::A16, l.bytes - mx);
            } else {
                // An A16 expert policy refuses the grouped W4A8 every bank (w4a8_bank_refusal
                // Policy).
                const std::uint64_t int8_bytes = a8 ? l.int8_bytes : 0;
                add(runtime::ExpertPrefill::Int8, int8_bytes);
                add(runtime::ExpertPrefill::A16, l.bytes - int8_bytes);
            }
        }
        const auto winner = [](const std::array<std::uint64_t, 4>& tally) {
            const auto most = std::max_element(tally.begin() + 1, tally.end());
            return *most > tally[0] ? static_cast<runtime::ExpertPrefill>(most - tally.begin())
                                    : runtime::ExpertPrefill::Unknown;
        };
        const runtime::ExpertPrefill first = winner(by[0]);
        const bool agree                   = std::all_of(by.begin() + 1, by.end(),
                                                         [&](const auto& tally) { return winner(tally) == first; });
        return agree ? first : runtime::ExpertPrefill::Unknown;
    }

    // Whether the route rests on a bank whose kept format the header does not tell (add's
    // `assumed`).
    [[nodiscard]] bool assumed() const {
        return std::any_of(layers_.begin(), layers_.end(), [](const auto& entry) {
            return entry.second.assumed && entry.second.bytes > 0;
        });
    }

    // The layers by kind (runtime::PlanExpertLayers), `gated` the model's; a layer whose banks are
    // not read whole (a format not parsed, a bank missing, a third format) is one kind with empty
    // formats.
    [[nodiscard]] std::vector<runtime::PlanExpertLayers> layers(bool gated) const {
        std::vector<runtime::PlanExpertLayers> out;
        for (const auto& [name, l] : layers_) {
            runtime::PlanExpertLayers kind;
            kind.gated = gated;
            if (l.known && l.gate_up.seen && l.down.seen && l.gate_up.whole && l.down.whole &&
                (!l.up.seen || (l.up.whole && l.up.k == l.gate_up.k))) {
                if (l.up.seen) {
                    kind.up_format = l.up.format;
                    kind.up_layout = l.up.layout;
                }
                kind.gate_up_format = l.gate_up.format;
                kind.gate_up_layout = l.gate_up.layout;
                kind.gate_up_k      = l.gate_up.k;
                kind.down_format    = l.down.format;
                kind.down_layout    = l.down.layout;
                kind.down_k         = l.down.k;
                kind.policy         = layer_policy(first_banks(l), l.down);
            }
            const auto same = [&](const runtime::PlanExpertLayers& o) {
                return o.up_format == kind.up_format && o.up_layout == kind.up_layout &&
                       o.gate_up_format == kind.gate_up_format &&
                       o.gate_up_layout == kind.gate_up_layout && o.gate_up_k == kind.gate_up_k &&
                       o.down_format == kind.down_format && o.down_layout == kind.down_layout &&
                       o.down_k == kind.down_k && o.policy == kind.policy;
            };
            auto it = std::find_if(out.begin(), out.end(), same);
            if (it == out.end()) { it = out.insert(out.end(), kind); }
            it->layers += 1;
            it->bytes += l.bytes + l.float_bytes;
        }
        return out;
    }

private:
    struct Bank {
        std::string format, layout;
        std::uint64_t k = 0;
        bool seen = false, whole = true;
        artifact::ActivationPolicy policy = artifact::ActivationPolicy::A16Only;
        bool policy_known                 = true;
        // An object of the bank records A16Only (note()'s policy, its uses folded first): the bank
        // runs A16 whatever the other objects record or leave unrecorded (the strictest of its
        // policies, ops::common_policy, #796).
        bool a16 = false;
    };

    // The experts' policy as a start reads it (ops::moe_policy of the two banks': A16 unless both
    // allow A8, then A4 where either allows it); A16 where a bank is known A16 even if the other
    // records nothing (#796); else Unknown where a bank records none.
    static runtime::PlanExpertPolicy layer_policy(const Bank& gate_up, const Bank& down) {
        using P = artifact::ActivationPolicy;
        if (gate_up.a16 || down.a16) { return runtime::PlanExpertPolicy::A16Only; }
        if (!gate_up.policy_known || !down.policy_known) {
            return runtime::PlanExpertPolicy::Unknown;
        }
        if (gate_up.policy == P::A16Only || down.policy == P::A16Only) {
            return runtime::PlanExpertPolicy::A16Only;
        }
        return gate_up.policy == P::AllowA4 || down.policy == P::AllowA4
                   ? runtime::PlanExpertPolicy::AllowA4
                   : runtime::PlanExpertPolicy::AllowA8;
    }

    // A bank as stored (`stored`: its layout's name); a gate and an up bank of one layer are one
    // gate/up bank only where they agree. A bank read through several objects or uses takes the
    // strictest of their policies.
    static void note(Bank& b, const std::string& format, const std::string& stored, std::uint64_t k,
                     const std::optional<artifact::ActivationPolicy>& policy) {
        if (b.seen && (b.format != format || b.layout != stored || b.k != k)) { b.whole = false; }
        if (policy == artifact::ActivationPolicy::A16Only) { b.a16 = true; }
        if (!policy) {
            b.policy_known = false;
        } else if (!b.seen || static_cast<int>(*policy) < static_cast<int>(b.policy)) {
            b.policy = *policy;
        }
        b.seen   = true;
        b.format = format;
        b.layout = stored;
        b.k      = k;
    }
    struct Layer {
        std::uint64_t bytes = 0, int8_bytes = 0;
        std::uint64_t float_bytes = 0; // its floating-point weight banks (not the prefill route's)
        std::uint64_t mxfp4_bytes = 0; // of an MXFP4 layer: its banks in whole blocks
        // kept_a8: every bank a format the converter keeps at AllowA8 (int8 codes); assumed: a
        // bank kept as a format the header does not tell; loader_a16: a bank the loader runs at
        // A16 whatever it keeps (add's `assumed`, `loader_a16`)
        bool known = true, mxfp4 = true, kept_a8 = true, assumed = false, loader_a16 = false;
        // nvfp4: a bank of the layer is NVFP4 in whole W4A8 blocks (under an A4 policy the build
        // decides, route()).
        bool nvfp4 = false;
        // all_nvfp4: every bank NVFP4 in whole blocks (on sm_120a such a layer may take a fused
        // W4A4 kernel, SparseMoe or Gemma4Moe, which no ExpertPrefill value prices; the facts do
        // not name the model's kernel path, so it is Unknown there, never a guessed A16).
        bool all_nvfp4 = true;
        // any_nvfp4: a bank of the layer is NVFP4, in whole blocks or not (#1097).
        bool any_nvfp4 = false;
        Bank gate_up, up, down; // up: seen where the gate and the up have two formats
    };

    // The first stage's bank a tensor of `format` belongs to.
    static Bank& first_bank(Layer& l, const std::string& format) {
        return l.gate_up.seen && l.gate_up.format != format ? l.up : l.gate_up;
    }

    // Both of them as one for the policy, the strictest of theirs.
    static Bank first_banks(const Layer& l) {
        Bank out = l.gate_up;
        if (!l.up.seen) { return out; }
        out.a16          = out.a16 || l.up.a16;
        out.policy_known = out.policy_known && l.up.policy_known;
        if (static_cast<int>(l.up.policy) < static_cast<int>(out.policy)) {
            out.policy = l.up.policy;
        }
        return out;
    }

    // Whether the layer's expert policy allows int8 activations in prefill (ops::allows_a8 of
    // ops::moe_policy): the policy its banks run at (layer_policy, the decode kind's, #769), and
    // the formats' kept policy only where a bank has none (or a bank is missing).
    static bool layer_allows_a8(const Layer& l) {
        if (l.gate_up.seen && l.down.seen) {
            switch (layer_policy(first_banks(l), l.down)) {
            case runtime::PlanExpertPolicy::A16Only:
                return false;
            case runtime::PlanExpertPolicy::AllowA8:
            case runtime::PlanExpertPolicy::AllowA4:
                return true;
            case runtime::PlanExpertPolicy::Unknown:
                break;
            }
        }
        // One bank known A16-only makes the layer A16 whatever the other records
        // (ops::moe_policy), even where the other's policy is unknown (codex on #792), and a bank
        // one of whose objects records A16Only is A16 even where another records none (#796).
        if ((l.gate_up.seen && first_banks(l).a16) || (l.down.seen && l.down.a16)) { return false; }
        return l.kept_a8;
    }
    std::map<std::string, Layer> layers_;

public:
    // Each layer's routed bytes in layer order: by the first number in its key (a GGUF's block,
    // an artifact's layer path), keys without one last.
    [[nodiscard]] std::vector<std::uint64_t> ordered_bytes() const {
        std::vector<std::pair<std::pair<std::uint64_t, std::string>, std::uint64_t>> keyed;
        for (const auto& [key, layer] : layers_) {
            const auto digit = key.find_first_of("0123456789");
            std::uint64_t n  = std::numeric_limits<std::uint64_t>::max();
            if (digit != std::string::npos) { n = std::stoull(key.substr(digit)); }
            keyed.push_back({{n, key}, layer.bytes + layer.float_bytes}); // as layers() counts it
        }
        std::sort(keyed.begin(), keyed.end());
        std::vector<std::uint64_t> out;
        for (const auto& k : keyed) { out.push_back(k.second); }
        return out;
    }
};

// ---- config.json and the artifact's text config.

Geometry geometry_of_config(const json& config) {
    Geometry g;
    if (const auto it = config.find("architectures");
        it != config.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
        g.architecture = (*it)[0].get<std::string>();
    } else {
        g.architecture = config.value("model_type", std::string());
    }
    g.model_type           = plan_model_type_of_config(config);
    const auto text        = config.find("text_config");
    const json& c          = text != config.end() && text->is_object() ? *text : config;
    const std::string type = c.value("model_type", config.value("model_type", std::string()));
    const double heads     = number(c, "num_attention_heads");
    const double kv_heads  = number(c, "num_key_value_heads", heads);
    g.query_heads          = heads;
    if (g.model_type == "gemma4_text") {
        g.ple_width = number(c, "hidden_size_per_layer_input");
        g.ple_known = true;
    }
    g.hidden               = u32(number(c, "hidden_size"));
    const double head_dim = number(c, "head_dim", heads > 0 && g.hidden > 0 ? g.hidden / heads : 0);
    g.context             = u32(number(c, "max_position_embeddings"));
    // NemoChonk's DSA indexer keeps a key of head_dim values a position beside every attention
    // layer's keys and values (ninferno/ops/dsa.h, #1608).
    if (type == "nemochonk" && c.contains("indexer") && c["indexer"].is_object()) {
        g.nemochonk_index_key = u32(number(c["indexer"], "head_dim"));
    }
    g.vocab               = u32(number(c, "vocab_size"));
    double layers         = number(c, "num_hidden_layers");
    {
        const json* tied = c.contains("tie_word_embeddings")        ? &c["tie_word_embeddings"]
                           : config.contains("tie_word_embeddings") ? &config["tie_word_embeddings"]
                                                                    : nullptr;
        g.tied           = tied != nullptr && tied->is_boolean() && tied->get<bool>();
    }
    g.mtp = number(c, "mtp_num_hidden_layers", number(config, "mtp_num_hidden_layers")) > 0 ||
            number(c, "num_nextn_predict_layers", number(config, "num_nextn_predict_layers")) > 0;
    g.window = u32(number(c, "sliding_window"));

    // Layer kinds: layer_types (full / sliding / linear attention; the converter's NemotronH
    // mamba / attention / moe), else layers_block_type or hybrid_override_pattern (NemotronH), else
    // Gemma 3's older sliding_window_pattern, else full_attention_interval (Qwen3.5), else one
    // window on every layer (Mistral, Ministral 3, Phi-3: dense.cpp's rule), else every layer full.
    std::vector<std::string> kinds;
    const auto strings = [&](const json& array) {
        for (const auto& t : array) { kinds.push_back(t.is_string() ? t.get<std::string>() : ""); }
    };
    if (const auto it = c.find("layer_types"); it != c.end() && it->is_array()) {
        strings(*it);
    } else if (const auto blocks = c.find("layers_block_type");
               blocks != c.end() && blocks->is_array()) {
        strings(*blocks);
    } else if (const auto pattern = c.find("hybrid_override_pattern");
               pattern != c.end() && pattern->is_string()) {
        for (const char ch : pattern->get<std::string>()) {
            kinds.emplace_back(ch == 'M'   ? "mamba"
                               : ch == '*' ? "attention"
                               : ch == 'E' ? "moe"
                                           : "mlp");
        }
    } else if (const double every = number(c, "sliding_window_pattern");
               every > 0 && g.window > 0) {
        for (long i = 0; i < static_cast<long>(layers); ++i) {
            kinds.emplace_back((i + 1) % static_cast<long>(every) != 0 ? "sliding_attention"
                                                                       : "full_attention");
        }
    } else if (const double interval = number(c, "full_attention_interval"); interval > 1) {
        for (long i = 0; i < static_cast<long>(layers); ++i) {
            kinds.emplace_back((i + 1) % static_cast<long>(interval) == 0 ? "full_attention"
                                                                          : "linear_attention");
        }
    } else {
        const bool mistral = type == "mistral" || type == "ministral3" || type == "phi3";
        const bool use     = type != "mistral" || !c.contains("use_sliding_window") ||
                         truthy(c["use_sliding_window"]);
        const bool slides = mistral && use && g.window > 0 && g.window < g.context;
        for (long i = 0; i < static_cast<long>(layers); ++i) {
            kinds.emplace_back(slides ? "sliding_attention" : "full_attention");
        }
    }
    if (layers <= 0) { layers = static_cast<double>(kinds.size()); }
    kinds.resize(static_cast<std::size_t>(layers));
    g.layers = u32(layers);

    // Latent attention (kv_lora_rank) caches what this estimate does not model: no attention.
    if (c.contains("kv_lora_rank")) { kinds.assign(kinds.size(), ""); }

    // Gemma 4: the sliding layers' geometry is head_dim / num_key_value_heads, the full layers'
    // global_head_dim and, with attention_k_eq_v, num_global_key_value_heads (gemma4.cpp
    // text_config); the artifact spells both in attention_geometry.
    double sliding_dim = head_dim, sliding_kv = kv_heads;
    double full_dim = number(c, "global_head_dim", head_dim);
    // attention_k_eq_v: the full layers' keys are their values, one projection for both.
    const bool k_eq_v = c.contains("attention_k_eq_v") && truthy(c["attention_k_eq_v"]);
    double full_kv =
        c.contains("attention_k_eq_v")
            ? (k_eq_v ? number(c, "num_global_key_value_heads", kv_heads) : kv_heads)
            : number(c, "num_global_key_value_heads", kv_heads);
    if (const auto geo = c.find("attention_geometry"); geo != c.end() && geo->is_object()) {
        if (const auto s = geo->find("sliding_attention"); s != geo->end() && s->is_object()) {
            sliding_dim = number(*s, "head_dim", sliding_dim);
            sliding_kv  = number(*s, "num_key_value_heads", sliding_kv);
        }
        if (const auto f = geo->find("full_attention"); f != geo->end() && f->is_object()) {
            full_dim = number(*f, "head_dim", full_dim);
            full_kv  = number(*f, "num_key_value_heads", full_kv);
        }
    }
    // KV sharing (Gemma 4): the artifact's kv_source_layers, the checkpoint's last
    // num_kv_shared_layers.
    std::vector<bool> own_kv(kinds.size(), true);
    if (const auto src = c.find("kv_source_layers"); src != c.end() && src->is_array()) {
        for (std::size_t i = 0; i < own_kv.size() && i < src->size(); ++i) {
            own_kv[i] = !(*src)[i].is_number() || (*src)[i].get<double>() == static_cast<double>(i);
        }
    } else if (const double shared = number(c, "num_kv_shared_layers");
               shared > 0 && shared < static_cast<double>(own_kv.size())) {
        for (std::size_t i = own_kv.size() - static_cast<std::size_t>(shared); i < own_kv.size();
             ++i) {
            own_kv[i] = false;
        }
    }
    bool ffn_kinds           = false; // NemotronH: feed-forward on its own layers
    std::uint32_t ffn_layers = 0;
    for (std::size_t i = 0; i < kinds.size(); ++i) {
        const auto& kind = kinds[i];
        if (kind == "sliding_attention" && g.window > 0) {
            add_attention(g, true, own_kv[i], heads, sliding_kv, sliding_dim, sliding_dim);
        } else if (kind == "full_attention" || kind == "attention" || kind == "sliding_attention" ||
                   kind == "attention_moe") {
            add_attention(g, false, own_kv[i], heads, full_kv, full_dim, full_dim, k_eq_v);
            if (kind == "attention_moe") {
                ffn_kinds = true;
                ++ffn_layers;
            }
        } else if (kind == "linear_attention" || kind == "mamba" || kind == "gdp" ||
                   kind == "gdp_moe") {
            ++g.recurrent_layers;
            if (kind == "gdp_moe") {
                ffn_kinds = true;
                ++ffn_layers;
            }
        } else if (kind == "moe" || kind == "mlp") {
            ffn_kinds = true;
            ++ffn_layers;
        }
    }
    g.ffn_layers = ffn_kinds ? ffn_layers : g.layers;

    // Recurrent geometry: Qwen3.5's GatedDeltaNet (linear_*), NemotronH's Mamba2 (the artifact's
    // mamba object, the checkpoint's mamba_* / ssm_state_size).
    if (c.contains("linear_num_value_heads")) {
        g.ssm_heads  = number(c, "linear_num_value_heads");
        g.ssm_inner  = g.ssm_heads * number(c, "linear_value_head_dim");
        g.ssm_state  = number(c, "linear_key_head_dim");
        g.ssm_groups = number(c, "linear_num_key_heads");
        g.ssm_conv   = number(c, "linear_conv_kernel_dim");
    } else if (const auto mamba = c.find("mamba"); mamba != c.end() && mamba->is_object()) {
        g.ssm_heads  = number(*mamba, "num_heads");
        g.ssm_inner  = g.ssm_heads * number(*mamba, "head_dim");
        g.ssm_state  = number(*mamba, "state_size");
        g.ssm_groups = number(*mamba, "n_groups");
        g.ssm_conv   = number(*mamba, "conv_kernel");
    } else if (c.contains("mamba_num_heads")) {
        g.ssm_heads  = number(c, "mamba_num_heads");
        g.ssm_inner  = g.ssm_heads * number(c, "mamba_head_dim");
        g.ssm_state  = number(c, "ssm_state_size");
        g.ssm_groups = number(c, "n_groups");
        g.ssm_conv   = number(c, "conv_kernel");
    }

    // Feed-forward: the dense width, and the experts (the artifact's moe object; the checkpoint's
    // num_experts / num_local_experts / n_routed_experts, gpt-oss's expert width being its
    // intermediate_size).
    g.ffn     = number(c, "intermediate_size");
    g.own_ffn = g.ffn * static_cast<double>(std::count(own_kv.begin(), own_kv.end(), true));
    if (const auto moe = c.find("moe"); moe != c.end() && moe->is_object()) {
        g.experts      = number(*moe, "num_experts");
        g.experts_used = number(*moe, "num_experts_per_tok");
        g.expert_ffn   = number(*moe, "moe_intermediate_size");
        g.shared_ffn   = number(*moe, "shared_intermediate_size");
    } else {
        g.experts =
            number(c, "num_experts", number(c, "num_local_experts", number(c, "n_routed_experts")));
        g.experts_used = number(c, "num_experts_per_tok",
                                number(c, "experts_per_token", number(c, "top_k_experts")));
        g.expert_ffn   = number(c, "moe_intermediate_size", g.ffn);
        g.shared_ffn   = number(c, "shared_expert_intermediate_size",
                                number(c, "moe_shared_expert_intermediate_size",
                                       number(c, "n_shared_experts") * g.expert_ffn));
    }
    g.ffn_matrices         = starts_with(type, "nemotron_h") || g.model_type == "nemotron_h" ||
                             g.model_type == "nemochonk"
                                 ? 2
                                 : 3;
    g.dense_beside_experts = g.model_type == "gemma4_text";
    if (g.model_type == "qwen4_moe_text") { qwen4_extras(g, c, "", false); }
    if (g.model_type == "inkling2_text") {
        std::vector<bool> full(kinds.size());
        for (std::size_t i = 0; i < kinds.size(); ++i) { full[i] = kinds[i] == "full_attention"; }
        std::uint32_t start = 0, end = 0, passes = 1;
        if (const auto loop = c.find("loop_config"); loop != c.end() && loop->is_object()) {
            start  = u32(number(*loop, "core_start"));
            end    = u32(number(*loop, "core_end"));
            passes = u32(number(*loop, "num_passes", 1));
        }
        inkling2_visits(full, start, end, passes, heads, kv_heads, head_dim, g);
    }
    return g;
}

bool is_family(std::string_view type) {
    return type == "qwen3_5_text" || type == "qwen3_5_moe_text" || type == "qwen4_moe_text" ||
           type == "gemma4_text" || type == "dense_decoder" || type == "moe_decoder" ||
           type == "nemotron_h" || type == "nemochonk" || type == "inkling2_text";
}

std::string normalized_board(std::string_view name) {
    std::string out = trim(lower(name));
    for (const std::string_view prefix : {"nvidia ", "geforce "}) {
        if (starts_with(out, prefix)) { out = trim(out.substr(prefix.size())); }
    }
    return out;
}

} // namespace

std::string plan_model_type_of_gguf(const json& metadata) {
    const std::string arch = metadata.value("general.architecture", std::string());
    if (arch == "qwen35") { return "qwen3_5_text"; }
    if (arch == "qwen35moe") { return "qwen3_5_moe_text"; }
    if (arch == "qwen4exp") { return "qwen4_moe_text"; }
    if (arch == "gemma4") { return "gemma4_text"; }
    if (arch == "gpt-oss" || arch == "qwen3moe") { return "moe_decoder"; }
    if (arch == "nemotron_h_moe") { return "nemotron_h"; }
    if (arch == "inkling2" || arch == "inkling2_loop") { return "inkling2_text"; }
    if (std::find(std::begin(kDenseGgufArchs), std::end(kDenseGgufArchs), arch) !=
        std::end(kDenseGgufArchs)) {
        return number(metadata, arch + ".expert_count") > 1 ? "moe_decoder" : "dense_decoder";
    }
    return {};
}

std::string plan_model_type_of_config(const json& config) {
    // An artifact's text config declares its family already.
    const std::string own = config.value("model_type", std::string());
    if (is_family(own)) { return own; }
    std::string arch;
    if (const auto it = config.find("architectures");
        it != config.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
        arch = (*it)[0].get<std::string>();
    }
    if (starts_with(arch, "Qwen3_5Moe")) { return "qwen3_5_moe_text"; }
    // Hugging Face's Qwen4MoeForConditionalGeneration / Qwen4ForCausalLM and the converter's
    // Qwen4MoeForCausalLM (llama.cpp reads them all as qwen4exp).
    if (starts_with(arch, "Qwen4")) { return "qwen4_moe_text"; }
    if (starts_with(arch, "Qwen3_5")) { return "qwen3_5_text"; }
    if (starts_with(arch, "Gemma4")) {
        return arch.find("Assistant") == std::string::npos ? "gemma4_text" : "";
    }
    if (starts_with(arch, "GptOss")) { return "moe_decoder"; }
    if (starts_with(arch, "NemotronH")) {
        return arch.find("Mtp") == std::string::npos ? "nemotron_h" : ""; // the drafter
    }
    if (!arch.empty() && convert::is_dense_architecture(arch)) {
        const auto text = config.find("text_config");
        const json& c   = text != config.end() && text->is_object() ? *text : config;
        const double experts =
            number(c, "num_experts", number(c, "num_local_experts", number(c, "n_routed_experts")));
        return experts > 1 ? "moe_decoder" : "dense_decoder";
    }
    return {};
}

std::optional<models::DrafterStateShape> plan_drafter_state_of_config(const json& config,
                                                                      std::uint32_t target_hidden) {
    const auto draft = config.find("dflash_config");
    const auto kinds = config.find("layer_types");
    if (draft == config.end() || !draft->is_object() || kinds == config.end() ||
        !kinds->is_array() || target_hidden == 0) {
        return std::nullopt;
    }
    models::DrafterStateShape out;
    for (const auto& kind : *kinds) {
        const std::string name = kind.is_string() ? kind.get<std::string>() : std::string();
        if (name == "sliding_attention") {
            ++out.local_layers;
        } else if (name == "full_attention") {
            ++out.full_layers;
        } else {
            return std::nullopt;
        }
    }
    out.window      = out.local_layers != 0 ? u32(number(config, "sliding_window")) : 0;
    // A drafter without a sliding layer whose YaRN rope was scaled from a length a ring holds
    // (gpt-oss's 4096 of 131072): the runtime runs every layer as a sliding one of that window
    // (speculation::parse_dflash_config, #564), its keys and values in rings, not pages. The rope
    // is the one the converter writes (convert::dflash_rope), or the converted artifact's own, and
    // the window is told from it as the runtime tells it (core/dflash_ring.h).
    if (out.local_layers == 0) {
        const std::uint32_t positions = u32(number(config, "max_position_embeddings"));
        const std::uint32_t head_dim  = u32(number(config, "head_dim"));
        std::optional<convert::OJson> rope;
        if (const auto it = config.find("rope"); it != config.end() && it->is_object()) {
            rope = convert::OJson::parse(it->dump());
        } else if (head_dim != 0) {
            // A rope the converter refuses converts no drafter: nothing to plan rings for.
            try {
                rope =
                    convert::dflash_rope(convert::OJson::parse(config.dump()), head_dim, "drafter");
            } catch (const std::exception&) {}
        }
        if (rope && rope->is_object()) {
            const auto length     = rope->find("original_max_position_embeddings");
            const auto recorded   = length != rope->end() && length->is_number()
                                        ? std::optional<std::uint64_t>(length->get<std::uint64_t>())
                                        : std::nullopt;
            const auto type       = rope->find("rope_type");
            const bool yarn       = type != rope->end() && type->is_string() && *type == "yarn";
            const auto scaling    = rope->find("attention_scaling");
            const float attention = scaling != rope->end() && scaling->is_number()
                                        ? static_cast<float>(scaling->get<double>())
                                        : 0.0F;
            const std::uint32_t window = core::dflash_ring_window(
                core::yarn_original_length(recorded, yarn, attention, positions), head_dim);
            if (window != 0) {
                out.local_layers = out.full_layers;
                out.full_layers  = 0;
                out.window       = window;
            }
        }
    }
    out.kv_heads    = static_cast<std::int32_t>(u32(number(config, "num_key_value_heads")));
    out.head_dim    = static_cast<std::int32_t>(u32(number(config, "head_dim")));
    const auto taps = draft->find("target_layer_ids");
    if (taps == draft->end() || !taps->is_array() || taps->empty() || out.kv_heads == 0 ||
        out.head_dim == 0 || (out.local_layers != 0 && out.window == 0)) {
        return std::nullopt;
    }
    const std::uint64_t rows = std::uint64_t{target_hidden} * taps->size();
    if (rows > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        return std::nullopt;
    }
    out.feature_rows         = static_cast<std::int32_t>(rows);
    out.prefill_feature_rows = out.feature_rows;
    std::string arch;
    if (const auto it = config.find("architectures");
        it != config.end() && it->is_array() && !it->empty() && (*it)[0].is_string()) {
        arch = (*it)[0].get<std::string>();
    }
    out.dflash2 = arch == "DFlash2DraftModel" || draft->contains("selector_rank");
    return out;
}

PlanSourceFacts plan_facts_of_gguf_metadata(const json& metadata, std::uint64_t file_bytes) {
    auto out = finish(geometry_of_gguf(metadata), file_bytes, runtime::WeightBasis::FileSize);
    if (auto base = convert::gguf_metadata_base_repository(metadata)) {
        out.shape.base_models = {std::move(*base)};
    }
    return out;
}

namespace {

// A role's weights' elements by storage format.
using RoleFormats = std::map<runtime::LinearRole, std::map<std::string, double>>;

// The role of a trunk layer's GGUF tensor (blk.<b>.<role>.weight): a recurrent layer's attn_qkv and
// attn_gate (Qwen 3.5's GatedDeltaNet) are its mixer's input, ssm_out its output.
runtime::LinearRole gguf_role(const std::string& name, bool recurrent) {
    const auto dot = name.find('.', 4);
    if (dot == std::string::npos) { return runtime::LinearRole::Other; }
    const std::string_view rest = std::string_view(name).substr(dot + 1);
    const auto is = [rest](std::string_view r) {
        return rest.size() > r.size() && rest.substr(0, r.size()) == r && rest[r.size()] == '.';
    };
    using R = runtime::LinearRole;
    if (is("attn_q") || is("attn_k") || is("attn_v") || is("attn_qkv") || is("attn_gate")) {
        return recurrent ? R::MixerIn : R::AttentionIn;
    }
    if (is("attn_output")) { return R::AttentionOut; }
    if (is("ssm_in")) { return R::MixerIn; }
    if (is("ssm_out")) { return R::MixerOut; }
    if (is("ffn_gate") || is("ffn_up")) { return R::FfnUp; }
    if (is("ffn_down")) { return R::FfnDown; }
    return R::Other;
}

// Each linear of a role whose tensors were read, one a format: per_token at the format's share of
// the role's elements (a Q4_K_M's FFN down in Q6_K on some layers, Q4_K on the rest).
void split_linears_by_format(std::vector<runtime::PlanLinear>& linears, const RoleFormats& formats) {
    std::vector<runtime::PlanLinear> out;
    for (const runtime::PlanLinear& l : linears) {
        const auto it = formats.find(l.role);
        double total  = 0;
        if (it != formats.end()) {
            for (const auto& [format, elements] : it->second) { total += elements; }
        }
        if (l.expert || total <= 0) {
            out.push_back(l);
            continue;
        }
        for (const auto& [format, elements] : it->second) {
            runtime::PlanLinear part = l;
            part.per_token           = l.per_token * elements / total;
            part.format              = format;
            out.push_back(part);
        }
    }
    linears = std::move(out);
}

// The role of a trunk layer's parameter in an artifact (text/layers/<i>/<role>, as the loaders bind
// them: models/gemma4/load_target.cpp, models/qwen3_5/load/text.cpp), as gguf_role gives the
// GGUF tensor it converts from: Qwen 3.5's gated attention's gate is the attention's input, its
// GatedDeltaNet's projections the mixer's (its a/b projections, like the GGUF's ssm_alpha/beta,
// none); the routed banks' are apart.
runtime::LinearRole artifact_role(std::string_view name) {
    using R = runtime::LinearRole;
    constexpr std::string_view layers = "text/layers/";
    if (!name.starts_with(layers)) { return R::Other; }
    const auto slash = name.find('/', layers.size());
    if (slash == std::string_view::npos) { return R::Other; }
    const std::string_view rest = name.substr(slash + 1);
    if (rest == "attention/query" || rest == "attention/key" || rest == "attention/value" ||
        rest == "attention/gate") {
        return R::AttentionIn;
    }
    if (rest == "gdn/query" || rest == "gdn/key" || rest == "gdn/value" || rest == "gdn/z") {
        return R::MixerIn;
    }
    if (rest == "gdn/output") { return R::MixerOut; }
    if (rest == "attention/output") { return R::AttentionOut; }
    if (rest == "mlp/gate" || rest == "mlp/up" || rest == "mlp/gate_up") { return R::FfnUp; }
    if (rest == "mlp/down") { return R::FfnDown; }
    return R::Other;
}

// An artifact's bound storage formats: the trunk's linears' by role (their elements), the routed
// banks' (gate/up, down), and the output head's with its elements.
struct ArtifactFormats {
    RoleFormats roles;
    std::set<std::string> expert_up, expert_down;
    std::string head_format;
    std::uint64_t head_elements = 0;
};
ArtifactFormats artifact_formats(const artifact::Directory& dir) {
    ArtifactFormats out;
    for (const auto& [name, binding] : dir.bindings) {
        for (const auto& piece : binding.parts) {
            if (piece.object.index >= dir.objects.size()) { continue; }
            const auto* tensor = std::get_if<artifact::TensorObject>(&dir.objects[piece.object.index]);
            if (tensor == nullptr) { continue; }
            const auto elements = static_cast<double>(piece.end - piece.begin);
            if (name == "text/output_head") {
                out.head_format = tensor->format;
                out.head_elements += piece.end - piece.begin;
            } else if (name.starts_with("text/") && artifact::routed_expert_layer(name) &&
                       (name.ends_with("/down") || name.ends_with("/gate_up") ||
                        name.ends_with("/gate") || name.ends_with("/up"))) {
                // A routed bank by the artifact's naming of routed experts in every MoE family
                // (moe/experts, gpt-oss's mlp/experts/<x>; #1059), by its matrix's name: the
                // stacked biases and any other expert tensor are not a bank's format.
                (name.ends_with("/down") ? out.expert_down : out.expert_up).insert(tensor->format);
            } else if (const auto role = artifact_role(name); role != runtime::LinearRole::Other) {
                out.roles[role][tensor->format] += elements;
            }
        }
    }
    return out;
}

} // namespace

namespace {
std::optional<runtime::PromptShape> prompt_shape_of_gguf(const convert::GgufFile& head);

void take_prompt_shape(PlanSourceFacts& out, const std::optional<runtime::PromptShape>& shape) {
    if (!shape) { return; }
    out.shape.thinks = shape->thinks;
    if (!models::family_joins_prefill(out.model.state.family)) {
        out.shape.prompt_tail_calls = shape->tail_calls;
    }
}

// A GGUF matrix's part in a layer of routed experts. NemoChonk's shared expert follows its routed
// ones (models/nemotron_h/pass_nemochonk.cu).
spec::MoePart moe_part_of(const std::string& name, const std::string& model_type) {
    if (model_type == "nemochonk") { return spec::MoePart::None; }
    if (name.ends_with(".ffn_gate_inp.weight")) { return spec::MoePart::Router; }
    return name.find("_shexp.") != std::string::npos ? spec::MoePart::Shared : spec::MoePart::None;
}

// The side of a hyper-connection mix a GGUF matrix is: "blk.0.hc_ffn_down_inject.weight" (or
// "..._down.weight", its inject rows apart), "output_hc_up.weight".
spec::MixPart mix_part_of(const std::string& name) {
    if (name.find("hc_") == std::string::npos) { return spec::MixPart::None; }
    if (name.ends_with("_down_inject.weight") || name.ends_with("_down.weight")) {
        return spec::MixPart::Down;
    }
    return name.ends_with("_up.weight") ? spec::MixPart::Up : spec::MixPart::None;
}

// The bytes of a GGUF's tensor in the converted file. Two kinds take others than their own: what a
// file keeps in F32 is written in BF16, matrices (the routers of a mixture of experts are the most
// of them, 17 to 73 MB a model) and norms, but for Qwen4's norms and convolutions; and the rows of
// a Q8_0 matrix are filled up to 128 values (weight_geometry, RowSplit: 116 MB of Nemotron 3.5's
// UD-Q4_K_XL). Some of Inkling 2's small matrices stay in F32 too: 2 MB that this leaves out.
std::uint64_t stored_bytes(const convert::GgufTensor& t, bool qwen4) {
    const bool matrix = std::count_if(t.ne.begin(), t.ne.end(), [](auto n) { return n > 1; }) > 1;
    const auto named  = [&](const char* part) { return t.name.find(part) != std::string::npos; };
    if (t.type == convert::ggml::F32 &&
        (qwen4 ? matrix && !named("_conv1d.") : matrix || named("_norm"))) {
        return t.bytes / 2;
    }
    if (matrix && t.type == convert::ggml::Q8_0) {
        const std::uint64_t k = t.ne.front();
        return t.bytes * ((k + 127) / 128 * 128) / k;
    }
    return t.bytes;
}

// A tensor's weights in the pass that reads them (spec::PassFacts), its matrix among the linears of
// its shape and format; a bank of routed experts ([k, n, experts]) apart. `runs`: of its layer in a
// pass (spec::LayerLoop).
void add_weights(spec::PassFacts& pass, const convert::GgufTensor& t, bool expert, bool head,
                 spec::MoePart moe = spec::MoePart::None, std::int32_t runs = 1) {
    const auto values = static_cast<double>(t.elements());
    if (expert) {
        const double ran = pass.expert_runs * pass.expert_params + runs * values;
        pass.expert_bytes += static_cast<double>(t.bytes);
        pass.expert_params += values;
        if (values > 0) { pass.expert_runs = ran / pass.expert_params; }
    } else {
        pass.bytes += runs * static_cast<double>(t.bytes);
        pass.params += runs * values;
    }
    if (t.name.ends_with(".ssm_out.weight") && !t.ne.empty()) {
        pass.recurrent += static_cast<double>(t.ne[0]);
    }
    if (t.ne.size() < 2 || t.ne[0] < 32 || !t.name.ends_with(".weight")) { return; }
    const spec::LinearGroup one{.format = spec::facts_format(format_of_ggml(t.type)),
                                .n      = static_cast<std::int64_t>(t.ne[1]),
                                .k      = static_cast<std::int64_t>(t.ne[0]),
                                .count =
                                    runs * static_cast<std::int32_t>(t.ne.size() > 2 ? t.ne[2] : 1),
                                .head   = head,
                                .expert = expert,
                                .a16    = head,
                                .moe    = moe,
                                .mix    = mix_part_of(t.name)};
    const auto same = std::find_if(pass.linears.begin(), pass.linears.end(), [&](const auto& g) {
        return g.format == one.format && g.n == one.n && g.k == one.k && g.head == one.head &&
               g.expert == one.expert && g.moe == one.moe && g.mix == one.mix;
    });
    if (same != pass.linears.end()) {
        same->count += one.count;
    } else {
        pass.linears.push_back(one);
    }
}

// PlanSourceFacts::round_facts from the passes add_weights filled: the layers, the output head (the
// token table where the two are tied) and the NextN layers. Null without layers or a head.
std::shared_ptr<const spec::RoundFacts> round_facts_of(spec::PassFacts layers, spec::PassFacts head,
                                                       spec::PassFacts mtp, const Geometry& g) {
    if (layers.bytes <= 0 || head.bytes <= 0) { return nullptr; }
    const auto routed = [&](spec::PassFacts& p) {
        if (p.expert_bytes <= 0) { return true; }
        p.experts      = static_cast<std::int32_t>(g.experts);
        p.experts_used = static_cast<std::int32_t>(g.experts_used);
        return p.experts > 0 && p.experts_used > 0 && p.experts_used <= p.experts;
    };
    if (!routed(layers) || !routed(mtp)) { return nullptr; }
    auto out    = std::make_shared<spec::RoundFacts>();
    out->target = std::move(layers);
    out->target.bytes += head.bytes;
    out->target.params += head.params;
    out->target.linears.insert(out->target.linears.end(), head.linears.begin(), head.linears.end());
    if (mtp.bytes > 0) {
        out->drafters.emplace(
            "mtp",
            spec::DraftFacts{.pass = std::move(mtp), .rows = 1, .per_draft = true, .head = head});
    }
    out->head = std::move(head);
    return out;
}
} // namespace

PlanSourceFacts plan_facts_of_gguf(const convert::GgufFile& head, std::uint64_t file_bytes) {
    std::set<std::string> names;
    for (const auto& t : head.tensors) { names.insert(t.name); }
    const auto left = head.left_out.find("tokenizer.ggml.tokens");
    Geometry g      = geometry_of_gguf(
        head.metadata, [&names](const std::string& n) { return names.count(n) > 0; },
        left != head.left_out.end() ? left->second.count : 0);
    bool has_output = false;
    std::set<std::string> formats, layer_formats, rest_formats;
    std::uint64_t tensor_bytes = 0;
    // The NextN blocks after the trunk (blk.<b>.* for b at least the trunk's layers): the MTP
    // layers the converter moves to the mtp component, uploaded under MTP only.
    std::uint64_t mtp_bytes = 0;
    std::uint64_t stored    = 0; // of the tensors this head lists (stored_bytes)
    const auto block_of     = [](const std::string& name) -> std::optional<std::uint64_t> {
        if (!starts_with(name, "blk.")) { return std::nullopt; }
        const auto dot = name.find('.', 4);
        if (dot == std::string::npos || dot == 4) { return std::nullopt; }
        std::uint64_t block = 0;
        for (std::size_t i = 4; i < dot; ++i) {
            if (name[i] < '0' || name[i] > '9') { return std::nullopt; }
            block = block * 10 + static_cast<std::uint64_t>(name[i] - '0');
        }
        return block;
    };
    // Gemma 4 E2B and E4B: the last layers read an earlier one's keys and values, and the converter
    // leaves out the matrices the file has for them all the same.
    const double shared_kv = number(head.metadata, "gemma4.attention.shared_kv_layers");
    const bool qwen4       = g.model_type == "qwen4_moe_text";
    const auto left_out    = [&](const std::string& name) {
        const auto block = block_of(name);
        return shared_kv > 0 && block && *block + shared_kv >= g.layers &&
               (name.find(".attn_k.") != std::string::npos ||
                name.find(".attn_v.") != std::string::npos ||
                name.find(".attn_k_norm.") != std::string::npos);
    };
    double elements = 0;
    std::uint64_t input_table_bytes = 0;
    std::uint64_t host_table_bytes  = 0; // the per-layer token table (Qwen4, Gemma 4 E2B and E4B)
    std::uint64_t output_bytes = 0, embedding_bytes = 0, routed = 0, mtp_routed = 0;
    ExpertRoutes expert_routes;
    // The trunk's linears' formats by role, weighted by their elements (split_linears_by_format).
    std::set<std::uint64_t> recurrent_blocks; // a recurrent mixer's layers (their attn_qkv is its input)
    for (const auto& t : head.tensors) {
        const auto block = block_of(t.name);
        if (block && t.name.find(".ssm_out.") != std::string::npos) { recurrent_blocks.insert(*block); }
    }
    RoleFormats role_formats;
    std::set<std::string> expert_up, expert_down; // the routed banks' formats
    std::string head_format;
    std::uint64_t head_rows = 0;
    spec::PassFacts layers_read, head_read, table_read, mtp_read; // what a round's passes read
    for (const auto& t : head.tensors) {
        tensor_bytes += t.bytes;
        if (left_out(t.name)) { continue; }
        stored += stored_bytes(t, qwen4);
        if (starts_with(t.name, "per_layer_token_embd.") &&
            (qwen4 || g.model_type == "gemma4_text")) {
            host_table_bytes += stored_bytes(t, qwen4);
            continue; // a table, not a layer's weights (PlanModelFacts::weight_elements)
        }
        if (t.name == "output.weight") { output_bytes = stored_bytes(t, qwen4); }
        if (t.name == "token_embd.weight") { embedding_bytes = stored_bytes(t, qwen4); }
        elements += static_cast<double>(t.elements());
        if (t.name == "token_embd.weight") { input_table_bytes = stored_bytes(t, qwen4); }
        const auto block = block_of(t.name);
        const bool mtp   = g.mtp && block && *block >= g.layers;
        if (mtp) { mtp_bytes += stored_bytes(t, qwen4); }
        if (t.name == "output.weight") {
            add_weights(head_read, t, false, true);
        } else if (t.name == "token_embd.weight") {
            add_weights(table_read, t, false, true);
        } else {
            add_weights(mtp ? mtp_read : layers_read, t, t.name.find("_exps.") != std::string::npos,
                        false, moe_part_of(t.name, g.model_type),
                        block ? g.loop.runs(static_cast<std::int64_t>(*block)) : 1);
        }
        // Routed expert banks (ffn_{gate,up,down}_exps; the shared expert is *_shexp).
        if (block && t.name.find("_exps.") != std::string::npos) {
            (mtp ? mtp_routed : routed) += stored_bytes(t, qwen4);
            if (!mtp && !t.ne.empty()) {
                // A gate or up bank reads x at the hidden width; a down bank its own K.
                const bool down = t.name.find("ffn_down_exps.") != std::string::npos;
                const std::string format = format_of_ggml(t.type);
                const bool input_scale =
                    t.name.ends_with(".weight") &&
                    names.count(t.name.substr(0, t.name.size() - 7) + ".input_scale") > 0;
                // Gemma 4's MXFP4 experts are kept as a site the header does not tell; without an
                // activation divisor every such site runs at A16 under fast activations, with one
                // the NVFP4 site is AllowA4 where probe_mx fits (codex on #792): the policy is
                // the probe's, not A16 (gguf_expert_policy: the decode kind's stays unknown).
                const bool gemma4_mx =
                    g.model_type == "gemma4_text" && t.type == convert::ggml::MXFP4;
                expert_routes.add(
                    std::to_string(*block), down, format, "", t.ne[0], down ? t.ne[0] : g.hidden,
                    t.bytes, gguf_expert_policy(g.model_type, format, input_scale),
                    t.name.ends_with("_exps.weight"), gemma4_mx, gemma4_mx && !input_scale);
            }
            // The banks' weights only: a bank's per-expert scale (Gemma 4's ffn_down_exps.scale,
            // FP32) is not one of them.
            if (!mtp && t.name.ends_with("_exps.weight")) {
                (t.name.find("ffn_down_exps.") != std::string::npos ? expert_down : expert_up)
                    .insert(format_of_ggml(t.type));
            }
        }
        has_output = has_output || t.name == "output.weight";
        // The head: output.weight, else the token table a tied head reads (#302).
        if ((t.name == "output.weight" || (t.name == "token_embd.weight" && head_format.empty())) &&
            t.ne.size() >= 2) {
            head_format = format_of_ggml(t.type);
            head_rows   = t.ne[1];
        }
        if (t.name == "token_embd.weight" && g.vocab == 0 && t.ne.size() >= 2) {
            g.vocab = static_cast<std::uint32_t>(t.ne[1]);
        }
        formats.insert(format_of_ggml(t.type));
        // The trunk's layers: not the tables, not the NextN blocks (priced apart, off plain decode).
        if (t.name != "token_embd.weight" && t.name != "output.weight" && !mtp) {
            layer_formats.insert(format_of_ggml(t.type));
            if (t.name.find("_exps.") == std::string::npos) { rest_formats.insert(format_of_ggml(t.type)); }
            if (block && t.ne.size() >= 2) {
                const runtime::LinearRole role = gguf_role(t.name, recurrent_blocks.count(*block) > 0);
                if (role != runtime::LinearRole::Other) {
                    role_formats[role][format_of_ggml(t.type)] += static_cast<double>(t.elements());
                }
            }
        }
    }
    // The tensor table names the whole model only in an unsplit file: a split part's head lists
    // its own tensors, so the listed file sizes stand for the rest.
    const double splits      = number(head.metadata, "split.count");
    const bool whole         = splits <= 1 && !head.tensors.empty();
    // The MTP block joined from a sidecar is whole beside a split part too, and in no listed size.
    const bool mtp_whole = whole || head.joined_bytes != 0;
    // Tied embeddings only from a whole tensor table: a split part may hold output.weight in a
    // later file (unknown: the parameter count is left out, the label's bits rank it).
    g.tied                   = whole && !has_output;
    // Of a split file's other parts nothing is known: their tensors count as they are.
    const std::uint64_t all    = file_bytes + head.joined_bytes;
    const std::uint64_t others = whole ? 0 : all - std::min(tensor_bytes, all);
    auto out                   = finish(g, stored + others,
                      whole ? runtime::WeightBasis::GgufTensors : runtime::WeightBasis::FileSize);
    // A file without a layer is no model, whatever its header names: Qwen4's engram by itself has
    // the geometry of the model it was cut from.
    if (whole && std::none_of(head.tensors.begin(), head.tensors.end(),
                              [&](const auto& t) { return block_of(t.name).has_value(); })) {
        out.model.full_layers = out.model.sliding_layers = 0;
    }
    out.shape.weight_formats = std::vector<std::string>(formats.begin(), formats.end());
    out.shape.layer_formats  = std::vector<std::string>(layer_formats.begin(), layer_formats.end());
    out.shape.rest_layer_formats = std::vector<std::string>(rest_formats.begin(), rest_formats.end());
    out.model.expert_up_formats   = std::vector<std::string>(expert_up.begin(), expert_up.end());
    out.model.expert_down_formats = std::vector<std::string>(expert_down.begin(), expert_down.end());
    // A split part may hold output.weight in a later file: the head only from a whole table.
    if (whole) {
        out.model.head_format = head_format;
        out.model.head_rows   = head_rows;
    }
    // A split part's head lists its own tensors only: no shares from it (the label stands).
    if (whole) { split_linears_by_format(out.model.linears, role_formats); }
    if (auto base = convert::gguf_metadata_base_repository(head.metadata)) {
        out.shape.base_models = {std::move(*base)};
    }
    out.model.mtp_bytes        = mtp_whole ? mtp_bytes : 0;
    out.model.host_table_bytes = whole ? host_table_bytes : 0;
    // The input table apart from the output head (a part that lists output.weight says so).
    out.shape.input_table_bytes = has_output ? input_table_bytes : 0;
    out.model.head_bytes     = !whole ? 0 : has_output ? output_bytes : embedding_bytes;
    out.model.embedding_bytes = has_output ? embedding_bytes : 0;
    out.model.token_table_bytes = embedding_bytes;
    out.model.routed_expert_bytes     = whole ? routed : 0;
    out.model.expert_prefill          = expert_routes.route();
    out.model.expert_prefill_int8     = expert_routes.route(true);
    // A split part's banks are the first part's alone and a later part may hold banks of another
    // format: a route read off them is assumed (#813), the same as gguf_tensor_table's split row.
    // Either route counts: `--activations int8` reads expert_prefill_int8, which can be known
    // where the fast one is not (codex on #826).
    out.model.expert_prefill_assumed =
        expert_routes.assumed() ||
        (!whole && (out.model.expert_prefill != runtime::ExpertPrefill::Unknown ||
                    out.model.expert_prefill_int8 != runtime::ExpertPrefill::Unknown));
    // A split part's table lists its own layers only.
    if (whole) {
        out.model.expert_layers      = expert_routes.layers(g.ffn_matrices != 2);
        out.model.routed_layer_bytes = expert_routes.ordered_bytes();
    }
    out.model.mtp_routed_expert_bytes = mtp_whole ? mtp_routed : 0;
    out.model.gguf_data_offset = head.data_offset;
    // A split part's table lists its own tensors only: the elements of the whole are not known.
    out.model.weight_elements = whole ? elements : 0;
    if (!whole && !has_output) { out.model.params = 0; }
    if (whole) {
        out.round_facts =
            round_facts_of(std::move(layers_read), std::move(has_output ? head_read : table_read),
                           std::move(mtp_read), g);
    }
    // The prefill's tail calls from the GGUF's own frontend, as plan_facts_of_artifact reads its
    // conversion's (a part without the vocabulary: none counted).
    take_prompt_shape(out, prompt_shape_of_gguf(head));
    return out;
}

PlanSourceFacts plan_facts_of_config(const json& config, std::uint64_t weight_bytes,
                                     runtime::WeightBasis basis) {
    const Geometry g = geometry_of_config(config);
    auto out         = finish(g, weight_bytes, basis);
    // A checkpoint's Qwen4 engram table as the converter stores it (q8_g32_fp16: 34 bytes a 32),
    // Gemma 4's per-layer table as published (BF16).
    if (g.ple_table_elements > 0) {
        out.model.host_table_bytes = static_cast<std::uint64_t>(g.ple_table_elements * 34.0 / 32.0);
    } else if (g.model_type == "gemma4_text" && g.ple_width > 0) {
        out.model.host_table_bytes =
            static_cast<std::uint64_t>(2.0 * g.ple_width * g.layers * g.vocab);
    }
    // The Hugging Face Qwen4 checkpoint runs as its default recipe converts it (convert/qwen4.cpp
    // qwen4_q4): the routed experts 4.25 bits a weight, the mixers 8.5, every other weight Q6
    // (6.25), the table beside them; not as its ~60 GB of files.
    if (g.model_type == "qwen4_moe_text" &&
        config.value("model_type", std::string()) != "qwen4_moe_text" && out.model.params > 0) {
        const double routed =
            static_cast<double>(g.layers) * g.experts * 3.0 * g.hidden * g.expert_ffn;
        // The hyper-connection mixers stay Q8 (8.5): before every sublayer and the head.
        const double mixers =
            (2.0 * g.layers + 1) * g.hc_streams * g.hidden * (2.0 * g.hc_low_rank + g.hc_streams);
        const double rest      = std::max(0.0, out.model.params - routed - mixers);
        out.model.weight_bytes = static_cast<std::uint64_t>(
                                     routed * 4.25 / 8.0 + mixers * 8.5 / 8.0 + rest * 6.25 / 8.0) +
                                 out.model.host_table_bytes;
        // Its MTP block (an attention block, its two mixers and head mixer, eh_proj) as qwen4_q4
        // stores it, in place of the checkpoint's FP8 / BF16 bytes.
        const auto text = config.find("text_config");
        const json& tc  = text != config.end() && text->is_object() ? *text : config;
        if (number(tc, "mtp_num_hidden_layers") > 0 && g.attention_layers > 0) {
            const double h            = g.hidden;
            const double hc           = static_cast<double>(g.hc_streams) * h;
            const double block_routed = g.experts * 3.0 * h * g.expert_ffn;
            const double block_mixers = 3.0 * hc * (2.0 * g.hc_low_rank + g.hc_streams);
            const double block_other =
                g.attention_params / g.attention_layers + 3.0 * h * g.shared_ffn + 2.0 * h * h;
            out.model.mtp_bytes = static_cast<std::uint64_t>(
                block_routed * 4.25 / 8.0 + block_mixers * 8.5 / 8.0 + block_other * 6.25 / 8.0);
        }
    }
    return out;
}

void CheckpointBytes::add(const std::string& name, std::uint64_t bytes) {
    const auto has = [&](const char* part) { return name.find(part) != std::string::npos; };
    (has("vision") || has("visual") || has("audio") ? towers
     : convert::mtp_tensor(name)                    ? mtp
     : name.ends_with("lm_head.weight")             ? head
                                                    : text) += bytes;
}

PlanSourceFacts plan_facts_of_config(const json& config, const CheckpointBytes& bytes) {
    const Geometry g = geometry_of_config(config);
    // Nemotron-H's MTP layers are not converted with it: its drafter is a file of its own.
    const std::uint64_t mtp  = g.model_type == "nemotron_h" ? 0 : bytes.mtp;
    const std::uint64_t head = g.tied ? 0 : bytes.head;
    auto out =
        plan_facts_of_config(config, bytes.text + head + mtp, runtime::WeightBasis::FileSize);
    // Not where the facts price a converted block (Qwen4's checkpoint, above).
    if (out.model.mtp_bytes == 0) { out.model.mtp_bytes = mtp; }
    out.model.vision_bytes = bytes.towers;
    return out;
}

namespace {
PromptShapeSource& prompt_shape_source() {
    static PromptShapeSource source;
    return source;
}

// The count renders the artifact's chat template twice; a start reads the facts several times, so
// it is kept per artifact path and write time.
std::optional<runtime::PromptShape> prompt_shape_of(const std::filesystem::path& artifact) {
    static std::mutex mutex;
    static std::map<std::filesystem::path,
                    std::pair<std::filesystem::file_time_type, std::optional<runtime::PromptShape>>>
        counted;
    std::error_code error;
    const auto written = std::filesystem::last_write_time(artifact, error);
    std::lock_guard lock(mutex);
    if (const auto it = counted.find(artifact);
        !error && it != counted.end() && it->second.first == written) {
        return it->second.second;
    }
    const std::optional<runtime::PromptShape> calls = prompt_shape_source()(artifact);
    if (!error) { counted[artifact] = {written, calls}; }
    return calls;
}
} // namespace

void set_prompt_shape_source(PromptShapeSource source) {
    prompt_shape_source() = std::move(source);
}

bool chats_think(const std::filesystem::path& artifact, std::optional<bool> enable_thinking) {
    if (enable_thinking) { return *enable_thinking; }
    if (!prompt_shape_source() || artifact.empty()) { return true; }
    return prompt_shape_of(artifact).value_or(runtime::PromptShape{}).thinks;
}

namespace {
PromptShapeFilesSource& prompt_shape_files_source() {
    static PromptShapeFilesSource source;
    return source;
}

// The counts of the registered reader (a new reader, another template or prefix reuse: cleared).
std::mutex& tail_calls_mutex() {
    static std::mutex mutex;
    return mutex;
}

std::map<std::string, std::optional<runtime::PromptShape>>& tail_calls_counted() {
    static std::map<std::string, std::optional<runtime::PromptShape>> counted;
    return counted;
}

// A GGUF's frontend rebuilt from its metadata, counted once per frontend: a plan reads the facts
// of every listed quantization, whose tokenizer and template are one. The key is the rebuilt files
// themselves (rebuilding them costs little beside the count: a frontend and two template renders).
// Metadata the rebuild cannot read prices no tail call, as an unreadable frontend does; so does a
// GGUF that cannot rebuild its tokenizer (a tokenizer the rebuild does not know), or its template
// where the program serves none of its own (--chat-template: the reader's), whose conversion takes
// the base model's files (convert/acquire.cpp base_tokenizer), not read here: 0, as before the
// GGUF counted any.
std::optional<runtime::PromptShape> prompt_shape_of_frontend(const convert::GgufFile& head);

// The same counts by the GGUF metadata the count depends on (every tokenizer key and the
// architecture: the files convert::gguf_frontend_resources rebuilds from it; its sampling defaults
// it also reads never reach the count): the rebuild itself is what a plan of a repository's every
// quantization repeated (#1400: 13-20 % of a --plan), the metadata is one.
std::map<std::string, std::optional<runtime::PromptShape>>& gguf_tail_calls_counted() {
    static std::map<std::string, std::optional<runtime::PromptShape>> counted;
    return counted;
}

// Raised by set_prompt_shape_files_source: a count made with the reader before it is dropped.
std::uint64_t& tail_calls_generation() {
    static std::uint64_t generation = 0;
    return generation;
}

// A metadata value's bytes as they are: a GGUF's strings need not be UTF-8 (raw-byte vocabularies),
// which Json::dump() refuses; strings length-prefixed, so no two values share a spelling.
void append_metadata(std::string& out, const nlohmann::json& value) {
    if (value.is_string()) {
        const auto& text = value.get_ref<const std::string&>();
        out += std::to_string(text.size());
        out += ':';
        out += text;
    } else if (value.is_array()) {
        out += '[';
        for (const auto& item : value) { append_metadata(out, item); }
        out += ']';
    } else if (value.is_object()) {
        out += '{';
        for (const auto& [key, item] : value.items()) {
            append_metadata(out, key);
            append_metadata(out, item);
        }
        out += '}';
    } else {
        out += value.dump();
    }
}

std::string gguf_frontend_identity(const convert::GgufFile& head) {
    std::string keys;
    for (const auto& [key, value] : head.metadata.items()) {
        if (key.rfind("tokenizer.", 0) != 0 && key != "general.architecture") { continue; }
        append_metadata(keys, key);
        append_metadata(keys, value);
    }
    return sha256_hex(keys);
}

std::optional<runtime::PromptShape> prompt_shape_of_gguf(const convert::GgufFile& head) {
    std::uint64_t generation = 0;
    {
        std::lock_guard lock(tail_calls_mutex());
        if (!prompt_shape_files_source()) { return std::nullopt; }
        generation = tail_calls_generation();
    }
    if (head.find("tokenizer.ggml.tokens") == nullptr) { return std::nullopt; }
    const std::string identity = gguf_frontend_identity(head);
    {
        std::lock_guard lock(tail_calls_mutex());
        if (const auto it = gguf_tail_calls_counted().find(identity);
            it != gguf_tail_calls_counted().end()) {
            return it->second;
        }
    }
    const std::optional<runtime::PromptShape> calls = prompt_shape_of_frontend(head);
    std::lock_guard lock(tail_calls_mutex());
    if (tail_calls_generation() == generation) { gguf_tail_calls_counted()[identity] = calls; }
    return calls;
}

std::optional<runtime::PromptShape> prompt_shape_of_frontend(const convert::GgufFile& head) {
    PromptFrontendFiles files;
    try {
        const convert::RebuiltResources rebuilt = convert::gguf_frontend_resources(head);
        const auto file = [&rebuilt](const char* role) {
            const auto it = rebuilt.files.find(role);
            return it != rebuilt.files.end() ? it->second : std::string();
        };
        files = {file("tokenizer.json"), file("tokenizer_config.json"), file("chat_template.jinja"),
                 file("generation_config.json")};
    } catch (const std::exception&) { return std::nullopt; }
    if (files.tokenizer_json.empty()) { return std::nullopt; }
    std::string key = files.tokenizer_json;
    for (const std::string* part : {&files.tokenizer_config_json, &files.chat_template_jinja, &files.generation_config_json}) {
        key += '\n';
        key += std::to_string(part->size());
        key += '\n';
        key += *part;
    }
    std::lock_guard lock(tail_calls_mutex());
    if (const auto it = tail_calls_counted().find(key); it != tail_calls_counted().end()) { return it->second; }
    const std::optional<runtime::PromptShape> calls = prompt_shape_files_source()(files);
    tail_calls_counted()[key] = calls;
    return calls;
}
} // namespace

void set_prompt_shape_files_source(PromptShapeFilesSource source) {
    std::lock_guard lock(tail_calls_mutex());
    prompt_shape_files_source() = std::move(source);
    tail_calls_counted().clear();
    gguf_tail_calls_counted().clear();
    ++tail_calls_generation();
}

namespace {

PlanSourceFacts directory_facts(const artifact::Directory& dir, const std::string& where);

// The families whose workspace query binds the model over the artifact's directory (#615): Qwen
// 3.5 (W2) and Qwen4 in its Program (#1386: its QSA selection grows with the context), the dense
// decoder and NemotronH (W3), Inkling 2.
bool binds_directory(const runtime::PlanModelFacts& model) {
    const std::string& type = model.model_type;
    return type == "qwen3_5_text" || type == "qwen3_5_moe_text" || type == "qwen4_moe_text" ||
           runtime::hf_decoder_family(type) || type == "inkling2_text";
}

// What the workspace query reads of an artifact beside its facts (#615): its directory and its
// tokenizer's public ids, kept per path, write time, size, the file's own identity and the
// directory its parts resolve in. A start
// reads its artifact's facts up to three times and a --plan more; the copy of a 35B-A3B's
// ~30,000-object directory and the tokenizer (a ~10 MB tokenizer.json) are made once, and the facts
// share one directory, which the query's described start is kept by.
struct KeptArtifact {
    std::filesystem::path path; // canonical where it resolves
    // Where the reader resolves a multipart file's continuations: the directory of the path as
    // given (artifact::Reader opens each part beside it), canonical where it resolves. An entry
    // reached through a symlink in another directory reads other parts, so it is another key.
    std::filesystem::path parts;
    std::filesystem::file_time_type written;
    std::uintmax_t size = 0;
    // The reader's id: a new conversion written over the file within the clock's resolution
    // differs (an in-place relayout keeps it; its write time tells it apart).
    artifact::ArtifactId id{};
    std::shared_ptr<const artifact::Directory> directory;
    std::uint32_t tokenizer_tokens = 0;
};

// The artifacts kept at once (#837): a serve plans with a few distinct sets of load options of one
// file, a hub listing reads each row's file once; the least recently read is dropped first, so a
// long-lived process holds at most this many directories (and the described starts they keep).
constexpr std::size_t kKeptArtifacts = 4;

KeptArtifact kept_artifact(const std::filesystem::path& artifact, const artifact::Reader& reader) {
    static std::mutex mutex;
    static std::list<KeptArtifact> kept; // the most recently read first
    std::error_code time_error, size_error, path_error;
    const auto written                = std::filesystem::last_write_time(artifact, time_error);
    const auto size                   = std::filesystem::file_size(artifact, size_error);
    const auto canonical              = std::filesystem::weakly_canonical(artifact, path_error);
    const std::filesystem::path& path = path_error ? artifact : canonical;
    std::error_code parts_error;
    const auto parts_canonical = std::filesystem::weakly_canonical(
        artifact.parent_path().empty() ? std::filesystem::path(".") : artifact.parent_path(),
        parts_error);
    const std::filesystem::path parts = parts_error ? artifact.parent_path() : parts_canonical;
    const artifact::ArtifactId& id    = reader.artifact_id();
    const bool keyed                  = !time_error && !size_error;
    const auto same_key = [&](const KeptArtifact& k) { return k.path == path && k.parts == parts; };
    std::shared_ptr<const artifact::Directory> directory;
    {
        std::lock_guard lock(mutex);
        const auto it = std::find_if(kept.begin(), kept.end(), same_key);
        if (keyed && it != kept.end() && it->written == written && it->size == size &&
            it->id == id) {
            kept.splice(kept.begin(), kept, it);
            // A count not read (no query registered yet, a tokenizer that failed) is asked again.
            if (it->tokenizer_tokens != 0) { return *it; }
            directory = it->directory;
        }
    }
    if (!directory) { directory = std::make_shared<const artifact::Directory>(reader.directory()); }
    KeptArtifact out{path,
                     parts,
                     written,
                     size,
                     id,
                     std::move(directory),
                     runtime::plan_tokenizer_tokens(reader).value_or(0)};
    if (keyed) {
        std::lock_guard lock(mutex);
        kept.remove_if(same_key);
        kept.push_front(out);
        while (kept.size() > kKeptArtifacts) { kept.pop_back(); }
    }
    return out;
}

} // namespace

PlanSourceFacts plan_facts_of_artifact(const std::filesystem::path& artifact) {
    const artifact::Reader reader(artifact);
    auto out = directory_facts(reader.directory(), artifact.string());
    if (prompt_shape_source()) { take_prompt_shape(out, prompt_shape_of(artifact)); }
    // The directory and the tokenizer's public ids for the workspace query that binds the model
    // over them: the file's frontend resources, as a start reads them.
    if (binds_directory(out.model)) {
        const KeptArtifact kept      = kept_artifact(artifact, reader);
        out.model.artifact_directory = kept.directory;
        out.model.tokenizer_tokens   = kept.tokenizer_tokens;
    }
    return out;
}

namespace {

// PlanModelFacts::own_scale_bytes: an NVFP4 bank keeps the scales of 128 rows in a tile, and an
// expert that ends inside one shares it with the next.
std::uint64_t own_scale_bytes(const artifact::Directory& dir,
                              const std::vector<std::optional<std::string>>& routed) {
    // The experts of each object, by the part of a name up to their number; a stacked bank
    // (experts, rows, columns) has one name.
    std::map<std::size_t, std::set<std::string>> experts;
    for (const auto& [name, binding] : dir.bindings) {
        constexpr std::string_view kExperts = "/experts/";
        const auto at                       = name.find(kExperts);
        if (at == std::string::npos) { continue; }
        for (const auto& piece : binding.parts) {
            const std::size_t i = piece.object.index;
            if (i < routed.size() && routed[i]) {
                experts[i].insert(name.substr(0, name.find('/', at + kExperts.size())));
            }
        }
    }
    constexpr std::uint64_t kTileRows = 128;
    std::uint64_t out                 = 0;
    for (const auto& [i, of] : experts) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&dir.objects[i]);
        if (tensor == nullptr || tensor->format != "nvfp4") { continue; }
        const auto& shape = tensor->shape;
        if (shape.size() != 2 && shape.size() != 3) { continue; }
        const std::uint64_t count = shape.size() == 3 ? shape[0] : of.size();
        const std::uint64_t rows  = shape.size() == 3 ? shape[1] : shape[0] / count;
        if (rows % kTileRows == 0) { continue; }
        // A byte for 16 columns.
        const std::uint64_t k = (shape.back() + 63) / 64 * 64;
        out += count * ((rows + kTileRows - 1) / kTileRows) * kTileRows * (k / 16);
    }
    return out;
}

PlanSourceFacts directory_facts(const artifact::Directory& dir, const std::string& where) {
    const auto text = dir.components.find("text");
    if (text == dir.components.end()) {
        throw std::runtime_error(where + ": the artifact has no text component");
    }

    // The vision encoder's tensors stay off the Device for a text plan: the objects only
    // "vision/..." parameters bind (a parameter is named <component>/<name>).
    // An object only a component the options may leave unloaded binds: the vision encoder's (under
    // --vision), the MTP layers' (under MTP), the own DFlash drafter's (under DFlash).
    enum Part : std::uint8_t { Vision, Mtp, Drafter, Proposal, Other, Parts };

    std::vector<std::array<bool, Parts>> marks(dir.objects.size(), std::array<bool, Parts>{});
    // The routed expert objects as the runtime counts them (model_instance.cpp).
    const auto routed = artifact::routed_expert_object_layers(dir);
    ExpertRoutes expert_routes;
    // The width of the activation each routed bank reads (ExpertRoutes::add): the hidden size for a
    // gate/up bank ("experts/<i>/gate_up", "/gate", "/up"), the bank's own K for a down bank.
    const std::uint64_t hidden = geometry_of_config(text->second.config).hidden;
    std::vector<std::uint8_t> reads_x(dir.objects.size(), 0);
    for (const auto& [name, binding] : dir.bindings) {
        if (!artifact::routed_expert_layer(name) || name.ends_with("/down")) { continue; }
        for (const auto& piece : binding.parts) {
            if (piece.object.index < reads_x.size()) { reads_x[piece.object.index] = 1; }
        }
    }
    // The activation policy each routed object's uses record (the converter's, convert/planner.cpp;
    // the start reads it: models/common/weight_use.cpp), the strictest where several read it; none
    // where a use records none (ExpertRoutes: the layer's policy unknown). An A16Only use stands
    // whatever another use leaves unrecorded: the object never takes a narrower input (#1081).
    enum class Recorded : std::uint8_t { None, Policy, Unknown };
    std::vector<std::optional<artifact::ActivationPolicy>> recorded(dir.objects.size());
    std::vector<Recorded> used(dir.objects.size(), Recorded::None);
    for (const auto& [key, use] : dir.uses) {
        if (!artifact::routed_expert_layer(use.parameter)) { continue; }
        const auto binding = dir.bindings.find(use.parameter);
        if (binding == dir.bindings.end()) { continue; }
        for (const auto& piece : binding->second.parts) {
            const std::size_t i = piece.object.index;
            if (i >= recorded.size()) { continue; }
            auto& r = recorded[i];
            const bool a16 = use.activation_policy == artifact::ActivationPolicy::A16Only;
            if (a16) {
                r       = use.activation_policy;
                used[i] = Recorded::Policy;
            } else if (used[i] == Recorded::Policy && r == artifact::ActivationPolicy::A16Only) {
                // already the strictest
            } else if (!use.activation_policy) {
                used[i] = Recorded::Unknown; // a use without a policy, whatever the others say
            } else if (used[i] == Recorded::None ||
                       (used[i] == Recorded::Policy &&
                        static_cast<int>(*use.activation_policy) < static_cast<int>(*r))) {
                r       = use.activation_policy;
                used[i] = Recorded::Policy;
            }
        }
    }
    for (std::size_t i = 0; i < recorded.size(); ++i) {
        if (used[i] != Recorded::Policy) { recorded[i].reset(); }
    }
    // The input table's objects that the output head does not share (an untied table: a decode
    // step gathers one row of it).
    std::vector<std::uint8_t> table(dir.objects.size(), 0); // bit 0: input table, bit 1: head
    for (const auto& [name, binding] : dir.bindings) {
        // bit 2: Qwen4's engram table (PlanModelFacts::host_table_bytes).
        const std::uint8_t bit = name == "text/token_embedding" ? 1
                                 : name == "text/output_head"   ? 2
                                 : name == "text/ple_table"     ? 4
                                                                : 0;
        for (const auto& piece : binding.parts) {
            if (bit != 0 && piece.object.index < table.size()) { table[piece.object.index] |= bit; }
        }
    }
    // The untied input table's bytes: the embedding binding's own element range of each object
    // the head does not share (a packed object holds other parameters' elements too).
    std::uint64_t input_table_bytes = 0;
    if (const auto embedding = dir.bindings.find("text/token_embedding");
        embedding != dir.bindings.end()) {
        for (const auto& piece : embedding->second.parts) {
            const std::size_t i = piece.object.index;
            if (i >= dir.objects.size() || table[i] != 1) { continue; }
            const auto* tensor = std::get_if<artifact::TensorObject>(&dir.objects[i]);
            if (tensor == nullptr) { continue; }
            double n = tensor->shape.empty() ? 0 : 1;
            for (const std::uint64_t d : tensor->shape) { n *= static_cast<double>(d); }
            const double share =
                piece.end > piece.begin && n > 0
                    ? std::min(1.0, static_cast<double>(piece.end - piece.begin) / n)
                    : 1.0;
            input_table_bytes += static_cast<std::uint64_t>(share * static_cast<double>(tensor->bytes));
        }
    }
    for (const auto& [name, binding] : dir.bindings) {
        const Part part = starts_with(name, "vision/")                                    ? Vision
                          : starts_with(name, "mtp/")                                     ? Mtp
                          : starts_with(name, "dflash/") || starts_with(name, "dflash2/") ? Drafter
                          : starts_with(name, "proposal/")                                ? Proposal
                                                                                          : Other;
        for (const auto& piece : binding.parts) {
            if (piece.object.index < marks.size()) { marks[piece.object.index][part] = true; }
        }
    }
    std::uint64_t bytes = 0, vision_bytes = 0, mtp_bytes = 0, drafter_bytes = 0, proposal_bytes = 0,
                  routed_bytes = 0, mtp_routed_bytes = 0, host_table_bytes = 0;
    // The weights' elements the bytes cover, the own drafter, the proposal head and the engram
    // left out: as a GGUF's tensor table counts the model it converts from (bits_per_weight's
    // denominator on both paths).
    double elements = 0;
    std::set<std::string> formats, layer_formats, rest_formats;
    for (std::size_t i = 0; i < dir.objects.size(); ++i) {
        const auto* tensor = std::get_if<artifact::TensorObject>(&dir.objects[i]);
        if (tensor == nullptr) { continue; } // resources
        const auto& m    = marks[i];
        const bool alone =
            !m[Other] &&
            (int(m[Vision]) + int(m[Mtp]) + int(m[Drafter]) + int(m[Proposal]) == 1);
        if (alone && m[Vision]) {
            vision_bytes += tensor->bytes; // off the text plan's weights
            continue;
        }
        bytes += tensor->bytes;
        formats.insert(tensor->format);
        if (table[i] == 4) { host_table_bytes += tensor->bytes; }
        if (table[i] == 0 && !(alone && (m[Mtp] || m[Drafter] || m[Proposal]))) {
            layer_formats.insert(tensor->format); // the trunk's layers
            if (!routed[i]) { rest_formats.insert(tensor->format); }
        }
        if (alone && m[Mtp]) { mtp_bytes += tensor->bytes; }
        if (routed[i]) {
            // The trunk's banks and an MTP layer's apart, as a GGUF's (its NextN blocks apart): an
            // MTP layer's banks run under MTP alone, and the decode step's weights leave the MTP
            // layers out (plan_choice.cpp; #1366: counted with the trunk's, the step's routed
            // read was 0.45 GB high and its rest as much low on Qwen4).
            if (alone && m[Mtp]) {
                mtp_routed_bytes += tensor->bytes;
            } else {
                routed_bytes += tensor->bytes;
            }
            if (!tensor->shape.empty() && !(alone && m[Mtp])) {
                const std::uint64_t k = tensor->shape.back();
                expert_routes.add(*routed[i], reads_x[i] == 0, tensor->format, tensor->layout, k,
                                  reads_x[i] ? hidden : k, tensor->bytes, recorded[i],
                                  used[i] != Recorded::None);
            }
        }
        if (alone && m[Drafter]) {
            drafter_bytes += tensor->bytes;
        } else if (alone && m[Proposal]) {
            proposal_bytes += tensor->bytes;
        } else if (table[i] != 4) {
            double n = tensor->shape.empty() ? 0 : 1;
            for (const std::uint64_t d : tensor->shape) { n *= static_cast<double>(d); }
            elements += n;
        }
    }
    const auto artifact_geometry = geometry_of_config(text->second.config);
    auto out                     = finish(artifact_geometry, bytes, runtime::WeightBasis::Artifact);
    out.model.vision_bytes      = vision_bytes;
    out.model.host_table_bytes    = host_table_bytes;
    out.model.mtp_bytes         = mtp_bytes;
    out.model.own_drafter_bytes = drafter_bytes;
    out.model.routed_expert_bytes = routed_bytes;
    out.model.mtp_routed_expert_bytes = mtp_routed_bytes;
    out.model.expert_prefill      = expert_routes.route();
    out.model.expert_prefill_int8 = expert_routes.route(true);
    out.model.expert_layers       = expert_routes.layers(artifact_geometry.ffn_matrices != 2);
    out.model.routed_layer_bytes      = expert_routes.ordered_bytes();
    out.model.own_scale_bytes         = own_scale_bytes(dir, routed);
    out.shape.input_table_bytes = input_table_bytes;
    out.model.weight_elements   = elements;
    // The source quantization the converter recorded (a GGUF file name's label), where the
    // weights are still its encodings: a maintainer requantization (--maintainer-quantize) stores
    // other ones, priced by what the artifact holds (no label).
    const auto requantized = dir.provenance.find("maintainer_quantize");
    if (const auto q = dir.provenance.find("quant");
        q != dir.provenance.end() && q->is_string() &&
        !(requantized != dir.provenance.end() && requantized->is_boolean() && requantized->get<bool>())) {
        out.shape.quant_label = q->get<std::string>();
        // The files it was converted from, still their encodings: a measurement of them is its.
        out.shape.weights = spec::provenance_weights(dir.provenance).value_or("");
    }
    out.model.proposal_bytes    = proposal_bytes;
    out.model.proposal_serves_mtp =
        dir.uses.contains({std::string("proposal/head"), std::string("mtp/final_hidden")});
    out.model.proposal_serves_dflash =
        dir.uses.contains({std::string("proposal/head"), std::string("dflash/final_hidden")});
    out.model.proposal_serves_dflash2 =
        dir.uses.contains({std::string("proposal/head"), std::string("dflash2/final_hidden")});
    // What a drafter's own leading rows take of it (qwen3_5 bind_proposal loads no others).
    const spec::ProposalRows proposal_rows = spec::artifact_proposal_rows(dir);
    const auto loaded                      = [&](std::uint64_t rows) {
        std::uint64_t taken = 0;
        for (const char* name : {"proposal/head", "proposal/token_ids"}) {
            const auto bound = dir.bindings.find(name);
            if (rows == 0 || bound == dir.bindings.end()) { continue; }
            const auto& tensor = dir.tensor(bound->second.parts.at(0).object);
            const auto layout  = artifact::parse_layout(tensor.layout);
            const auto whole =
                weight_geometry(artifact::parse_format(tensor.format), layout, tensor.shape);
            taken += weight_row_prefix(whole, rows).value_or(whole).bytes;
        }
        return taken;
    };
    out.model.proposal_mtp_bytes    = loaded(proposal_rows.of("mtp"));
    out.model.proposal_dflash_bytes = loaded(proposal_rows.of("dflash"));
    out.shape.builtin_mtp       = out.shape.builtin_mtp || dir.components.contains("mtp");
    // A Qwen artifact's own DFlash drafter (its dflash or dflash2 component).
    for (const char* component : {"dflash", "dflash2"}) {
        const auto it = dir.components.find(component);
        if (it == dir.components.end() || out.model.state.drafter) { continue; }
        out.model.state.drafter = plan_drafter_state_of_config(it->second.config, out.model.hidden);
    }
    out.shape.weight_formats = std::vector<std::string>(formats.begin(), formats.end());
    out.shape.layer_formats  = std::vector<std::string>(layer_formats.begin(), layer_formats.end());
    out.shape.rest_layer_formats = std::vector<std::string>(rest_formats.begin(), rest_formats.end());
    // The bound formats, as a whole GGUF's tensor table gives them (#302): the trunk's linears by
    // role, the routed banks', the head's with its rows.
    const ArtifactFormats bound   = artifact_formats(dir);
    out.model.expert_up_formats   = std::vector<std::string>(bound.expert_up.begin(), bound.expert_up.end());
    out.model.expert_down_formats = std::vector<std::string>(bound.expert_down.begin(), bound.expert_down.end());
    out.model.head_format         = bound.head_format;
    if (out.model.hidden != 0) { out.model.head_rows = bound.head_elements / out.model.hidden; }
    split_linears_by_format(out.model.linears, bound.roles);
    return out;
}

} // namespace

PlanSourceFacts plan_facts_of_directory(const artifact::Directory& dir, const std::string& where) {
    auto out = directory_facts(dir, where);
    if (binds_directory(out.model)) {
        out.model.artifact_directory = std::make_shared<const artifact::Directory>(dir);
    }
    return out;
}

PlanSourceFacts with_weights(PlanSourceFacts facts, std::uint64_t bytes,
                             runtime::WeightBasis basis) {
    // The speculation-only shares at the other quantization: in proportion (a listing names only
    // the file's size).
    const auto scaled = [&](std::uint64_t part) -> std::uint64_t {
        const std::uint64_t whole = facts.model.weight_bytes;
        if (whole == 0 || part == 0) { return 0; }
        return static_cast<std::uint64_t>(static_cast<long double>(part) * bytes / whole);
    };
    facts.model.mtp_bytes         = scaled(facts.model.mtp_bytes);
    facts.shape.input_table_bytes = scaled(facts.shape.input_table_bytes);
    facts.model.own_drafter_bytes = scaled(facts.model.own_drafter_bytes);
    facts.model.embedding_bytes   = scaled(facts.model.embedding_bytes);
    facts.model.routed_expert_bytes     = scaled(facts.model.routed_expert_bytes);
    facts.model.mtp_routed_expert_bytes = scaled(facts.model.mtp_routed_expert_bytes);
    // Another quantization's weight formats are not this file's: unknown (its label names them).
    if (bytes != facts.model.weight_bytes) {
        facts.shape.weight_formats.clear();
        facts.shape.layer_formats.clear();
        facts.shape.rest_layer_formats.clear();
        facts.model.expert_prefill         = runtime::ExpertPrefill::Unknown;
        facts.model.expert_prefill_int8    = runtime::ExpertPrefill::Unknown;
        facts.model.expert_prefill_assumed = false;
        facts.model.expert_layers.clear();
        facts.model.artifact_directory.reset(); // its bindings are this file's too
        // Nor its host table (one table beside many quantizations, not in proportion: a listed
        // row's own from row_host_table).
        facts.model.host_table_bytes = 0;
    }
    facts.model.weight_bytes      = bytes;
    facts.model.weight_basis      = basis;
    return facts;
}

HostTablePlacement plan_host_table(const EngineOptions& options) {
    if (options.host_table != HostTablePlacement::Auto || options.artifact_path.empty()) {
        return options.host_table;
    }
    try {
        {
            const artifact::Reader reader(options.artifact_path);
            const auto text = reader.directory().components.find("text");
            if (text == reader.directory().components.end() ||
                text->second.config.value("model_type", std::string()) != "qwen4_moe_text") {
                return HostTablePlacement::Auto;
            }
        }
        // The artifact's facts with its directory and tokenizer (plan_facts_of_artifact): the dry
        // run sizes each rung's workspace by the start's own planner, the QSA selection that grows
        // with the context included (#1386), so the placement is priced as the start will run.
        const PlanSourceFacts facts = plan_facts_of_artifact(options.artifact_path);
        if (facts.model.host_table_bytes == 0) { return HostTablePlacement::Auto; }
        const runtime::PlanDeviceFacts device =
            plan_device_of_cuda(options.device, true, runtime::plan_automatic_fit(options));
        const runtime::DryRunPlan plan = runtime::dry_run_plan(facts.model, device, options);
        if (plan.host_table_placement == "device") { return HostTablePlacement::Device; }
        if (plan.host_table_placement == "host") { return HostTablePlacement::Host; }
        if (plan.host_table_placement == "disk") { return HostTablePlacement::Disk; }
    } catch (const std::exception&) {} // the loader's own default
    return HostTablePlacement::Auto;
}

std::uint32_t plan_expert_cache(const EngineOptions& options) {
    if (options.expert_offload != ExpertOffload::Auto) { return options.expert_cache_mib; }
    if (options.artifact_path.empty()) {
        throw std::runtime_error("--expert-offload auto: no artifact to size the expert cache for");
    }
    const PlanSourceFacts facts = plan_facts_of_artifact(options.artifact_path);
    const runtime::PlanDeviceFacts device =
        plan_device_of_cuda(options.device, true, runtime::plan_automatic_fit(options));
    const runtime::DryRunPlan plan = runtime::dry_run_plan(facts.model, device, options);
    if (!plan.expert_cache_mib) {
        throw std::runtime_error(
            "--expert-offload auto: the model has no routed experts to offload");
    }
    return *plan.expert_cache_mib;
}

std::uint32_t plan_expert_chunk(const EngineOptions& options) {
    std::uint32_t chunk = options.prefill_chunk;
    if (options.expert_offload != ExpertOffload::Fixed || !options.prefill_chunk_automatic ||
        options.max_concurrency > 1 || options.artifact_path.empty()) {
        return chunk;
    }
    try {
        const PlanSourceFacts facts = plan_facts_of_artifact(options.artifact_path);
        const runtime::PlanDeviceFacts device =
            plan_device_of_cuda(options.device, true, runtime::plan_automatic_fit(options));
        const auto at = [&](std::uint32_t width) {
            EngineOptions asked = options;
            asked.prefill_chunk = width;
            return runtime::dry_run_plan(facts.model, device, asked);
        };
        const runtime::DryRunPlan plan = at(chunk);
        const runtime::DryRunRung* own = plan.chosen();
        while (own != nullptr && chunk < own->rung.max_context &&
               chunk < runtime::kPlanWidestOffloadChunk &&
               runtime::plan_width_holds(at(2 * chunk), 2 * chunk, plan)) {
            chunk *= 2;
        }
    } catch (const std::exception&) {} // the loader names what does not fit
    return chunk;
}

std::uint32_t plan_expert_file_layers(const EngineOptions& options) {
    if (options.expert_offload == ExpertOffload::Off) { return 0; }
    // The test pin (--expert-file-layers): the file path against the pinned one on a host with
    // RAM for both (bytes equal).
    if (options.maintainer.expert_file_layers) { return *options.maintainer.expert_file_layers; }
    if (options.artifact_path.empty()) { return 0; }
    try {
        const PlanSourceFacts facts = plan_facts_of_artifact(options.artifact_path);
        const runtime::PlanDeviceFacts device =
            plan_device_of_cuda(options.device, true, runtime::plan_automatic_fit(options));
        return runtime::dry_run_plan(facts.model, device, options).expert_file_layers;
    } catch (const std::exception&) {
        return 0; // the loader's refusal names what does not fit
    }
}

bool has_host_table(const runtime::PlanModelFacts& model) {
    return (model.model_type == "qwen4_moe_text" && model.state.ple_conv_rows > 1) ||
           (model.model_type == "gemma4_text" && model.ple_width != 0);
}

bool host_paravirtual() {
#ifdef _WIN32
    return true;
#else
    static const bool present = [] {
        std::error_code error;
        return std::filesystem::exists("/dev/dxg", error);
    }();
    return present;
#endif
}

std::optional<runtime::PlanDeviceFacts> plan_device_of_board(std::string_view spec,
                                                             std::string* error) {
    const auto fail = [&](std::string message) -> std::optional<runtime::PlanDeviceFacts> {
        if (error != nullptr) { *error = std::move(message); }
        return std::nullopt;
    };
    std::vector<std::string> parts;
    std::vector<std::size_t> commas;
    for (std::size_t begin = 0;;) {
        const auto comma = spec.find(',', begin);
        parts.push_back(trim(spec.substr(
            begin, comma == std::string_view::npos ? std::string_view::npos : comma - begin)));
        if (comma == std::string_view::npos) { break; }
        commas.push_back(comma);
        begin = comma + 1;
    }
    const auto table = gpu_facts_table();
    // A registry name may hold commas ("GeForce GTX 1650 (TU116, GDDR6)"): the longest leading run
    // of parts that is a row's exact name is the board, the parts after it its facts (#831).
    const auto names_a_row = [&](std::string_view text) {
        const auto wanted = normalized_board(text);
        return std::any_of(table.begin(), table.end(), [&](const GpuFactsRow& r) {
            return normalized_board(r.name) == wanted ||
                   std::any_of(r.subsystems.begin(), r.subsystems.end(),
                               [&](const GpuFactsSubsystem& v) {
                                   return normalized_board(v.name) == wanted;
                               });
        });
    };
    if (!commas.empty()) {
        std::size_t taken = 0; // the commas inside the board's name
        if (names_a_row(spec)) {
            taken = commas.size();
        } else {
            for (std::size_t k = commas.size() - 1; k > 0 && taken == 0; --k) {
                if (names_a_row(spec.substr(0, commas[k]))) { taken = k; }
            }
        }
        if (taken > 0) {
            const auto end = taken == commas.size() ? std::string_view::npos : commas[taken];
            parts.erase(parts.begin() + 1, parts.begin() + 1 + static_cast<std::ptrdiff_t>(taken));
            parts.front() = trim(spec.substr(0, end));
        }
    }
    const std::string query = parts.front();
    if (query.empty()) { return fail("no board named: give a GPU name or a PCI id (0x2684)"); }
    std::optional<bool> display, paravirtual;
    for (std::size_t i = 1; i < parts.size(); ++i) {
        const auto fact = lower(parts[i]);
        if (fact == "headless") {
            display = false;
        } else if (fact == "display") {
            display = true;
        } else if (fact == "linux") {
            paravirtual = false;
        } else if (fact == "wddm") {
            paravirtual = true;
        } else {
            return fail("unknown board fact '" + parts[i] +
                        "' (headless | display | linux | wddm)");
        }
    }

    const GpuFactsRow* row           = nullptr;
    const GpuFactsSubsystem* variant = nullptr; // a registered variant of the row (#903)
    if (const auto q = lower(query); starts_with(q, "0x") && q.size() > 2) {
        // "0x1DBA" names the product's board, "0x1DBA:0x10DE12EB" a registered variant of it.
        const auto colon     = q.find(':');
        const std::string pd = q.substr(0, colon);
        // Hex digits only, at most `digits` of them: strtoul alone takes a sign, spaces and a
        // second 0x, and a cast to 32 bits wraps a longer id onto another board's.
        const auto hex_of = [](const std::string& s,
                               std::size_t digits) -> std::optional<std::uint32_t> {
            if (s.empty() || s.size() > digits || !std::all_of(s.begin(), s.end(), [](char ch) {
                    return std::isxdigit(static_cast<unsigned char>(ch)) != 0;
                })) {
                return std::nullopt;
            }
            return static_cast<std::uint32_t>(std::stoul(s, nullptr, 16));
        };
        if (const auto id = hex_of(pd.substr(2), 4)) { row = find_gpu_facts(*id); }
        if (row == nullptr) { return fail("no board with PCI id " + query + " in gpu_facts.json"); }
        if (colon != std::string::npos) {
            // The subsystem's vendor and device: 0x10DE12EB, 10DE12EB, or lspci's 10de:12eb.
            std::string sub = q.substr(colon + 1);
            if (starts_with(sub, "0x")) { sub = sub.substr(2); }
            if (sub.size() == 9 && sub[4] == ':') { sub.erase(4, 1); }
            const auto sid = hex_of(sub, 8);
            if (!sid) {
                return fail("'" + query +
                            "': no subsystem id after ':' (write 0xDEVICE:0xVVVVDDDD, "
                            "the subsystem's vendor and device)");
            }
            for (const auto& v : row->subsystems) {
                if (v.id == *sid) { variant = &v; }
            }
            if (variant == nullptr) {
                static constexpr char kHex[] = "0123456789ABCDEF";
                std::string spelled          = "0x";
                for (int shift = 28; shift >= 0; shift -= 4) {
                    spelled += kHex[(*sid >> shift) & 0xF];
                }
                std::string listed;
                for (const auto& v : row->subsystems) {
                    listed += (listed.empty() ? "" : ", ") + v.name;
                }
                return fail("no registered variant " + spelled + " of " + row->name +
                            (listed.empty() ? " (it lists none)" : " (listed: " + listed + ")"));
            }
        }
    } else {
        // The exact name first, else the shortest name containing the query ("4090" finds
        // "GeForce RTX 4090", not "... 4090 D" or "... 4090 Laptop GPU"); the table's order
        // breaks a tie.
        // A registered variant (a row's `subsystems`, #903) is named as a board of its own.
        const auto wanted = normalized_board(query);
        for (const auto& r : table) {
            if (normalized_board(r.name) == wanted) {
                row = &r;
                break;
            }
            for (const auto& v : r.subsystems) {
                if (row == nullptr && normalized_board(v.name) == wanted) {
                    row     = &r;
                    variant = &v;
                }
            }
            if (row != nullptr) { break; }
        }
        if (row == nullptr && !wanted.empty()) {
            std::size_t best    = 0;
            const auto consider = [&](const GpuFactsRow& r, const GpuFactsSubsystem* v) {
                const auto name = normalized_board(v != nullptr ? v->name : r.name);
                if (name.find(wanted) != std::string::npos &&
                    (row == nullptr || name.size() < best)) {
                    row     = &r;
                    variant = v;
                    best    = name.size();
                }
            };
            for (const auto& c : table) {
                consider(c, nullptr);
                for (const auto& v : c.subsystems) { consider(c, &v); }
            }
        }
    }
    if (row == nullptr) {
        // Close names: those containing any word of the query.
        std::vector<std::string> words;
        for (std::size_t begin = 0; begin < query.size();) {
            const auto space = query.find(' ', begin);
            const auto word  = normalized_board(query.substr(begin, space - begin));
            if (!word.empty() && word != "rtx" && word != "nvidia" && word != "geforce") {
                words.push_back(word);
            }
            if (space == std::string::npos) { break; }
            begin = space + 1;
        }
        // A registered variant's name too (#903).
        std::vector<std::string> close;
        const auto propose = [&](const std::string& board) {
            const auto name = normalized_board(board);
            const bool near = std::any_of(words.begin(), words.end(), [&](const std::string& w) {
                return name.find(w) != std::string::npos;
            });
            if (near && close.size() < 8 &&
                std::find(close.begin(), close.end(), board) == close.end()) {
                close.push_back(board);
            }
        };
        for (const auto& r : table) {
            propose(r.name);
            for (const auto& v : r.subsystems) { propose(v.name); }
        }
        std::string message = "no board named '" + query + "' in gpu_facts.json";
        for (std::size_t i = 0; i < close.size(); ++i) {
            message += (i == 0 ? "; close names: " : ", ") + close[i];
        }
        return fail(message);
    }
    runtime::PlanDeviceFacts out;
    out.name        = variant != nullptr ? variant->name : row->name;
    out.source      = "named board " + out.name;
    out.total_bytes = runtime::plan_board_total_bytes(
        variant != nullptr && variant->vram_gib > 0 ? variant->vram_gib : row->vram_gib);
    out.pci_subsystem_id   = variant != nullptr ? variant->id : 0;
    out.compute_capability = row->major * 10 + row->minor;
    out.pci_device_id      = row->pci_device_id;
    out.sms                = row->sms;
    out.paravirtual        = paravirtual.value_or(host_paravirtual());
    // Unknown: a display under WDDM (a desktop's GPU, the conservative side), none on Linux.
    out.drives_display = display.value_or(out.paravirtual);
    return out;
}

namespace {
// What this host may pin now (#1373), nullopt where its memory cannot be read.
std::optional<std::uint64_t> host_pin_limit_now() {
    try {
        if (const auto memory = read_host_memory()) { return pinned_host_limit(*memory); }
    } catch (const std::exception&) {}
    return std::nullopt;
}
} // namespace

runtime::PlanDeviceFacts plan_device_of_cuda(int device, bool measure_free, bool stack_reset) {
    const auto check = [&](cudaError_t status, const char* what) {
        if (status != cudaSuccess) {
            throw PlanDeviceError("GPU " + std::to_string(device) + ": " + what + ": " +
                                      cudaGetErrorString(status),
                                  status == cudaErrorMemoryAllocation);
        }
    };
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, device), "cudaGetDeviceProperties");
    runtime::PlanDeviceFacts out;
    out.name               = props.name;
    out.source             = "GPU " + std::to_string(device);
    out.cuda_device        = device;
    out.total_bytes        = props.totalGlobalMem;
    out.compute_capability = props.major * 10 + props.minor;
    out.integrated         = props.integrated != 0;
    // The driver model and the display as a start reads them (core/device_traits.h, the
    // functions model_instance.cpp calls).
    out.paravirtual    = paravirtualized_gpu(device);
    out.drives_display = drives_display(device);
    // The PCI product id and the multiprocessors as the device class reads them (the
    // pciDeviceID property is the bus slot, not the product).
    const auto& cls   = device_class(device);
    out.pci_device_id = cls.pci_device_id;
    out.sms           = cls.sms;
    // The board under a shared product id, as the start's class reads it (#903): a TITAN V CEO
    // Edition is planned as itself, not as the Quadro GV100; an unread subsystem as the slowest
    // board the row lists.
    out.pci_subsystem_id     = cls.pci_subsystem_id;
    out.pci_subsystem_unread = cls.pci_subsystem_unread;
    out.host_pin_limit       = host_pin_limit_now();
    if (measure_free) {
        check(cudaSetDevice(device), "cudaSetDevice");
        // As a start reads it (model_instance.cpp, construct_or_plan): when its plan has an
        // automatic axis, with the CUDA stack limit at 0, which returns the driver's default
        // per-thread stack reservation (about 1 KiB for each resident thread: 0.09-0.19 GiB on
        // the lab's cards) before the free memory is read.
        if (stack_reset) { check(cudaDeviceSetLimit(cudaLimitStackSize, 0), "cudaDeviceSetLimit"); }
        std::size_t free_bytes = 0, total_bytes = 0;
        check(cudaMemGetInfo(&free_bytes, &total_bytes), "cudaMemGetInfo");
        out.free_bytes = free_bytes;
    }
    return out;
}

void release_plan_device(int device) noexcept {
    if (cudaSetDevice(device) == cudaSuccess) { (void)cudaDeviceReset(); }
}

runtime::PlanDeviceFacts plan_device_of_stats(const std::string& name, std::uint64_t total_bytes,
                                              int cc_major, int cc_minor,
                                              std::optional<bool> display,
                                              std::uint32_t pci_device_id, int sms) {
    runtime::PlanDeviceFacts out;
    out.name               = name;
    out.source             = "GPU (NVML)";
    out.host_pin_limit     = host_pin_limit_now();
    out.total_bytes        = total_bytes;
    out.compute_capability = cc_major * 10 + cc_minor;
    out.pci_device_id      = pci_device_id;
    out.sms                = sms;
    out.paravirtual        = host_paravirtual();
    out.drives_display     = display.value_or(out.paravirtual);
    return out;
}

json plan_facts_json(const PlanSourceFacts& facts) {
    const runtime::PlanModelFacts& m = facts.model;
    const PlanTargetShape& t         = facts.shape;
    json out                         = {{"model_type", m.model_type},
                                        {"architecture", m.architecture},
                                        {"native_context", m.native_context},
                                        {"full_layers", m.full_layers},
                                        {"full_kv_heads_total", m.full_kv_heads_total},
                                        {"full_key_dim", m.full_key_dim},
                                        {"full_value_dim", m.full_value_dim},
                                        {"sliding_layers", m.sliding_layers},
                                        {"sliding_kv_heads_total", m.sliding_kv_heads_total},
                                        {"sliding_key_dim", m.sliding_key_dim},
                                        {"sliding_value_dim", m.sliding_value_dim},
                                        {"window", m.window},
                                        {"recurrent_layers", m.recurrent_layers},
                                        {"recurrent_state_elements", m.recurrent_state_elements},
                                        {"recurrent_conv_bytes", m.recurrent_conv_bytes},
                                        {"hidden", m.hidden},
                                        {"ffn_active", m.ffn_active},
                                        {"vocab", m.vocab},
                                        {"params", m.params},
                                        {"weight_bytes", m.weight_bytes},
                                        {"weight_basis", std::string(runtime::weight_basis_name(m.weight_basis))},
                                        {"shape",
                                         {{"hidden_size", t.hidden_size},
                                          {"num_hidden_layers", t.num_hidden_layers},
                                          {"vocab_size", t.vocab_size},
                                          {"experts", t.experts},
                                          {"experts_per_token", t.experts_per_token},
                                          {"active_params", t.active_params},
                                          {"routed_expert_params", t.routed_expert_params},
                                          {"builtin_mtp", t.builtin_mtp},
                                          {"weight_formats", t.weight_formats},
                                          {"base_model", t.base_models.empty() ? std::string() : t.base_models.front()}}}};
    if (m.host_table_bytes != 0) { out["host_table_bytes"] = m.host_table_bytes; }
    if (t.revisit_share != 0) { out["shape"]["revisit_share"] = t.revisit_share; }
    if (t.prompt_params != 0) { out["shape"]["prompt_params"] = t.prompt_params; }
    return out;
}

PlanSourceFacts plan_facts_of_json(const json& j) {
    const auto basis = [](const std::string& name) {
        if (name == "artifact") { return runtime::WeightBasis::Artifact; }
        if (name == "gguf_tensors") { return runtime::WeightBasis::GgufTensors; }
        if (name == "file_size") { return runtime::WeightBasis::FileSize; }
        return runtime::WeightBasis::Unknown;
    };
    PlanSourceFacts f;
    runtime::PlanModelFacts& m = f.model;
    m.model_type               = j.at("model_type").get<std::string>();
    m.architecture             = j.at("architecture").get<std::string>();
    m.native_context           = j.at("native_context").get<std::uint32_t>();
    m.full_layers              = j.at("full_layers").get<std::uint32_t>();
    m.full_kv_heads_total      = j.at("full_kv_heads_total").get<std::uint32_t>();
    m.full_key_dim             = j.at("full_key_dim").get<std::uint32_t>();
    m.full_value_dim           = j.at("full_value_dim").get<std::uint32_t>();
    m.sliding_layers           = j.at("sliding_layers").get<std::uint32_t>();
    m.sliding_kv_heads_total   = j.at("sliding_kv_heads_total").get<std::uint32_t>();
    m.sliding_key_dim          = j.at("sliding_key_dim").get<std::uint32_t>();
    m.sliding_value_dim        = j.at("sliding_value_dim").get<std::uint32_t>();
    m.window                   = j.at("window").get<std::uint32_t>();
    m.recurrent_layers         = j.at("recurrent_layers").get<std::uint32_t>();
    m.recurrent_state_elements = j.at("recurrent_state_elements").get<std::uint64_t>();
    m.recurrent_conv_bytes     = j.at("recurrent_conv_bytes").get<std::uint64_t>();
    m.hidden                   = j.at("hidden").get<std::uint32_t>();
    m.ffn_active               = j.at("ffn_active").get<std::uint32_t>();
    m.vocab                    = j.at("vocab").get<std::uint32_t>();
    m.params                   = j.at("params").get<double>();
    m.weight_bytes             = j.at("weight_bytes").get<std::uint64_t>();
    m.weight_basis             = basis(j.at("weight_basis").get<std::string>());
    m.host_table_bytes         = j.value("host_table_bytes", std::uint64_t{0});
    const json& s              = j.at("shape");
    PlanTargetShape& t         = f.shape;
    t.hidden_size              = s.at("hidden_size").get<std::uint64_t>();
    t.num_hidden_layers        = s.at("num_hidden_layers").get<std::uint64_t>();
    t.vocab_size               = s.at("vocab_size").get<std::uint64_t>();
    t.experts                  = s.at("experts").get<int>();
    t.experts_per_token        = s.at("experts_per_token").get<int>();
    t.active_params            = s.at("active_params").get<double>();
    t.routed_expert_params     = s.at("routed_expert_params").get<double>();
    t.revisit_share            = s.value("revisit_share", 0.0);
    t.prompt_params            = s.value("prompt_params", 0.0);
    t.builtin_mtp              = s.at("builtin_mtp").get<bool>();
    t.weight_formats           = s.at("weight_formats").get<std::vector<std::string>>();
    if (const auto base = s.at("base_model").get<std::string>(); !base.empty()) {
        t.base_models = {base};
    }
    return f;
}

} // namespace ninferno::product
