// The plan without the weights for the dense decoder (dense_decoder, moe_decoder), NemotronH
// (#615 W3) and Inkling 2: --plan sizes the workspace with the start's own planner
// (target_workspace_plan, which the start's execution sizes its arena with) over the model the
// artifact's directory describes (Model::describe: the parameters load binds and prepares, without
// the payload or a device).
//
// Each case is a lab model's geometry as a converted artifact's directory (the converter's packing
// or a GGUF's one-tensor-a-parent, its formats, the Uses with their policies) read by --plan's
// facts (product::plan_facts_of_directory). Checked:
// - the dry run's rung (runtime::plan_rung_bytes, the workspace query registered as
//   ninferno-serve registers it) carries the start planner's capacity to the byte for the start's
//   sequence plan and the tokenizer's public ids, with "start" as its basis, under the fast and
//   the exact profile (A16 activations, the invariant routes);
// - the facts without the directory, without the tokenizer's ids, under a --moe-path pin (a model
//   that routes experts; a dense one answers as unpinned, #892), under
//   speculation (the drafter is an artifact of its own), under --activations int8,
//   --rope-yarn-factor or --state-dtype bf16 (the start refuses them), with more
//   tokenizer ids than embedding rows, and with a Use that reads the payload (an activation
//   divisor) keep the formula and say why.
// The capacity queries answer for a substituted board. No GPU, no files.
// With every CUDA device hidden (as ctest runs it) the bytes are compared as with one visible: the
// attention decode plan prices its residency from the kernels' committed facts (#830, closed), so
// nothing on the start's planner reads the host GPU (the GPU test
// ninferno_decoder_plan_workspace_real_test compares them against a real start).
//
// With NINFERNO_PLAN_WORKSPACE_ARTIFACTS (paths joined by ':'), each artifact file of these
// families is read as --plan reads it (product::plan_facts_of_artifact: its directory and its
// tokenizer's ids) and checked the same way; unset, that part is skipped.

#include "artifact/formats.h"
#include "artifact/schema.h"
#include "core/cuda_error.h"
#include "core/device_class.h"
#include "core/weight_view.h"
#include "models/dense/model.h"
#include "models/dense/program_family.h"
#include "core/arena.h"
#include "core/decode_graph.h"
#include "models/inkling2/model.h"
#include "models/inkling2/pass.h"
#include "models/inkling2/program_family.h"
#include "models/nemotron_h/model.h"
#include "models/nemotron_h/program_family.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "models/qwen3_5/program/planning/sequence_plan.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/kernel_facts.h"
#include "ops/route_pins.h"
#include "product/choice/choice_constants.h"
#include "product/plan/plan_facts.h"
#include "runtime/engine/family_experts.h"
#include "runtime/engine/plan_dry_run.h"
#include "runtime/engine/plan_workspace.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

namespace {

using namespace ninferno;
namespace detail = ninferno::models::qwen3_5::detail;
namespace art    = ninferno::artifact;
namespace rt     = ninferno::runtime;
namespace dense  = ninferno::models::dense;
namespace nemo   = ninferno::models::nemotron_h;
namespace ink    = ninferno::models::inkling2;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

// The policy a converter records for a stored format (BF16 and FP32 keep A16, NVFP4 allows four-bit
// activations, every other format eight).
art::ActivationPolicy policy_of(QType qtype) {
    if (qtype == QType::BF16 || qtype == QType::FP32) { return art::ActivationPolicy::A16Only; }
    if (qtype == QType::NVFP4) { return art::ActivationPolicy::AllowA4; }
    return art::ActivationPolicy::AllowA8;
}

// A converted artifact's directory without its payload: each object a stack of its members' rows,
// every member a binding of its row range with the Uses it is read through, each recording the
// converter's policy for its format.
class DirectoryOf {
public:
    struct Member {
        std::string name;
        std::uint64_t rows = 0;
        std::vector<std::string> inputs;
    };

    explicit DirectoryOf(art::Json config) { d_.components["text"].config = std::move(config); }

    // One object of the members' rows stacked, `k` wide, in `qtype`; its Uses record `policy`, the
    // converter's for the format unless given.
    void object(QType qtype, std::uint64_t k, const std::vector<Member>& members,
                std::optional<art::ActivationPolicy> policy = {}) {
        std::uint64_t total = 0;
        for (const Member& m : members) { total += m.rows; }
        add(qtype, {total, k}, members, k, policy);
    }

    // The members as one object (`packed`, the converter's) or one object each (a GGUF's).
    void objects(bool packed, QType qtype, std::uint64_t k, const std::vector<Member>& members,
                 std::optional<art::ActivationPolicy> policy = {}) {
        if (packed) {
            object(qtype, k, members, policy);
            return;
        }
        for (const Member& m : members) { object(qtype, k, {m}, policy); }
    }

    // A parameter a load reads as a Tensor (a norm, a bias, a convolution): its own object.
    void direct(const std::string& name, std::vector<std::uint64_t> shape,
                QType qtype = QType::BF16) {
        std::uint64_t elements = 1;
        for (const std::uint64_t d : shape) { elements *= d; }
        add(qtype, shape, {{name, elements, {}}}, 1);
    }

    [[nodiscard]] art::Directory build() { return std::move(d_); }

private:
    void add(QType qtype, const std::vector<std::uint64_t>& shape,
             const std::vector<Member>& members, std::uint64_t row_elements,
             std::optional<art::ActivationPolicy> policy = {}) {
        const QuantLayout layout = default_weight_layout(qtype);
        const WeightGeometry g   = weight_geometry(qtype, layout, shape);
        offset_                  = (offset_ + g.alignment - 1) / g.alignment * g.alignment;
        art::TensorObject t;
        t.id     = members.front().name + "#object";
        t.shape  = shape;
        t.format = std::string(art::format_name(qtype));
        t.layout = std::string(art::layout_name(layout));
        t.offset = offset_;
        t.bytes  = g.bytes;
        offset_ += g.bytes;
        const art::ObjectHandle handle{d_.objects.size()};
        d_.objects.emplace_back(t);
        d_.object_index[t.id] = handle;
        std::uint64_t row     = 0;
        for (const Member& m : members) {
            art::Binding b;
            b.whole_object = members.size() == 1;
            b.elements     = m.rows * row_elements;
            b.parts        = {art::Part{handle, row * row_elements, (row + m.rows) * row_elements}};
            row += m.rows;
            d_.bindings[m.name] = b;
            for (const std::string& input : m.inputs) {
                art::Use use;
                use.parameter            = m.name;
                use.input                = input;
                use.activation_policy    = policy.value_or(policy_of(qtype));
                d_.uses[{m.name, input}] = use;
            }
        }
    }

    art::Directory d_;
    std::uint64_t offset_ = 0;
};

// How a dense decoder is stored: the converter packs Q/K/V and gate/up into one parent each, a
// GGUF keeps one tensor a parent; the formats of each projection.
struct DenseLayout {
    bool packed       = true;
    QType query_key   = QType::Q8_G32_FP16; // query, key, output, gate, up
    QType value_down  = QType::Q8_G32_FP16; // value, down (a K-quant mix's wider rows)
    QType head        = QType::Q8_G32_FP16;
    QType expert_up   = QType::MXFP4;
    QType expert_down = QType::MXFP4;
    // Recorded instead of the format's own.
    std::optional<art::ActivationPolicy> attention = {}, mlp = {};
};

// A dense decoder's (or a moe_decoder's) directory, as models/dense/load.cpp binds it.
art::Directory dense_directory(const art::Json& c, const DenseLayout& f) {
    DirectoryOf d(c);
    const std::uint64_t h = c.at("hidden_size"), v = c.at("vocab_size");
    const std::uint64_t hd = c.at("head_dim");
    const std::uint64_t q  = hd * c.at("num_attention_heads").get<std::uint64_t>();
    const std::uint64_t kv = hd * c.at("num_key_value_heads").get<std::uint64_t>();
    const bool moe         = c.contains("moe");
    const bool bias        = c.value("attention_bias", false);
    d.object(f.query_key, h, {{"text/token_embedding", v, {}}});
    d.object(f.head, h, {{"text/output_head", v, {"text/final_hidden"}}});
    d.direct("text/final_norm", {h});
    for (std::uint64_t i = 0; i < c.at("num_hidden_layers").get<std::uint64_t>(); ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        d.direct(p + "attention_norm", {h});
        d.direct(p + "ffn_norm", {h});
        const std::vector<std::string> in{p + "attention_input"};
        if (f.packed) {
            d.object(f.query_key, h,
                     {{p + "attention/query", q, in},
                      {p + "attention/key", kv, in},
                      {p + "attention/value", kv, in}},
                     f.attention);
        } else {
            d.object(f.query_key, h, {{p + "attention/query", q, in}}, f.attention);
            d.object(f.query_key, h, {{p + "attention/key", kv, in}}, f.attention);
            d.object(f.value_down, h, {{p + "attention/value", kv, in}}, f.attention);
        }
        d.object(f.query_key, q, {{p + "attention/output", h, {p + "attention/context"}}},
                 f.attention);
        if (c.value("qk_norm", std::string("none")) == "head") {
            d.direct(p + "attention/query_norm", {hd});
            d.direct(p + "attention/key_norm", {hd});
        }
        if (bias) {
            d.direct(p + "attention/query_bias", {q});
            d.direct(p + "attention/key_bias", {kv});
            d.direct(p + "attention/value_bias", {kv});
        }
        if (c.value("attention_output_bias", false)) { d.direct(p + "attention/output_bias", {h}); }
        if (c.value("attention_sinks", false)) {
            d.direct(p + "attention/sinks", {c.at("num_attention_heads").get<std::uint64_t>()},
                     QType::FP32);
        }
        const std::vector<std::string> ffn{p + "ffn_input"};
        if (moe) {
            const auto& m         = c.at("moe");
            const std::uint64_t e = m.at("num_experts"), ff = m.at("moe_intermediate_size");
            d.object(QType::BF16, h, {{p + "mlp/router", e, ffn}});
            if (m.value("router_bias", false)) { d.direct(p + "mlp/router_bias", {e}); }
            std::vector<DirectoryOf::Member> gate_up, down;
            for (std::uint64_t x = 0; x < e; ++x) {
                const std::string ep = p + "mlp/experts/" + std::to_string(x) + "/";
                gate_up.push_back({ep + "gate_up", 2 * ff, ffn});
                down.push_back({ep + "down", h, {p + "mlp/expert_product"}});
            }
            d.object(f.expert_up, h, gate_up);
            d.object(f.expert_down, ff, down);
            if (m.value("expert_bias", false)) {
                d.direct(p + "mlp/experts/gate_up_bias", {e * 2 * ff});
                d.direct(p + "mlp/experts/down_bias", {e * h});
            }
            continue;
        }
        const std::uint64_t ir = c.at("intermediate_size");
        d.objects(f.packed, f.query_key, h, {{p + "mlp/gate", ir, ffn}, {p + "mlp/up", ir, ffn}},
                  f.mlp);
        d.object(f.value_down, ir, {{p + "mlp/down", h, {p + "mlp/product"}}}, f.mlp);
    }
    return d.build();
}

art::Json layer_list(std::uint64_t layers, const std::function<std::string(std::uint64_t)>& kind) {
    art::Json out = art::Json::array();
    for (std::uint64_t i = 0; i < layers; ++i) { out.push_back(kind(i)); }
    return out;
}

// The converter's dense_decoder config (convert's dense text config) for a Llama-lineage model.
art::Json dense_config(std::uint64_t hidden, std::uint64_t layers, std::uint64_t heads,
                       std::uint64_t kv_heads, std::uint64_t ffn, std::uint64_t vocab,
                       std::uint64_t positions, bool qk_norm) {
    return {{"architectures", art::Json::array({"DenseDecoderForCausalLM"})},
            {"model_type", "dense_decoder"},
            {"hidden_size", hidden},
            {"vocab_size", vocab},
            {"num_hidden_layers", layers},
            {"max_position_embeddings", positions},
            {"num_attention_heads", heads},
            {"num_key_value_heads", kv_heads},
            {"head_dim", 128},
            {"intermediate_size", ffn},
            {"rms_norm_eps", 1e-6},
            {"hidden_act", "silu"},
            {"norm_placement", "pre"},
            {"qk_norm", qk_norm ? "head" : "none"},
            {"attention_scale", 0.08838834764831845},
            {"layer_types", layer_list(layers, [](std::uint64_t) { return "full_attention"; })},
            {"layer_rope", layer_list(layers, [](std::uint64_t) { return "default"; })},
            {"rope_groups",
             {{"default",
               {{"rotary_dim", 128}, {"inv_freq", art::Json(std::vector<double>(64, 0.5))}}}}}};
}

// Qwen3-8B: 36 layers of 4096, 32 query and 8 KV heads of 128 with per-head QK norms, a
// feed-forward of 12288, 151936 embedding rows (its tokenizer's 151669 public ids).
art::Json qwen3_8b() { return dense_config(4096, 36, 32, 8, 12288, 151936, 40960, true); }

// Llama-3.1-8B: 32 layers of 4096, 32 query and 8 KV heads of 128, a feed-forward of 14336.
art::Json llama31_8b() { return dense_config(4096, 32, 32, 8, 14336, 128256, 131072, false); }

// gpt-oss-20b as the converter writes it (moe_decoder): 24 layers of 2880 alternating a
// 128-token window and full attention, 64 query and 8 KV heads of 64 with sinks and biases, 32
// experts of 2880 (4 routed), interleaved gate/up, clamped SwiGLU.
art::Json gpt_oss_20b() {
    const std::uint64_t layers = 24;
    const auto kind            = [](std::uint64_t i) {
        return i % 2 == 0 ? "sliding_attention" : "full_attention";
    };
    return {{"architectures", art::Json::array({"MoeDecoderForCausalLM"})},
            {"model_type", "moe_decoder"},
            {"hidden_size", 2880},
            {"vocab_size", 201088},
            {"num_hidden_layers", layers},
            {"max_position_embeddings", 131072},
            {"num_attention_heads", 64},
            {"num_key_value_heads", 8},
            {"head_dim", 64},
            {"intermediate_size", 2880},
            {"rms_norm_eps", 1e-5},
            {"hidden_act", "silu"},
            {"norm_placement", "pre"},
            {"qk_norm", "none"},
            {"moe",
             {{"num_experts", 32},
              {"num_experts_per_tok", 4},
              {"moe_intermediate_size", 2880},
              {"scoring", "softmax"},
              {"renormalize", true},
              {"activation", "clamped_swiglu"},
              {"alpha", 1.702},
              {"limit", 7.0},
              {"gate_up_layout", "interleaved"},
              {"router_bias", true},
              {"expert_bias", true},
              {"shared_intermediate_size", 0}}},
            {"attention_sinks", true},
            {"attention_bias", true},
            {"attention_output_bias", true},
            {"attention_scale", 0.125},
            {"sliding_window", 128},
            {"layer_types", layer_list(layers, kind)},
            {"layer_rope", layer_list(layers, kind)},
            {"rope_groups",
             {{"sliding_attention",
               {{"rotary_dim", 64}, {"inv_freq", art::Json(std::vector<double>(32, 0.5))}}},
              {"full_attention",
               {{"rotary_dim", 64}, {"inv_freq", art::Json(std::vector<double>(32, 0.5))}}}}}};
}

// Nemotron 3 Nano 30B-A3B's 52 blocks: Mamba2 (M), MoE (E) and attention (*).
std::string nemotron_pattern() { return "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEMEME"; }

// Its converter config: 2688 wide, 32 query and 2 KV heads of 128, Mamba2 64 heads of 64 over 8
// groups of state 128, 128 experts of 1856 (6 routed) beside a shared expert of 3712.
art::Json nemotron_nano() {
    art::Json layers = art::Json::array();
    for (const char ch : nemotron_pattern()) {
        layers.push_back(ch == 'M' ? "mamba" : ch == '*' ? "attention" : "moe");
    }
    return {{"architectures", art::Json::array({"NemotronHForCausalLM"})},
            {"model_type", "nemotron_h"},
            {"hidden_size", 2688},
            {"vocab_size", 131072},
            {"num_hidden_layers", nemotron_pattern().size()},
            {"max_position_embeddings", 262144},
            {"rms_norm_eps", 1e-5},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
            {"attention_scale", 0.08838834764831845},
            {"layer_types", layers},
            {"mamba",
             {{"num_heads", 64},
              {"head_dim", 64},
              {"n_groups", 8},
              {"state_size", 128},
              {"conv_kernel", 4}}},
            {"moe",
             {{"num_experts", 128},
              {"num_experts_per_tok", 6},
              {"moe_intermediate_size", 1856},
              {"shared_intermediate_size", 3712}}}};
}

// NemotronH's directory, as models/nemotron_h/load.cpp binds it: Q8_0 projections and expert
// banks (one parent each), a BF16 router.
art::Directory nemotron_directory(const art::Json& c, QType linear, QType experts) {
    DirectoryOf d(c);
    const std::uint64_t h = c.at("hidden_size"), v = c.at("vocab_size");
    const std::uint64_t hd    = c.at("head_dim");
    const std::uint64_t q     = hd * c.at("num_attention_heads").get<std::uint64_t>();
    const std::uint64_t kv    = hd * c.at("num_key_value_heads").get<std::uint64_t>();
    const auto& mb            = c.at("mamba");
    const std::uint64_t mh    = mb.at("num_heads"),
                        inner = mh * mb.at("head_dim").get<std::uint64_t>();
    const std::uint64_t gn =
        mb.at("n_groups").get<std::uint64_t>() * mb.at("state_size").get<std::uint64_t>();
    const std::uint64_t in_rows = 2 * inner + 2 * gn + mh, conv = inner + 2 * gn;
    const auto& moe       = c.at("moe");
    const std::uint64_t e = moe.at("num_experts"), ff = moe.at("moe_intermediate_size"),
                        fs = moe.at("shared_intermediate_size");
    d.object(linear, h, {{"text/token_embedding", v, {}}});
    d.object(linear, h, {{"text/output_head", v, {"text/final_hidden"}}});
    d.direct("text/final_norm", {h});
    const auto& types = c.at("layer_types");
    for (std::size_t i = 0; i < types.size(); ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/";
        const std::vector<std::string> in{p + "mixer_input"};
        d.direct(p + "norm", {h});
        const std::string kind = types[i];
        if (kind == "mamba") {
            d.object(linear, h, {{p + "mamba/in_proj", in_rows, in}});
            d.direct(p + "mamba/conv_weight", {conv, 4});
            d.direct(p + "mamba/conv_bias", {conv});
            d.direct(p + "mamba/dt_bias", {mh}, QType::FP32);
            d.direct(p + "mamba/a_log", {mh}, QType::FP32);
            d.direct(p + "mamba/d", {mh}, QType::FP32);
            d.direct(p + "mamba/norm", {inner});
            d.object(linear, inner, {{p + "mamba/out_proj", h, {p + "mamba/gated"}}});
        } else if (kind == "attention") {
            d.object(linear, h,
                     {{p + "attention/query", q, in},
                      {p + "attention/key", kv, in},
                      {p + "attention/value", kv, in}});
            d.object(linear, q, {{p + "attention/output", h, {p + "attention/context"}}});
        } else {
            d.object(QType::BF16, h, {{p + "mlp/router", e, in}});
            d.direct(p + "mlp/selection_bias", {e}, QType::FP32);
            std::vector<DirectoryOf::Member> up, down;
            for (std::uint64_t x = 0; x < e; ++x) {
                const std::string ep = p + "mlp/experts/" + std::to_string(x) + "/";
                up.push_back({ep + "up", ff, in});
                down.push_back({ep + "down", h, {p + "mlp/expert_product"}});
            }
            d.object(experts, h, up);
            d.object(experts, ff, down);
            d.object(linear, h, {{p + "mlp/shared_up", fs, in}});
            d.object(linear, fs, {{p + "mlp/shared_down", h, {p + "mlp/shared_product"}}});
        }
    }
    return d.build();
}

// Inkling-2-Mini as its converter writes it (docs/maintainer/inkling2-model.md): 24 layers of 2304,
// full attention at 5, 11, 17, 23, the rest a 1024 window, 24 query and 8 KV heads of 128, the
// core [6, 18) run three times with rank-64 controllers, 128 experts of 1152 (8 routed).
art::Json inkling2_mini() {
    art::Json types = art::Json::array();
    for (int i = 0; i < 24; ++i) {
        types.push_back(i % 6 == 5 ? "full_attention" : "sliding_attention");
    }
    return {{"architectures", art::Json::array({"Inkling2LoopForCausalLM"})},
            {"model_type", "inkling2_text"},
            {"hidden_size", 2304},
            {"num_hidden_layers", 24},
            {"vocab_size", 201024},
            {"unpadded_vocab_size", 200058},
            {"max_position_embeddings", 262144},
            {"num_attention_heads", 24},
            {"num_key_value_heads", 8},
            {"head_dim", 128},
            {"sliding_window", 1024},
            {"d_rel", 16},
            {"rel_extent", 1024},
            {"sconv_kernel_size", 4},
            {"n_layers_per_attn_res_block", 6},
            {"n_routed_experts", 128},
            {"num_experts_per_tok", 8},
            {"intermediate_size", 1152},
            {"rms_norm_eps", 1e-5},
            {"qk_l2_clip_threshold", 22.627},
            {"rel_l2_clip_threshold", 8.0},
            {"log_scaling_n_floor", 8192},
            {"log_scaling_alpha", 0.1},
            {"route_scale", 8.0},
            {"mlp_gate_softcap", 4.0},
            {"mlp_up_softcap", 25.0},
            {"final_logit_softcapping", 30.0},
            {"layer_types", types},
            {"loop_config",
             {{"core_start", 6}, {"core_end", 18}, {"num_passes", 3}, {"gate_rank", 64}}}};
}

// Inkling 2's directory, as models/inkling2/load.cpp binds it: `linear` projections and head, the
// experts' gate_up and down one stacked parent each in `experts`, a BF16 router, FP32 tables.
art::Directory inkling2_directory(const art::Json& c, QType linear, QType experts) {
    DirectoryOf d(c);
    const std::uint64_t h = c.at("hidden_size"), v = c.at("vocab_size"), dh = c.at("head_dim");
    const std::uint64_t hq = c.at("num_attention_heads"), hkv = c.at("num_key_value_heads");
    const std::uint64_t dr = c.at("d_rel"), e = c.at("n_routed_experts"),
                        f = c.at("intermediate_size"), window = c.at("sliding_window"),
                        extent     = c.at("rel_extent");
    const auto& loop               = c.at("loop_config");
    const std::uint64_t rank       = loop.at("gate_rank");
    const std::uint64_t core_start = loop.at("core_start"), core_end = loop.at("core_end");
    constexpr std::uint64_t taps = 4;
    d.object(linear, h, {{"text/token_embedding", v, {}}});
    d.direct("text/embedding_norm", {h});
    d.object(linear, h, {{"text/output_head", v, {"text/final_hidden"}}});
    d.direct("text/final_norm", {h});
    d.direct("text/output_query", {1, h}, QType::FP32);
    const auto& types = c.at("layer_types");
    for (std::uint64_t i = 0; i < types.size(); ++i) {
        const std::string p = "text/layers/" + std::to_string(i) + "/", a = p + "attention/";
        const bool full = types[i] == "full_attention";
        if (full) {
            d.direct(p + "q_input_norm", {h});
            d.direct(p + "k_input_norm", {h});
            d.direct(p + "v_input_norm", {h});
            d.object(linear, h, {{a + "key_taps", hkv * taps, {a + "key_input"}}});
            d.object(linear, h, {{a + "value_taps", hkv * taps, {a + "value_input"}}});
        } else {
            d.direct(p + "input_norm", {h});
        }
        const std::vector<std::string> query_in{a + "query_input"};
        d.object(linear, h, {{a + "query", hq * dh, query_in}});
        d.object(linear, h, {{a + "key", hkv * dh, {a + "key_input"}}});
        d.object(linear, h, {{a + "value", hkv * dh, {a + "value_input"}}});
        d.object(linear, h, {{a + "gate", hq * dh, query_in}});
        d.object(linear, h, {{a + "relative", dr * hq, query_in}});
        d.object(linear, h, {{a + "sink", hq, query_in}});
        d.object(linear, hq * dh, {{a + "output", h, {a + "context"}}});
        d.direct(a + "query_clip", {hq, dh}, QType::FP32);
        d.direct(a + "relative_clip", {hq, dr}, QType::FP32);
        d.direct(a + "relative_bias", {full ? extent : window, dr}, QType::FP32);
        d.direct(a + "key_conv", {hkv * dh, taps}, QType::FP32);
        d.direct(a + "value_conv", {hkv * dh, taps}, QType::FP32);
        d.direct(a + "output_conv", {h, taps}, QType::FP32);
        d.direct(p + "moe/output_conv", {h, taps}, QType::FP32);
        if (i > 0) { d.direct(p + "attention_query", {full ? 3U : 1U, h}, QType::FP32); }
        d.direct(p + "ffn_query", {1, h}, QType::FP32);
        d.direct(p + "ffn_norm", {h});
        d.object(QType::BF16, h, {{p + "moe/router", e, {p + "moe/router_input"}}});
        d.direct(p + "moe/selection_bias", {e}, QType::FP32);
        std::vector<DirectoryOf::Member> gate_up, down;
        for (std::uint64_t x = 0; x < e; ++x) {
            const std::string ep = p + "moe/experts/" + std::to_string(x) + "/";
            gate_up.push_back({ep + "gate_up", 2 * f, {p + "moe/expert_input"}});
            down.push_back({ep + "down", h, {ep + "product"}});
        }
        d.object(experts, h, gate_up);
        d.object(experts, f, down);
        if (i >= core_start && i < core_end) {
            d.direct(p + "loop/message_query", {4, h}, QType::FP32);
            for (const char* role : {"q", "k", "v", "ffn"}) {
                const std::string lp = p + "loop/" + role + "/";
                d.object(linear, 2 * h, {{lp + "down", rank, {lp + "pair"}}});
                d.object(linear, rank, {{lp + "gain", h, {lp + "low_rank"}}});
                d.object(linear, rank, {{lp + "forget", h, {lp + "low_rank"}}});
            }
        }
    }
    return d.build();
}

DeviceClass board(std::uint32_t pci, int major, int minor, int sms, std::size_t l2_mib) {
    DeviceClass d = synthetic_device_class(pci, major, minor, sms, l2_mib << 20, 0);
    d.facts       = machine_facts_of(d);
    return d;
}

EngineOptions options_of(std::uint32_t context, std::uint32_t chunk, std::uint32_t concurrency,
                         ActivationMode activations = ActivationMode::Fast) {
    EngineOptions o;
    o.max_context     = context;
    o.prefill_chunk   = chunk;
    o.max_concurrency = concurrency;
    o.kv_capacity     = KvCapacityPolicy::explicit_capacity(context * concurrency);
    o.kv_cache        = KvCacheStorage::BFloat16;
    o.activations     = activations;
    return o;
}

// The plan a start's planner lays out for `options` (make_sequence_planner_impl: the options the
// family validated, its copy window, the smallest candidate), its workspace not yet planned.
detail::SequencePlanImpl plan_of(const EngineOptions& options, models::StateFamily family,
                                 std::uint64_t positions, std::int32_t sms) {
    detail::validate_program_options(options, positions, 0);
    const detail::SequencePlanningInputs inputs =
        detail::sequence_planning_inputs(options, detail::family_copy_rounds(family), sms, false);
    const auto range = detail::sequence_page_range(inputs.capacity, inputs.max_concurrency);
    return std::move(*detail::sequence_plan_shell(inputs, range.minimum));
}

// The start planner's arenas over the described model, as the start's execution sizes them
// (DenseExecution / NemotronExecution::workspace_plan without a drafter or the MTP head,
// Inkling2Execution::workspace_plan).
detail::WorkspacePlan start_plan(const art::Directory& directory, const EngineOptions& options,
                                 std::int32_t tokens, const detail::SequencePlanImpl& plan) {
    const bool exact = options.activations == ActivationMode::Exact;
    const ops::ScopedInvariantRoutes routes(exact);
    const std::string type =
        directory.components.at("text").config.value("model_type", std::string());
    if (type == "inkling2_text") {
        const auto model = ink::Model::describe(
            directory, exact ? ink::ActivationProfile::A16 : ink::ActivationProfile::Artifact);
        return ink::target_workspace_plan(*model, tokens, plan);
    }
    if (type == "nemotron_h") {
        const auto model = nemo::Model::describe(
            directory, exact ? nemo::ActivationProfile::A16 : nemo::ActivationProfile::Artifact);
        return nemo::target_workspace_plan(*model, tokens, plan);
    }
    const auto model = dense::Model::describe(
        directory, exact ? dense::ActivationProfile::A16 : dense::ActivationProfile::Artifact);
    return dense::target_workspace_plan(*model, tokens, plan);
}

// The family whose planner lays the rung's sequence plan out.
models::StateFamily family_of(const rt::PlanModelFacts& facts) {
    if (facts.model_type == "nemotron_h") { return models::StateFamily::NemotronH; }
    if (facts.model_type == "inkling2_text") { return models::StateFamily::Inkling2; }
    return models::StateFamily::DenseDecoder;
}

std::string bytes(const detail::WorkspacePlan& p) {
    return "prefill " + std::to_string(p.text_prefill) + ", ordinary " +
           std::to_string(p.ordinary_round) + ", capacity " + std::to_string(p.capacity);
}

std::string with_commas(std::uint64_t n) {
    std::string s = std::to_string(n);
    for (int i = static_cast<int>(s.size()) - 3; i > 0; i -= 3) { s.insert(i, ","); }
    return s;
}

// No CUDA device is visible (ctest runs this with CUDA_VISIBLE_DEVICES=-1).
bool device_hidden = false;

// No known escape: #830 (the attention decode plan, which DensePass and NemotronH's Pass size their
// attention with, read the host GPU's occupancy) is closed; the plan reads the kernels' facts, of
// the tile the board's release build compiles (#912: the tile is a function of the architecture),
// so every board whose release snapshot holds the gemma4 section answers, whatever this build is.
bool own_tile(const DeviceClass& device) {
    namespace kf           = ninferno::ops::detail::generic::kernel_facts;
    const std::string arch = kf::release_arch(device.major, device.minor);
    return !arch.empty() && kf::section_header(arch, "gemma4").has_value();
}

// A board no snapshot covers: the query refuses by name and the formula stands.
void check_refused_other_arch(const std::string& name, const std::string& basis) {
    check(basis.rfind("formula: ", 0) == 0 && basis.find("no kernel facts") != std::string::npos,
          name + ": a board no snapshot covers keeps the formula, by name (" + basis + ")");
}

// The rung's dry run against the start planner's capacity; prints the formula's beside it.
void compare(const std::string& name, const rt::PlanModelFacts& facts,
             const art::Directory& directory, const EngineOptions& options,
             const DeviceClass& device) {
    const ScopedDeviceClass substitute(device);
    const auto plan = plan_of(options, family_of(facts), facts.native_context, device.sms);
    rt::PlanRung rung;
    rung.max_context   = options.max_context;
    rung.prefill_chunk = options.prefill_chunk;
    const auto dry     = rt::plan_rung_bytes(facts, rung, options, options.max_concurrency, false);
    rt::PlanModelFacts bare = facts;
    bare.artifact_directory.reset();
    const auto formula = rt::plan_rung_bytes(bare, rung, options, options.max_concurrency, false);
    if (!own_tile(device)) {
        std::cout << name << ": no snapshot covers the board, --plan workspace " << dry.workspace
                  << " (" << dry.workspace_basis << ")" << std::endl;
        check_refused_other_arch(name, dry.workspace_basis);
        return;
    }
    const auto start =
        start_plan(directory, options, static_cast<std::int32_t>(facts.tokenizer_tokens), plan);
    std::cout << name << ": start " << bytes(start) << "\n  --plan workspace " << dry.workspace
              << " (" << dry.workspace_basis << "), the formula's " << formula.workspace << "\n";
    std::cout << "  | " << name << " | " << with_commas(formula.workspace) << " | "
              << with_commas(dry.workspace) << " |\n";
    check(start.text_prefill > 0 && start.ordinary_round > 0 && start.causal_score == 0 &&
              start.mtp_prefill == 0 && start.dflash_context == 0 &&
              start.capacity == std::max(start.text_prefill, start.ordinary_round),
          name + ": the target's arenas sized, the capacity their widest");
    check(dry.workspace_basis.rfind("start", 0) == 0,
          name + ": the dry run sizes the workspace by the start's planner (" +
              dry.workspace_basis + ")");
    check(dry.workspace == start.capacity,
          name + ": the dry run's workspace " + std::to_string(dry.workspace) +
              " is the start's capacity " + std::to_string(start.capacity));
    check(formula.workspace_basis.rfind("formula: ", 0) == 0,
          name + ": facts without the artifact's bindings keep the formula and say why (" +
              formula.workspace_basis + ")");
    check(dry.total() - dry.workspace == formula.total() - formula.workspace,
          name + ": only the workspace differs");
}

// The query's answer for `facts` at `options` (the rung's sequence plan laid out as above).
std::string basis_of(const rt::PlanModelFacts& facts, const EngineOptions& options,
                     const DeviceClass& device) {
    const ScopedDeviceClass substitute(device);
    EngineOptions planned = options;
    planned.speculative   = {};
    const auto plan       = plan_of(planned, family_of(facts), facts.native_context, device.sms);
    rt::PlanRung rung;
    rung.max_context   = options.max_context;
    rung.prefill_chunk = options.prefill_chunk;
    std::string basis;
    (void)rt::plan_workspace_estimate(facts, rung, options, options.max_concurrency, &plan, &basis);
    return basis;
}

void declines(const std::string& name, const rt::PlanModelFacts& facts,
              const art::Directory& directory, const DeviceClass& device,
              SpeculativeBackend backend) {
    const EngineOptions options = options_of(32768, 2048, 1);
    const auto refuses          = [&](const std::string& basis, const std::string& why,
                             const std::string& what) {
        check(basis.rfind("formula: ", 0) == 0 && basis.find(why) != std::string::npos,
                       name + ": " + what + " keeps the formula (" + basis + ")");
    };
    const std::string answered = basis_of(facts, options, device);
    if (!own_tile(device)) {
        check_refused_other_arch(name, answered);
        return;
    }
    check(answered.rfind("start", 0) == 0,
          name + ": the query answers at the decline cases' options (" + answered + ")");
    rt::PlanModelFacts unread = facts;
    unread.tokenizer_tokens   = 0;
    refuses(basis_of(unread, options, device), "tokenizer", "without the tokenizer's ids, it");
    rt::PlanModelFacts wide = facts;
    wide.tokenizer_tokens   = static_cast<std::uint32_t>(facts.vocab) + 1;
    refuses(basis_of(wide, options, device), "embedding has rows",
            "a tokenizer wider than the embedding");
    {
        // The overrides of the options planned decline; a pin left in the process by an earlier
        // engine is not these options' (#842 review).
        EngineOptions pinned       = options;
        pinned.maintainer.moe_path = MoePath::Generic;
        // The facts themselves, not only the rule: a dense decoder routes no experts.
        check(facts.model_type != "dense_decoder" || facts.experts <= 1,
              name + ": a dense_decoder's facts name no routed experts");
        if (facts.model_type == "dense_decoder" && facts.experts <= 1) {
            // No MoE layer for the pin to move: the answer is the unpinned one (#892).
            check(basis_of(facts, pinned, device) == answered,
                  name + ": a --moe-path pin leaves a model without experts as it is");
        } else {
            refuses(basis_of(facts, pinned, device), "--moe-path", "a pinned MoE path");
        }
        EngineOptions routed           = options;
        routed.maintainer.decode_route = DecodeRoute::A16;
        refuses(basis_of(facts, routed, device), "route is pinned", "a pinned decode route");
        EngineOptions legacy           = options;
        legacy.maintainer.route_policy = RoutePolicy::Legacy;
        refuses(basis_of(facts, legacy, device), "--route-policy legacy", "the legacy policy");
        ops::RoutePins stale;
        stale.moe = MoePath::Generic;
        ops::set_route_pins(stale);
        const std::string unpinned = basis_of(facts, options, device);
        ops::set_route_pins({});
        check(unpinned.find("--moe-path") == std::string::npos,
              name + ": a stale process pin does not decline the plan (" + unpinned + ")");
    }
    EngineOptions speculative            = options;
    speculative.speculative.backend      = backend;
    speculative.speculative.draft_tokens = 3;
    refuses(basis_of(facts, speculative, device), "speculation", "speculation");
    refuses(basis_of(facts, options_of(32768, 2048, 1, ActivationMode::Int8), device), "int8",
            "--activations int8");
    // The start's other refusals of the Qwen-only options, in its words (#892).
    EngineOptions yarn    = options;
    yarn.rope_yarn_factor = 4.0F;
    refuses(basis_of(facts, yarn, device), "--rope-yarn-factor", "--rope-yarn-factor");
    EngineOptions narrow   = options;
    narrow.recurrent_state = RecurrentStateStorage::BF16;
    refuses(basis_of(facts, narrow, device), "--state-dtype", "--state-dtype bf16");
    // A Use's activation divisor (an NVFP4 A4 route's calibration) lies in the payload; the plan
    // needs only that there is one.
    art::Directory divided = directory;
    {
        const std::string head = "text/output_head";
        const auto use         = divided.uses.find({head, "text/final_hidden"});
        art::TensorObject t;
        t.id     = "divisor#object";
        t.shape  = {1};
        t.format = std::string(art::format_name(QType::FP32));
        t.layout = std::string(art::layout_name(default_weight_layout(QType::FP32)));
        t.offset = 0;
        t.bytes  = 4;
        const art::ObjectHandle handle{divided.objects.size()};
        divided.objects.emplace_back(t);
        divided.object_index[t.id] = handle;
        art::Binding b;
        b.whole_object                                      = true;
        b.elements                                          = 1;
        b.parts                                             = {art::Part{handle, 0, 1}};
        use->second.auxiliaries["activation_input_divisor"] = b;
    }
    rt::PlanModelFacts payload = facts;
    payload.artifact_directory = std::make_shared<const art::Directory>(divided);
    const std::string calibrated = basis_of(payload, options, device);
    check(calibrated == answered,
          name + ": an activation divisor leaves the start's planner (" + calibrated + ")");
    // A dense model whose every layer is windowed: the start's Program refuses it (#892 item 2).
    if (facts.model_type != "nemotron_h") {
        art::Directory windowed = directory;
        auto& config            = windowed.components.at("text").config;
        if (config.contains("layer_types") && config.contains("sliding_window")) {
            for (auto& type : config["layer_types"]) { type = "sliding_attention"; }
            rt::PlanModelFacts sliding = facts;
            sliding.artifact_directory = std::make_shared<const art::Directory>(windowed);
            refuses(basis_of(sliding, options, device), "full-attention layers",
                    "a model without a full-attention layer");
        }
    }
    rt::PlanModelFacts bare = facts;
    bare.artifact_directory.reset();
    refuses(basis_of(bare, options, device), "artifact", "facts without the directory");
}

// Inkling 2's declines: the options its start refuses (int8 activations, a narrow state, Vision,
// speculation), a pin, the tokenizer, the directory.
// What a prompt's calls do with NVFP4 matrices marked for 16-bit activations
// (models/common/prompt_activations.h): `measured` a directory of a family whose int8 was measured
// to pay, `unmeasured` the same matrices under another family's name, `other` one without a mark.
void prompt_activations(const art::Directory& measured, const art::Directory& unmeasured,
                        const art::Directory& other) {
    using ninferno::models::PromptInt8;
    using ninferno::ops::LinearPolicy;
    static_assert(ninferno::models::kPromptKldWeight == product::choice::kAccuracyWeight);
    const auto fast  = dense::ActivationProfile::Artifact;
    const auto model = dense::Model::describe(measured, fast);
    const auto& w    = model->weights();
    check(model->prompt_int8() == PromptInt8::Taken, "a measured family's prompts take int8");
    for (const auto* p : dense::attention_projections(w.layers.front())) {
        check(p->policy == LinearPolicy::A16Only &&
                  model->prompt_policy(*p) == LinearPolicy::AllowA8,
              "its attention: 16 bits in a round, int8 in a prompt");
    }

    const auto same = dense::Model::describe(unmeasured, fast);
    check(same->prompt_int8() == PromptInt8::Unmeasured &&
              same->prompt_policy(same->weights().layers.front().output) == LinearPolicy::A16Only,
          "without a measurement the publisher's mark stands");
    const auto exact = dense::Model::describe(measured, dense::ActivationProfile::A16);
    check(!exact->prompt_int8() &&
              exact->prompt_policy(exact->weights().layers.front().output) == LinearPolicy::A16Only,
          "--activations exact keeps 16 bits in a prompt");
    check(!dense::Model::describe(other, fast)->prompt_int8(),
          "a model without the mark has no rule");
}

// Check retention against immutable visit IDs, including an empty prelude,
// a last core block with no suffix, and repeated use of both plane sets.
void inkling_stream_planes() {
    using S = ink::StreamPlanes;
    for (int bs : {1, 3, 6})
        for (int start : {0, 1, 2})
            for (int end : {start + 1, 4})
                for (int visits : {1, 2, 3, 4, 5}) {
                    ink::Config c;
                    c.layers           = 4 * bs;
                    c.block_size       = bs;
                    c.core_start       = start * bs;
                    c.core_end         = end * bs;
                    c.passes           = visits;
                    const int max_bank = c.looped() ? end - start : 0;
                    std::vector<int> data(S::kBlocks + 4 + max_bank, -1);

                    struct Record {
                        int at, value;
                    };

                    std::vector<Record> blocks, bank;
                    Record cur{S::kBlocks, 0}, prelude = cur;
                    data[cur.at]       = 0;
                    int id             = 0;
                    const auto inspect = [&](Record r) {
                        check(data.at(r.at) == r.value, "Inkling 2: overwritten residual");
                    };
                    for (auto v : ink::visit_schedule(c)) {
                        if (c.looped() && v.layer == c.core_start) {
                            if (!v.pass)
                                prelude = cur;
                            else {
                                bank.assign(blocks.begin() + start + 1, blocks.end());
                                bank.push_back(cur);
                                blocks.resize(start);
                                cur = prelude;
                            }
                        }
                        if (v.layer % bs == 0) blocks.push_back(cur);
                        const int next = S::output(c, v, cur.at);
                        check(next == S::kCur0 || next == S::kCur1 || next == S::kPass0 ||
                                  next == S::kPass1 || next >= S::kBlocks,
                              "Inkling 2: reserved plane");
                        data.at(next) = ++id;
                        inspect(cur);
                        for (auto r : blocks) inspect(r);
                        if (v.layer < c.core_end)
                            for (auto r : bank) inspect(r);
                        cur = {next, id};
                    }
                    check(id == c.visits() && blocks.size() == 4, "Inkling 2: residual schedule");
                }
}

void inkling2_declines(const rt::PlanModelFacts& facts, const DeviceClass& device) {
    const std::string name      = "Inkling-2-Mini";
    const EngineOptions options = options_of(32768, 2048, 1);
    const auto refuses          = [&](const std::string& basis, const std::string& why,
                             const std::string& what) {
        check(basis.rfind("formula: ", 0) == 0 && basis.find(why) != std::string::npos,
                       name + ": " + what + " keeps the formula (" + basis + ")");
    };
    const std::string answered = basis_of(facts, options, device);
    if (!own_tile(device)) {
        check_refused_other_arch(name, answered);
        return;
    }
    check(answered.rfind("start", 0) == 0,
          name + ": the query answers at the decline cases' options (" + answered + ")");
    rt::PlanModelFacts unread = facts;
    unread.tokenizer_tokens   = 0;
    refuses(basis_of(unread, options, device), "tokenizer", "without the tokenizer's ids, it");
    // The start's bound is the vocabulary (unpadded_vocab_size), below the head's padded rows: one
    // id past it is refused.
    rt::PlanModelFacts wide = facts;
    wide.tokenizer_tokens   = inkling2_mini().at("unpadded_vocab_size").get<std::uint32_t>() + 1;
    refuses(basis_of(wide, options, device), "vocabulary", "a tokenizer wider than the vocabulary");
    refuses(basis_of(facts, options_of(32768, 2048, 1, ActivationMode::Int8), device), "int8",
            "--activations int8");
    EngineOptions narrow   = options;
    narrow.recurrent_state = RecurrentStateStorage::BF16;
    refuses(basis_of(facts, narrow, device), "--state-dtype", "--state-dtype bf16");
    EngineOptions vision = options;
    vision.enable_vision = true;
    refuses(basis_of(facts, vision, device), "Vision", "Vision");
    EngineOptions pinned       = options;
    pinned.maintainer.moe_path = MoePath::Generic;
    refuses(basis_of(facts, pinned, device), "--moe-path", "a pinned MoE path");
    EngineOptions speculative            = options;
    speculative.speculative.backend      = SpeculativeBackend::Mtp;
    speculative.speculative.draft_tokens = 3;
    refuses(basis_of(facts, speculative, device), "speculative", "speculation");
    rt::PlanModelFacts bare = facts;
    bare.artifact_directory.reset();
    refuses(basis_of(bare, options, device), "artifact", "facts without the directory");
}

struct Case {
    std::string name;
    std::function<art::Directory()> directory;
    std::uint32_t tokens = 0; // the tokenizer's public ids
    DeviceClass device;
    EngineOptions options;
};

// A lab board of this build's arch, or none: each case also runs on it where no snapshot covers its
// own board, so every stand compares a start.
std::optional<DeviceClass> own_board() {
    namespace kf             = ninferno::ops::detail::generic::kernel_facts;
    const std::string_view a = kf::build_arch();
    if (a == "70") return board(0x1DBA, 7, 0, 80, 6);      // Quadro GV100
    if (a == "75") return board(0x1E07, 7, 5, 68, 5);      // RTX 2080 Ti
    if (a == "86") return board(0x2204, 8, 6, 82, 6);      // RTX 3090
    if (a == "89") return board(0x2782, 8, 9, 60, 48);     // RTX 4070 Ti
    if (a == "120a") return board(0x2B85, 12, 0, 170, 96); // RTX 5090
    return std::nullopt;
}

void run(const Case& k) {
    const art::Directory directory = k.directory();
    rt::PlanModelFacts facts       = product::plan_facts_of_directory(directory, k.name).model;
    check(facts.offline_bytes && facts.artifact_directory != nullptr,
          k.name + ": the artifact's facts lay out its state and keep its directory (" +
              facts.offline_reason + ")");
    // As plan_facts_of_artifact reads them from the file's resources.
    facts.tokenizer_tokens = k.tokens;
    compare(k.name, facts, directory, k.options, k.device);
    if (!own_tile(k.device)) {
        if (const auto own = own_board()) {
            compare(k.name + " (on this build's arch, sm_" +
                        std::string(ninferno::ops::detail::generic::kernel_facts::build_arch()) +
                        ")",
                    facts, directory, k.options, *own);
        }
    }
}

// The artifact files NINFERNO_PLAN_WORKSPACE_ARTIFACTS names, read as --plan reads them.
void real_artifacts(const std::vector<std::pair<std::string, DeviceClass>>& boards) {
    const char* env = std::getenv("NINFERNO_PLAN_WORKSPACE_ARTIFACTS");
    if (env == nullptr || *env == '\0') {
        std::cout << "real artifacts: skipped (NINFERNO_PLAN_WORKSPACE_ARTIFACTS unset)\n";
        return;
    }
    std::stringstream paths(env);
    std::string path;
    while (std::getline(paths, path, ':')) {
        if (path.empty()) { continue; }
        // What the query adds to a start's (and a --plan's) reads of the facts: the tokenizer
        // parsed once a path (the first read), the model described once a profile (the first
        // query); the later reads and queries are the caches'.
        using clock   = std::chrono::steady_clock;
        const auto ms = [](clock::duration d) {
            return std::chrono::duration<double, std::milli>(d).count();
        };
        const auto t0     = clock::now();
        const auto source = product::plan_facts_of_artifact(path);
        const auto t1     = clock::now();
        (void)product::plan_facts_of_artifact(path);
        const auto t2                  = clock::now();
        const rt::PlanModelFacts facts = source.model;
        check(facts.artifact_directory != nullptr && facts.tokenizer_tokens != 0,
              path + ": the facts keep the directory and the tokenizer's ids");
        if (facts.artifact_directory == nullptr || facts.tokenizer_tokens == 0) { continue; }
        std::cout << path << ": " << facts.model_type << ", tokenizer " << facts.tokenizer_tokens
                  << " of " << facts.vocab << " rows\n";
        {
            const ScopedDeviceClass substitute(boards.front().second);
            rt::PlanRung rung;
            rung.max_context          = 32768;
            rung.prefill_chunk        = 2048;
            const EngineOptions first = options_of(32768, 2048, 1);
            const auto t3             = clock::now();
            (void)rt::plan_rung_bytes(facts, rung, first, 1, false);
            const auto t4 = clock::now();
            (void)rt::plan_rung_bytes(facts, rung, first, 1, false);
            const auto t5 = clock::now();
            std::cout << "  facts " << ms(t1 - t0) << " ms first (tokenizer parsed), "
                      << ms(t2 - t1) << " ms again; rung " << ms(t4 - t3)
                      << " ms first (model described), " << ms(t5 - t4) << " ms again\n";
        }
        const std::string stem = std::filesystem::path(path).stem().string();
        // A long context within the model's positions.
        const std::uint32_t wide = std::min<std::uint32_t>(65536, facts.native_context);
        for (const auto& [label, device] : boards) {
            compare(stem + ", " + label + ", ctx 32k, chunk 2048, 1 stream", facts,
                    *facts.artifact_directory, options_of(32768, 2048, 1), device);
            compare(stem + ", " + label + ", ctx " + std::to_string(wide / 1024) +
                        "k, chunk 4096, 4 streams",
                    facts, *facts.artifact_directory, options_of(wide, 4096, 4), device);
        }
    }
}

} // namespace

// The kernels a decode step of Inkling-2-Mini launches, against the family's row of the launch
// census that prices the step (product/choice/choice_constants.h kDecodeLaunches). The count is
// the captured graph's: the pass and the head over the described model, one row. A capture runs
// no kernel, so no weight and no plane is read, and every tensor of the call stands at one small
// buffer. A change of the pass's kernels that leaves the row as it was fails here.
void inkling2_step_is_the_census(const art::Directory& directory) {
    namespace ch = ninferno::product::choice;
    // A round's kernels behind the head, the engine's own and no pass's: the scatter of the
    // rows, the partial top-k, the sample, the token's probabilities, the copy, the finite check.
    constexpr double kRoundKernels = 6;
    const auto row =
        std::find_if(std::begin(ch::kDecodeLaunches), std::end(ch::kDecodeLaunches),
                     [](const ch::DecodeLaunches& r) { return r.family == "inkling2_text"; });
    check(row != std::end(ch::kDecodeLaunches), "the launch census has Inkling 2's row");
    if (row == std::end(ch::kDecodeLaunches)) { return; }
    const auto model     = ink::Model::describe(directory, ink::ActivationProfile::Artifact);
    const ink::Config& c = model->config();
    ink::Pass pass(*model);
    check(static_cast<double>(pass.visits().size()) == row->layers,
          "Inkling 2's census row counts a step by the visits of a token");
    if (device_hidden) { return; } // a capture needs a device
    const auto cuda_check = [](cudaError_t status, const char* what) {
        if (status != cudaSuccess) {
            throw CudaError(status, std::string("the census capture: ") + what + ": " +
                                        cudaGetErrorString(status));
        }
    };
    void* buffer        = nullptr;
    cudaStream_t stream = nullptr;
    cuda_check(cudaMalloc(&buffer, std::size_t{1} << 20), "a buffer");
    cuda_check(cudaStreamCreate(&stream), "a stream");
    {
        DeviceArena work(ink::Pass::work_bytes(*model, 1));
        std::vector<ops::Gemma4KvLayer> kv(static_cast<std::size_t>(pass.slots()));
        std::vector<ops::Inkling2ConvState> conv(kv.size());
        for (const auto& v : pass.visits()) {
            const bool full = c.kinds[static_cast<std::size_t>(v.layer)] == ink::LayerKind::Full;
            auto& slot      = kv[static_cast<std::size_t>(v.slot)];
            slot.k = slot.v = Tensor(buffer, DType::BF16, {c.head_dim, 4096, c.kv_heads});
            slot.window     = full ? 0 : c.sliding_window;
            conv[static_cast<std::size_t>(v.slot)] = {
                .data = buffer, .stride = c.conv_channels(), .rows = ops::inkling2_conv_rows(1)};
        }
        const Tensor tokens(buffer, DType::I32, {1}), positions(buffer, DType::I32, {1});
        const ink::Bindings bound{.kv = kv, .conv = conv, .batch = 1};
        DecodeGraphDefinition step;
        step.capture(stream, [&] {
            const Tensor hidden = pass.forward(work, tokens, positions, bound, stream);
            Tensor logits(buffer, DType::BF16, {c.vocab_rows, 1});
            pass.head(work, hidden, logits, stream);
        });
        // The head alone: its projection and the softcap, a kernel each in the census. Volta reads
        // the head's weights with two kernels.
        DecodeGraphDefinition head;
        head.capture(stream, [&] {
            Tensor logits(buffer, DType::BF16, {c.vocab_rows, 1});
            pass.head(work, Tensor(buffer, DType::BF16, {c.hidden_size, 1}), logits, stream);
        });
        const double split  = static_cast<double>(head.kernel_nodes()) - 2;
        const double census = row->gemv + row->small[0];
        std::cout << "Inkling-2-Mini: a step's pass launches " << step.kernel_nodes()
                  << " kernels, the census " << census << " with the round's " << kRoundKernels
                  << "\n";
        check(split == 0 || (split == 1 && !build_features().mma_tensor),
              "Inkling 2's head is a projection and a softcap");
        // Volta combines the experts in Down and keeps a separate filter. The other targets
        // use a separate Down and combine the experts in the filter. Both launch one pair.
        check(step.kernel_nodes() - split + kRoundKernels == census,
              "Inkling 2's census row is the kernels its step launches (choice_constants.h "
              "kDecodeLaunches: the plan prices them)");
    }
    cuda_check(cudaStreamDestroy(stream), "the stream");
    cuda_check(cudaFree(buffer), "the buffer");
}

// Which of a prompt's calls run the last layer past its keys for one token (dense/target.h): the
// ones inside it that nobody reads.
void last_output_alone() {
    check(dense::reads_last_output_alone({}), "a call inside a prompt is read at its end alone");
    check(!dense::reads_last_output_alone({.scores = true}), "a scored call is read whole");
    check(!dense::reads_last_output_alone({.ends_prompt = true}),
          "the prompt's last call is whole");
    check(!dense::reads_last_output_alone({.ends_capture = true}), "a capture's call is whole");
    check(!dense::reads_last_output_alone({.passes_captures = true}),
          "a call that passes captures is whole");
    check(!dense::reads_last_output_alone({.taps_last_layer = true}),
          "a drafter that taps the last layer reads every token");
}

int main() {
    try {
        // The plan's workspace query (and the tokenizer's), as ninferno-serve registers them.
        inkling_stream_planes();
        rt::register_plan_workspace_queries();
        int devices   = 0;
        device_hidden = cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0;
        if (device_hidden) {
            std::cout << "every CUDA device hidden: the bytes are compared all the same (#830)\n";
        }
        const DeviceClass rtx5090   = board(0x2B85, 12, 0, 170, 96);
        const DeviceClass rtx4070ti = board(0x2782, 8, 9, 60, 48);
        const DeviceClass rtx4060ti = board(0x2805, 8, 9, 34, 32);
        const DenseLayout converter_q8{};
        // A Q4_K_M GGUF: one parent a tensor, Q4_K projections with Q6_K value and down rows and
        // head.
        const DenseLayout gguf_q4km{.packed     = false,
                                    .query_key  = QType::GGML_Q4_K,
                                    .value_down = QType::GGML_Q6_K,
                                    .head       = QType::GGML_Q6_K};
        // gpt-oss-20b: Q8_0 attention and head, MXFP4 experts, the converter's packing.
        const DenseLayout gpt_oss{};
        const auto qwen3    = [&] { return dense_directory(qwen3_8b(), gguf_q4km); };
        const auto llama    = [&] { return dense_directory(llama31_8b(), converter_q8); };
        const auto oss      = [&] { return dense_directory(gpt_oss_20b(), gpt_oss); };
        const auto nemotron = [] {
            return nemotron_directory(nemotron_nano(), QType::Q8_G32_FP16, QType::Q8_G32_FP16);
        };
        const auto inkling = [] {
            return inkling2_directory(inkling2_mini(), QType::Q8_G32_FP16, QType::Q8_G32_FP16);
        };
        // An NVFP4 checkpoint that marks its attention for 16-bit activations, as Muse
        // Glimmer 1.5's does. (Its MLP is marked for four, whose divisors lie in the payload; here
        // for eight.)
        const auto nvfp4 = [](const std::string& source_model_type) {
            art::Json config            = llama31_8b();
            config["source_model_type"] = source_model_type;
            return dense_directory(config, {.query_key  = QType::NVFP4,
                                            .value_down = QType::NVFP4,
                                            .attention  = art::ActivationPolicy::A16Only,
                                            .mlp        = art::ActivationPolicy::AllowA8});
        };
        const auto muse = [&] { return nvfp4("muse_glimmer_text"); };
        last_output_alone();
        prompt_activations(muse(), nvfp4("llama"), llama());
        const std::vector<Case> cases = {
            {"Inkling-2-Mini Q8_0, RTX 4070 Ti, ctx 32k, chunk 1024, 1 stream", inkling, 200058,
             rtx4070ti, options_of(32768, 1024, 1)},
            {"Inkling-2-Mini Q8_0, RTX 5090, ctx 64k, chunk 4096, 4 streams", inkling, 200058,
             rtx5090, options_of(65536, 4096, 4)},
            {"Inkling-2-Mini Q8_0, RTX 4060 Ti, exact, ctx 16k, chunk 1024, 1 stream", inkling,
             200058, rtx4060ti, options_of(16384, 1024, 1, ActivationMode::Exact)},
            {"Qwen3-8B Q4_K_M, RTX 4060 Ti, ctx 32k, chunk 2048, 1 stream", qwen3, 151669,
             rtx4060ti, options_of(32768, 2048, 1)},
            {"Qwen3-8B Q4_K_M, RTX 5090, ctx 40k, chunk 4096, 4 streams", qwen3, 151669, rtx5090,
             options_of(40960, 4096, 4)},
            {"Llama-3.1-8B Q8_0, RTX 4070 Ti, ctx 32k, chunk 2048, 2 streams", llama, 128256,
             rtx4070ti, options_of(32768, 2048, 2)},
            {"Llama-3.1-8B Q8_0, RTX 4070 Ti, exact, ctx 32k, chunk 2048, 1 stream", llama, 128256,
             rtx4070ti, options_of(32768, 2048, 1, ActivationMode::Exact)},
            {"an NVFP4 decoder with int8 prompts, RTX 5090, ctx 64k, chunk 4096, 4 streams", muse,
             128256, rtx5090, options_of(65536, 4096, 4)},
            {"an NVFP4 decoder with int8 prompts, RTX 4070 Ti, ctx 32k, chunk 1024, 1 stream", muse,
             128256, rtx4070ti, options_of(32768, 1024, 1)},
            {"gpt-oss-20b MXFP4, RTX 5090, ctx 64k, chunk 4096, 4 streams", oss, 200019, rtx5090,
             options_of(65536, 4096, 4)},
            {"gpt-oss-20b MXFP4, RTX 4070 Ti, ctx 32k, chunk 2048, 1 stream", oss, 200019,
             rtx4070ti, options_of(32768, 2048, 1)},
            {"gpt-oss-20b MXFP4, RTX 4060 Ti, exact, ctx 16k, chunk 1024, 1 stream", oss, 200019,
             rtx4060ti, options_of(16384, 1024, 1, ActivationMode::Exact)},
            {"Nemotron-3-Nano-30B-A3B Q8_0, RTX 5090, ctx 64k, chunk 4096, 4 streams", nemotron,
             131072, rtx5090, options_of(65536, 4096, 4)},
            {"Nemotron-3-Nano-30B-A3B Q8_0, RTX 4070 Ti, ctx 32k, chunk 2048, 1 stream", nemotron,
             131072, rtx4070ti, options_of(32768, 2048, 1)},
            {"Nemotron-3-Nano-30B-A3B Q8_0, RTX 4060 Ti, exact, ctx 16k, chunk 1024, 1 stream",
             nemotron, 131072, rtx4060ti, options_of(16384, 1024, 1, ActivationMode::Exact)},
        };
        for (const Case& k : cases) { run(k); }

        // The declines, once a family.
        for (const auto& [name, make, tokens, backend] :
             std::vector<std::tuple<std::string, std::function<art::Directory()>, std::uint32_t,
                                    SpeculativeBackend>>{
                 {"Llama-3.1-8B", llama, 128256, SpeculativeBackend::DFlash},
                 {"gpt-oss-20b", oss, 200019, SpeculativeBackend::DFlash},
                 {"Nemotron-3-Nano", nemotron, 131072, SpeculativeBackend::Mtp}}) {
            const art::Directory directory = make();
            rt::PlanModelFacts facts = product::plan_facts_of_directory(directory, name).model;
            facts.tokenizer_tokens   = tokens;
            declines(name, facts, directory, rtx4070ti, backend);
        }

        {
            const art::Directory directory = inkling();
            rt::PlanModelFacts facts =
                product::plan_facts_of_directory(directory, "Inkling-2-Mini").model;
            facts.tokenizer_tokens = 200058;
            inkling2_declines(facts, rtx4070ti);
        }

        // The expert facts a start reports (FamilyLoad, family_experts.h over the family's own
        // config) are the dry run's (plan_facts): the widest automatic chunk (#1483) and the
        // decode-round price read the same model with and without the weights. Nemotron-H and
        // Inkling 2 once reported none at a start (chunk 1024 there, 4096 in the dry run).
        {
            const auto same_experts = [&](const std::string& name, const art::Directory& directory,
                                          const rt::ExpertFacts& start) {
                const rt::PlanModelFacts facts =
                    product::plan_facts_of_directory(directory, name).model;
                check(start.routed == facts.experts && start.per_token == facts.experts_used,
                      name + ": the start's experts (" + std::to_string(start.routed) + " x " +
                          std::to_string(start.per_token) + ") are the dry run's (" +
                          std::to_string(facts.experts) + " x " +
                          std::to_string(facts.experts_used) + ")");
            };
            for (const auto& [name, make] :
                 std::vector<std::pair<std::string, std::function<art::Directory()>>>{
                     {"Qwen3-8B", qwen3}, {"Llama-3.1-8B", llama}, {"gpt-oss-20b", oss}}) {
                const art::Directory directory = make();
                const auto model =
                    dense::Model::describe(directory, dense::ActivationProfile::Artifact);
                same_experts(name, directory, rt::expert_facts(model->config()));
            }
            {
                const art::Directory directory = nemotron();
                const auto model =
                    nemo::Model::describe(directory, nemo::ActivationProfile::Artifact);
                same_experts("Nemotron-3-Nano", directory, rt::expert_facts(model->config()));
                check(rt::expert_facts(model->config()).routed == 128,
                      "Nemotron-3-Nano: a start reports its 128 routed experts");
            }
            inkling2_step_is_the_census(inkling());
            {
                const art::Directory directory = inkling();
                const auto model =
                    ink::Model::describe(directory, ink::ActivationProfile::Artifact);
                same_experts("Inkling-2-Mini", directory, rt::expert_facts(model->config()));
                check(rt::expert_facts(model->config()).routed == 128,
                      "Inkling-2-Mini: a start reports its 128 routed experts");
            }
            {
                // Gemma 4 26B-A4B's converted text config (the converter's fixture): the start
                // parses it (gemma4::parse_config), the dry run reads the same directory.
                std::ifstream in(std::string(NINFERNO_SOURCE_DIR) +
                                 "/tests/convert/fixtures/gemma4/rh-26b-a4b.expected.json");
                const art::Json config         = art::Json::parse(in);
                const art::Directory directory = DirectoryOf(config).build();
                same_experts("Gemma-4-26B-A4B", directory,
                             rt::expert_facts(ninferno::models::gemma4::parse_config(config)));
                check(rt::expert_facts(ninferno::models::gemma4::parse_config(config)) ==
                          rt::ExpertFacts{128, 8},
                      "Gemma-4-26B-A4B: a start reports its 128 routed experts, 8 a token");
            }
        }

        real_artifacts({{"RTX 5090", rtx5090}, {"RTX 4070 Ti", rtx4070ti}});
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "decoder plan workspace: pass\n";
    return 0;
}
