// The Qwen 3.5 workspace planner over a view of prepared forms (#615 W1,
// models/qwen3_5/program/planning/workspace_plan.h): no Model, no device, no files.
//
// A start passes its Parameters' own forms through workspace_inputs (qwen3_5_workspace_plan). Here
// those forms are prepared by the loader's own functions (ops::prepare_*, as
// execution/parameters.cpp calls them) over weights described by format and shape alone, in a
// converter's packing (each bank one parent) or a GGUF's (one parent a tensor), for the geometries
// of Qwen3.5-9B and Qwen3.6-35B-A3B. Checked:
// - the start's view (workspace_inputs over owned forms) and a view built field by field over a
//   second set of the same forms, described at other addresses, give the same plan to the byte:
//   the bytes are a function of (format, rows, inputs, policy) and the forms, which a plan
//   without the weights can describe;
// - the arenas the plan's features ask for are sized, the others are 0, and the widest is the
//   capacity (no Vision region: qwen3_5_workspace_plan adds it);
// - a plan whose features read a part the view does not carry is refused;
// - the plan without the weights (#615 W2): the same model as a converted artifact's directory, in
//   the same packing, read by --plan's facts (product::plan_facts_of_directory), sizes the dry
//   run's rung (runtime::plan_rung_bytes, the workspace query registered as ninferno-serve
//   registers it) at the start's capacity to the byte, with "start" as its basis, every arena of
//   the described start equal to the start's at the tokenizer's public ids (fewer than the
//   embedding rows); facts without the directory (a config.json, a GGUF header) or without the
//   tokenizer's ids keep the formula and say so, as do a --moe-path pin and an indexed proposal
//   head wider than the tokenizer's ids (the start refuses it).
// - Qwen4 (#1386, qwen4() below): a converted Qwen4-35B-A3B artifact's dry run sizes the workspace
//   by the start's planner, equal to prepared_workspace_plan to the byte at three contexts, plain
//   and under mtp:2+head; the same model from a hub GGUF's header adds Qwen4's context-dependent
//   terms to the formula, growing exactly as the start's above the crossover; the projections its
//   MTP block runs over a prompt chunk have the workspace their routes take (#1764).
// - the planning memo (#1505, rt::ScopedPlanWorkspaceMemo): every member of the sequence plan its
//   key leaves out moves no arena, every member it holds changes the key, a capacity query's key
//   follows the route profile, a layout that throws midway leaves the memo's next layout equal to
//   a fresh one, and inside a scope every rung (repeated, or differing in the context, the chunk,
//   the KV pages, the streams, the board, the KV codec, the activations or the speculation) is the
//   one the start's planner lays out afresh.
// The capacity queries answer for a substituted board (the RTX 5090, the RTX 4060 Ti), and for
// every target board of gpu_facts.json with every CUDA device hidden from the process (#615 W4:
// a device read the substitute does not answer throws), the same in either board order.

#include "artifact/formats.h"
#include "artifact/schema.h"
#include "core/device_class.h"
#include "core/machine_facts.h"
#include "core/weight_view.h"
#include "models/load_options.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/execution/parameter_types.h"
#include "models/qwen3_5/execution/workspace.h"
#include "models/qwen3_5/program/internal.h"
#include "models/qwen3_5/program/planning/described_start.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/planning/workspace_plan.h"
#include "models/qwen3_5/program/qwen3_5_execution.h"
#include "runtime/engine/family_experts.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/weight_input.h"
#include "ops/generic/route_query.h"
#include "ops/generic/scratch_lifetime.h"
#include "ops/common/native_nvfp4.h"
#include "ops/route_pins.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "runtime/engine/plan_dry_run.h"
#include "runtime/engine/plan_workspace.h"
#include "support/named_board.h"
#include "support/no_device.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace {

using namespace ninferno;
namespace qwen   = ninferno::models::qwen3_5;
namespace ex     = ninferno::models::qwen3_5::execution;
namespace detail = ninferno::models::qwen3_5::detail;
namespace art    = ninferno::artifact;
namespace rt     = ninferno::runtime;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

// The policy a converter records for a stored format (BF16 and FP32 keep A16, every other
// format here allows eight-bit activations).
ops::LinearPolicy policy_of(QType qtype) {
    if (qtype == QType::BF16 || qtype == QType::FP32) { return ops::LinearPolicy::A16Only; }
    if (qtype == QType::NVFP4) { return ops::LinearPolicy::AllowA4; }
    return ops::LinearPolicy::AllowA8;
}

// Weights described by format and shape alone: one parent per bank, its inputs consecutive row
// ranges of it, at an address that is never read (each parent its own, from `base`).
class Described {
public:
    explicit Described(std::uintptr_t base) : next_(base) {}

    Described(const Described&)            = delete;
    Described& operator=(const Described&) = delete;

    std::vector<ops::WeightInput> bank(QType qtype, std::uint64_t k,
                                       std::span<const std::uint64_t> rows) {
        std::uint64_t total = 0;
        for (const std::uint64_t r : rows) { total += r; }
        WeightParent& parent        = parents_.emplace_back();
        const std::uint64_t shape[] = {total, k};
        parent.geometry             = weight_geometry(qtype, default_weight_layout(qtype), shape);
        parent.data                 = reinterpret_cast<const std::byte*>(next_);
        parent.weight_scale_divisor = 1.0F;
        next_ += std::uintptr_t{1} << 32;
        std::vector<ops::WeightInput> out;
        std::uint64_t row = 0;
        for (const std::uint64_t r : rows) {
            WeightView& view = views_.emplace_back();
            view.shape       = {r, k};
            view.parts       = {WeightRegion{&parent, row * k, (row + r) * k}};
            out.push_back(ops::WeightInput{view, policy_of(qtype),
                                           qtype == QType::NVFP4 ? std::optional<float>(1.0F)
                                                                 : std::nullopt});
            row += r;
        }
        return out;
    }

    std::vector<ops::WeightInput> bank(QType qtype, std::uint64_t k,
                                       std::initializer_list<std::uint64_t> rows) {
        return bank(qtype, k, std::span<const std::uint64_t>(rows.begin(), rows.size()));
    }

    ops::WeightInput one(QType qtype, std::uint64_t n, std::uint64_t k) {
        return bank(qtype, k, {n}).front();
    }

    // A bank's inputs as one parent (`packed`) or one parent each.
    std::vector<ops::WeightInput> inputs(bool packed, QType qtype, std::uint64_t k,
                                         std::initializer_list<std::uint64_t> rows) {
        if (packed) { return bank(qtype, k, rows); }
        std::vector<ops::WeightInput> out;
        for (const std::uint64_t r : rows) { out.push_back(one(qtype, r, k)); }
        return out;
    }

private:
    std::deque<WeightParent> parents_;
    std::deque<WeightView> views_;
    std::uintptr_t next_;
};

// How a load stores the model: a converter packs each bank into one parent, a GGUF keeps one
// tensor a parent; the formats of the trunk's projections, the GDN control, the routed experts
// and the head.
struct Layout {
    bool packed       = true;
    QType linear      = QType::Q8_G32_FP16;
    QType control     = QType::BF16;
    QType expert_up   = QType::Q8_G32_FP16;
    QType expert_down = QType::Q8_G32_FP16;
    QType head        = QType::Q8_G32_FP16;
    // The shared expert's format where it is not the projections'.
    std::optional<QType> shared = std::nullopt;
    // The format of Qwen4's MTP block where it is not the trunk's.
    std::optional<QType> mtp = std::nullopt;
};

// The forms a load prepares (execution/parameters.cpp, Prepare), over described weights.
class Forms {
public:
    Forms(const qwen::Config& config, const Layout& layout, std::uintptr_t base)
        : c_(config), f_(layout), d_(base) {}

    ex::FfnParameters ffn() {
        const std::uint64_t h = c_.text.hidden_size;
        if (const auto* dense = std::get_if<qwen::DenseConfig>(&c_.text.ffn)) {
            const std::uint64_t i = dense->intermediate_size;
            const auto gu         = d_.inputs(f_.packed, f_.linear, h, {i, i});
            auto gate_up          = ops::prepare_dense_gate_up_weights(gu[0], gu[1]);
            ex::DenseParameters p;
            p.down = ops::prepare_linear_weight(d_.one(f_.linear, h, i));
            if (auto* split = std::get_if<ops::SegmentedProjectionWeights>(&gate_up)) {
                p.split_gate_up = std::move(*split);
            } else {
                p.gate_up = std::get<ops::SingleProjectionWeight>(gate_up);
            }
            return p;
        }
        const auto& m         = std::get<qwen::MoeConfig>(c_.text.ffn);
        const std::uint64_t e = m.num_experts, ff = m.moe_intermediate_size,
                            s = m.shared_expert_intermediate_size;
        // The router and the shared expert's score: one BF16 parent in a converter's packing (the
        // SparseMoe router bank).
        const auto routers = d_.inputs(f_.packed, QType::BF16, h, {e, 1});
        const auto& router = routers[0];
        const auto& score  = routers[1];
        const std::vector<std::uint64_t> gate_up_rows(2 * e, ff), down_rows(e, h);
        const auto gate_up     = d_.bank(f_.expert_up, h, gate_up_rows);
        const auto down        = d_.bank(f_.expert_down, ff, down_rows);
        const auto shared      = d_.bank(f_.shared.value_or(f_.linear), h, {s, s});
        const auto shared_down = d_.one(f_.shared.value_or(f_.linear), h, s);
        auto generic = ops::prepare_moe_weights(router, score, gate_up, down, shared[0], shared[1],
                                                shared_down);
        // --moe-path auto: SparseMoe where it runs the layer, for its wide calls alone where
        // the narrow rounds stay on the generic Op (Prepare::ffn).
        std::optional<ops::SparseMoeWeights> wide;
        if (m.num_experts_per_tok == 8 && ops::sparse_moe_admits(generic)) {
            auto fused = ops::prepare_sparse_moe_weights(router, score, gate_up, down, shared[0],
                                                         shared[1], shared_down);
            if (!ops::sparse_moe_wide_only(generic)) { return fused; }
            wide = std::move(fused);
        }
        ops::MoeConfig config;
        config.top_k          = static_cast<std::int32_t>(m.num_experts_per_tok);
        config.scoring        = ops::MoeScoring::Softmax;
        config.renormalize    = true;
        config.activation     = ops::MoeActivation::SwiGlu;
        config.gate_up_layout = ops::MoeGateUpLayout::Concatenated;
        return ex::GenericMoeParameters{std::move(generic), config, std::move(wide)};
    }

    ex::BlockParameters block(qwen::MixerKind kind) {
        const std::uint64_t h = c_.text.hidden_size;
        ex::BlockParameters out;
        out.ffn = ffn();
        if (kind == qwen::MixerKind::FullAttention) {
            const std::uint64_t q  = c_.text.attention->query_width(),
                                kv = c_.text.attention->key_width();
            const auto in          = d_.inputs(f_.packed, f_.linear, h, {q, kv, q, kv});
            out.mixer              = ex::AttentionParameters{
                ops::prepare_attn_input_proj_weights(in[0], in[1], in[2], in[3]),
                             {},
                             {},
                ops::prepare_linear_weight(d_.one(f_.linear, h, q))};
        } else {
            const auto& g          = *c_.text.gdn;
            const std::uint64_t kw = g.key_width(), vw = g.value_width(),
                                heads = g.linear_num_value_heads;
            const auto in             = d_.inputs(f_.packed, f_.linear, h, {kw, kw, vw, vw});
            const auto ab             = d_.inputs(f_.packed, f_.control, h, {heads, heads});
            out.mixer =
                ex::GdnParameters{ops::prepare_gdn_input_proj_weights(in[0], in[1], in[2], in[3]),
                                  ops::prepare_gdn_gating_proj_weights(ab[0], ab[1]),
                                  {},
                                  {},
                                  {},
                                  {},
                                  ops::prepare_linear_weight(d_.one(f_.linear, h, vw))};
        }
        return out;
    }

    ex::TextParameters text() {
        ex::TextParameters out;
        out.output_head =
            ops::prepare_linear_weight(d_.one(f_.head, c_.text.vocab_size, c_.text.hidden_size));
        for (const qwen::MixerKind kind : c_.text.layer_types) {
            out.layers.push_back(block(kind));
        }
        return out;
    }

    ex::MtpParameters mtp() {
        const std::uint64_t h = c_.text.hidden_size, q = c_.text.attention->query_width(),
                            kv = c_.text.attention->key_width();
        ex::MtpParameters out;
        out.input_projection = ops::prepare_linear_weight(d_.one(f_.linear, h, 2 * h));
        const auto in        = d_.inputs(f_.packed, f_.linear, h, {q, kv, q, kv});
        const bool dense     = c_.text.architecture == models::Architecture::Qwen3_5;
        if (!dense || ops::consecutive_rows_of_one_parent(in)) {
            out.projection.packed =
                ops::prepare_linear_weight(std::span<const ops::WeightInput>(in));
        }
        if (dense) {
            out.projection.rows =
                std::array{ops::prepare_linear_weight(in[0]), ops::prepare_linear_weight(in[1]),
                           ops::prepare_linear_weight(in[2]), ops::prepare_linear_weight(in[3])};
        }
        out.output      = ops::prepare_linear_weight(d_.one(f_.linear, h, q));
        out.ffn         = ffn();
        out.output_head = ops::prepare_linear_weight(d_.one(f_.head, c_.text.vocab_size, h));
        return out;
    }

    ex::ProposalParameters proposal(std::uint32_t rows) {
        return {ops::prepare_linear_weight(d_.one(f_.head, rows, c_.text.hidden_size)),
                std::nullopt, rows};
    }

private:
    const qwen::Config& c_;
    Layout f_;
    Described d_;
};

// The same model as a converted artifact's directory, without its payload: Forms' parents as its
// objects (each bank one object where the layout packs it, else one object a tensor), every
// parameter a load binds (load/text.cpp, load/mtp.cpp, bind_proposal) as a row range of its
// object with the Uses it reads, each recording the converter's policy for its format, the MTP
// component and an indexed proposal head of `proposal_rows`, and the text config as the converter
// writes it (convert/qwen3_5.cpp text_config).
// A directory's objects without their payload, in a layout's formats and packing: each object
// the rows of its members stacked, each member a binding of its row range with the Uses it reads,
// each Use recording the converter's policy for its format.
class Objects {
protected:
    explicit Objects(const Layout& layout) : f_(layout) {}

    struct Member {
        std::string name;
        std::uint64_t rows = 0;
        std::vector<std::string> inputs;
    };

    // One object of the members' rows stacked, `k` wide, in `qtype`: each member a row range.
    void object(QType qtype, std::uint64_t k, const std::vector<Member>& members) {
        std::uint64_t total = 0;
        for (const Member& m : members) { total += m.rows; }
        const std::vector<std::uint64_t> shape{total, k};
        add(qtype, shape, members, k);
    }

    // A bank as one object where the layout packs it, else one object a member.
    void inputs(bool packed, QType qtype, std::uint64_t k, const std::vector<Member>& members) {
        if (packed) {
            object(qtype, k, members);
            return;
        }
        for (const Member& m : members) { object(qtype, k, {m}); }
    }

    // A parameter a load reads as a Tensor (a norm, a convolution, the ids): its own object.
    void direct(const std::string& name, std::vector<std::uint64_t> shape,
                QType qtype = QType::BF16) {
        std::uint64_t elements = 1;
        for (const std::uint64_t d : shape) { elements *= d; }
        add(qtype, shape, {{name, elements, {}}}, 1);
    }

    void add(QType qtype, const std::vector<std::uint64_t>& shape,
             const std::vector<Member>& members, std::uint64_t row_elements) {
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
                use.parameter             = m.name;
                use.input                 = input;
                const ops::LinearPolicy p = policy_of(qtype);
                use.activation_policy =
                    p == ops::LinearPolicy::A16Only   ? art::ActivationPolicy::A16Only
                    : p == ops::LinearPolicy::AllowA4 ? art::ActivationPolicy::AllowA4
                                                      : art::ActivationPolicy::AllowA8;
                d_.uses[{m.name, input}] = use;
            }
        }
    }

    Layout f_;
    art::Directory d_;
    std::uint64_t offset_ = 0;
};

class DirectoryOf : Objects {
public:
    DirectoryOf(const qwen::Config& config, const Layout& layout) : Objects(layout), c_(config) {}

    art::Directory build(std::uint32_t proposal_rows) {
        const std::uint64_t h = c_.text.hidden_size, v = c_.text.vocab_size;
        const bool moe               = std::holds_alternative<qwen::MoeConfig>(c_.text.ffn);
        d_.components["text"].config = text_config(moe);
        d_.components["mtp"].config =
            art::Json{{"architectures", art::Json::array({moe ? "Qwen3_5MoeMTP" : "Qwen3_5MTP"})}};
        d_.components["mtp"].target = "text";
        object(f_.head, h, {{"text/token_embedding", v, {}}});
        object(f_.head, h, {{"text/output_head", v, {"text/final_hidden", "mtp/final_hidden"}}});
        direct("text/final_norm", {h});
        for (std::size_t i = 0; i < c_.text.layer_types.size(); ++i) {
            block("text/layers/" + std::to_string(i) + "/", c_.text.layer_types[i]);
        }
        object(f_.linear, 2 * h, {{"mtp/input_projection", h, {"mtp/stem_input"}}});
        for (const char* norm : {"mtp/embedding_norm", "mtp/hidden_norm", "mtp/final_norm"}) {
            direct(norm, {h});
        }
        block("mtp/layers/0/", qwen::MixerKind::FullAttention);
        art::Proposal proposal;
        proposal.indexed               = true;
        proposal.rows                  = proposal_rows;
        d_.components["text"].proposal = proposal;
        object(f_.head, h, {{"proposal/head", proposal_rows, {"mtp/final_hidden"}}});
        direct("proposal/token_ids", {proposal_rows}, QType::INT32);
        return std::move(d_);
    }

private:
    void block(const std::string& p, qwen::MixerKind kind) {
        const std::uint64_t h = c_.text.hidden_size;
        direct(p + "input_norm", {h});
        direct(p + "post_attention_norm", {h});
        const std::vector<std::string> mixer{p + "mixer_input"};
        if (kind == qwen::MixerKind::FullAttention) {
            const auto& a         = *c_.text.attention;
            const std::uint64_t q = a.query_width(), kv = a.key_width();
            inputs(f_.packed, f_.linear, h,
                   {{p + "attention/query", q, mixer},
                    {p + "attention/key", kv, mixer},
                    {p + "attention/gate", q, mixer},
                    {p + "attention/value", kv, mixer}});
            direct(p + "attention/query_norm", {a.head_dim});
            direct(p + "attention/key_norm", {a.head_dim});
            object(f_.linear, q, {{p + "attention/output", h, {p + "attention/gated_output"}}});
        } else {
            const auto& g          = *c_.text.gdn;
            const std::uint64_t kw = g.key_width(), vw = g.value_width(),
                                heads = g.linear_num_value_heads;
            inputs(f_.packed, f_.linear, h,
                   {{p + "gdn/query", kw, mixer},
                    {p + "gdn/key", kw, mixer},
                    {p + "gdn/value", vw, mixer},
                    {p + "gdn/z", vw, mixer}});
            inputs(
                f_.packed, f_.control, h,
                {{p + "gdn/a_projection", heads, mixer}, {p + "gdn/b_projection", heads, mixer}});
            direct(p + "gdn/a_log", {heads}, QType::FP32);
            direct(p + "gdn/dt_bias", {heads}, QType::FP32);
            direct(p + "gdn/convolution", {g.linear_conv_kernel_dim, g.conv_channels()});
            direct(p + "gdn/norm", {g.linear_value_head_dim});
            object(f_.linear, vw, {{p + "gdn/output", h, {p + "gdn/gated_output"}}});
        }
        const std::vector<std::string> in{p + "ffn_input"};
        if (const auto* dense = std::get_if<qwen::DenseConfig>(&c_.text.ffn)) {
            const std::uint64_t i = dense->intermediate_size;
            inputs(f_.packed, f_.linear, h, {{p + "mlp/gate", i, in}, {p + "mlp/up", i, in}});
            object(f_.linear, i, {{p + "mlp/down", h, {p + "mlp/product"}}});
            return;
        }
        const auto& m         = std::get<qwen::MoeConfig>(c_.text.ffn);
        const std::uint64_t e = m.num_experts, ff = m.moe_intermediate_size,
                            s = m.shared_expert_intermediate_size;
        inputs(f_.packed, QType::BF16, h,
               {{p + "moe/router", e, in}, {p + "moe/shared_score", 1, in}});
        std::vector<Member> gate_up, down;
        for (std::uint64_t x = 0; x < e; ++x) {
            const std::string ep = p + "moe/experts/" + std::to_string(x) + "/";
            gate_up.push_back({ep + "gate", ff, in});
            gate_up.push_back({ep + "up", ff, in});
            down.push_back({ep + "down", h, {ep + "product"}});
        }
        object(f_.expert_up, h, gate_up);
        object(f_.expert_down, ff, down);
        object(f_.linear, h, {{p + "moe/shared/gate", s, in}, {p + "moe/shared/up", s, in}});
        object(f_.linear, s, {{p + "moe/shared/down", h, {p + "moe/shared/product"}}});
    }

    art::Json text_config(bool moe) const {
        const auto& t    = c_.text;
        art::Json layers = art::Json::array();
        for (const qwen::MixerKind kind : t.layer_types) {
            layers.push_back(kind == qwen::MixerKind::FullAttention ? "full_attention"
                                                                    : "linear_attention");
        }
        art::Json out = {{"architectures",
                          art::Json::array({moe ? "Qwen3_5MoeForCausalLM" : "Qwen3_5ForCausalLM"})},
                         {"model_type", moe ? "qwen3_5_moe_text" : "qwen3_5_text"},
                         {"hidden_size", t.hidden_size},
                         {"vocab_size", t.vocab_size},
                         {"num_hidden_layers", t.num_hidden_layers},
                         {"max_position_embeddings", t.max_position_embeddings},
                         {"tie_word_embeddings", false},
                         {"rms_norm_eps", 1e-6},
                         {"layer_types", layers},
                         {"num_attention_heads", t.attention->num_attention_heads},
                         {"num_key_value_heads", t.attention->num_key_value_heads},
                         {"head_dim", t.attention->head_dim},
                         {"rope_parameters",
                          {{"rope_theta", 10000000.0},
                           {"partial_rotary_factor", 0.25},
                           {"mrope_section", art::Json::array({11, 11, 10})}}},
                         {"linear_num_key_heads", t.gdn->linear_num_key_heads},
                         {"linear_key_head_dim", t.gdn->linear_key_head_dim},
                         {"linear_num_value_heads", t.gdn->linear_num_value_heads},
                         {"linear_value_head_dim", t.gdn->linear_value_head_dim},
                         {"linear_conv_kernel_dim", t.gdn->linear_conv_kernel_dim}};
        if (const auto* m = std::get_if<qwen::MoeConfig>(&t.ffn)) {
            out["num_experts"]                     = m->num_experts;
            out["num_experts_per_tok"]             = m->num_experts_per_tok;
            out["moe_intermediate_size"]           = m->moe_intermediate_size;
            out["shared_expert_intermediate_size"] = m->shared_expert_intermediate_size;
        } else {
            out["intermediate_size"] = std::get<qwen::DenseConfig>(t.ffn).intermediate_size;
        }
        return out;
    }

    const qwen::Config& c_;
};

// Qwen4-35B-A3B (models/qwen3_5/qwen4_config.h) as a converted artifact's directory without its
// payload: the Qwen 3.6 MoE trunk of 40 layers of 2048 (every fourth attention, 16/2 heads of 256;
// GDN 16 key and 32 value heads of 128; 256 experts of 512, 8 routed, a shared expert of 512) with
// 4 hyper-connection streams of rank 256, the 4 x 128 indexer keeping 2048 keys in pools of 4, PLE
// trigrams of 8 heads x 128 on layer 1 with 4 taps (a small table: its rows read nothing the
// workspace depends on), one MTP block, an indexed proposal head of `proposal_rows`. Every
// parameter bind_qwen4 asks for (load/qwen4.cpp), with its shape, inputs and FP32 vectors; the
// engram bound as the options place it. The text config as the converters write it
// (convert/qwen4.cpp, gguf_model.cpp map_qwen4exp).
class Qwen4DirectoryOf : Objects {
public:
    static constexpr std::uint64_t kHidden = 2048, kVocab = 248320, kLayers = 40, kHc = 4,
                                   kLowRank = 256, kExperts = 256, kExpert = 512, kShared = 512,
                                   kPleHeads = 16, kPleRows = 1000;

    explicit Qwen4DirectoryOf(const Layout& layout) : Objects(layout) {}

    art::Directory build(std::uint32_t proposal_rows) {
        const std::uint64_t h = kHidden, hc = kHc * kHidden, v = kVocab;
        d_.components["text"].config = text_config();
        d_.components["mtp"].config =
            art::Json{{"architectures", art::Json::array({"Qwen4MoeMTP"})}};
        d_.components["mtp"].target = "text";
        object(f_.head, h, {{"text/token_embedding", v, {}}});
        object(f_.head, h, {{"text/output_head", v, {"text/final_hidden", "mtp/final_hidden"}}});
        object(f_.linear, 128, {{"text/ple_table", kPleHeads * kPleRows, {}}});
        mixer("text/hc_head/", true);
        for (std::uint64_t i = 0; i < kLayers; ++i) {
            block("text/layers/" + std::to_string(i) + "/", (i + 1) % 4 == 0, i == 1);
        }
        if (f_.mtp) { f_.linear = *f_.mtp; } // nothing of the trunk's follows
        object(f_.linear, 2 * h, {{"mtp/input_projection", h, {"mtp/stem_input"}}});
        direct("mtp/embedding_norm", {h}, QType::FP32);
        direct("mtp/hidden_norm", {hc}, QType::FP32);
        mixer("mtp/hc_head/", true);
        block("mtp/layers/0/", true, false);
        art::Proposal proposal;
        proposal.indexed               = true;
        proposal.rows                  = proposal_rows;
        d_.components["text"].proposal = proposal;
        object(f_.head, h, {{"proposal/head", proposal_rows, {"mtp/final_hidden"}}});
        direct("proposal/token_ids", {proposal_rows}, QType::INT32);
        return std::move(d_);
    }

private:
    // A hyper-connection mixer: its grouped norm, the low-rank down projection (with one inject row
    // a stream before a sublayer; the head's has none) and the up projection.
    void mixer(const std::string& p, bool head) {
        const std::uint64_t hc = kHc * kHidden;
        direct(p + "norm", {hc}, QType::FP32);
        object(f_.linear, hc,
               {{p + (head ? "down" : "down_inject"), kLowRank + (head ? 0 : kHc), {p + "input"}}});
        object(f_.linear, kLowRank, {{p + "up", hc, {p + "low_rank"}}});
    }

    void block(const std::string& p, bool attends, bool ple) {
        const std::uint64_t h = kHidden, hc = kHc * kHidden;
        mixer(p + "hc_attention/", false);
        mixer(p + "hc_ffn/", false);
        const std::vector<std::string> mixer_in{p + "mixer_input"};
        if (attends) {
            const std::uint64_t q = 16 * 256, kv = 2 * 256;
            inputs(f_.packed, f_.linear, h,
                   {{p + "attention/query", q, mixer_in},
                    {p + "attention/key", kv, mixer_in},
                    {p + "attention/gate", q, mixer_in},
                    {p + "attention/value", kv, mixer_in}});
            direct(p + "attention/query_norm", {256}, QType::FP32);
            direct(p + "attention/key_norm", {256}, QType::FP32);
            object(f_.linear, q, {{p + "attention/output", h, {p + "attention/gated_output"}}});
            inputs(f_.packed, f_.linear, h,
                   {{p + "indexer/query", 4 * 128, mixer_in}, {p + "indexer/key", 128, mixer_in}});
            direct(p + "indexer/query_norm", {128}, QType::FP32);
            direct(p + "indexer/key_norm", {128}, QType::FP32);
        } else {
            const std::uint64_t kw = 16 * 128, vw = 32 * 128, heads = 32;
            inputs(f_.packed, f_.linear, h,
                   {{p + "gdn/query", kw, mixer_in},
                    {p + "gdn/key", kw, mixer_in},
                    {p + "gdn/value", vw, mixer_in},
                    {p + "gdn/z", vw, mixer_in}});
            // beta rows then alpha rows, one parent (Prepare::qwen4_block's control projection).
            inputs(f_.packed, f_.control, h,
                   {{p + "gdn/b_projection", heads, mixer_in},
                    {p + "gdn/a_projection", heads, mixer_in}});
            direct(p + "gdn/a_log", {heads}, QType::FP32);
            direct(p + "gdn/dt_bias", {heads}, QType::FP32);
            direct(p + "gdn/convolution", {4, 2 * kw + vw}, QType::FP32);
            direct(p + "gdn/norm", {128}, QType::FP32);
            object(f_.linear, vw, {{p + "gdn/output", h, {p + "gdn/gated_output"}}});
        }
        if (ple) {
            const std::vector<std::string> gathered{p + "ple/gathered"};
            inputs(f_.packed, f_.linear, h,
                   {{p + "ple/key", hc, gathered}, {p + "ple/value", h, gathered}});
            for (const char* norm : {"ple/norm_key", "ple/norm_query", "ple/norm_conv"}) {
                direct(p + norm, {hc}, QType::FP32);
            }
            direct(p + "ple/convolution", {hc, 4}, QType::FP32);
        }
        const std::vector<std::string> in{p + "ffn_input"};
        inputs(f_.packed, QType::BF16, h,
               {{p + "moe/router", kExperts, in}, {p + "moe/shared_score", 1, in}});
        std::vector<Member> gate_up, down;
        for (std::uint64_t x = 0; x < kExperts; ++x) {
            const std::string ep = p + "moe/experts/" + std::to_string(x) + "/";
            gate_up.push_back({ep + "gate", kExpert, in});
            gate_up.push_back({ep + "up", kExpert, in});
            down.push_back({ep + "down", h, {ep + "product"}});
        }
        object(f_.expert_up, h, gate_up);
        object(f_.expert_down, kExpert, down);
        object(f_.linear, h,
               {{p + "moe/shared/gate", kShared, in}, {p + "moe/shared/up", kShared, in}});
        object(f_.linear, kShared, {{p + "moe/shared/down", h, {p + "moe/shared/product"}}});
    }

    static art::Json text_config() {
        art::Json layers = art::Json::array(), ratios = art::Json::array();
        for (std::uint64_t i = 0; i < kLayers; ++i) {
            const bool attends = (i + 1) % 4 == 0;
            layers.push_back(attends ? "full_attention" : "linear_attention");
            ratios.push_back(attends ? 4 : 0);
        }
        ratios.push_back(4); // the MTP block's
        art::Json offsets = art::Json::array(), sizes = art::Json::array();
        for (std::uint64_t head = 0; head < kPleHeads; ++head) {
            offsets.push_back(head * kPleRows);
            sizes.push_back(kPleRows);
        }
        return {{"architectures", art::Json::array({"Qwen4MoeForCausalLM"})},
                {"model_type", "qwen4_moe_text"},
                {"hidden_size", kHidden},
                {"vocab_size", kVocab},
                {"num_hidden_layers", kLayers},
                {"max_position_embeddings", 1048576},
                {"tie_word_embeddings", false},
                {"rms_norm_eps", 1e-6},
                {"layer_types", layers},
                {"num_attention_heads", 16},
                {"num_key_value_heads", 2},
                {"head_dim", 256},
                {"rope_parameters",
                 {{"rope_theta", 10000000.0},
                  {"partial_rotary_factor", 0.25},
                  {"mrope_section", art::Json::array({11, 11, 10})}}},
                {"linear_num_key_heads", 16},
                {"linear_key_head_dim", 128},
                {"linear_num_value_heads", 32},
                {"linear_value_head_dim", 128},
                {"linear_conv_kernel_dim", 4},
                {"num_experts", kExperts},
                {"num_experts_per_tok", 8},
                {"moe_intermediate_size", kExpert},
                {"shared_expert_intermediate_size", kShared},
                {"linear_output_gate", "sigmoid"},
                {"mtp_num_hidden_layers", 1},
                {"hc_count", kHc},
                {"hc_low_rank", kLowRank},
                {"index_n_heads", 4},
                {"index_head_dim", 128},
                {"index_topk", 2048},
                {"compress_ratios", ratios},
                {"ple_layers", art::Json::array({1})},
                {"ple_ngram_size", 3},
                {"ple_heads_per_ngram", 8},
                {"ple_conv_kernel", 4},
                {"ple_eos_token_id", 248044},
                {"ple_image_token_id", 248056},
                {"ple_dim", 128},
                {"ple_layer_multipliers",
                 art::Json::array({23703573157769ULL, 20109073645365ULL, 8052911324071ULL})},
                {"ple_head_offsets", offsets},
                {"ple_head_vocab_sizes", sizes},
                {"ple_table_rows", kPleHeads * kPleRows}};
    }
};

// unsloth/Qwen4-35B-A3B-GGUF's header metadata (tests/test_plan_facts.cpp qwen4: the tokenizer
// keys left out, the vocabulary given): the same model as Qwen4DirectoryOf, as a hub GGUF names it.
art::Json qwen4_gguf_header() {
    return art::Json::parse(
        R"({"general.architecture":"qwen4exp","qwen4exp.block_count":41,"qwen4exp.context_length":104)"
        R"(8576,"qwen4exp.embedding_length":2048,"qwen4exp.attention.head_count":16,"qwen4exp.attenti)"
        R"(on.head_count_kv":2,"qwen4exp.rope.dimension_sections":[11,11,10,0],"qwen4exp.rope.freq_ba)"
        R"(se":10000000.0,"qwen4exp.attention.layer_norm_rms_epsilon":9.999999974752427e-07,"qwen4exp)"
        R"(.expert_count":256,"qwen4exp.expert_used_count":8,"qwen4exp.attention.key_length":256,"qwe)"
        R"(n4exp.attention.value_length":256,"qwen4exp.expert_feed_forward_length":512,"qwen4exp.expe)"
        R"(rt_shared_feed_forward_length":512,"qwen4exp.nextn_predict_layers":1,"qwen4exp.ssm.conv_ke)"
        R"(rnel":4,"qwen4exp.ssm.state_size":128,"qwen4exp.ssm.group_count":16,"qwen4exp.ssm.time_ste)"
        R"(p_rank":32,"qwen4exp.ssm.inner_size":4096,"qwen4exp.attention.recurrent_layers":[true,true)"
        R"(,true,false,true,true,true,false,true,true,true,false,true,true,true,false,true,true,true,)"
        R"(false,true,true,true,false,true,true,true,false,true,true,true,false,true,true,true,false,)"
        R"(true,true,true,false,false],"qwen4exp.full_attention_interval":4,"qwen4exp.rope.dimension_)"
        R"(count":64,"qwen4exp.hyper_connection.count":4,"qwen4exp.hyper_connection.low_rank":256,"qw)"
        R"(en4exp.attention.indexer.head_count":4,"qwen4exp.attention.indexer.key_length":128,"qwen4e)"
        R"(xp.attention.indexer.top_k":2048,"qwen4exp.attention.compress_ratios":[0,0,0,4,0,0,0,4,0,0)"
        R"(,0,4,0,0,0,4,0,0,0,4,0,0,0,4,0,0,0,4,0,0,0,4,0,0,0,4,0,0,0,4,4],"qwen4exp.ple.layers":[1],)"
        R"("qwen4exp.ple.ngram_size":3,"qwen4exp.ple.heads_per_ngram":8,"qwen4exp.ple.conv_kernel":4,)"
        R"("qwen4exp.ple.eos_token_id":248044,"qwen4exp.ple.image_token_id":248056,"qwen4exp.embeddin)"
        R"(g_length_per_layer_input":128,"qwen4exp.ple.layer_multipliers":[23703573157769,20109073645)"
        R"(365,8052911324071],"qwen4exp.ple.head_offsets":[0,10000019,20000098,30000201,40000322,5000)"
        R"(0461,60000602,70000771,80000960,90001183,100001412,110001659,120001912,130002173,140002444)"
        R"(,150002747],"qwen4exp.ple.head_vocab_sizes":[10000019,10000079,10000103,10000121,10000139,)"
        R"(10000141,10000169,10000189,10000223,10000229,10000247,10000253,10000261,10000271,10000303,)"
        R"(10000339],"qwen4exp.vocab_size":248320})");
}

std::vector<qwen::MixerKind> hybrid_layers(std::uint32_t layers) {
    std::vector<qwen::MixerKind> out;
    for (std::uint32_t i = 0; i < layers; ++i) {
        out.push_back((i + 1) % 4 == 0 ? qwen::MixerKind::FullAttention
                                       : qwen::MixerKind::LinearAttention);
    }
    return out;
}

qwen::Config text_config(models::Architecture architecture, std::uint32_t hidden,
                         std::uint32_t layers, qwen::AttentionConfig attention,
                         qwen::GdnConfig gdn) {
    qwen::Config c;
    c.mtp                          = true;
    c.text.architecture            = architecture;
    c.text.hidden_size             = hidden;
    c.text.vocab_size              = 248320;
    c.text.num_hidden_layers       = layers;
    c.text.max_position_embeddings = 262144;
    c.text.layer_types             = hybrid_layers(layers);
    c.text.full_attention_layers   = layers / 4;
    c.text.linear_attention_layers = layers - layers / 4;
    c.text.attention               = attention;
    c.text.gdn                     = gdn;
    return c;
}

// Qwen3.5-9B: 32 layers of 4096, 16 query and 4 KV heads of 256, GDN 16 key and 32 value heads of
// 128, a dense FFN of 12288.
qwen::Config qwen35_9b() {
    auto c =
        text_config(models::Architecture::Qwen3_5, 4096, 32, {16, 4, 256}, {16, 128, 32, 128, 4});
    c.text.ffn = qwen::DenseConfig{12288};
    return c;
}

// Qwen3.6-35B-A3B: 40 layers of 2048, 16 query and 2 KV heads of 256, GDN 16 key and 32 value
// heads of 128, 256 experts of 512 (8 routed) beside a shared expert of 512.
qwen::Config qwen36_35b_a3b() {
    auto c     = text_config(models::Architecture::Qwen3_5Moe, 2048, 40, {16, 2, 256},
                             {16, 128, 32, 128, 4});
    c.text.ffn = qwen::MoeConfig{256, 8, 512, 512};
    return c;
}

DeviceClass board(std::uint32_t pci, int major, int minor, int sms, std::size_t l2_mib) {
    DeviceClass d = synthetic_device_class(pci, major, minor, sms, l2_mib << 20, 0);
    d.facts       = machine_facts_of(d);
    return d;
}

// The plan a start's planner lays out for `options` (make_sequence_planner_impl: the options the
// family validated, its copy window, the smallest candidate), its workspace not yet planned.
detail::SequencePlanImpl plan_of(const qwen::Config& config, const EngineOptions& options,
                                 std::int32_t sms) {
    detail::validate_program_options(options, config.text.max_position_embeddings,
                                     qwen::kMaximumMtpDraftTokens,
                                     detail::family_copy_rounds(models::StateFamily::Qwen35));
    const detail::SequencePlanningInputs inputs = detail::sequence_planning_inputs(
        options, detail::family_copy_rounds(models::StateFamily::Qwen35), sms, false);
    const auto range = detail::sequence_page_range(inputs.capacity, inputs.max_concurrency);
    return std::move(*detail::sequence_plan_shell(inputs, range.minimum));
}

EngineOptions options_of(std::uint32_t context, std::uint32_t chunk, std::uint32_t concurrency,
                         SpeculativeBackend backend, ProposalHead head) {
    EngineOptions o;
    o.max_context               = context;
    o.prefill_chunk             = chunk;
    o.max_concurrency           = concurrency;
    o.kv_capacity               = KvCapacityPolicy::explicit_capacity(context * concurrency);
    o.kv_cache                  = KvCacheStorage::Fp8E4M3Row256;
    o.speculative.backend       = backend;
    o.speculative.draft_tokens  = backend == SpeculativeBackend::Mtp ? 3 : 0;
    o.speculative.proposal_head = head;
    return o;
}

bool same_regions(const std::vector<WorkspaceRegion>& a, const std::vector<WorkspaceRegion>& b) {
    if (a.size() != b.size()) { return false; }
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i].op != b[i].op || a[i].offset != b[i].offset || a[i].bytes != b[i].bytes ||
            a[i].scratch != b[i].scratch) {
            return false;
        }
    }
    return true;
}

bool same(const detail::WorkspacePlan& a, const detail::WorkspacePlan& b) {
    return same_regions(a.text_prefill_regions, b.text_prefill_regions) &&
           a.text_prefill == b.text_prefill && a.ordinary_round == b.ordinary_round &&
           a.mtp_prefill == b.mtp_prefill && a.mtp_round == b.mtp_round &&
           a.dflash_context == b.dflash_context && a.dflash_round == b.dflash_round &&
           a.dflash_round_append == b.dflash_round_append && a.causal_score == b.causal_score &&
           a.general_capacity == b.general_capacity &&
           a.vision.has_value() == b.vision.has_value() && a.capacity == b.capacity;
}

std::string bytes(const detail::WorkspacePlan& p) {
    return "prefill " + std::to_string(p.text_prefill) + ", ordinary " +
           std::to_string(p.ordinary_round) + ", mtp prefill " + std::to_string(p.mtp_prefill) +
           ", mtp round " + std::to_string(p.mtp_round) + ", capacity " +
           std::to_string(p.capacity);
}

const char* form(const ops::ProjectionWeights& p) {
    return std::holds_alternative<ops::SingleProjectionWeight>(p)    ? "single"
           : std::holds_alternative<ops::PairedProjectionWeights>(p) ? "paired"
                                                                     : "segmented";
}

// The forms the load gave the first attention and GDN layers' projections and the feed-forward:
// "attention/gdn input/gdn control/ffn".
std::string forms(const ex::TextParameters& text) {
    std::string attention, gdn;
    for (const auto& block : text.layers) {
        if (const auto* a = std::get_if<ex::AttentionParameters>(&block.mixer)) {
            if (attention.empty()) { attention = form(a->projection); }
        } else if (gdn.empty()) {
            const auto& g = std::get<ex::GdnParameters>(block.mixer);
            gdn           = std::string(form(g.projection)) + "/" + form(g.control);
        }
    }
    const auto& ffn     = text.layers.front().ffn;
    const auto* generic = std::get_if<ex::GenericMoeParameters>(&ffn);
    const char* f       = std::holds_alternative<ops::SparseMoeWeights>(ffn) ? "sparse moe"
                          : generic != nullptr && generic->wide              ? "moe by width"
                          : generic != nullptr                               ? "generic moe"
                          : std::get<ex::DenseParameters>(ffn).split_gate_up ? "dense split"
                                                                             : "dense";
    return attention + "/" + gdn + "/" + f;
}

struct Case {
    std::string name;
    std::function<qwen::Config()> config;
    Layout layout;
    DeviceClass device;
    EngineOptions options;
    std::string forms; // the layout branches the case takes (forms(), above)
};

// The members of the sequence plan the planning memo's key leaves out (detail::WorkspacePlanKey,
// #1505) move no arena: each changed alone, the planner lays out `expected` again and the key is
// the same. A member the planner reads belongs in the key.
void unread_members(const std::string& name, const detail::WorkspaceInputs& view,
                    const detail::SequencePlanImpl& plan, const detail::WorkspacePlan& expected) {
    const auto unchanged = [&](const std::string& member, const auto& change) {
        detail::SequencePlanImpl other = plan;
        change(other);
        check(detail::workspace_plan_key(other) == detail::workspace_plan_key(plan),
              name + ": " + member + " is not in the memo's key");
        check(same(detail::build_workspace_plan(view, other), expected),
              name + ": " + member + " moves no arena (the memo's key leaves it out)");
    };
    using P = detail::SequencePlanImpl;
    unchanged("model", [](P& p) {
        p.model = reinterpret_cast<const detail::ModelExecution*>(std::uintptr_t{1} << 36);
    });
    unchanged("kv_capacity", [](P& p) { p.kv_capacity = p.kv_capacity * 2 + 64; });
    unchanged("main_page_groups", [](P& p) { p.main_page_groups += 3; });
    unchanged("launch_window_shapes", [](P& p) {
        for (auto& shape : p.launch_window_shapes) { shape.min_batch += 1; }
        p.launch_window_shapes.push_back({.drafts = 7, .min_batch = 7});
    });
    unchanged("default_draft_depth", [](P& p) { p.default_draft_depth += 1; });
    unchanged("ring_storage", [](P& p) { p.ring_storage = KvCacheStorage::Int8Group64; });
    unchanged("recurrent_state_dtype", [](P& p) { p.recurrent_state_dtype = DType::BF16; });
    unchanged("draft_width", [](P& p) { p.draft_width = DFlashDraftWidth::Block; });
    unchanged("acceptance_floor", [](P& p) { p.acceptance_floor = 0.75; });
    unchanged("step_down", [](P& p) { p.step_down.push_back({1, 0.5}); });
    unchanged("load", [](P& p) { p.load.push_back({2, 1, DFlashDraftWidth::Drafts}); });
    unchanged("context_limit", [](P& p) { p.context_limit = 4096; });
    unchanged("watchdog_window", [](P& p) { p.watchdog_window += 9; });
    unchanged("watchdog_min_rounds", [](P& p) { p.watchdog_min_rounds += 5; });
    unchanged("shared_trip_floor", [](P& p) { p.shared_trip_floor = 2.5; });
    unchanged("ngram_draft_tokens", [](P& p) { p.ngram_draft_tokens += 6; });
    unchanged("ngram_min_match", [](P& p) { p.ngram_min_match += 2; });
    unchanged("kv_lease_window", [](P& p) { p.kv_lease_window += 128; });
    unchanged("prefill_chunk_automatic",
              [](P& p) { p.prefill_chunk_automatic = !p.prefill_chunk_automatic; });
    unchanged("prompt_rate", [](P& p) { p.prompt_rate += 1000; });
    unchanged("ring_pages", [](P& p) { p.ring_pages = 5; });
    unchanged("decode_pacing", [](P& p) { p.decode_pacing.steps = 4; });
    unchanged("use_cuda_graph", [](P& p) { p.use_cuda_graph = !p.use_cuda_graph; });
    unchanged("device", [](P& p) { p.device += 1; });
    unchanged("context_cache", [](P& p) {
        p.context_cache.enabled            = !p.context_cache.enabled;
        p.context_cache.device_state_slots = 11;
    });
    unchanged("persistent", [](P& p) {
        p.persistent.bytes += 4096;
        p.persistent.kv_payload_bytes += 1024;
    });
    unchanged("workspace", [](P& p) { p.workspace.capacity += 4096; });
    unchanged("graph_allowance_bytes", [](P& p) { p.graph_allowance_bytes += 4096; });
    unchanged("launch_window_graph_bytes",
              [](P& p) { p.launch_window_graph_bytes.push_back(4096); });
    unchanged("device_reservation_bytes", [](P& p) { p.device_reservation_bytes += 4096; });
}

// The memo's keys tell apart what the planner reads (#1505): every member of the sequence plan
// the key holds, changed alone, changes the key (the multiprocessor count apart from the board),
// and a capacity query's key follows the route profile of the call.
void keyed_members(const std::string& name, const detail::SequencePlanImpl& plan) {
    const detail::WorkspacePlanKey base = detail::workspace_plan_key(plan);
    const auto differs                  = [&](const std::string& member, const auto& change) {
        detail::SequencePlanImpl other = plan;
        change(other);
        check(!(detail::workspace_plan_key(other) == base),
                               name + ": " + member + " is in the memo's key");
    };
    using P = detail::SequencePlanImpl;
    differs("capacity", [](P& p) { p.capacity += 64; });
    differs("max_concurrency", [](P& p) { p.max_concurrency += 1; });
    differs("prefill_chunk", [](P& p) { p.prefill_chunk /= 2; });
    differs("draft_window", [](P& p) { p.draft_window += 1; });
    differs("copy_window", [](P& p) { p.copy_window += 1; });
    differs("launch_windows", [](P& p) { p.launch_windows.push_back(9); });
    differs("launch_window_batches", [](P& p) { p.launch_window_batches.push_back(1); });
    differs("side_drafts", [](P& p) { p.side_drafts = !p.side_drafts; });
    differs("draft_choices", [](P& p) { p.sure_chains.push_back({1, 5, 0.7F}); });
    differs("speculative_batch_limit", [](P& p) { p.speculative_batch_limit += 1; });
    differs("speculative_backend", [](P& p) {
        p.speculative_backend = p.speculative_backend == SpeculativeBackend::Mtp
                                    ? SpeculativeBackend::None
                                    : SpeculativeBackend::Mtp;
    });
    differs("kv_storage", [](P& p) {
        p.kv_storage = p.kv_storage == KvCacheStorage::Int8Group64 ? KvCacheStorage::BFloat16
                                                                   : KvCacheStorage::Int8Group64;
    });
    differs("proposal_head", [](P& p) {
        p.proposal_head = p.proposal_head == ProposalHead::Optimized ? ProposalHead::Full
                                                                     : ProposalHead::Optimized;
    });
    differs("features", [](P& p) {
        p.features.activations = p.features.activations == ActivationMode::Exact
                                     ? ActivationMode::Fast
                                     : ActivationMode::Exact;
    });
    differs("causal_scoring", [](P& p) { p.causal_scoring = !p.causal_scoring; });
    differs("multiprocessor_count", [](P& p) { p.multiprocessor_count += 2; });

    int form         = 0;
    const auto query = [&] { return detail::capacity_query(1, &form, 1, 64, 0); };
    detail::CapacityQuery prefill, verify, lanes;
    {
        const ops::ScopedPrefillRoutes profile(true);
        prefill = query();
    }
    {
        const ops::ScopedPrefillRoutes profile(false);
        verify = query();
        const ops::ScopedRoundLanes rows(4);
        lanes = query();
    }
    check(!(prefill == verify), name + ": a capacity query's key holds the prefill route profile");
    check(!(lanes == verify), name + ": a capacity query's key holds the round's lanes");
    check(detail::capacity_query(2, &form, 1, 64, 0) != query() &&
              detail::capacity_query(1, &lanes, 1, 64, 0) != query() &&
              detail::capacity_query(1, &form, 2, 64, 0) != query() &&
              detail::capacity_query(1, &form, 1, 65, 0) != query() &&
              detail::capacity_query(1, &form, 1, 64, 1) != query(),
          name + ": a capacity query's key holds its site, form and arguments");
}

// A layout that throws midway (#1505 review): an MTP round whose widest launch window does not
// fit a column count throws after the prefill's and the ordinary rounds' queries were answered.
// The capacity memo keeps only whole answers, so the next layout over it is the one laid out
// afresh.
detail::SequencePlanImpl overflowing(const detail::SequencePlanImpl& plan) {
    detail::SequencePlanImpl bad = plan;
    bad.launch_window_batches.resize(bad.launch_windows.size(), 0xFFFFFFFFU);
    bad.launch_windows.push_back(0x80000000U);
    bad.launch_window_batches.push_back(0xFFFFFFFFU);
    return bad;
}

void throw_mid_layout(const std::string& name, const detail::WorkspaceInputs& view,
                      const detail::SequencePlanImpl& plan, const detail::WorkspacePlan& expected) {
    if (plan.speculative_backend != SpeculativeBackend::Mtp) { return; }
    detail::CapacityMemo memo;
    const detail::ScopedCapacityMemo remembered(memo);
    bool threw = false;
    try {
        (void)detail::build_workspace_plan(view, overflowing(plan));
    } catch (const std::exception&) { threw = true; }
    check(threw && !memo.empty(),
          name + ": the overflowing round throws after some queries were answered (" +
              std::to_string(memo.size()) + ")");
    check(same(detail::build_workspace_plan(view, plan), expected),
          name + ": after a layout threw, the memo's next layout is the one laid out afresh");
}

// A planning scope's memo (rt::ScopedPlanWorkspaceMemo, #1505) answers every rung as the start's
// planner lays it out afresh: rungs repeated inside the scope, rungs differing in the context, the
// chunk, the KV pages or the streams, under another board's class, another KV codec, the exact
// activations and another speculation backend, all by the start's planner (not the formula), and
// a rung asked after a layout of the same start threw inside the scope.
void memo_answers(const std::string& name, const rt::PlanModelFacts& facts,
                  const EngineOptions& options, const rt::PlanRung& rung, const DeviceClass& device,
                  const detail::SequencePlanImpl* plan = nullptr) {
    struct Ask {
        rt::PlanRung rung;
        std::uint32_t concurrency = 1;
        bool other_board          = false;
        EngineOptions options;
    };

    DeviceClass other    = device;
    other.sms            = device.sms / 2;
    rt::PlanRung chunk   = rung;
    chunk.prefill_chunk  = std::max<std::uint32_t>(rung.prefill_chunk / 2, 256);
    rt::PlanRung context = rung;
    context.max_context  = rung.max_context / 2;
    rt::PlanRung pages   = rung;
    pages.kv_pages       = rung.max_context / 64 * 2;
    EngineOptions codec  = options;
    codec.kv_cache      = options.kv_cache == KvCacheStorage::Int8Group64 ? KvCacheStorage::BFloat16
                                                                          : KvCacheStorage::Int8Group64;
    EngineOptions exact = options;
    exact.activations   = ActivationMode::Exact;
    EngineOptions backend = options;
    if (options.speculative.backend == SpeculativeBackend::Mtp) {
        backend.speculative = SpeculativeOptions{};
    } else {
        backend.speculative.backend      = SpeculativeBackend::Mtp;
        backend.speculative.draft_tokens = 2;
    }
    std::vector<Ask> asks;
    for (const rt::PlanRung& r : {rung, chunk, context, pages}) {
        for (const std::uint32_t c : {std::uint32_t{1}, options.max_concurrency}) {
            asks.push_back({r, c, false, options});
        }
    }
    asks.push_back({rung, options.max_concurrency, true, options});
    for (const EngineOptions& o : {codec, exact, backend}) {
        asks.push_back({rung, options.max_concurrency, false, o});
    }
    const auto at = [&](const Ask& a) {
        std::optional<ScopedDeviceClass> board;
        if (a.other_board) { board.emplace(other); }
        return rt::plan_rung_bytes(facts, a.rung, a.options, a.concurrency, false);
    };
    std::vector<rt::PlanRungBytes> fresh;
    for (const Ask& a : asks) {
        fresh.push_back(at(a));
        // An MTP ask of a plain case may name a layer its packing cannot describe (a GGUF's
        // segmented MTP input): the formula stands there, and every other ask is the start's.
        const bool may_decline =
            &a == &asks.back() && options.speculative.backend == SpeculativeBackend::None;
        check(may_decline || fresh.back().workspace_basis.rfind("start", 0) == 0,
              name + ": ask " + std::to_string(fresh.size() - 1) +
                  " is sized by the start's planner (" + fresh.back().workspace_basis + ")");
    }
    const rt::ScopedPlanWorkspaceMemo memo;
    if (plan != nullptr && plan->speculative_backend == SpeculativeBackend::Mtp) {
        // The same start's layout throwing inside the scope (the registered query answers the
        // formula and says why); the rungs after it are still the ones laid out afresh.
        const detail::SequencePlanImpl bad = overflowing(*plan);
        std::string basis;
        (void)rt::plan_workspace_estimate(facts, rung, options, options.max_concurrency, &bad,
                                          &basis);
        check(basis.find("refused") != std::string::npos,
              name + ": the overflowing layout throws inside the scope (" + basis + ")");
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t i = 0; i < asks.size(); ++i) {
            const rt::PlanRungBytes scoped = at(asks[i]);
            check(scoped.workspace == fresh[i].workspace &&
                      scoped.workspace_basis == fresh[i].workspace_basis &&
                      same_regions(scoped.workspace_regions, fresh[i].workspace_regions) &&
                      scoped.total() == fresh[i].total(),
                  name + ": the memo's rung " + std::to_string(i) + " (pass " +
                      std::to_string(pass) + ") is the one laid out afresh (" +
                      std::to_string(scoped.workspace) + " against " +
                      std::to_string(fresh[i].workspace) + ")");
        }
    }
}

void run(const Case& k) {
    const ScopedDeviceClass substitute(k.device);
    const qwen::Config config = k.config();
    // The start's public ids are its tokenizer's (FrontendResources::public_token_count), fewer
    // than the embedding's 248320 rows, as the 265 of the loading fixture's 272: far enough below
    // that the sampler's and the accept step's scratch (512-id tiles) differ, so an arena sized
    // over the embedding's rows instead fails the comparison below.
    const std::int32_t public_tokens      = 240000;
    const auto plan                       = plan_of(config, k.options, k.device.sms);
    const bool mtp                        = plan.features.mtp();
    const bool optimal                    = plan.proposal_head == ProposalHead::Optimized;
    constexpr std::uint32_t kProposalRows = 32768;

    // The start's forms, as its Parameters owns them, and its view of them.
    Forms start_forms(config, k.layout, std::uintptr_t{1} << 40);
    const ex::TextParameters text = start_forms.text();
    std::optional<ex::MtpParameters> start_mtp;
    std::optional<ex::ProposalParameters> start_proposal;
    if (mtp) { start_mtp = start_forms.mtp(); }
    if (mtp && optimal) { start_proposal = start_forms.proposal(kProposalRows); }
    const auto start = detail::build_workspace_plan(
        detail::workspace_inputs(config, public_tokens, text, start_mtp, start_proposal,
                                 std::nullopt),
        plan);

    // The same forms described again at other addresses, the view built field by field.
    Forms described_forms(config, k.layout, std::uintptr_t{1} << 44);
    const ex::TextParameters described_text = described_forms.text();
    std::optional<ex::MtpParameters> described_mtp;
    std::optional<ex::ProposalParameters> described_proposal;
    if (mtp) { described_mtp = described_forms.mtp(); }
    if (mtp && optimal) { described_proposal = described_forms.proposal(kProposalRows); }
    const detail::WorkspaceInputs view{.config        = config.text,
                                       .public_tokens = public_tokens,
                                       .text          = described_text,
                                       .mtp           = described_mtp ? &*described_mtp : nullptr,
                                       .proposal =
                                           described_proposal ? &*described_proposal : nullptr};
    const auto described = detail::build_workspace_plan(view, plan);
    unread_members(k.name, view, plan, described);
    keyed_members(k.name, plan);
    throw_mid_layout(k.name, view, plan, described);

    std::cout << k.name << " (" << forms(text) << "): " << bytes(start) << '\n';
    check(forms(text) == k.forms, k.name + ": the forms are " + forms(text) + ", not " + k.forms);
    check(same(start, described), k.name + ": the described forms' plan (" + bytes(described) +
                                      ") is the start's (" + bytes(start) + ")");
    check(start.text_prefill > 0 && start.ordinary_round > 0, k.name + ": text arenas sized");
    // The prefill arena region by region (#615 W5): every region inside the arena, the highest end
    // its peak, the first layer's mixer and the head (or the sampler) named.
    std::size_t top  = 0;
    bool first_layer = false, tail = false;
    for (const WorkspaceRegion& r : start.text_prefill_regions) {
        top         = std::max(top, r.offset + r.bytes);
        first_layer = first_layer || r.op.rfind("L00.", 0) == 0;
        tail        = tail || r.op == "output_head" || r.op == "sampling";
    }
    check(!start.text_prefill_regions.empty() && top == start.text_prefill,
          k.name + ": the prefill regions end at the arena's peak (" + std::to_string(top) +
              " against " + std::to_string(start.text_prefill) + ")");
    check(first_layer && tail,
          k.name + ": the prefill regions name the layers' and the head's ops");
    // The prefill chain's scratch through the PDL check (#615 W5, ops/generic/scratch_lifetime.h).
    // A planner region is an op's whole scratch capacity, not one launch's prepared activations:
    // each stands for one producer and one consumer here, a simplification.
    {
        namespace gen = ninferno::ops::detail::generic;
        std::vector<gen::ScratchRegion> regions;
        std::vector<std::string_view> names;
        for (const WorkspaceRegion& r : start.text_prefill_regions) {
            if (!r.scratch) { continue; }
            regions.push_back({static_cast<std::uint32_t>(regions.size()), r.offset, r.bytes});
            names.emplace_back(r.op);
        }
        // Plumbing: every producer in stream order, every consumer under the widest overlap
        // launch_overlap grants (join and release), its read stamped after the wait. Under these
        // stamps no layout can fail the check (the header: no kernel makes a scratch use before the
        // wait today), so this holds the chain's construction, not the offsets.
        gen::LaunchOverlap widest;
        widest.join    = gen::OverlapRefusal::None;
        widest.release = gen::OverlapRefusal::None;
        std::vector<gen::LaunchLifetime> chain;
        for (std::size_t i = 0; i < regions.size(); ++i) {
            chain.push_back(gen::quantizer_lifetime(names[i], regions[i]));
            chain.push_back(
                gen::launch_lifetime(names[i], widest, true, gen::PreparedRule{}, regions[i]));
        }
        check(regions.size() >= 2 && !gen::first_scratch_violation(chain),
              k.name + ": the prefill chain's " + std::to_string(regions.size()) +
                  " scratch regions pass the PDL check under the widest overlap");
        // The check reads the chain: a consumer that read its scratch before the wait races its
        // producer's write.
        std::vector<gen::LaunchLifetime> mutated = chain;
        mutated[1].uses[0].first                 = gen::ScratchFirst::BeforeWait;
        const auto race                          = gen::first_scratch_violation(mutated);
        check(race && race->launch == 1 && race->predecessor == 0 &&
                  race->hazard == gen::ScratchHazard::ReadAfterWrite,
              k.name + ": a read before the wait races its producer");
        // Where the planner's layout decides: op i releases while it still reads its scratch, op
        // i + 1 starts under it and writes its own before the wait. A hazard exactly where the
        // planner placed the two regions over the same bytes.
        std::size_t reused = 0;
        for (std::size_t i = 0; i + 1 < regions.size(); ++i) {
            gen::LaunchLifetime before;
            before.name     = names[i];
            before.releases = true;
            (void)before.add({regions[i], gen::ScratchAccess::Read, gen::ScratchFirst::AfterWait,
                              gen::ScratchLast::AtExit});
            gen::LaunchLifetime next;
            next.name         = names[i + 1];
            next.starts_early = true;
            (void)next.add({regions[i + 1], gen::ScratchAccess::Write,
                            gen::ScratchFirst::BeforeWait, gen::ScratchLast::AtExit});
            const bool overlap = gen::regions_overlap(regions[i], regions[i + 1]);
            reused += overlap ? 1 : 0;
            check(gen::first_scratch_violation({before, next}).has_value() == overlap,
                  k.name + ": " + std::string(names[i]) + " -> " + std::string(names[i + 1]) +
                      ": the hazard follows the planner's offsets");
        }
        std::cout << "  prefill scratch: " << regions.size() << " regions, " << reused
                  << " consecutive pairs on the same bytes\n";
        // The same early-writing chain over a disjoint packing of the same sizes has no hazard:
        // the one found over the planner's offsets is its reuse.
        std::vector<gen::LaunchLifetime> early, packed;
        std::size_t cursor = 0;
        for (std::size_t i = 0; i < regions.size(); ++i) {
            for (auto* list : {&early, &packed}) {
                gen::LaunchLifetime e;
                e.name                    = names[i];
                e.starts_early            = true;
                e.releases                = true;
                gen::ScratchRegion region = regions[i];
                if (list == &packed) { region.offset = cursor; }
                (void)e.add({region, gen::ScratchAccess::Write, gen::ScratchFirst::BeforeWait,
                             gen::ScratchLast::AtExit});
                list->push_back(e);
            }
            cursor += regions[i].bytes;
        }
        check(gen::first_scratch_violation(early).has_value() &&
                  !gen::first_scratch_violation(packed),
              k.name + ": early writes race over the planner's reused offsets, not over a "
                       "disjoint packing");
    }
    check(mtp == (start.mtp_prefill > 0 && start.mtp_round > 0),
          k.name + ": MTP arenas sized exactly under MTP");
    check(start.dflash_context == 0 && start.dflash_round == 0 && start.causal_score == 0,
          k.name + ": no drafter or scoring arena");
    check(start.general_capacity == std::max({start.text_prefill, start.ordinary_round,
                                              start.mtp_prefill, start.mtp_round}) &&
              start.capacity == start.general_capacity && !start.vision,
          k.name + ": the capacity is the widest arena, no Vision region");

    if (mtp) {
        // A plan that reads the MTP layer (or the optimized head) the view leaves out is refused.
        detail::WorkspaceInputs missing = view;
        missing.mtp                     = nullptr;
        bool refused                    = false;
        try {
            (void)detail::build_workspace_plan(missing, plan);
        } catch (const std::invalid_argument&) { refused = true; }
        check(refused, k.name + ": an MTP plan without the MTP layer is refused");
        if (optimal) {
            detail::WorkspaceInputs headless = view;
            headless.proposal                = nullptr;
            refused                          = false;
            try {
                (void)detail::build_workspace_plan(headless, plan);
            } catch (const std::invalid_argument&) { refused = true; }
            check(refused, k.name + ": an optimized-head plan without the head is refused");
        }
    }

    // The plan without the weights (#615 W2): the same model as an artifact's directory, its
    // facts as --plan reads them, the dry run's rung at the case's options and context.
    const art::Directory directory = DirectoryOf(config, k.layout).build(kProposalRows);
    rt::PlanModelFacts facts       = product::plan_facts_of_directory(directory, k.name).model;
    // The experts a start reports (FamilyLoad, family_experts.h) are the dry run's (#1483).
    check(rt::expert_facts(config) == rt::ExpertFacts{facts.experts, facts.experts_used},
          k.name + ": the start's routed experts are the dry run's");
    check(facts.offline_bytes && facts.artifact_directory != nullptr,
          k.name + ": the artifact's facts lay out its state and keep its directory (" +
              facts.offline_reason + ")");
    rt::PlanRung rung;
    rung.max_context   = k.options.max_context;
    rung.prefill_chunk = k.options.prefill_chunk;
    const auto at      = [&](const rt::PlanModelFacts& f) {
        return rt::plan_rung_bytes(f, rung, k.options, k.options.max_concurrency, false);
    };
    // A directory without its file: the tokenizer is not read, the formula stands.
    const auto unread = at(facts);
    check(unread.workspace_basis.find("tokenizer") != std::string::npos,
          k.name + ": without the tokenizer's public ids the formula stands (" +
              unread.workspace_basis + ")");
    // As plan_facts_of_artifact reads them from the file's resources.
    facts.tokenizer_tokens = static_cast<std::uint32_t>(public_tokens);
    const auto dry         = at(facts);
    memo_answers(k.name, facts, k.options, rung, k.device, &plan);
    // Every arena of the described start, the sampler's and the accept step's domain included.
    const auto described_start  = detail::describe_start(directory, models::load_options(k.options),
                                                         static_cast<std::uint32_t>(public_tokens));
    const auto described_arenas = described_start->workspace_plan(plan);
    check(same(described_arenas, start), k.name + ": the described start's arenas (" +
                                             bytes(described_arenas) + ") are the start's (" +
                                             bytes(start) + ")");
    if (optimal) {
        // A tokenizer naming fewer ids than the indexed head's rows: the start refuses the head
        // (bind_proposal), and so does the plan.
        rt::PlanModelFacts narrow = facts;
        narrow.tokenizer_tokens   = kProposalRows - 1;
        const auto refused        = at(narrow);
        check(refused.workspace_basis.rfind("formula: ", 0) == 0,
              k.name + ": a proposal head wider than the tokenizer's ids is refused (" +
                  refused.workspace_basis + ")");
    }
    {
        // A --moe-path pin in the options planned: the plan sizes the automatic path only.
        EngineOptions pinned_options       = k.options;
        pinned_options.maintainer.moe_path = MoePath::Generic;
        const auto pinned =
            rt::plan_rung_bytes(facts, rung, pinned_options, pinned_options.max_concurrency, false);
        check(pinned.workspace_basis.find("--moe-path") != std::string::npos,
              k.name + ": a pinned MoE path keeps the formula (" + pinned.workspace_basis + ")");
        // A pin left in the process by an earlier engine is not these options' (#842 review).
        ops::RoutePins stale;
        stale.moe = MoePath::Generic;
        ops::set_route_pins(stale);
        const auto unpinned = at(facts);
        ops::set_route_pins({});
        check(unpinned.workspace_basis.find("--moe-path") == std::string::npos,
              k.name + ": a stale process pin does not decline the plan (" +
                  unpinned.workspace_basis + ")");
    }
    // A quantization row of equal bytes (another packing of the same widths) is not the source
    // file: it keeps no directory, so it is never planned with the source's forms; the row whose
    // files are the source's keeps it (codex on #832).
    {
        product::PlanSourceFacts shape = product::plan_facts_of_directory(directory, k.name);
        shape.shape.weights            = "digest:source";
        product::QuantRow other;
        other.weight_bytes    = shape.model.weight_bytes;
        other.basis           = shape.model.weight_basis;
        other.listing.weights = "digest:other";
        check(product::row_facts(shape, other).model.artifact_directory == nullptr,
              k.name + ": an equal-bytes row of other files has no directory");
        product::QuantRow unknown = other;
        unknown.listing.weights.clear();
        check(product::row_facts(shape, unknown).model.artifact_directory == nullptr,
              k.name + ": a row of unknown files has no directory");
        product::QuantRow same = other;
        same.listing.weights   = "digest:source";
        check(product::row_facts(shape, same).model.artifact_directory != nullptr,
              k.name + ": the source file's own row keeps its directory");
    }
    // The same facts without the directory: a config.json's or a GGUF header's.
    rt::PlanModelFacts bare = facts;
    bare.artifact_directory.reset();
    const auto formula =
        rt::plan_rung_bytes(bare, rung, k.options, k.options.max_concurrency, false);
    std::cout << "  --plan workspace " << dry.workspace << " (" << dry.workspace_basis
              << "), the formula's " << formula.workspace << " (" << formula.workspace_basis
              << ")\n";
    check(dry.workspace_basis.rfind("start", 0) == 0,
          k.name + ": the dry run sizes the workspace by the start's planner (" +
              dry.workspace_basis + ")");
    check(dry.workspace == start.capacity,
          k.name + ": the dry run's workspace " + std::to_string(dry.workspace) +
              " is the start's capacity " + std::to_string(start.capacity));
    check(same_regions(dry.workspace_regions, start.text_prefill_regions),
          k.name + ": --plan's prefill regions are the start's (" +
              std::to_string(dry.workspace_regions.size()) + " against " +
              std::to_string(start.text_prefill_regions.size()) + ")");
    check(formula.workspace_regions.empty(), k.name + ": the formula records no regions");
    check(formula.workspace_basis.rfind("formula: ", 0) == 0,
          k.name + ": facts without the artifact's bindings keep the formula and say why (" +
              formula.workspace_basis + ")");
    // The rest of the rung is the start's whatever sizes the workspace.
    check(dry.total() - dry.workspace == formula.total() - formula.workspace,
          k.name + ": only the workspace differs");
}

// The start's plan of a case on `device` (substituted): its forms prepared and planned there, the
// sequence plan for the board's multiprocessors (device.sms, as run() does; in production the
// caller supplies them: the start from its DeviceContext, the dry run from device_class().sms,
// plan_workspace.cpp).
std::string plan_on(const Case& k, const DeviceClass& device) {
    const ScopedDeviceClass substitute(device);
    const qwen::Config config = k.config();
    const auto plan           = plan_of(config, k.options, device.sms);
    const bool mtp            = plan.features.mtp();
    Forms prepared(config, k.layout, std::uintptr_t{1} << 40);
    const ex::TextParameters text = prepared.text();
    std::optional<ex::MtpParameters> start_mtp;
    std::optional<ex::ProposalParameters> start_proposal;
    if (mtp) { start_mtp = prepared.mtp(); }
    if (mtp && plan.proposal_head == ProposalHead::Optimized) {
        start_proposal = prepared.proposal(32768);
    }
    const auto p = detail::build_workspace_plan(
        detail::workspace_inputs(config, static_cast<std::int32_t>(config.text.vocab_size), text,
                                 start_mtp, start_proposal, std::nullopt),
        plan);
    check(p.capacity > 0, k.name + " on " + device.name + ": an arena is sized");
    return forms(text) + ": " + bytes(p);
}

// Every target board of gpu_facts.json (#615 W4), with every CUDA device hidden (main): the forms
// and the capacity queries answer for the substituted class, so a device read it does not answer
// throws; and each board's plans are the same whichever boards were planned before (no cache
// keeps the first board's answer).
void every_board(const std::vector<Case>& cases) {
    std::vector<DeviceClass> boards;
    for (const GpuFactsRow& row : gpu_facts_table()) {
        if (!row.target) { continue; }
        // The class the plan reads for the named board; the name (never read by a decision, not
        // in device_class_key) only names it in the messages.
        DeviceClass d = named_board_class(named_board_facts(row));
        d.name        = row.name;
        boards.push_back(std::move(d));
    }
    check(boards.size() >= 50, "the registry has its target boards");
    const auto plans = [&](const DeviceClass& d) {
        std::vector<std::string> out;
        for (const Case& k : cases) {
            try {
                out.push_back(plan_on(k, d));
            } catch (const std::exception& error) {
                check(false, k.name + " on " + d.name + ": " + error.what());
                out.push_back(std::string("threw: ") + error.what());
            }
        }
        return out;
    };
    std::vector<std::vector<std::string>> forward;
    for (const DeviceClass& d : boards) { forward.push_back(plans(d)); }
    // The board reaches the plan (#841): some case takes more than one plan over the boards, so the
    // workspace sizing reads the multiprocessors each board's plan carries (a sizing that stopped
    // reading them would give one plan everywhere and still pass the order check below). For these
    // cases that count is the only board fact the plan depends on: with it held at one value, no
    // target board changes a case's forms or arenas (#1009, codex). Its supply is the caller's; the
    // dry run's own read of the substitute (device_class().sms, plan_workspace.cpp) is checked by
    // run()'s dry.workspace == start.capacity, on the named cases whose workspace depends on the
    // count (those printed with more than one plan below).
    std::size_t varying = 0;
    for (std::size_t j = 0; j < cases.size(); ++j) {
        std::set<std::string> answers;
        for (const auto& per_board : forward) { answers.insert(per_board[j]); }
        std::cout << "  " << answers.size() << " distinct plans over the boards: " << cases[j].name
                  << '\n';
        varying += answers.size() > 1 ? 1 : 0;
    }
    check(varying > 0, "a Qwen 3.5 case's plan differs between boards (the substitute is read)");
    for (std::size_t i = boards.size(); i-- > 0;) {
        check(plans(boards[i]) == forward[i],
              boards[i].name + ": the same plans after the other boards");
    }
    std::cout << boards.size() << " boards x " << cases.size() << " cases planned\n";
}

// What Qwen4's MTP block runs over a prompt chunk has the scratch it takes, by its own weights
// (#1764). Its projections run the routes the selector gives them at every width to the widest a
// call has: the stem's had 8 MiB at any chunk, its 2048 x 4096 int8 call takes 5 KiB a column, and
// past 1638 columns, 409 tokens, it ran a slower A16 route with a warning. Its first mixer had what
// the trunk's head mixer takes, a call of another form where the block is of another format. And
// the drafter's calls fit the arena that the text's layers take.
void append_scratch(const DeviceClass& device, const detail::WorkspacePlan& plan,
                    const ex::Qwen4MtpParameters& mtp, std::int32_t hidden, std::int32_t streams,
                    std::int32_t chunk, const std::string& at) {
    namespace gen       = ninferno::ops::detail::generic;
    const auto room_for = [&](const std::string& op) {
        std::size_t room = 0;
        for (const WorkspaceRegion& r : plan.mtp_chunk_regions) {
            if (r.scratch && r.op == op) { room = std::max(room, r.bytes); }
        }
        return room;
    };
    const auto check_route = [&](const std::string& op, const ex::LinearParameters& p,
                                 std::int32_t widest) {
        const std::size_t room = room_for(op);
        int described          = 0;
        int demoted            = 0;
        std::string first;
        for (std::int32_t columns = 1; columns <= widest;) {
            const auto route =
                gen::resolved_route_query(device, p.weight.qtype, p.policy, gen::Epilogue::Store,
                                          p.weight.n, p.weight.k, columns, room);
            described += route ? 1 : 0;
            if (route && (route->reason == gen::Demotion::Workspace ||
                          route->reason == gen::Demotion::GgmlWorkspace)) {
                if (demoted++ == 0) {
                    first = "; first " + gen::route_name(route->asked) + " at " +
                            std::to_string(columns) + " columns, which runs " +
                            gen::route_name(route->executed);
                }
            }
            // Each of the narrow widths, then every 64th and the widest.
            columns += columns < 256 || columns == widest ? 1 : std::min(64, widest - columns);
        }
        check(described != 0 && demoted == 0, at + ": " + op + " (" + std::to_string(p.weight.n) +
                                                  " x " + std::to_string(p.weight.k) + ") has " +
                                                  std::to_string(room) + " bytes, short for " +
                                                  std::to_string(demoted) + " of " +
                                                  std::to_string(described) + " widths" + first);
    };
    const std::int32_t part = std::min(chunk, ex::workspace::kQwen4StemTokens);
    check_route("mtp.projection", mtp.input_projection, streams * part);
    if (mtp.block.indexer) { check_route("mtp.indexer", mtp.block.indexer->key, chunk); }
    const auto& mixer = mtp.block.hc_attention;
    const std::size_t mix =
        ops::qwen4_hc_mix_workspace_bytes(hidden, mixer.weights, mixer.policy, part);
    check(room_for("mtp.mix") >= mix, at + ": the block's first mixer has " +
                                          std::to_string(room_for("mtp.mix")) + " bytes of the " +
                                          std::to_string(mix) + " its own weights take");
    check(plan.mtp_prefill <= plan.text_prefill,
          at + ": the drafter's prompt calls, " + std::to_string(plan.mtp_prefill) +
              " bytes, fit the text's arena of " + std::to_string(plan.text_prefill));
}

// A prompt with images gives the block its columns embedded, and the embeddings and the places of
// the images in them are held to the end of the chunk (TextContext::prefill): every call of the
// block, the last column's and the drafts' too, is laid out behind them.
void images_held(const std::string& at, const detail::WorkspaceInputs& view,
                 detail::SequencePlanImpl plan, std::int32_t hidden, std::int32_t chunk) {
    const auto held_to = [&](bool vision) {
        plan.features.vision             = vision;
        const detail::WorkspacePlan laid = detail::build_workspace_plan(view, plan);
        std::size_t begin = std::numeric_limits<std::size_t>::max(), end = 0, first_call = begin;
        for (const WorkspaceRegion& r : laid.mtp_chunk_regions) {
            if (r.op == "mtp.chunk" && first_call == std::numeric_limits<std::size_t>::max()) {
                begin = std::min(begin, r.offset);
                end   = std::max(end, r.offset + r.bytes);
            } else {
                first_call = std::min(first_call, r.offset);
            }
        }
        check(end > begin && first_call >= end,
              at + (vision ? ", images" : "") + ": the block's calls begin at " +
                  std::to_string(first_call) + ", what the chunk holds ends at " +
                  std::to_string(end));
        return end - begin;
    };
    const std::size_t embeddings =
        static_cast<std::size_t>(hidden) * static_cast<std::size_t>(chunk) * 2;
    const std::size_t text = held_to(false), images = held_to(true);
    check(images >= text + embeddings,
          at + ": a chunk with images holds " + std::to_string(images - text) +
              " bytes more, its embeddings alone take " + std::to_string(embeddings));
}

// Qwen4 (#1386). A converted Qwen4-35B-A3B artifact's directory (Qwen4DirectoryOf): its facts keep
// the directory (binds_directory), the start describes it with the engram mapped (the options'
// automatic placement binds it Mapped, load/qwen4.cpp), and the dry run's rung sizes the workspace
// by the start's planner, equal to prepared_workspace_plan over the described start's forms to the
// byte, at 32,768, 262,144 and 370,688 tokens (chunk 4096, one stream, int8 KV), plain and under
// mtp:2+head; the plain arena grows with the context (the QSA bitmap and attention: pools = keys /
// 4 a row; its scores are tiled to a budget since #1577). The same model from a hub GGUF's header
// (no artifact): the facts name the same Qwen4 geometry as the artifact's config, and the dry run
// adds Qwen4's context-dependent terms to the formula (detail::qwen4_context_workspace, the
// start's own functions): between 262,144 and 370,688 tokens, where the QSA call is the peak stage
// of the widest arena in both, the workspace grows by exactly the start's; at 370,688 it is at
// least the start's and within a quarter above it (the formula's route scratch and activations
// stand beside the terms: ~330 MB at chunk 4096), under MTP too, whose prompt's block runs after
// the layers and takes none of theirs.
void qwen4(const DeviceClass& device, const Layout& layout, const std::string& name) {
    const ScopedDeviceClass substitute(device);
    constexpr std::uint32_t kProposalRows = 32768;
    constexpr std::uint32_t kPublicTokens = 240000;
    constexpr std::uint32_t kChunk        = 4096;
    const art::Directory directory        = Qwen4DirectoryOf(layout).build(kProposalRows);
    rt::PlanModelFacts facts              = product::plan_facts_of_directory(directory, name).model;
    check(facts.model_type == "qwen4_moe_text" && facts.offline_bytes &&
              facts.artifact_directory != nullptr,
          name + ": the artifact's facts lay out its state and keep its directory (" +
              facts.offline_reason + ")");
    facts.tokenizer_tokens = kPublicTokens; // as plan_facts_of_artifact reads them
    // The MTP layer's routed banks apart from the trunk's (#1366: a decode step reads the trunk's,
    // never the MTP layer's; the MTP pass its own), as a GGUF's facts keep them: every layer, the
    // MTP one too, stores the same bank.
    check(facts.mtp_routed_expert_bytes > 0 && facts.mtp_routed_expert_bytes <= facts.mtp_bytes &&
              facts.routed_expert_bytes ==
                  std::uint64_t{facts.layers} * facts.mtp_routed_expert_bytes,
          name + ": routed banks " + std::to_string(facts.routed_expert_bytes) + " = " +
              std::to_string(facts.layers) + " trunk layers x the MTP layer's " +
              std::to_string(facts.mtp_routed_expert_bytes) + " (MTP bytes " +
              std::to_string(facts.mtp_bytes) + ")");
    const rt::PlanModelFacts hub =
        product::plan_facts_of_gguf_metadata(qwen4_gguf_header(), 1).model;
    check(hub.offline_bytes && hub.artifact_directory == nullptr,
          name + ": the hub header's facts lay out the state without a directory");
    check(facts.qwen4.has_value() && hub.qwen4.has_value(), name + ": both name Qwen4's geometry");
    if (facts.qwen4 && hub.qwen4) {
        const auto& a = *facts.qwen4;
        const auto& g = *hub.qwen4;
        check(a.hc_streams == 4 && a.hc_low_rank == 256 && a.indexer_heads == 4 &&
                  a.indexer_key == 128 && a.indexer_top_k == 2048 && a.compress_ratio == 4 &&
                  a.ple_ngram == 3 && a.ple_heads_per_ngram == 8 && a.ple_dim == 128 &&
                  a.ple_conv_kernel == 4 && a.mtp_layers == 1,
              name + ": the artifact config's Qwen4 geometry");
        check(g.hc_streams == a.hc_streams && g.hc_low_rank == a.hc_low_rank &&
                  g.indexer_heads == a.indexer_heads && g.indexer_key == a.indexer_key &&
                  g.indexer_top_k == a.indexer_top_k && g.compress_ratio == a.compress_ratio &&
                  g.ple_ngram == a.ple_ngram && g.ple_heads_per_ngram == a.ple_heads_per_ngram &&
                  g.ple_dim == a.ple_dim && g.ple_conv_kernel == a.ple_conv_kernel &&
                  g.mtp_layers == a.mtp_layers,
              name + ": the hub header names the artifact's Qwen4 geometry");
    }
    check(hub.hidden == facts.hidden && hub.layers == facts.layers &&
              hub.full_layers == facts.full_layers && hub.query_heads == facts.query_heads &&
              hub.full_kv_heads_total == facts.full_kv_heads_total &&
              hub.full_key_dim == facts.full_key_dim,
          name + ": the hub header names the artifact's attention geometry");
    for (const bool mtp : {false, true}) {
        const std::string spec = name + (mtp ? ", mtp:2+head" : ", plain");
        std::map<std::uint32_t, std::uint64_t> start_at, hub_at;
        for (const std::uint32_t context : {32768U, 262144U, 370688U}) {
            EngineOptions options = options_of(
                context, kChunk, 1, mtp ? SpeculativeBackend::Mtp : SpeculativeBackend::None,
                mtp ? ProposalHead::Optimized : ProposalHead::Full);
            options.kv_cache = KvCacheStorage::Int8Group64;
            if (mtp) { options.speculative.draft_tokens = 2; }
            const std::string at = spec + " at " + std::to_string(context);
            // The start's three steps: the model bound as plan_load binds it, its forms, its
            // planner.
            const auto described =
                detail::describe_start(directory, models::load_options(options), kPublicTokens);
            const qwen::Config& config = described->model->config();
            check(config.text.qwen4.has_value(), at + ": the described start is Qwen4's");
            const auto plan                   = plan_of(config, options, device.sms);
            const detail::WorkspacePlan start = detail::prepared_workspace_plan(
                config, static_cast<std::int32_t>(kPublicTokens), described->forms, plan);
            rt::PlanRung rung;
            rung.max_context   = context;
            rung.prefill_chunk = kChunk;
            const auto dry     = rt::plan_rung_bytes(facts, rung, options, 1, false);
            if (context == 32768U) {
                // The planning memo's key and answers over Qwen4's inputs (#1505).
                const detail::WorkspaceInputs view = detail::workspace_inputs(
                    config, static_cast<std::int32_t>(kPublicTokens), described->forms.text,
                    described->forms.mtp, described->forms.proposal, described->forms.draft,
                    described->forms.qwen4, described->forms.qwen4_mtp);
                const detail::WorkspacePlan laid = detail::build_workspace_plan(view, plan);
                unread_members(at, view, plan, laid);
                keyed_members(at, plan);
                throw_mid_layout(at, view, plan, laid);
                if (mtp) {
                    images_held(at, view, plan, static_cast<std::int32_t>(config.text.hidden_size),
                                static_cast<std::int32_t>(kChunk));
                }
                EngineOptions streams   = options;
                streams.max_concurrency = 4;
                memo_answers(at, facts, streams, rung, device, &plan);
            }
            check(start.mtp_chunk_regions.empty() == !mtp,
                  at + ": the MTP block's prompt chunk is laid out under MTP alone");
            if (mtp) {
                check(described->forms.qwen4_mtp.has_value(), at + ": the start binds the block");
                append_scratch(device, start, described->forms.qwen4_mtp.value(),
                               static_cast<std::int32_t>(config.text.hidden_size),
                               static_cast<std::int32_t>(config.text.qwen4->hc.count),
                               static_cast<std::int32_t>(kChunk), at);
            }
            check(dry.workspace_basis.rfind("start", 0) == 0,
                  at + ": the dry run sizes the workspace by the start's planner (" +
                      dry.workspace_basis + ")");
            check(dry.workspace == start.capacity,
                  at + ": the dry run's workspace " + std::to_string(dry.workspace) +
                      " is prepared_workspace_plan's " + std::to_string(start.capacity));
            const auto from_hub = rt::plan_rung_bytes(hub, rung, options, 1, false);
            check(from_hub.workspace_basis.rfind("formula: ", 0) == 0 &&
                      from_hub.workspace_basis.find("Qwen4's context-dependent terms (") !=
                          std::string::npos,
                  at + ": the hub header's workspace is the formula plus Qwen4's terms (" +
                      from_hub.workspace_basis + ")");
            std::cout << at << ": start " << start.capacity << " (" << bytes(start)
                      << "), hub header " << from_hub.workspace << '\n';
            start_at[context] = start.capacity;
            hub_at[context]   = from_hub.workspace;
        }
        // The text prefill's QSA call is the widest arena's peak stage in both, with the MTP block
        // and without it, and its bitmap and attention terms grow with the keys (the scores no
        // longer do past kQwen4QsaScoreBudgetBytes, #1577).
        check(start_at[370688] > start_at[262144] && start_at[262144] > start_at[32768],
              spec + ": the start's arena grows with the context");
        check(hub_at[370688] - hub_at[262144] == start_at[370688] - start_at[262144],
              spec + ": the hub header's workspace grows by the start's from 262,144 to 370,688 (" +
                  std::to_string(hub_at[370688] - hub_at[262144]) + " against " +
                  std::to_string(start_at[370688] - start_at[262144]) + ")");
        check(hub_at[370688] >= start_at[370688] &&
                  hub_at[370688] <= start_at[370688] + start_at[370688] / 4,
              spec + ": at 370,688 the hub header's workspace " + std::to_string(hub_at[370688]) +
                  " is within a quarter above the start's " + std::to_string(start_at[370688]));
    }
}

// Qwen's NVFP4 experts by the width of the call (GenericMoeParameters::wide): a prompt's arena is
// SparseMoe's alone, and the start takes no more than the wider of the two paths.
void moe_by_width(const DeviceClass& device, const Layout& layout) {
    const ScopedDeviceClass substitute(device);
    const qwen::Config config      = qwen36_35b_a3b();
    constexpr std::int32_t kTokens = 240000;
    Forms forms_of(config, layout, std::uintptr_t{1} << 40);
    const ex::TextParameters text = forms_of.text();
    const ex::MtpParameters mtp   = forms_of.mtp();
    const std::string want        = ops::detail::kNativeNvfp4 ? "moe by width" : "generic moe";
    check(forms(text) == "single/single/single/" + want, "NVFP4 experts: " + forms(text));
    if (!ops::detail::kNativeNvfp4) { return; }
    const auto on_one_path = [](const ex::FfnParameters& ffn, bool fused) -> ex::FfnParameters {
        auto form = std::get<ex::GenericMoeParameters>(ffn);
        if (fused) { return *form.wide; }
        form.wide.reset();
        return form;
    };
    for (const std::uint32_t streams : {1U, 4U, 8U}) {
        const auto plan = plan_of(
            config, options_of(65536, 4096, streams, SpeculativeBackend::Mtp, ProposalHead::Full),
            device.sms);
        const auto arenas = [&](std::optional<bool> fused) {
            ex::TextParameters t = text;
            ex::MtpParameters m  = mtp;
            if (fused) {
                for (auto& block : t.layers) { block.ffn = on_one_path(block.ffn, *fused); }
                m.ffn = on_one_path(m.ffn, *fused);
            }
            return detail::build_workspace_plan({.config        = config.text,
                                                 .public_tokens = kTokens,
                                                 .text          = t,
                                                 .mtp           = &m,
                                                 .proposal      = nullptr},
                                                plan);
        };
        const auto by_width = arenas(std::nullopt), sparse = arenas(true), generic = arenas(false);
        const std::string name = "NVFP4 experts, " + std::to_string(streams) + " streams";
        std::cout << name << "\n  by width: " << bytes(by_width)
                  << "\n  SparseMoe: " << bytes(sparse) << "\n  generic: " << bytes(generic)
                  << '\n';
        const auto moe_region = [](const detail::WorkspacePlan& p) {
            std::size_t widest = 0;
            for (const WorkspaceRegion& r : p.text_prefill_regions) {
                if (r.op == "L00.ffn") { widest = std::max(widest, r.bytes); }
            }
            return widest;
        };
        std::cout << "  a prompt's MoE region: " << moe_region(by_width) << ", SparseMoe "
                  << moe_region(sparse) << ", generic " << moe_region(generic) << '\n';
        check(moe_region(by_width) == moe_region(sparse) &&
                  moe_region(by_width) != moe_region(generic) &&
                  by_width.text_prefill == sparse.text_prefill,
              name + ": a prompt's arena is not SparseMoe's");
        check(by_width.ordinary_round == generic.ordinary_round,
              name + ": the plain steps' arena is not the generic Op's");
        check(by_width.capacity <= std::max(sparse.capacity, generic.capacity),
              name + ": two paths take more than the wider one");
    }
}

} // namespace

int main() {
    if (!hide_cuda_devices()) {
        std::cerr << "FAIL: a CUDA device is visible to the test (run it with "
                     "CUDA_VISIBLE_DEVICES=-1)\n";
        return 1;
    }
    try {
        // The plan's workspace query, as ninferno-serve registers it.
        rt::register_plan_workspace_queries();
        const DeviceClass rtx5090   = board(0x2B85, 12, 0, 170, 96);
        const DeviceClass rtx4060ti = board(0x2805, 8, 9, 34, 32);
        const DeviceClass rtx4070ti = board(0x2782, 8, 9, 60, 48);
        const DeviceClass rtx2080ti = board(0x1E07, 7, 5, 68, 5);
        const Layout converter_q8{};
        // A GGUF: one parent a tensor (the generic segmented projections), K-quant experts (the
        // generic MoE), a Q8_0 control.
        const Layout gguf{.packed      = false,
                          .linear      = QType::Q8_G32_FP16,
                          .control     = QType::Q8_G32_FP16,
                          .expert_up   = QType::GGML_Q4_K,
                          .expert_down = QType::GGML_Q6_K,
                          .head        = QType::GGML_Q6_K};
        Layout nvfp4_experts    = converter_q8;
        nvfp4_experts.expert_up = nvfp4_experts.expert_down = QType::NVFP4;
        nvfp4_experts.shared                                = QType::NVFP4;
        // The 9B's geometry has no fused input or control projection (every load segments them);
        // the 35B-A3B's Q8 parents take the fused forms and SparseMoe, a GGUF's the generic ones.
        const std::string nine_b      = "segmented/segmented/segmented/dense";
        const std::string a3b_q8      = "single/single/single/sparse moe";
        const std::vector<Case> cases = {
            {"Qwen3.5-9B Q8_0, RTX 5090, MTP 3, 1 stream", qwen35_9b, converter_q8, rtx5090,
             options_of(32768, 2048, 1, SpeculativeBackend::Mtp, ProposalHead::Full), nine_b},
            {"Qwen3.5-9B Q8_0, RTX 5090, MTP 3 optimized head, 4 streams", qwen35_9b, converter_q8,
             rtx5090, options_of(32768, 2048, 4, SpeculativeBackend::Mtp, ProposalHead::Optimized),
             nine_b},
            {"Qwen3.5-9B GGUF, RTX 4060 Ti, no speculation, 2 streams", qwen35_9b, gguf, rtx4060ti,
             options_of(16384, 1024, 2, SpeculativeBackend::None, ProposalHead::Full),
             "segmented/segmented/segmented/dense split"},
            {"Qwen3.6-35B-A3B Q8, RTX 4060 Ti, MTP 3 optimized head, 1 stream", qwen36_35b_a3b,
             converter_q8, rtx4060ti,
             options_of(32768, 2048, 1, SpeculativeBackend::Mtp, ProposalHead::Optimized), a3b_q8},
            {"Qwen3.6-35B-A3B Q8, RTX 5090, MTP 3, 4 streams", qwen36_35b_a3b, converter_q8,
             rtx5090, options_of(65536, 4096, 4, SpeculativeBackend::Mtp, ProposalHead::Full),
             a3b_q8},
            {"Qwen3.6-35B-A3B GGUF, RTX 4060 Ti, no speculation, 1 stream", qwen36_35b_a3b, gguf,
             rtx4060ti, options_of(32768, 2048, 1, SpeculativeBackend::None, ProposalHead::Full),
             "segmented/segmented/segmented/generic moe"},
            // The boards of the lab's --plan against the start's log (#615 W2).
            {"Qwen3.5-9B Q8_0, RTX 4070 Ti, MTP 3 optimized head, 2 streams", qwen35_9b,
             converter_q8, rtx4070ti,
             options_of(32768, 2048, 2, SpeculativeBackend::Mtp, ProposalHead::Optimized), nine_b},
            {"Qwen3.5-9B Q8_0, RTX 2080 Ti, no speculation, 1 stream", qwen35_9b, converter_q8,
             rtx2080ti, options_of(16384, 1024, 1, SpeculativeBackend::None, ProposalHead::Full),
             nine_b},
            {"Qwen3.6-35B-A3B Q8, RTX 2080 Ti, MTP 3, 1 stream", qwen36_35b_a3b, converter_q8,
             rtx2080ti, options_of(16384, 1024, 1, SpeculativeBackend::Mtp, ProposalHead::Full),
             a3b_q8},
        };
        for (const Case& k : cases) { run(k); }
        every_board(cases);
        moe_by_width(rtx5090, nvfp4_experts);
        // Qwen4-35B-A3B on the RTX 4090 of #1386's measurement (128 SMs, 72 MiB L2): a
        // converter's Q8 packing (SparseMoe) and a GGUF's (one tensor a parent, K-quant experts).
        const DeviceClass rtx4090 = board(0x2684, 8, 9, 128, 72);
        qwen4(rtx4090, converter_q8, "Qwen4-35B-A3B Q8, RTX 4090");
        qwen4(rtx4090, gguf, "Qwen4-35B-A3B GGUF, RTX 4090");
        // unsloth's files keep the whole MTP block in Q4_K under a trunk of Q8_0 mixers.
        Layout q4_block = gguf;
        q4_block.mtp    = QType::GGML_Q4_K;
        qwen4(rtx4090, q4_block, "Qwen4-35B-A3B GGUF, MTP block in Q4_K, RTX 4090");
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "workspace inputs: pass\n";
    return 0;
}
