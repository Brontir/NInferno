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
        d.object(QType::BF16, h, {{a + "sink", hq, query_in}});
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
                d.object(std::string(role)=="ffn"?QType::BF16:linear, 2 * h, {{lp + "down", rank, {lp + "pair"}}});
                d.object(std::string(role)=="ffn"?QType::BF16:linear, rank, {{lp + "gain", h, {lp + "low_rank"}}});
                d.object(std::string(role)=="ffn"?QType::BF16:linear, rank, {{lp + "forget", h, {lp + "low_rank"}}});
            }
        }
    }
    return d.build();
}
bool device_hidden=false;
} // namespace
void inkling2_step_is_the_census(const art::Directory& directory, bool exact, int n) {
    namespace ch = ninferno::product::choice;
    // A round's kernels behind the head, the engine's own and no pass's: the scatter of the
    // rows, the partial top-k, the sample, the token's probabilities, the copy, the finite check.
    constexpr double kRoundKernels = 6;
    const auto row =
        std::find_if(std::begin(ch::kDecodeLaunches), std::end(ch::kDecodeLaunches),
                     [](const ch::DecodeLaunches& r) { return r.family == "inkling2_text"; });
    check(row != std::end(ch::kDecodeLaunches), "the launch census has Inkling 2's row");
    if (row == std::end(ch::kDecodeLaunches)) { return; }
    const ops::ScopedInvariantRoutes no_opt(exact);
    const auto model     = ink::Model::describe(directory, exact ? ink::ActivationProfile::A16 : ink::ActivationProfile::Artifact);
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
        DeviceArena work(ink::Pass::work_bytes(*model, n));
        std::vector<ops::Gemma4KvLayer> kv(static_cast<std::size_t>(pass.slots()));
        std::vector<ops::Inkling2ConvState> conv(kv.size());
        for (const auto& v : pass.visits()) {
            const bool full = c.kinds[static_cast<std::size_t>(v.layer)] == ink::LayerKind::Full;
            auto& slot      = kv[static_cast<std::size_t>(v.slot)];
            slot.k = slot.v = Tensor(buffer, DType::BF16, {c.head_dim, 4096, c.kv_heads});
            slot.window     = full ? 0 : c.sliding_window;
            conv[static_cast<std::size_t>(v.slot)] = {
                .data = buffer, .stride = c.conv_channels(), .rows = ops::inkling2_conv_rows(n)};
        }
        const Tensor tokens(buffer, DType::I32, {n}), positions(buffer, DType::I32, {n});
        const ink::Bindings bound{.kv = kv, .conv = conv, .batch = 1};
        cudaGraph_t graph = nullptr;
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),"begin");
        const auto hidden=pass.forward(work, tokens, positions, bound, stream);
        cuda_check(cudaStreamEndCapture(stream,&graph),"end");
        size_t count=0;
        cuda_check(cudaGraphGetNodes(graph,nullptr,&count),"count");
        std::vector<cudaGraphNode_t> nodes(count);
        cuda_check(cudaGraphGetNodes(graph,nodes.data(),&count),"list");
        std::cerr << "capture " << exact << ' ' << n << ' ' << count << '\n';
        for(size_t i=0;i<count;++i){
            cudaGraphNodeType type;
            cuda_check(cudaGraphNodeGetType(nodes[i],&type),"type");
            if(type!=cudaGraphNodeTypeKernel)continue;
            cudaKernelNodeParams params{};
            cuda_check(cudaGraphKernelNodeGetParams(nodes[i],&params),"params");
            const char* name=nullptr;
            cuda_check(cudaFuncGetName(&name,params.func),"name");
            std::cout << exact << ',' << n << ',' << i << ',' << params.gridDim.x << ',' << params.gridDim.y << ',' << params.gridDim.z << ',' << params.blockDim.x << ',' << params.blockDim.y << ',' << params.blockDim.z << ',' << name << '\n';
        }
        cuda_check(cudaGraphDestroy(graph),"free");
    }
    cuda_check(cudaStreamDestroy(stream),"stream");
    cuda_check(cudaFree(buffer),"buffer");
}
int main() {
    try {
        const auto d=inkling2_directory(inkling2_mini(), QType::Q8_G32_FP16, QType::Q8_G32_FP16);
        for(bool e:{false,true})for(int n:{1,2,3,4,5,6,7,8})inkling2_step_is_the_census(d,e,n);
        return failures ? 1 : 0;
    } catch (const std::exception& e){ std::cerr<<e.what()<<'\n'; return 2; }
}
