// The plan without the weights takes a start's bytes: for every family, the state shape the dry
// run reads from a config.json or a GGUF header (product/plan/plan_facts.cpp) is the one the
// family's own planner reads from its bound config (each family's state_shape), and a dry-run
// rung's bytes (runtime/engine/plan_dry_run.h, plan_rung_bytes) are the start's planner's to the
// byte, but for the workspace: its Op scratch the bound weights' routes size, an estimate.
//
// The start's side is the planner a start builds (make_sequence_planner_impl, startup.h, over its
// device-free seam: the options the family validated and the multiprocessor count): its copy
// window resolved from the model's traits, its inputs, its candidates and its affine page curve,
// then the plan finalize_sequence_plan_impl lays out at the rung's pages. The model under it is a
// ModelExecution that lays out the family's synthetic shape (the families' persistent_layout is
// plan_persistent_layout over their state_shape; test_shapes checks the shapes) with the family's
// traits (family_copy_rounds, which the families' traits read) and no workspace: the real
// families need bound weights and a device to construct. Synthetic shapes of the lab's models
// over concurrencies, speculation (none, MTP, DFlash), codecs, contexts, chunks, cached states and
// the copy window (automatic as a server's default options leave it, and off). CPU, no GPU, no
// files.

#include "spec/round_cost.h"
#include "models/dense/program_family.h"
#include "models/gemma4/program_family.h"
#include "models/nemotron_h/program_family.h"
#include "models/qwen3_5/program/model_family.h"
#include "models/qwen3_5/program/planning/sequence_bytes.h"
#include "models/qwen3_5/program/planning/startup.h"
#include "models/qwen3_5/program/program.h"
#include "models/qwen3_5/program/qwen3_5_execution.h"
#include "convert/checks.h"
#include "ops/softmax_attention/gemma4/row_codec.h"
#include "convert/dense.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/engine/plan_dry_run.h"
#include "runtime/engine/plan_ladder.h"

#include <nlohmann/json.hpp>

#include <cmath>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <tuple>
#include <vector>

namespace ninferno::models::qwen3_5::detail {
namespace {

// A model the start's planner plans over without weights: a family's state shape laid out by the
// family's rule, the family's traits, no workspace (the dry run estimates it) unless a test hands
// it one. Nothing runs on it.
class ShapeExecution final : public ModelExecution {
public:
    explicit ShapeExecution(const StateShape& shape, WorkspacePlan workspace = {})
        : shape_(shape), workspace_(std::move(workspace)),
          traits_{.hidden        = shape.hidden,
                  .output_rows   = shape.output_rows,
                  .public_tokens = shape.public_tokens,
                  .copy_rounds   = family_copy_rounds(shape.family),
                  .side_drafts   = family_side_drafts(shape.family)} {}

    [[nodiscard]] const ModelTraits& traits() const noexcept override { return traits_; }

    [[nodiscard]] models::LoadOptions load_options() const override { return {}; }

    void validate_options(DeviceContext&, const EngineOptions&) const override { unused(); }

    [[nodiscard]] PersistentLayout persistent_layout(const SequencePlanImpl& plan) const override {
        return plan_persistent_layout(shape_, plan);
    }

    [[nodiscard]] WorkspacePlan workspace_plan(const SequencePlanImpl&) const override {
        return workspace_;
    }

    [[nodiscard]] std::uint32_t prefill_call_tokens(std::uint32_t, std::uint32_t,
                                                    std::uint32_t) const override {
        unused();
    }

    [[nodiscard]] execution::PrefillChunkResult
    prefill_text_chunk(execution::PrefillContext&, std::span<const TokenId>, std::uint32_t,
                       std::optional<std::uint32_t>, bool) const override {
        unused();
    }

    void output_logits(const Tensor&, Tensor&, WorkspaceArena&, cudaStream_t) const override {
        unused();
    }

    void capture_ordinary_decode_batch(execution::OrdinaryBatchContext&, std::int32_t,
                                       ops::CausalAttentionExecutionEnvelope,
                                       DecodeGraphDefinition&) const override {
        unused();
    }

    void ordinary_decode_batch(execution::OrdinaryBatchContext&, std::int32_t,
                               ops::CausalAttentionExecutionEnvelope,
                               DecodeGraphExecutable*) const override {
        unused();
    }

private:
    [[noreturn]] static void unused() {
        throw std::logic_error("the planning-only model runs nothing");
    }

    StateShape shape_;
    WorkspacePlan workspace_;
    ModelTraits traits_;
};

} // namespace
} // namespace ninferno::models::qwen3_5::detail

namespace {

namespace rt     = ninferno::runtime;
namespace pr     = ninferno::product;
namespace m      = ninferno::models;
namespace detail = ninferno::models::qwen3_5::detail;
using ninferno::EngineOptions;
using ninferno::ExpertOffload;
using ninferno::HostTablePlacement;
using ninferno::KvCacheStorage;
using ninferno::RecurrentStateStorage;
using ninferno::ProposalHead;
using ninferno::SpeculativeBackend;
using nlohmann::json;

constexpr std::uint64_t kGiB = std::uint64_t{1} << 30;

int failures         = 0;
std::size_t compared = 0;

void check(bool condition, const std::string& message) {
    if (condition) { return; }
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
}

std::string shape_text(const m::StateShape& s) {
    std::string out =
        "family " + std::to_string(static_cast<int>(s.family)) + " full " +
        std::to_string(s.full_layers) + "x" + std::to_string(s.kv_heads) + "x" +
        std::to_string(s.head_dim) + " sliding " + std::to_string(s.sliding_layers) + "x" +
        std::to_string(s.sliding_kv_heads) + "x" + std::to_string(s.sliding_head_dim) + " w" +
        std::to_string(s.window) + " recurrent " + std::to_string(s.recurrent_layers) + " v" +
        std::to_string(s.value_heads) + "x" + std::to_string(s.value_dim) + " k" +
        std::to_string(s.key_heads) + "x" + std::to_string(s.key_dim) + " conv" +
        std::to_string(s.conv_kernel) + " h" + std::to_string(s.hidden) + " vocab" +
        std::to_string(s.output_rows) + "/" + std::to_string(s.public_tokens) + " layers " +
        std::to_string(s.layers) + " heads " + std::to_string(s.query_heads) + " dense keys " +
        std::to_string(s.indexer_dense_keys) + (s.experts ? " experts" : "") +
        (s.layer_inputs ? " layer inputs" : "");
    if (s.drafter) {
        const auto& d = *s.drafter;
        out += " drafter full " + std::to_string(d.full_layers) + " local " +
               std::to_string(d.local_layers) + " w" + std::to_string(d.window) + " " +
               std::to_string(d.kv_heads) + "x" + std::to_string(d.head_dim) + " features " +
               std::to_string(d.feature_rows) + "/" + std::to_string(d.prefill_feature_rows) +
               (d.dflash2 ? " dflash2" : "");
    }
    return out;
}

// ---- The families' configs (as their loaders bind them) and the same models' config.json.

struct Subject {
    std::string name;
    m::StateShape family; // the family planner's shape, from its bound config
    rt::PlanModelFacts facts;
    std::vector<KvCacheStorage> kv;    // the codecs the family lays out
    std::vector<KvCacheStorage> rings; // its sliding rings' (BF16 alone without rings)
    std::vector<SpeculativeBackend> spec;
    bool recurrent = false;
};

json qwen27b_config() {
    return {{"architectures", {"Qwen3_5ForConditionalGeneration"}},
            {"model_type", "qwen3_5"},
            {"text_config",
             {{"model_type", "qwen3_5_text"},
              {"hidden_size", 5120},
              {"num_hidden_layers", 64},
              {"num_attention_heads", 24},
              {"num_key_value_heads", 4},
              {"head_dim", 256},
              {"max_position_embeddings", 262144},
              {"vocab_size", 248320},
              {"intermediate_size", 17408},
              {"full_attention_interval", 4},
              {"linear_num_value_heads", 48},
              {"linear_value_head_dim", 128},
              {"linear_num_key_heads", 16},
              {"linear_key_head_dim", 128},
              {"linear_conv_kernel_dim", 4}}}};
}

// The GGUF header of the same model (llama.cpp's qwen35 keys, the MTP block after the trunk).
json qwen27b_gguf() {
    return {{"general.architecture", "qwen35"},     {"qwen35.block_count", 65},
            {"qwen35.nextn_predict_layers", 1},     {"qwen35.context_length", 262144},
            {"qwen35.embedding_length", 5120},      {"qwen35.vocab_size", 248320},
            {"qwen35.feed_forward_length", 17408},  {"qwen35.attention.head_count", 24},
            {"qwen35.attention.head_count_kv", 4},  {"qwen35.attention.key_length", 256},
            {"qwen35.attention.value_length", 256}, {"qwen35.full_attention_interval", 4},
            {"qwen35.ssm.inner_size", 6144},        {"qwen35.ssm.state_size", 128},
            {"qwen35.ssm.group_count", 16},         {"qwen35.ssm.time_step_rank", 48},
            {"qwen35.ssm.conv_kernel", 4}};
}

// A DFlash drafter's config (the artifact's dflash component).
json qwen_drafter_config(bool dflash2) {
    json config = {
        {"architectures", {dflash2 ? "DFlash2DraftModel" : "DFlashDraftModel"}},
        {"num_hidden_layers", 5},
        {"num_attention_heads", 32},
        {"num_key_value_heads", 8},
        {"head_dim", 128},
        {"sliding_window", 2048},
        {"layer_types",
         {"sliding_attention", "sliding_attention", "sliding_attention", "sliding_attention",
          "full_attention"}},
        {"dflash_config", {{"target_layer_ids", {1, 16, 31, 46, 61}}, {"mask_token_id", 0}}}};
    if (dflash2) { config["dflash_config"]["selector_rank"] = 64; }
    return config;
}

m::qwen3_5::Config qwen27b_family(bool drafter, bool dflash2) {
    m::qwen3_5::Config c;
    c.text.hidden_size             = 5120;
    c.text.vocab_size              = 248320;
    c.text.num_hidden_layers       = 64;
    c.text.max_position_embeddings = 262144;
    c.text.full_attention_layers   = 16;
    c.text.linear_attention_layers = 48;
    c.text.attention               = m::qwen3_5::AttentionConfig{24, 4, 256};
    c.text.gdn                     = m::qwen3_5::GdnConfig{.linear_num_key_heads   = 16,
                                                           .linear_key_head_dim    = 128,
                                                           .linear_num_value_heads = 48,
                                                           .linear_value_head_dim  = 128,
                                                           .linear_conv_kernel_dim = 4};
    if (drafter) {
        m::qwen3_5::DraftConfig d;
        d.attention         = {32, 8, 128};
        d.num_hidden_layers = 5;
        d.layer_types.assign(4, m::qwen3_5::DraftAttentionKind::SlidingAttention);
        d.layer_types.push_back(m::qwen3_5::DraftAttentionKind::FullAttention);
        d.sliding_window   = 2048;
        d.target_layer_ids = {1, 16, 31, 46, 61};
        if (dflash2) { d.dflash2 = m::qwen3_5::DFlash2Config{4, 16, 64, 8}; }
        c.draft = d;
    }
    return c;
}

json qwen35b_config() {
    return {{"architectures", {"Qwen3_5MoeForConditionalGeneration"}},
            {"text_config",
             {{"model_type", "qwen3_5_moe_text"},
              {"hidden_size", 2048},
              {"num_hidden_layers", 40},
              {"num_attention_heads", 16},
              {"num_key_value_heads", 2},
              {"head_dim", 256},
              {"max_position_embeddings", 262144},
              {"vocab_size", 248320},
              {"full_attention_interval", 4},
              {"num_experts", 256},
              {"num_experts_per_tok", 8},
              {"moe_intermediate_size", 512},
              {"shared_expert_intermediate_size", 512},
              {"linear_num_value_heads", 32},
              {"linear_value_head_dim", 128},
              {"linear_num_key_heads", 16},
              {"linear_key_head_dim", 128},
              {"linear_conv_kernel_dim", 4}}}};
}

m::qwen3_5::Config qwen35b_family() {
    m::qwen3_5::Config c;
    c.text.hidden_size             = 2048;
    c.text.vocab_size              = 248320;
    c.text.num_hidden_layers       = 40;
    c.text.max_position_embeddings = 262144;
    c.text.full_attention_layers   = 10;
    c.text.linear_attention_layers = 30;
    c.text.attention               = m::qwen3_5::AttentionConfig{16, 2, 256};
    c.text.gdn                     = m::qwen3_5::GdnConfig{.linear_num_key_heads   = 16,
                                                           .linear_key_head_dim    = 128,
                                                           .linear_num_value_heads = 32,
                                                           .linear_value_head_dim  = 128,
                                                           .linear_conv_kernel_dim = 4};
    c.text.ffn = m::qwen3_5::MoeConfig{.num_experts = 256, .num_experts_per_tok = 8};
    return c;
}

json llama8b_config() {
    return {{"architectures", {"LlamaForCausalLM"}},
            {"model_type", "llama"},
            {"hidden_size", 4096},
            {"num_hidden_layers", 32},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 8},
            {"head_dim", 128},
            {"max_position_embeddings", 131072},
            {"vocab_size", 128256},
            {"intermediate_size", 14336}};
}

m::dense::Config llama8b_family() {
    m::dense::Config c;
    c.hidden_size = 4096;
    c.vocab_size  = 128256;
    c.layers      = 32;
    c.query_heads = 32;
    c.kv_heads    = 8;
    c.head_dim    = 128;
    c.layer_specs.assign(32, m::dense::LayerSpec{.window = 0});
    return c;
}

json gptoss20b_config() {
    json types = json::array();
    for (int i = 0; i < 24; ++i) {
        types.push_back(i % 2 == 0 ? "sliding_attention" : "full_attention");
    }
    return {{"architectures", {"GptOssForCausalLM"}},
            {"model_type", "gpt_oss"},
            {"hidden_size", 2880},
            {"num_hidden_layers", 24},
            {"num_attention_heads", 64},
            {"num_key_value_heads", 8},
            {"head_dim", 64},
            {"sliding_window", 128},
            {"layer_types", types},
            {"max_position_embeddings", 131072},
            {"vocab_size", 201088},
            {"intermediate_size", 2880},
            {"num_local_experts", 32},
            {"experts_per_token", 4}};
}

// gpt-oss's DFlash drafter (a separate artifact: the caller reads its config).
json gptoss_drafter_config() {
    return {
        {"architectures", {"DFlashDraftModel"}},
        {"model_type", "dflash"},
        {"num_hidden_layers", 4},
        {"num_attention_heads", 32},
        {"num_key_value_heads", 8},
        {"head_dim", 64},
        {"sliding_window", 2048},
        {"layer_types",
         {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"}},
        {"dflash_config", {{"target_layer_ids", {1, 6, 11, 16, 21}}, {"mask_token_id", 200000}}}};
}

m::dense::Config gptoss20b_family() {
    m::dense::Config c;
    c.hidden_size = 2880;
    c.vocab_size  = 201088;
    c.layers      = 24;
    c.query_heads = 64;
    c.moe.emplace();
    c.kv_heads    = 8;
    c.head_dim    = 64;
    for (int i = 0; i < 24; ++i) { c.layer_specs.push_back({.window = i % 2 == 0 ? 128 : 0}); }
    return c;
}

m::speculation::DFlashConfig gptoss_drafter_family() {
    m::speculation::DFlashConfig d;
    d.hidden_size    = 2880;
    d.layers         = 4;
    d.kv_heads       = 8;
    d.head_dim       = 64;
    d.sliding_window = 2048;
    d.windows        = {2048, 2048, 2048, 0};
    d.taps           = {1, 6, 11, 16, 21};
    return d;
}

json gemma_config(int layers, int shared) {
    json types = json::array();
    for (int i = 0; i < layers; ++i) {
        types.push_back((i + 1) % 6 == 0 ? "full_attention" : "sliding_attention");
    }
    json c = {{"architectures", {"Gemma4ForConditionalGeneration"}},
              {"text_config",
               {{"model_type", "gemma4_text"},
                {"hidden_size", 5376},
                {"num_hidden_layers", layers},
                {"num_attention_heads", 32},
                {"num_key_value_heads", 16},
                {"head_dim", 256},
                {"global_head_dim", 512},
                {"num_global_key_value_heads", 4},
                {"sliding_window", 1024},
                {"layer_types", types},
                {"max_position_embeddings", 262144},
                {"vocab_size", 262144},
                {"intermediate_size", 21504}}}};
    if (shared != 0) { c["text_config"]["num_kv_shared_layers"] = shared; }
    return c;
}

m::gemma4::Config gemma_family(int layers, int shared) {
    m::gemma4::Config c;
    c.hidden_size    = 5376;
    c.vocab_size     = 262144;
    c.layers         = layers;
    c.query_heads    = 32;
    c.sliding_window = 1024;
    c.full           = {.head_dim = 512, .kv_heads = 4};
    c.sliding        = {.head_dim = 256, .kv_heads = 16};
    for (int i = 0; i < layers; ++i) {
        c.kinds.push_back((i + 1) % 6 == 0 ? m::gemma4::LayerKind::Full
                                           : m::gemma4::LayerKind::Sliding);
    }
    // KV sharing: a sharing layer attends over the last layer of its kind before the first one.
    const int first_shared = layers - shared;
    for (int i = 0; i < layers; ++i) {
        int source = i;
        if (i >= first_shared) {
            for (int j = first_shared - 1; j >= 0; --j) {
                if (c.kinds[static_cast<std::size_t>(j)] == c.kinds[static_cast<std::size_t>(i)]) {
                    source = j;
                    break;
                }
            }
        }
        c.kv_source.push_back(source);
    }
    return c;
}

std::string nemotron_pattern() {
    // 52 blocks: Mamba2 (M), MoE (E) and attention (*), Nemotron 3 Nano's mix.
    return "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEMEME";
}

json nemotron_config() {
    return {{"architectures", {"NemotronHForCausalLM"}},
            {"model_type", "nemotron_h"},
            {"hidden_size", 2688},
            {"num_hidden_layers", static_cast<int>(nemotron_pattern().size())},
            {"hybrid_override_pattern", nemotron_pattern()},
            {"num_attention_heads", 32},
            {"num_key_value_heads", 2},
            {"head_dim", 128},
            {"mamba_num_heads", 64},
            {"mamba_head_dim", 64},
            {"ssm_state_size", 128},
            {"n_groups", 8},
            {"conv_kernel", 4},
            {"max_position_embeddings", 262144},
            {"vocab_size", 131072},
            {"n_routed_experts", 128},
            {"num_experts_per_tok", 6},
            {"moe_intermediate_size", 1856}};
}

m::nemotron_h::Config nemotron_family() {
    m::nemotron_h::Config c;
    c.hidden_size    = 2688;
    c.vocab_size     = 131072;
    c.query_heads    = 32;
    c.kv_heads       = 2;
    c.head_dim       = 128;
    c.mamba.geometry = {.heads = 64, .head_dim = 64, .groups = 8, .state = 128};
    for (const char ch : nemotron_pattern()) {
        c.blocks.push_back(ch == 'M'   ? m::nemotron_h::Block::Mamba
                           : ch == '*' ? m::nemotron_h::Block::Attention
                                       : m::nemotron_h::Block::Moe);
    }
    c.layers = static_cast<std::int32_t>(c.blocks.size());
    return c;
}

rt::PlanModelFacts facts_of(const json& config) {
    return pr::plan_facts_of_config(config, 10 * kGiB, rt::WeightBasis::FileSize).model;
}

std::vector<Subject> subjects() {
    const std::vector<KvCacheStorage> all = {
        KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
        KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value};
    const std::vector<KvCacheStorage> ring = {KvCacheStorage::BFloat16,
                                              KvCacheStorage::Fp8E4M3Row256};
    const std::vector<KvCacheStorage> bf16 = {KvCacheStorage::BFloat16};
    std::vector<Subject> out;
    {
        // The artifact's own DFlash drafter: the dry run reads its component's config.
        Subject s{.name = "qwen27b+dflash"};
        s.family              = detail::qwen3_5_state_shape(qwen27b_family(true, false), 248320);
        s.facts               = facts_of(qwen27b_config());
        s.facts.state.drafter = pr::plan_drafter_state_of_config(qwen_drafter_config(false), 5120);
        s.kv = all, s.rings = bf16, s.recurrent = true;
        s.spec = {SpeculativeBackend::None, SpeculativeBackend::Mtp, SpeculativeBackend::DFlash};
        out.push_back(s);
    }
    {
        Subject s{.name = "qwen27b+dflash2"};
        s.family              = detail::qwen3_5_state_shape(qwen27b_family(true, true), 248320);
        s.facts               = facts_of(qwen27b_config());
        s.facts.state.drafter = pr::plan_drafter_state_of_config(qwen_drafter_config(true), 5120);
        s.kv = {KvCacheStorage::Int8Group64}, s.rings = bf16, s.recurrent = true;
        s.spec = {SpeculativeBackend::DFlash2};
        out.push_back(s);
    }
    {
        Subject s{.name = "qwen27b gguf"};
        s.family = detail::qwen3_5_state_shape(qwen27b_family(false, false), 248320);
        s.facts  = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 16 * kGiB).model;
        s.kv = all, s.rings = bf16, s.recurrent = true;
        s.spec = {SpeculativeBackend::None, SpeculativeBackend::Mtp};
        out.push_back(s);
    }
    {
        Subject s{.name = "qwen35b-a3b"};
        s.family = detail::qwen3_5_state_shape(qwen35b_family(), 248320);
        s.facts  = facts_of(qwen35b_config());
        s.kv = all, s.rings = bf16, s.recurrent = true;
        s.spec = {SpeculativeBackend::None, SpeculativeBackend::Mtp};
        out.push_back(s);
    }
    {
        Subject s{.name = "llama8b"};
        s.family = m::dense::state_shape(llama8b_family(), nullptr, 0, 0, 128256);
        s.facts  = facts_of(llama8b_config());
        s.kv = ring, s.rings = bf16;
        s.spec = {SpeculativeBackend::None};
        out.push_back(s);
    }
    {
        const auto drafter = gptoss_drafter_family();
        Subject s{.name = "gpt-oss-20b+dflash"};
        s.family = m::dense::state_shape(gptoss20b_family(), &drafter, 2880 * 5, 2880 * 5, 201088);
        s.facts  = facts_of(gptoss20b_config());
        s.facts.state.drafter = pr::plan_drafter_state_of_config(gptoss_drafter_config(), 2880);
        s.kv = ring, s.rings = ring;
        s.spec = {SpeculativeBackend::None, SpeculativeBackend::DFlash};
        out.push_back(s);
    }
    {
        Subject s{.name = "gemma31b"};
        s.family = m::gemma4::state_shape(gemma_family(60, 0), 262144);
        s.facts  = facts_of(gemma_config(60, 0));
        s.kv = ring, s.rings = ring;
        s.spec = {SpeculativeBackend::None, SpeculativeBackend::Mtp};
        out.push_back(s);
    }
    {
        Subject s{.name = "gemma kv-shared"};
        s.family = m::gemma4::state_shape(gemma_family(42, 18), 262144);
        s.facts  = facts_of(gemma_config(42, 18));
        s.kv = ring, s.rings = ring;
        s.spec = {SpeculativeBackend::None};
        out.push_back(s);
    }
    {
        Subject s{.name = "nemotron30b"};
        s.family = m::nemotron_h::state_shape(nemotron_family(), 131072);
        s.facts  = facts_of(nemotron_config());
        s.kv = ring, s.rings = bf16;
        s.spec = {SpeculativeBackend::None, SpeculativeBackend::Mtp};
        out.push_back(s);
    }
    return out;
}

// ---- The start's bytes: the planner a start builds (make_sequence_planner_impl), its curve at
// the rung's pages and the plan it finalizes there.

struct StartPlan {
    std::uint64_t bytes        = 0; // the finalized plan's reservation (no workspace here)
    std::uint32_t draft_window = 0;
    std::uint32_t copy_window  = 0; // the planner's resolved ngram_draft_tokens
};

StartPlan start_plan(const m::StateShape& shape, const EngineOptions& planned,
                     std::uint32_t pages) {
    const detail::ShapeExecution model(shape);
    auto planner = detail::make_sequence_planner_impl(model, planned, 0, false);
    StartPlan out{.draft_window = planner->inputs.draft_window,
                  .copy_window  = planner->inputs.ngram_draft_tokens};
    const std::uint64_t curve = planner->curve.reservation_bytes(pages);
    const auto plan           = detail::finalize_sequence_plan_impl(std::move(planner), pages);
    check(plan->device_reservation_bytes == curve, "the start's plan is on its curve");
    check(plan->workspace.capacity == 0, "the planning-only model plans no workspace");
    out.bytes = plan->device_reservation_bytes;
    return out;
}

// The loaded --plan's prefill regions (#940): the planner hands out the regions its workspace
// plan laid out, which model_instance's dry run prints for the chosen rung.
void planner_regions(const m::StateShape& shape, const EngineOptions& planned) {
    detail::WorkspacePlan laid;
    laid.text_prefill_regions = {
        {.op = "L00.gdn.output", .offset = 0, .bytes = 4096},
        {.op = "output_head", .offset = 4096, .bytes = 512, .scratch = true}};
    const detail::ShapeExecution model(shape, laid);
    const m::qwen3_5::SequencePlanner planner(
        detail::make_sequence_planner_impl(model, planned, 0, false));
    const std::vector<ninferno::WorkspaceRegion>& got = planner.text_prefill_regions();
    check(got.size() == 2 && got[0].op == "L00.gdn.output" && got[0].bytes == 4096 &&
              !got[0].scratch && got[1].op == "output_head" && got[1].offset == 4096 &&
              got[1].bytes == 512 && got[1].scratch,
          "the planner hands out its workspace plan's prefill regions");
    check(m::qwen3_5::SequencePlanner(nullptr).text_prefill_regions().empty(),
          "an empty planner has no regions");
}

std::uint64_t start_bytes(const m::StateShape& shape, const EngineOptions& planned,
                          std::uint32_t pages) {
    return start_plan(shape, planned, pages).bytes;
}

EngineOptions options_of(std::uint32_t concurrency, SpeculativeBackend spec, KvCacheStorage kv,
                         KvCacheStorage ring, RecurrentStateStorage recurrent) {
    EngineOptions o;
    o.max_concurrency           = concurrency;
    o.kv_cache                  = kv;
    o.kv_cache_automatic        = false;
    o.sliding_kv_cache          = ring;
    o.recurrent_state           = recurrent;
    o.recurrent_state_automatic = false;
    o.use_cuda_graph            = true;
    o.speculative.backend       = spec;
    o.speculative.draft_tokens  = spec == SpeculativeBackend::None  ? 0U
                                  : spec == SpeculativeBackend::Mtp ? 3U
                                                                    : 7U;
    if (spec == SpeculativeBackend::DFlash || spec == SpeculativeBackend::DFlash2) {
        o.speculative.request_draft_tokens = {3U};
    }
    // The copy window stays the Engine's default (automatic), as a server leaves it.
    return o;
}

// #991: a start plan's kv_rows_int8 (plan_kv_rows_int8, what MemorySummary reports): the
// head-major one-byte rows (full pool or rings) of every ring decoder hold int8 codes exactly on an
// int8-codec build (ops::kGemma4RowInt8, sm_75..88), the Qwen 3.5 paged pool's never.
void test_kv_rows_int8(const std::vector<Subject>& all) {
    std::size_t planned_rows = 0;
    for (const Subject& s : all) {
        if (!s.facts.offline_bytes) { continue; }
        for (const KvCacheStorage kv : s.kv) {
            for (const KvCacheStorage ring : s.rings) {
                EngineOptions o = options_of(1, ninferno::SpeculativeBackend::None, kv, ring,
                                             RecurrentStateStorage::FP32);
                o.max_context   = 4096;
                o.prefill_chunk = 1024;
                o.context_cache.device_state_slots = 0;
                const detail::ShapeExecution model(s.family);
                auto planner     = detail::make_sequence_planner_impl(model, o, 0, false);
                const auto pages = std::max(rt::plan_context_pages(4096), 1U);
                const auto plan  = detail::finalize_sequence_plan_impl(std::move(planner), pages);
                const bool rows =
                    kv == KvCacheStorage::Fp8E4M3Row256 || ring == KvCacheStorage::Fp8E4M3Row256;
                const bool want = rows && s.family.family != m::StateFamily::Qwen35 &&
                                  ninferno::ops::kGemma4RowInt8;
                check(detail::plan_kv_rows_int8(*plan) == want,
                      s.name + " kv " + std::to_string(static_cast<int>(kv)) + " ring " +
                          std::to_string(static_cast<int>(ring)) + ": kv_rows_int8 " +
                          (want ? "false, want true" : "true, want false"));
                planned_rows += rows ? 1 : 0;
            }
        }
    }
    check(planned_rows > 0, "no one-byte-row plan checked");
}

// Which attention gives a prefill's token its bytes whatever the width of its call
// (family_attention_ignores_width): the device tests of the Ops hold what it says.
void test_attention_width() {
    using m::family_attention_ignores_width;
    using m::StateFamily;
    for (const auto storage :
         {KvCacheStorage::BFloat16, KvCacheStorage::Int8Group64, KvCacheStorage::Fp8E4M3Row256,
          KvCacheStorage::Nvfp4Group16, KvCacheStorage::Fp8KeyNvfp4Value})
        for (const int arch : {70, 75, 80, 86, 89, 120}) {
            const std::string name = std::string(kv_cache_storage_name(storage)) + " sm_" +
                                     std::to_string(arch) + ": the attention's width rule";
            check(family_attention_ignores_width(StateFamily::Qwen35, storage, arch) ==
                      (arch >= 80),
                  name + " (Qwen 3.5)");
            for (const auto family : {StateFamily::Gemma4, StateFamily::DenseDecoder})
                check(family_attention_ignores_width(family, storage, arch),
                      name + " (gemma4_attention)");
            for (const auto family :
                 {StateFamily::NemotronH, StateFamily::Inkling2, StateFamily::Qwen4})
                check(!family_attention_ignores_width(family, storage, arch), name);
        }
}

void test_shapes(const std::vector<Subject>& all) {
    for (const Subject& s : all) {
        check(s.facts.offline_bytes,
              s.name + ": the facts name the state (" + s.facts.offline_reason + ")");
        check(s.facts.state == s.family,
              s.name + ": the dry run's shape is the family's\n  dry run " +
                  shape_text(s.facts.state) + "\n  family  " + shape_text(s.family));
    }
}

void test_bytes(const std::vector<Subject>& all) {
    for (const Subject& s : all) {
        if (!s.facts.offline_bytes) { continue; }
        for (const std::uint32_t concurrency : {1U, 4U}) {
            for (const SpeculativeBackend spec : s.spec) {
                for (const KvCacheStorage kv : s.kv) {
                    for (const KvCacheStorage ring : s.rings) {
                        for (const RecurrentStateStorage recurrent :
                             s.recurrent
                                 ? std::vector<RecurrentStateStorage>{RecurrentStateStorage::FP32,
                                                                      RecurrentStateStorage::FP16}
                                 : std::vector<RecurrentStateStorage>{
                                       RecurrentStateStorage::FP32}) {
                            for (const std::uint32_t context :
                                 {1024U, 2048U, 4096U, 32768U, 131072U}) {
                                for (const std::uint32_t chunk : {1024U, 2048U}) {
                                    for (const std::uint32_t cached : {0U, 3U}) {
                                        EngineOptions o =
                                            options_of(concurrency, spec, kv, ring, recurrent);
                                        const std::uint32_t logical =
                                            rt::plan_context_pages(context);
                                        const std::uint32_t low  = std::max(logical, concurrency);
                                        const std::uint32_t high = logical * concurrency;
                                        for (const std::uint32_t pages :
                                             {low, (low + high) / 2, high}) {
                                            const rt::PlanRung rung{.max_context   = context,
                                                                    .kv_pages      = pages,
                                                                    .cached_states = cached,
                                                                    .prefill_chunk = chunk};
                                            const rt::PlanRungBytes dry = rt::plan_rung_bytes(
                                                s.facts, rung, o, concurrency, false);
                                            // A start plans the rung with these options
                                            // (planned_at).
                                            EngineOptions planned                    = o;
                                            planned.max_context                      = context;
                                            planned.prefill_chunk                    = chunk;
                                            planned.context_cache.device_state_slots = cached;
                                            const std::uint64_t start =
                                                start_bytes(s.family, planned, pages);
                                            ++compared;
                                            const std::uint64_t ours = dry.total() - dry.workspace;
                                            check(ours == start,
                                                  s.name + " C" + std::to_string(concurrency) +
                                                      " spec " +
                                                      std::to_string(static_cast<int>(spec)) +
                                                      " kv " +
                                                      std::to_string(static_cast<int>(kv)) +
                                                      " ctx " + std::to_string(context) +
                                                      " chunk " + std::to_string(chunk) +
                                                      " cached " + std::to_string(cached) +
                                                      " pages " + std::to_string(pages) +
                                                      ": dry run " + std::to_string(ours) +
                                                      " != start " + std::to_string(start));
                                            check(dry.kv != 0 && dry.fixed != 0 &&
                                                      dry.host_state_image != 0,
                                                  s.name + ": the bytes are laid out");
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// A round's frame holds the columns of the launch that verifies the most of them, whichever
// window it runs in: depth 5 of every row, with ten side drafts at one row, the copies' tree of up
// to four rows, or one row's copy alone.
void test_frame_columns() {
    for (const auto& [rows, chains, copies] : {std::tuple{1U, 16U, 64U},
                                               {2U, 16U, 64U},
                                               {3U, 18U, 64U},
                                               {4U, 24U, 64U},
                                               {8U, 48U, 64U}}) {
        for (const auto backend : {SpeculativeBackend::Mtp, SpeculativeBackend::DFlash2}) {
            for (const std::uint32_t copied : {0U, 63U}) {
                EngineOptions options;
                options.max_context                    = 8192;
                options.max_concurrency                = rows;
                options.speculative.backend            = backend;
                options.speculative.draft_tokens       = 5;
                options.speculative.ngram_draft_tokens = copied;
                options.speculative.side_drafts = {{.draft_tokens = 5, .rows = 1, .columns = 10}};
                const auto inputs                      = detail::sequence_planning_inputs(
                    options, ninferno::models::CopyRounds::Tree, 0, false, true);
                const auto plan   = detail::sequence_plan_shell(inputs, 128);
                const std::uint32_t columns = detail::frame_columns(*plan);
                check(columns == (copied == 0 ? chains : copies),
                      std::to_string(rows) + " rows, copies of " + std::to_string(copied) +
                          ": the frame holds " + std::to_string(columns) + " columns");
                for (std::size_t w = 0; w < plan->launch_windows.size(); ++w) {
                    const auto most =
                        static_cast<std::uint32_t>(std::bit_width(plan->launch_window_batches[w]));
                    check(most * (plan->launch_windows[w] + 1U) <= columns,
                          "the frame holds every window's rows");
                    for (std::uint32_t ended = 1; ended <= most; ++ended) {
                        check(std::ranges::count(detail::launched_widths(*plan, ended),
                                                 plan->launch_windows[w] + 1U) != 0,
                              "the rows of a launch that end append its width");
                    }
                }
            }
        }
    }
}

// The copy window a server's default options leave automatic (ngram_draft_tokens
// kCopyWindowAuto): a start plans MTP on a family whose rounds verify copies, and DFlash2 on one
// whose rounds verify side drafts too, with the 15-draft window and one row's copy alone of 63,
// DFlash2 on a dense decoder with the latter (a
// round's logits, replay width, drafter pages and graphs), and the dry run plans the same (the
// round-2 review's M1: it planned the depth's window alone). Under none and DFlash, and with the
// window off, no copy window.
void test_default_copy_window(const std::vector<Subject>& all) {
    std::size_t windows = 0;
    bool regions        = false; // the planner's prefill regions, checked on the first start
    for (const Subject& s : all) {
        if (!s.facts.offline_bytes) { continue; }
        for (const SpeculativeBackend spec : s.spec) {
            const char* name = spec == SpeculativeBackend::None     ? "none"
                               : spec == SpeculativeBackend::Mtp    ? "mtp"
                               : spec == SpeculativeBackend::DFlash ? "dflash"
                                                                    : "dflash2";
            for (const std::uint32_t concurrency : {1U, 4U}) {
                // ninferno-serve's options for --spec <name> (product/plan, launch_options), the
                // codecs and the depth named as the dry run normalizes them.
                EngineOptions o =
                    pr::launch_options(
                        {.max_context = 32768, .max_concurrency = concurrency, .spec = name})
                        .options;
                check(o.speculative.ngram_draft_tokens ==
                              ninferno::SpeculativeOptions::kCopyWindowAuto &&
                          o.speculative.ngram_min_match != 0,
                      "a server's default options leave the copy window automatic");
                const EngineOptions shaped = options_of(
                    concurrency, spec, s.kv.front(), s.rings.front(),
                    s.recurrent ? RecurrentStateStorage::FP16 : RecurrentStateStorage::FP32);
                o.kv_cache                         = shaped.kv_cache;
                o.kv_cache_automatic               = false;
                o.sliding_kv_cache                 = shaped.sliding_kv_cache;
                o.recurrent_state                  = shaped.recurrent_state;
                o.recurrent_state_automatic        = false;
                o.speculative.draft_tokens         = shaped.speculative.draft_tokens;
                o.speculative.request_draft_tokens = shaped.speculative.request_draft_tokens;
                EngineOptions off                  = o;
                off.speculative.ngram_draft_tokens = 0;
                // In the drafter's tree, or one row's copy alone at least.
                const ninferno::models::CopyRounds rounds =
                    detail::family_copy_rounds(s.family.family);
                const bool drafts = spec != SpeculativeBackend::None;
                const bool tree   = drafts && rounds != ninferno::models::CopyRounds::None &&
                                  (spec == SpeculativeBackend::Mtp ||
                                   detail::family_side_drafts(s.family.family));
                const bool copies =
                    tree || (drafts && rounds == ninferno::models::CopyRounds::Alone &&
                             spec != SpeculativeBackend::Mtp);
                for (const std::uint32_t cached : {0U, 2U}) {
                    const std::uint32_t logical = rt::plan_context_pages(32768);
                    const std::uint32_t low     = std::max(logical, concurrency);
                    const rt::PlanRung rung{.max_context   = 32768,
                                            .kv_pages      = low,
                                            .cached_states = cached,
                                            .prefill_chunk = 1024};
                    EngineOptions planned                      = o;
                    planned.max_context                        = 32768;
                    planned.prefill_chunk                      = 1024;
                    planned.context_cache.device_state_slots   = cached;
                    EngineOptions planned_off                  = planned;
                    planned_off.speculative.ngram_draft_tokens = 0;
                    const StartPlan start                      = start_plan(s.family, planned, low);
                    if (!regions) {
                        regions = true;
                        planner_regions(s.family,
                                        planned); // the options the start just planned with
                    }
                    const StartPlan start_off = start_plan(s.family, planned_off, low);
                    const rt::PlanRungBytes dry =
                        rt::plan_rung_bytes(s.facts, rung, o, concurrency, false);
                    const rt::PlanRungBytes dry_off =
                        rt::plan_rung_bytes(s.facts, rung, off, concurrency, false);
                    const std::string where = s.name + " --spec " + name + " C" +
                                              std::to_string(concurrency) + " cached " +
                                              std::to_string(cached);
                    ++compared;
                    check(dry.total() - dry.workspace == start.bytes,
                          where + ": default options: dry run " +
                              std::to_string(dry.total() - dry.workspace) + " != start " +
                              std::to_string(start.bytes));
                    check(dry_off.total() - dry_off.workspace == start_off.bytes,
                          where + ": copy window off: dry run " +
                              std::to_string(dry_off.total() - dry_off.workspace) + " != start " +
                              std::to_string(start_off.bytes));
                    check(start.copy_window == (copies ? 63U : 0U) && start_off.copy_window == 0,
                          where + ": the start resolves the copy window by the family's rule");
                    if (copies) {
                        ++windows;
                        check(start.draft_window == (tree ? 15U : o.speculative.draft_tokens) &&
                                  start_off.draft_window == o.speculative.draft_tokens,
                              where + ": the widest window of any batch is the tree's");
                        check(start.bytes > start_off.bytes && dry.workspace >= dry_off.workspace,
                              where + ": the copy window's bytes are planned, and its round's "
                                      "logits where they outgrow a prompt's chunk");
                    } else {
                        check(start.bytes == start_off.bytes && dry.workspace == dry_off.workspace,
                              where + ": no copy window where no round verifies copies");
                    }
                    // An explicit copy window deeper than the draft (validate_program_options
                    // requires one): the start and the dry run plan the same bytes, and the axes'
                    // round stays the draft window + 1 on both sides (plan_round_tokens), so a
                    // start's consistency check with the dry run's axes holds.
                    EngineOptions explicit_window                   = o;
                    explicit_window.speculative.ngram_draft_tokens  = 8;
                    EngineOptions planned_explicit                  = planned;
                    planned_explicit.speculative.ngram_draft_tokens = 8;
                    const StartPlan start_explicit = start_plan(s.family, planned_explicit, low);
                    const rt::PlanRungBytes dry_explicit =
                        rt::plan_rung_bytes(s.facts, rung, explicit_window, concurrency, false);
                    check(dry_explicit.total() - dry_explicit.workspace == start_explicit.bytes,
                          where + ": explicit copy window 8: dry run " +
                              std::to_string(dry_explicit.total() - dry_explicit.workspace) +
                              " != start " + std::to_string(start_explicit.bytes));
                    check(!copies || start_explicit.copy_window == 8U,
                          where + ": an explicit copy window is the start's");
                    const rt::PlanAxes axes = rt::plan_axes(planned_explicit, 262144, false, 0, 0);
                    check(axes.round_tokens ==
                                  rt::plan_round_tokens(planned_explicit.speculative) &&
                              axes.round_tokens ==
                                  std::max(planned_explicit.speculative.draft_tokens,
                                           planned_explicit.speculative.request_draft_tokens.empty()
                                               ? 0U
                                               : planned_explicit.speculative.request_draft_tokens
                                                     .front()) +
                                      1U,
                          where + ": the axes' round is the draft window + 1 with a copy window");
                }
            }
        }
    }
    check(windows != 0, "copy windows compared");
    // The review's row: Qwen3.8-27B UD-IQ3_XXS on the RTX 5070 Ti, --spec mtp at depth 3 with a
    // server's default options, the copy window planned (now) and not (the dry run before M1).
    rt::PlanDeviceFacts device;
    device.name               = "RTX 5070 Ti";
    device.total_bytes        = rt::plan_board_total_bytes(16);
    device.compute_capability = 120;
    rt::PlanModelFacts facts  = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0).model;
    facts.weight_bytes        = static_cast<std::uint64_t>(10.20 * kGiB);
    facts.mtp_bytes           = static_cast<std::uint64_t>(0.33 * kGiB);
    for (const auto& [concurrency, free_gib] :
         std::vector<std::tuple<std::uint32_t, double>>{{1, 5.21}, {4, 5.17}}) {
        device.free_bytes = facts.weight_bytes + static_cast<std::uint64_t>(free_gib * kGiB);
        EngineOptions now =
            pr::launch_options({.max_context = 0, .max_concurrency = concurrency, .spec = "mtp"})
                .options;
        now.speculative.draft_tokens          = 3;
        EngineOptions before                  = now;
        before.speculative.ngram_draft_tokens = 0;
        const rt::DryRunPlan plan_now         = rt::dry_run_plan(facts, device, now);
        const rt::DryRunPlan plan_before      = rt::dry_run_plan(facts, device, before);
        check(plan_now.planned && plan_before.planned, "the 27B MTP rows plan");
        if (!plan_now.planned || !plan_before.planned || plan_now.ladder.empty()) { continue; }
        // The ladder's first rung under both, and the rung each chooses.
        const rt::DryRunRung& top_now    = plan_now.ladder.front();
        const rt::DryRunRung& top_before = plan_before.ladder.front();
        std::cout << "5070 Ti 27B IQ3 --spec mtp C" << concurrency << " (" << free_gib
                  << " GiB free), rung 1 (" << top_before.rung.max_context << "/"
                  << top_before.rung.kv_pages << " -> " << top_now.rung.max_context << "/"
                  << top_now.rung.kv_pages << " tokens/pages): total " << top_before.bytes.total()
                  << " -> " << top_now.bytes.total() << " ("
                  << static_cast<long long>(top_now.bytes.total()) -
                         static_cast<long long>(top_before.bytes.total())
                  << ": kv " << top_before.bytes.kv << " -> " << top_now.bytes.kv << ", fixed "
                  << top_before.bytes.fixed << " -> " << top_now.bytes.fixed << ", graphs "
                  << top_before.bytes.graphs << " -> " << top_now.bytes.graphs << ", workspace "
                  << top_before.bytes.workspace << " -> " << top_now.bytes.workspace << "); chosen "
                  << (plan_before.fits ? std::to_string(plan_before.chosen()->rung.max_context)
                                       : std::string("none"))
                  << " -> "
                  << (plan_now.fits ? std::to_string(plan_now.chosen()->rung.max_context)
                                    : std::string("none"))
                  << " tokens\n";
        check(top_now.rung.max_context != top_before.rung.max_context ||
                  top_now.bytes.total() > top_before.bytes.total(),
              "the copy window costs the 27B MTP rung bytes");
    }
    check(regions, "the planner's prefill regions were checked on a start");
}

// An artifact's proposal head (proposal/*) is on the Device only while it drafts: under MTP or
// DFlash (which draft with it) or when asked for; plain and DFlash2 plans leave it off (Codex on
// #170: the default head counted for every plan, a false 484 MB on the 9B).
void test_proposal_bytes_only_when_drafting() {
    rt::PlanDeviceFacts device;
    device.name               = "RTX 5070 Ti";
    device.total_bytes        = rt::plan_board_total_bytes(16);
    device.compute_capability = 120;
    device.free_bytes         = device.total_bytes;
    rt::PlanModelFacts facts  = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0).model;
    facts.weight_bytes        = static_cast<std::uint64_t>(10.20 * kGiB);
    facts.proposal_bytes      = static_cast<std::uint64_t>(0.45 * kGiB);
    facts.proposal_serves_mtp    = true;
    facts.proposal_serves_dflash = true;
    const auto weights = [&](SpeculativeBackend backend, ProposalHead head) {
        EngineOptions options;
        options.speculative.backend       = backend;
        options.speculative.draft_tokens  = backend == SpeculativeBackend::None ? 0 : 3;
        options.speculative.proposal_head = head;
        return rt::dry_run_plan(facts, device, options).weight_bytes;
    };
    const std::uint64_t without = facts.weight_bytes - facts.proposal_bytes;
    check(weights(SpeculativeBackend::None, ProposalHead::Full) == without, "plain: no head");
    check(weights(SpeculativeBackend::Mtp, ProposalHead::Full) == facts.weight_bytes,
          "MTP: the head");
    check(weights(SpeculativeBackend::DFlash2, ProposalHead::Full) == without, "DFlash2: no head");
    check(weights(SpeculativeBackend::DFlash, ProposalHead::Full) == facts.weight_bytes,
          "DFlash: the head");
    check(weights(SpeculativeBackend::DFlash2, ProposalHead::Optimized) == facts.weight_bytes,
          "an asked-for head");
    // Each drafter loads its own leading rows of it (qwen3_5 bind_proposal).
    facts.proposal_mtp_bytes = facts.proposal_bytes / 2;
    check(weights(SpeculativeBackend::Mtp, ProposalHead::Full) ==
              without + facts.proposal_mtp_bytes,
          "MTP: its rows of the head");
    check(weights(SpeculativeBackend::DFlash, ProposalHead::Full) == facts.weight_bytes,
          "DFlash: all of them");
    check(weights(SpeculativeBackend::None, ProposalHead::Full) == without, "plain: none");
    // A head that does not serve MTP (revision 6's DFlash-only head) stays off an MTP plan.
    facts.proposal_serves_mtp = false;
    check(weights(SpeculativeBackend::Mtp, ProposalHead::Full) == without,
          "MTP: no head that does not serve it");
}

// The plan reads the quantizations' heads only where the converter would add the default proposal
// head (Codex on #170: not for every Qwen table): a declared DFlash companion, a speculation that
// may draft with DFlash.
void test_default_proposal_possible() {
    pr::PlannedTarget nine{.repo = "unsloth/Qwen3.5-9B-GGUF",
                           .facts = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0),
                           .gguf  = true};
    nine.facts.shape.hidden_size       = 4096;
    nine.facts.shape.num_hidden_layers = 32;
    nine.facts.shape.vocab_size        = 248320;
    nine.facts.shape.base_models       = {"Qwen/Qwen3.5-9B"};
    pr::SpeculationAsk automatic;
    check(pr::default_proposal_possible(nine, automatic), "9B, --spec auto: the companion's head");
    pr::SpeculationAsk none{.automatic = false};
    check(!pr::default_proposal_possible(nine, none), "--spec none: no head to price");
    pr::SpeculationAsk mtp{.automatic = false};
    mtp.given.backend = SpeculativeBackend::Mtp;
    nine.facts.shape.builtin_mtp = false;
    check(!pr::default_proposal_possible(nine, mtp), "--spec mtp without MTP layers: no head");
    nine.facts.shape.builtin_mtp = true;
    check(pr::default_proposal_possible(nine, mtp), "--spec mtp with MTP layers: the head");
    pr::SpeculationAsk dflash{.automatic = false};
    dflash.given.backend = SpeculativeBackend::DFlash;
    check(pr::default_proposal_possible(nine, dflash), "--spec dflash: the head");
    pr::PlannedTarget other = nine;
    other.facts.shape.base_models       = {};
    other.facts.shape.hidden_size       = 1234;
    other.repo                          = "someone/unknown-qwen";
    other.facts.shape.builtin_mtp       = false;
    check(!pr::default_proposal_possible(other, automatic), "no companion declared: none");
    pr::PlannedTarget llama = nine;
    llama.facts.model.model_type = "dense_decoder";
    check(!pr::default_proposal_possible(llama, automatic), "not Qwen 3.5: none");
}

// The default proposal head a Qwen conversion with a DFlash companion adds, per quantization:
// each row's own head where its header was read, else the parsed one's as it is (Codex on #170:
// GGUF quantizations often share one Q6_K output.weight while their layers differ).
void test_proposal_bytes_per_quant() {
    // unsloth/Qwen3.5-9B-MTP-GGUF Q4_K_M's tensor table: its text layers 4,283,598,848 bytes,
    // output.weight (Q6_K) 834,355,200, output_norm 16,384 (the 5,117,970,432 the converter's
    // verify reads), token_embd.weight 572,129,280 (never a verify's); the MTP layer apart below.
    pr::PlanSourceFacts q4 = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0);
    q4.model.weight_bytes    = 5117970432ULL + 572129280ULL;
    q4.model.embedding_bytes = 572129280;
    q4.model.head_bytes    = 834355200;
    q4.model.vocab         = 248320;
    q4.model.hidden        = 4096;
    q4.model.mtp_bytes     = 0;
    q4.shape.builtin_mtp   = false; // no MTP layers (the MTP case below has them)
    pr::DryRunInputs inputs;
    inputs.proposal_planned = true;
    inputs.proposal_drafter = {1372703744.0};
    // Q5_K_M: larger layers, the same Q6_K head (its header read).
    pr::PlanSourceFacts q5 = q4;
    q5.model.weight_bytes  = 6033000000 + 572129280ULL;
    pr::QuantListing row_q4{.quant = "Q4_K_M", .format = "gguf", .bytes = q4.model.weight_bytes};
    pr::QuantListing row_q5{.quant = "Q5_K_M", .format = "gguf", .bytes = q5.model.weight_bytes};
    row_q4.head_bytes = 834355200;
    row_q5.head_bytes = 834355200;
    const std::uint64_t at_q4 = pr::proposal_bytes_at(q4, pr::inputs_for(inputs, row_q4));
    const std::uint64_t at_q5 = pr::proposal_bytes_at(q5, pr::inputs_for(inputs, row_q5));
    check(at_q4 == 163840ULL * 2176 + 163840ULL * 4,
          "Q4_K_M: 163,840 rows of its Q6_K head, in Q4");
    check(at_q5 % (2176 + 4) == 0 && at_q5 / (2176 + 4) >= 163840,
          "Q5_K_M: rows of the same head (a smaller share: no fewer rows)");
    // A row whose header was not read: the parsed head as it is, not scaled by the weights.
    pr::QuantListing unread{.quant = "Q8_0", .format = "gguf", .bytes = 2 * q4.model.weight_bytes};
    pr::PlanSourceFacts q8 = q4;
    q8.model.weight_bytes  = unread.bytes;
    const std::uint64_t at_q8 = pr::proposal_bytes_at(q8, pr::inputs_for(inputs, unread));
    check(at_q8 % (2176 + 4) == 0, "an unread row's rows are the parsed head's, 2,176 bytes each");
    pr::DryRunInputs none = inputs;
    none.proposal_drafter = {};
    check(pr::proposal_bytes_at(q4, none) == 0, "no companion and no MTP layers: no head");
    // MTP layers alone: the rows MTP 3 asks for (73,728 on the 9B).
    pr::PlanSourceFacts mtp = q4;
    mtp.model.mtp_bytes     = 167757824; // blk.32, the MTP layer (it shares the head)
    mtp.model.weight_bytes  = 5857857536; // the whole table
    mtp.shape.builtin_mtp   = true;
    check(pr::proposal_bytes_at(mtp, none) == 73728ULL * 2176 + 73728ULL * 4,
          "MTP layers alone: 73,728 rows and ids");
    // The plan loads it under MTP and leaves it off plain decode (review on the MTP branch: it
    // went into the attached drafters' bytes, which built-in MTP never takes).
    pr::DryRunInputs at   = none;
    at.device.total_bytes = rt::plan_board_total_bytes(12);
    at.device.free_bytes  = at.device.total_bytes;
    const auto weights    = [&](SpeculativeBackend backend, bool planned) {
        pr::DryRunInputs ask              = at;
        ask.proposal_planned                 = planned;
        ask.options.speculative.backend      = backend;
        ask.options.speculative.draft_tokens = backend == SpeculativeBackend::None ? 0 : 3;
        ask.ask.automatic                    = false;
        ask.ask.given                        = ask.options.speculative;
        return pr::plan_model(mtp, ask).plan.weight_bytes;
    };
    check(weights(SpeculativeBackend::Mtp, true) - weights(SpeculativeBackend::Mtp, false) ==
              73728ULL * 2176 + 73728ULL * 4,
          "an MTP plan loads the head");
    check(weights(SpeculativeBackend::None, true) == weights(SpeculativeBackend::None, false),
          "a plain plan not");
    // The run sizes the restricted head under the drafters it serves (Codex on #192: a
    // pre-conversion MTP plan sized the full head's logits), never with a separate drafter.
    {
        rt::PlanModelFacts held     = mtp.model;
        held.proposal_bytes         = 73728ULL * 2180;
        held.proposal_serves_mtp    = true;
        held.proposal_serves_dflash = false;
        ninferno::SpeculativeOptions s;
        s.backend = SpeculativeBackend::Mtp;
        check(pr::planned_proposal_head(held, s) == ProposalHead::Optimized, "MTP: the head");
        s.backend = SpeculativeBackend::DFlash;
        check(pr::planned_proposal_head(held, s) == ProposalHead::Full, "DFlash it does not serve");
        s.backend = SpeculativeBackend::DFlash2;
        check(pr::planned_proposal_head(held, s) == ProposalHead::Full, "nor DFlash2");
        held.proposal_serves_dflash2 = true;
        check(pr::planned_proposal_head(held, s) == ProposalHead::Optimized,
              "DFlash2 it serves: the head");
        s.backend = SpeculativeBackend::Mtp;
        s.drafter = "/models/drafter.ninferno";
        check(pr::planned_proposal_head(held, s) == ProposalHead::Full, "a separate drafter: full");
        held.proposal_bytes = 0;
        s.drafter.clear();
        check(pr::planned_proposal_head(held, s) == ProposalHead::Full, "no head: full");
    }
    // A quantization whose subject has no MTP layers: none of their rows.
    pr::SpeculationSubject plain;
    plain.components = {"text"};
    pr::DryRunInputs of_plain = none;
    of_plain.subject          = &plain;
    check(pr::proposal_bytes_at(mtp, of_plain) == 0, "a subject without MTP: no MTP rows");
    // A checkpoint keeping its MTP layer inside the shards (no mtp_bytes): one layer's share.
    pr::PlanSourceFacts shards = mtp;
    shards.model.mtp_bytes     = 0;
    check(pr::proposal_bytes_at(shards, none) != 0, "MTP inside the shards: rows still planned");
    // A MoE MTP layer reads its routed experts as one row routes them (Codex on #192): priced as
    // the dense layer of that read, as the converter's default_proposal prices it.
    pr::PlanSourceFacts moe = mtp;
    moe.model.params               = 35e9;
    moe.shape.experts              = 256;
    moe.shape.experts_per_token    = 8;
    moe.shape.routed_expert_params = 32e9;
    moe.model.mtp_bytes            = 4 * mtp.model.mtp_bytes;
    ninferno::spec::PassFacts routed;
    routed.experts      = 256;
    routed.experts_used = 8;
    const double share  = 32e9 / 35e9;
    // As proposal_at computes it: the dense part, then the routed part at one row's share.
    routed.expert_bytes = static_cast<double>(moe.model.mtp_bytes) * share;
    routed.bytes        = static_cast<double>(moe.model.mtp_bytes) - routed.expert_bytes;
    const double read = routed.bytes + routed.expert_bytes * ninferno::spec::moe_read_fraction(routed, 1);
    // The layers' stored bytes out of the target's pass, the routed read the pass's price; the
    // target's verify as the converter prices it: its stored layers and head without the MTP
    // layers and the embedding, its routed experts at the verified rows' share (Codex on #199).
    ninferno::spec::PassFacts verify;
    const double stored = static_cast<double>(moe.model.weight_bytes) -
                          static_cast<double>(moe.model.mtp_bytes) -
                          static_cast<double>(moe.model.embedding_bytes);
    verify.expert_bytes = stored * share;
    verify.bytes        = stored - verify.expert_bytes;
    verify.experts      = 256;
    verify.experts_used = 8;
    const auto priced   = ninferno::convert::planned_proposal(
        static_cast<double>(moe.model.head_bytes), static_cast<double>(moe.model.weight_bytes),
        static_cast<double>(moe.model.mtp_bytes), {}, moe.model.vocab, moe.model.hidden, true, read,
        &verify);
    pr::PlanSourceFacts dense_all  = moe;
    dense_all.shape.experts        = 0;
    check(pr::proposal_bytes_at(moe, none) == priced.bytes &&
              pr::proposal_bytes_at(moe, none) != pr::proposal_bytes_at(dense_all, none),
          "MoE MTP: priced at its routed read, its stored bytes out of the target");
    // The routed banks as the table stores them where it counts them, not their parameter share
    // (Codex on #199: a mixed-quant model): a different verify read, different rows.
    pr::PlanSourceFacts stored_banks = moe;
    stored_banks.model.routed_expert_bytes =
        static_cast<std::uint64_t>(0.5 * (static_cast<double>(moe.model.weight_bytes) -
                                          static_cast<double>(moe.model.mtp_bytes) -
                                          static_cast<double>(moe.model.embedding_bytes)));
    stored_banks.model.mtp_routed_expert_bytes = moe.model.mtp_bytes / 2;
    check(pr::proposal_bytes_at(stored_banks, none) != pr::proposal_bytes_at(moe, none),
          "MoE: the stored routed banks price the passes");
    // Another row with its own tensor table (Codex on #202): its own banks and token table, not
    // the parsed row's scaled by the file's total (a mixed quantization stores them at other
    // widths).
    {
        pr::QuantRow row;
        row.listing.format = "gguf";
        row.weight_bytes   = moe.model.weight_bytes / 2;
        row.basis          = rt::WeightBasis::GgufTensors;
        row.mtp_bytes      = moe.model.mtp_bytes / 2;
        row.listing.table  = pr::GgufTensorTable{
             .tensor_bytes            = row.weight_bytes,
             .mtp_bytes               = *row.mtp_bytes,
             .routed_expert_bytes     = row.weight_bytes / 3,
             .mtp_routed_expert_bytes = *row.mtp_bytes / 3,
             .token_table_bytes       = 123456789};
        const auto own = pr::row_facts(moe, row);
        check(own.model.routed_expert_bytes == row.weight_bytes / 3 &&
                  own.model.mtp_routed_expert_bytes == *row.mtp_bytes / 3 &&
                  own.model.token_table_bytes == 123456789 &&
                  moe.model.embedding_bytes != 0 && own.model.embedding_bytes == 123456789,
              "a row's own table gives its routed banks and token table (untied: its embedding)");
        pr::PlanSourceFacts tied_shape = moe;
        tied_shape.model.embedding_bytes = 0;
        tied_shape.shape.tied_embeddings = true;
        check(pr::row_facts(tied_shape, row).model.embedding_bytes == 0,
              "a tied model's row reads its token table as the head: no embedding");
        pr::QuantRow scaled = row;
        scaled.listing.table->routed_expert_bytes.reset();
        check(pr::row_facts(moe, scaled).model.routed_expert_bytes ==
                  pr::with_weights(moe, row.weight_bytes, row.basis).model.routed_expert_bytes,
              "a table without banks keeps the scaled ones");
        // Linears' formats: a row's own table's, never the shape's (another file's).
        pr::PlanSourceFacts named = moe;
        named.model.linears = {{1024, 2048, 1, false, false, rt::LinearRole::FfnDown, "ggml_q3_k"}};
        check(pr::row_facts(named, row).model.linears.front().format.empty(),
              "a row without its own formats keeps the label's");
        pr::QuantRow own_formats = row;
        own_formats.listing.table->linears = {{1024, 2048, 1, false, false, rt::LinearRole::FfnDown, "ggml_q6_k"}};
        check(pr::row_facts(named, own_formats).model.linears.front().format == "ggml_q6_k",
              "a row's own table gives its linears' formats");
        // The routed layers by kind (#616 step 7, Codex on #764): a row's own table's, never the
        // shape's, even at the shape's very bytes; a row without its table has none.
        pr::PlanSourceFacts kinds = moe;
        rt::PlanExpertLayers q4;
        q4.gate_up_format = q4.down_format = "ggml_q4_k";
        q4.layers                          = 40;
        kinds.model.expert_layers          = {q4};
        rt::PlanExpertLayers mx            = q4;
        mx.gate_up_format = mx.down_format = "mxfp4";
        pr::QuantRow same_bytes;
        same_bytes.listing.format = "gguf";
        same_bytes.weight_bytes   = kinds.model.weight_bytes;
        same_bytes.basis          = rt::WeightBasis::GgufTensors;
        check(pr::row_facts(kinds, same_bytes).model.expert_layers.empty(),
              "a row of the shape's bytes without its table: no routed layers of the shape's");
        same_bytes.listing.table =
            pr::GgufTensorTable{.tensor_bytes = same_bytes.weight_bytes, .expert_layers = {mx}};
        const auto own_kinds = pr::row_facts(kinds, same_bytes).model.expert_layers;
        check(own_kinds.size() == 1 && own_kinds[0].gate_up_format == "mxfp4",
              "a row of the shape's bytes with its table: its own routed layers");
        pr::QuantRow read                 = row;
        read.listing.table->expert_layers = {mx};
        const auto read_kinds             = pr::row_facts(kinds, read).model.expert_layers;
        check(read_kinds.size() == 1 && read_kinds[0].gate_up_format == "mxfp4",
              "a row whose header was read: its own routed layers");
        // The table a head read gives carries them.
        pr::PlanSourceFacts parsed = kinds;
        parsed.model.weight_basis  = rt::WeightBasis::GgufTensors;
        const auto table           = pr::gguf_tensor_table(parsed);
        check(table && table->expert_layers.size() == 1 &&
                  table->expert_layers[0].gate_up_format == "ggml_q4_k",
              "a head read's table keeps its routed layers");
        // The banks' prefill route likewise (#775): the row's own table's, never the shape's at
        // equal bytes; a row without its table has none (Unknown: the MoE rows price the whole).
        pr::PlanSourceFacts routed          = kinds;
        routed.model.expert_prefill         = rt::ExpertPrefill::Int8;
        routed.model.expert_prefill_int8    = rt::ExpertPrefill::Int8;
        routed.model.expert_prefill_assumed = false;
        pr::QuantRow bare                   = same_bytes;
        bare.listing.table.reset();
        const auto bare_facts = pr::row_facts(routed, bare).model;
        check(bare_facts.expert_prefill == rt::ExpertPrefill::Unknown &&
                  bare_facts.expert_prefill_int8 == rt::ExpertPrefill::Unknown &&
                  !bare_facts.expert_prefill_assumed,
              "a row of the shape's bytes without its table: no prefill route of the shape's");
        pr::QuantRow own_route                          = same_bytes;
        own_route.listing.table->expert_prefill         = rt::ExpertPrefill::A16;
        own_route.listing.table->expert_prefill_int8    = rt::ExpertPrefill::Mxfp4;
        own_route.listing.table->expert_prefill_assumed = true;
        const auto own_facts                            = pr::row_facts(routed, own_route).model;
        check(own_facts.expert_prefill == rt::ExpertPrefill::A16 &&
                  own_facts.expert_prefill_int8 == rt::ExpertPrefill::Mxfp4 &&
                  own_facts.expert_prefill_assumed,
              "a row of the shape's bytes with its table: its own prefill, int8 and assumed");
        // An assumed shape does not mark a row whose own banks are read (the flag is the row's).
        pr::PlanSourceFacts assumed_shape          = routed;
        assumed_shape.model.expert_prefill_assumed = true;
        pr::QuantRow known                         = same_bytes;
        known.listing.table->expert_prefill        = rt::ExpertPrefill::Int8;
        known.listing.table->expert_prefill_int8   = rt::ExpertPrefill::Int8;
        check(!pr::row_facts(assumed_shape, known).model.expert_prefill_assumed,
              "a row's own known banks: not assumed for the shape's");
        // A head read's table carries the three; a split part's head (its file size stands)
        // carries its banks' route alone, with no tensor bytes; one with no route gives none.
        pr::PlanSourceFacts read_route          = routed;
        read_route.model.weight_basis           = rt::WeightBasis::GgufTensors;
        read_route.model.expert_prefill_assumed = true;
        const auto read_table                   = pr::gguf_tensor_table(read_route);
        check(read_table && read_table->expert_prefill == rt::ExpertPrefill::Int8 &&
                  read_table->expert_prefill_int8 == rt::ExpertPrefill::Int8 &&
                  read_table->expert_prefill_assumed,
              "a head read's table keeps its prefill route");
        pr::PlanSourceFacts part    = routed;
        part.model.weight_basis     = rt::WeightBasis::FileSize;
        part.model.gguf_data_offset = 4096;
        part.model.expert_prefill   = rt::ExpertPrefill::Mxfp4;
        const auto part_table       = pr::gguf_tensor_table(part);
        check(part_table && part_table->tensor_bytes == 0 && part_table->expert_layers.empty() &&
                  part_table->expert_prefill == rt::ExpertPrefill::Mxfp4 &&
                  part_table->expert_prefill_int8 == rt::ExpertPrefill::Int8,
              "a split part's head: no tensor bytes, its banks' prefill route");
        pr::QuantRow part_row;
        part_row.listing.format = "gguf";
        part_row.listing.table  = part_table;
        part_row.weight_bytes   = part.model.weight_bytes;
        part_row.basis          = rt::WeightBasis::FileSize;
        check(pr::row_facts(routed, part_row).model.expert_prefill == rt::ExpertPrefill::Mxfp4,
              "a split row: its own part's prefill route");
        // Read off the first part's banks alone (a later part may hold another format): assumed.
        check(!part.model.expert_prefill_assumed && part_table->expert_prefill_assumed &&
                  pr::row_facts(routed, part_row).model.expert_prefill_assumed,
              "a split row's prefill route is an assumed one (Transferred)");
        pr::PlanSourceFacts dense_part  = part;
        dense_part.model.expert_prefill = dense_part.model.expert_prefill_int8 =
            rt::ExpertPrefill::Unknown;
        dense_part.shape.weight_formats.clear();
        dense_part.shape.layer_formats.clear();
        dense_part.shape.rest_layer_formats.clear();
        check(!pr::gguf_tensor_table(dense_part),
              "a split part with no prefill route and no formats: no table");
        // The weight formats likewise (#811): the row's own table's, never the shape's at equal
        // bytes; a row without its table has none (its label names them).
        pr::PlanSourceFacts formatted      = routed;
        formatted.shape.weight_formats     = {"bf16", "ggml_q8_0", "mxfp4"};
        formatted.shape.layer_formats      = {"bf16", "ggml_q8_0", "mxfp4"};
        formatted.shape.rest_layer_formats = {"bf16", "ggml_q8_0"};
        pr::QuantRow unread_row            = same_bytes;
        unread_row.listing.table.reset();
        const auto unread_shape = pr::row_facts(formatted, unread_row).shape;
        check(unread_shape.weight_formats.empty() && unread_shape.layer_formats.empty() &&
                  unread_shape.rest_layer_formats.empty(),
              "a row of the shape's bytes without its table: no formats of the shape's");
        pr::QuantRow formats_row                      = same_bytes;
        formats_row.listing.table->weight_formats     = {"bf16", "ggml_q4_k", "ggml_q6_k"};
        formats_row.listing.table->layer_formats      = {"ggml_q4_k", "ggml_q6_k"};
        formats_row.listing.table->rest_layer_formats = {"ggml_q6_k"};
        const auto own_shape                          = pr::row_facts(formatted, formats_row).shape;
        check(own_shape.weight_formats ==
                      std::vector<std::string>{"bf16", "ggml_q4_k", "ggml_q6_k"} &&
                  own_shape.layer_formats == std::vector<std::string>{"ggml_q4_k", "ggml_q6_k"} &&
                  own_shape.rest_layer_formats == std::vector<std::string>{"ggml_q6_k"},
              "a row of the shape's bytes with its table: its own three format lists");
        // A head read's table carries them; a split part's head the formats of the tensors it
        // lists (a sample of its file's), with or without a prefill route.
        pr::PlanSourceFacts read_formats = formatted;
        read_formats.model.weight_basis  = rt::WeightBasis::GgufTensors;
        const auto formats_table         = pr::gguf_tensor_table(read_formats);
        check(formats_table && formats_table->weight_formats == formatted.shape.weight_formats &&
                  formats_table->layer_formats == formatted.shape.layer_formats &&
                  formats_table->rest_layer_formats == formatted.shape.rest_layer_formats,
              "a head read's table keeps its three format lists");
        pr::PlanSourceFacts formats_part = part;
        formats_part.shape               = formatted.shape;
        const auto formats_part_table    = pr::gguf_tensor_table(formats_part);
        check(formats_part_table && formats_part_table->tensor_bytes == 0 &&
                  formats_part_table->weight_formats == formatted.shape.weight_formats &&
                  formats_part_table->rest_layer_formats == formatted.shape.rest_layer_formats,
              "a split part's head: the formats of its tensors");
        pr::PlanSourceFacts dense_formats = dense_part;
        dense_formats.shape               = formatted.shape;
        const auto dense_table            = pr::gguf_tensor_table(dense_formats);
        check(dense_table && dense_table->tensor_bytes == 0 &&
                  dense_table->expert_prefill == rt::ExpertPrefill::Unknown &&
                  !dense_table->expert_prefill_assumed &&
                  dense_table->layer_formats == formatted.shape.layer_formats,
              "a dense split part: a table of its formats alone, no route, not assumed");
        // The facts' own assumed mark (ExpertRoutes::assumed()) survives a part with no route
        // (#835).
        pr::PlanSourceFacts marked_formats          = dense_formats;
        marked_formats.model.expert_prefill_assumed = true;
        const auto marked_table                     = pr::gguf_tensor_table(marked_formats);
        check(marked_table && marked_table->expert_prefill == rt::ExpertPrefill::Unknown &&
                  marked_table->expert_prefill_assumed,
              "a split part with no route keeps the facts' assumed mark");
        pr::QuantRow marked_row  = part_row;
        marked_row.listing.table = marked_table;
        check(pr::row_facts(routed, marked_row).model.expert_prefill_assumed,
              "a split row with no route: the mark reaches its facts (Transferred)");
        pr::QuantRow dense_row  = part_row;
        dense_row.listing.table = dense_table;
        check(pr::row_facts(routed, dense_row).shape.layer_formats == formatted.shape.layer_formats,
              "a split row: its own part's formats");
        // The banks' and head's formats likewise (#834): the workspace plan sizes the MoE layer
        // and the head by them, so a row reads its own table's, never the parsed file's at equal
        // bytes; without its table, none (the formula stands).
        pr::PlanSourceFacts banked       = formatted;
        banked.model.expert_up_formats   = {"mxfp4"};
        banked.model.expert_down_formats = {"mxfp4"};
        banked.model.head_format         = "bf16";
        const auto unread_banks          = pr::row_facts(banked, unread_row).model;
        check(
            unread_banks.expert_up_formats.empty() && unread_banks.expert_down_formats.empty() &&
                unread_banks.head_format.empty(),
            "a row of the shape's bytes without its table: no bank or head formats of the shape's");
        pr::QuantRow banks_row                       = same_bytes;
        banks_row.listing.table->expert_up_formats   = {"ggml_q4_k"};
        banks_row.listing.table->expert_down_formats = {"ggml_q6_k"};
        banks_row.listing.table->head_format         = "ggml_q6_k";
        const auto own_banks                         = pr::row_facts(banked, banks_row).model;
        check(own_banks.expert_up_formats == std::vector<std::string>{"ggml_q4_k"} &&
                  own_banks.expert_down_formats == std::vector<std::string>{"ggml_q6_k"} &&
                  own_banks.head_format == "ggml_q6_k",
              "a row of the shape's bytes with its table: its own bank and head formats");
        pr::PlanSourceFacts read_banks = banked;
        read_banks.model.weight_basis  = rt::WeightBasis::GgufTensors;
        const auto banks_table         = pr::gguf_tensor_table(read_banks);
        check(banks_table && banks_table->expert_up_formats == banked.model.expert_up_formats &&
                  banks_table->expert_down_formats == banked.model.expert_down_formats &&
                  banks_table->head_format == "bf16",
              "a head read's table keeps its bank and head formats");
        pr::PlanSourceFacts banks_part       = formats_part;
        banks_part.model.expert_up_formats   = banked.model.expert_up_formats;
        banks_part.model.expert_down_formats = banked.model.expert_down_formats;
        const auto banks_part_table          = pr::gguf_tensor_table(banks_part);
        check(banks_part_table && banks_part_table->tensor_bytes == 0 &&
                  banks_part_table->expert_up_formats.empty() &&
                  banks_part_table->expert_down_formats.empty() &&
                  banks_part_table->head_format.empty(),
              "a split part's head: no bank or head formats (a sample of the banks sizes short)");
    }
    // The 9B's verify as the converter reads it (the embedding out): the rows its conversions
    // log (163,840 with DFlash, 73,728 for MTP alone), from the whole tensor table.
    check(pr::proposal_bytes_at(mtp, none) == 73728ULL * 2180, "the 9B's MTP rows from its table");
    // Without the embedding's bytes known (a checkpoint's facts), the vocabulary's rows at the
    // weights' bytes per parameter come out of the verify too: a MoE target reads less a round.
    pr::PlanSourceFacts moe_unknown = moe;
    moe_unknown.model.embedding_bytes = 0;
    check(pr::proposal_bytes_at(moe_unknown, none) != 0, "the embedding estimated: rows planned");
}

// What the planner adds over the approximate estimate's KV pages: the MTP layer's pool, the
// replay records, a DFlash drafter's pool and ring (the review's M2: all of them were missing).
void test_what_the_estimate_missed() {
    rt::PlanModelFacts facts = facts_of(qwen27b_config());
    facts.state.drafter      = pr::plan_drafter_state_of_config(qwen_drafter_config(false), 5120);
    const rt::PlanRung rung{
        .max_context = 32768, .kv_pages = 512, .cached_states = 1, .prefill_chunk = 1024};
    const auto bytes = [&](SpeculativeBackend spec) {
        return rt::plan_rung_bytes(facts, rung,
                                   options_of(1, spec, KvCacheStorage::Int8Group64,
                                              KvCacheStorage::BFloat16,
                                              RecurrentStateStorage::FP16),
                                   1, false);
    };
    const rt::PlanRungBytes plain = bytes(SpeculativeBackend::None);
    const rt::PlanRungBytes mtp   = bytes(SpeculativeBackend::Mtp);
    const rt::PlanRungBytes flash = bytes(SpeculativeBackend::DFlash);
    check(mtp.kv > plain.kv, "the MTP layer's KV pool is counted");
    check(mtp.fixed > plain.fixed, "MTP's GDN replay records are counted");
    check(flash.kv > plain.kv && flash.rings > plain.rings,
          "the DFlash drafter's paged KV and its ring per StateImage slot are counted");
    // The plain rung: the estimate and the planner, side by side (the start's is the planner's).
    rt::PlanModelFacts approximate = facts;
    approximate.offline_bytes      = false;
    const EngineOptions o = options_of(1, SpeculativeBackend::None, KvCacheStorage::Int8Group64,
                                       KvCacheStorage::BFloat16, RecurrentStateStorage::FP16);
    const rt::PlanRungBytes estimate = rt::plan_rung_estimate(approximate, rung, o, 1);
    std::cout << "qwen27b 32K x1 plain: estimate " << estimate.total() << " (kv " << estimate.kv
              << " states " << estimate.states << " graphs " << estimate.graphs << " fixed "
              << estimate.fixed << "), planner " << plain.total() << " (kv " << plain.kv
              << " states " << plain.states << " graphs " << plain.graphs << " fixed "
              << plain.fixed << ")\n";
}

// The dry run's ladder over the planner's bytes: a fit when there is room, approximate and why
// without the state, refused with the family's words for a codec it does not lay out.
void test_dry_run_basis() {
    rt::PlanDeviceFacts device;
    device.name               = "RTX 5070 Ti";
    device.total_bytes        = rt::plan_board_total_bytes(16);
    device.compute_capability = 120;
    // The review's rows (docs/reference/serving.md, the 21.10 stand logs): Qwen3.8-27B UD-IQ3_XXS,
    // 10.20 GiB of weights, 5.21 GiB free after them at C=1 (5.17 at C=4); the start's ladder
    // served 142,912 tokens at C=1 and 131,072 at C=4.
    rt::PlanModelFacts facts = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0).model;
    facts.weight_bytes       = static_cast<std::uint64_t>(10.20 * kGiB);
    for (const auto& [concurrency, free_gib, start] :
         std::vector<std::tuple<std::uint32_t, double, std::uint32_t>>{{1, 5.21, 142912},
                                                                       {4, 5.17, 131072}}) {
        device.free_bytes = facts.weight_bytes + static_cast<std::uint64_t>(free_gib * kGiB);
        const EngineOptions o =
            pr::launch_options({.max_context = 0, .max_concurrency = concurrency, .spec = "none"})
                .options;
        const rt::DryRunPlan plan = rt::dry_run_plan(facts, device, o);
        check(plan.planned && plan.fits && plan.estimate_basis == "family_planner",
              "a GGUF's facts plan with the family planner");
        rt::PlanModelFacts approximate = facts;
        approximate.offline_bytes      = false;
        approximate.offline_reason     = "test";
        const rt::DryRunPlan old       = rt::dry_run_plan(approximate, device, o);
        check(old.estimate_basis == "approximate" && old.estimate_reason == "test",
              "facts without the state are approximate, with the reason");
        if (!plan.fits || !old.fits) { continue; }
        const rt::DryRunRung& r = *plan.chosen();
        std::cout << "5070 Ti 27B IQ3 C" << concurrency << " (" << free_gib
                  << " GiB free): " << r.rung.max_context << " tokens, rung " << plan.rung + 1
                  << " (kv " << r.bytes.kv << " states " << r.bytes.states << " fixed "
                  << r.bytes.fixed << " graphs " << r.bytes.graphs << " workspace "
                  << r.bytes.workspace << "); approximate " << old.chosen()->rung.max_context
                  << ", rung " << old.rung + 1 << "; the start " << start << '\n';
    }
    // The MTP layers are uploaded under MTP only (the 21.10 5070 Ti 32K x 4 row: a plain start
    // read 9.84 GiB of weights against the GGUF's 10.17, the NextN block left in the file).
    facts.mtp_bytes   = static_cast<std::uint64_t>(0.33 * kGiB);
    device.free_bytes = 15 * kGiB;
    EngineOptions plain_o =
        pr::launch_options({.max_context = 32768, .max_concurrency = 4, .spec = "none"}).options;
    EngineOptions mtp_o             = plain_o;
    mtp_o.speculative.backend       = SpeculativeBackend::Mtp;
    mtp_o.speculative.draft_tokens  = 3;
    const rt::DryRunPlan plain_plan = rt::dry_run_plan(facts, device, plain_o);
    const rt::DryRunPlan mtp_plan   = rt::dry_run_plan(facts, device, mtp_o);
    check(plain_plan.weight_bytes + facts.mtp_bytes == mtp_plan.weight_bytes &&
              mtp_plan.weight_bytes == facts.weight_bytes,
          "the MTP layers' weights only under MTP");
    // The C=4 rows of the 21.10 stand runs (the start's free memory, MTP at depth 3 as an
    // example of what --spec auto serves): what the planner now counts beside the KV.
    for (const auto& [name, total_gib, weights_gib, free_gib] :
         std::vector<std::tuple<std::string, double, double, double>>{
             {"5070 Ti 27B IQ3 auto c4", 16, 10.17, 5.27},
             {"A100 27B Q4_K_XL auto c4", 40, 16.34, 22.95}}) {
        device.total_bytes = rt::plan_board_total_bytes(total_gib);
        facts.weight_bytes = static_cast<std::uint64_t>(weights_gib * kGiB);
        device.free_bytes  = facts.weight_bytes + static_cast<std::uint64_t>(free_gib * kGiB);
        EngineOptions o =
            pr::launch_options({.max_context = 0, .max_concurrency = 4, .spec = "none"}).options;
        o.speculative.backend          = SpeculativeBackend::Mtp;
        o.speculative.draft_tokens     = 3;
        const rt::DryRunPlan now       = rt::dry_run_plan(facts, device, o);
        rt::PlanModelFacts approximate = facts;
        approximate.offline_bytes      = false;
        const rt::DryRunPlan old       = rt::dry_run_plan(approximate, device, o);
        if (now.fits && old.fits) {
            std::cout << name << " MTP3: planner rung " << now.rung + 1 << " kv "
                      << now.chosen()->rung.kv_pages * 64ULL << " tokens; approximate rung "
                      << old.rung + 1 << " kv " << old.chosen()->rung.kv_pages * 64ULL << '\n';
        }
    }
    device.total_bytes = rt::plan_board_total_bytes(16);
    device.free_bytes.reset();
    rt::PlanModelFacts gemma = facts_of(gemma_config(60, 0));
    gemma.weight_bytes       = 10 * kGiB;
    EngineOptions o;
    o.kv_cache                   = KvCacheStorage::Nvfp4Group16;
    o.kv_cache_automatic         = false;
    device.total_bytes           = rt::plan_board_total_bytes(32);
    const rt::DryRunPlan refused = rt::dry_run_plan(gemma, device, o);
    check(!refused.planned && refused.reason.find("BF16 or FP8") != std::string::npos,
          "a codec the family does not lay out is refused with its words");
    // DFlash without the drafter's shape: approximate.
    rt::PlanModelFacts qwen      = facts_of(qwen27b_config());
    qwen.weight_bytes            = 15 * kGiB;
    o                            = EngineOptions{};
    o.speculative.backend        = SpeculativeBackend::DFlash;
    o.speculative.draft_tokens   = 7;
    const rt::DryRunPlan unknown = rt::dry_run_plan(qwen, device, o);
    check(unknown.estimate_basis == "approximate", "a DFlash plan without its drafter's shape");
}

// The advice is the start's: the asked concurrency only when an axis was pinned, then each lower
// one that fits longer, until one fits the ceiling.
// A forced --host-table placement is the one the dry run plans (the engine loads it so); Auto
// places the table on the host, however much room the Device has.
void test_dry_run_forced_host_table() {
    rt::PlanDeviceFacts device;
    device.name               = "RTX 5070 Ti";
    device.total_bytes        = rt::plan_board_total_bytes(16);
    device.compute_capability = 120;
    rt::PlanModelFacts facts  = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0).model;
    facts.weight_bytes        = static_cast<std::uint64_t>(10.20 * kGiB);
    facts.host_table_bytes    = static_cast<std::uint64_t>(1.0 * kGiB);
    device.free_bytes         = facts.weight_bytes + static_cast<std::uint64_t>(5.0 * kGiB);
    EngineOptions o =
        pr::launch_options({.max_context = 0, .max_concurrency = 1, .spec = "none"}).options;
    check(rt::dry_run_plan(facts, device, o).host_table_placement == "host",
          "auto places the table on the host even with room to spare on the Device");
    o.host_table = HostTablePlacement::Host;
    check(rt::dry_run_plan(facts, device, o).host_table_placement == "host",
          "a forced host table is planned on the host");
    device.free_bytes = facts.weight_bytes + static_cast<std::uint64_t>(0.3 * kGiB);
    o.host_table      = HostTablePlacement::Device;
    check(rt::dry_run_plan(facts, device, o).host_table_placement == "device",
          "a forced device table is planned on the Device even where auto would not");
    o.host_table = HostTablePlacement::Auto;
    check(rt::dry_run_plan(facts, device, o).host_table_placement == "host",
          "auto places the table on the host when the Device is short");
}

// A host that cannot pin the table now (#1373): Auto reads it from the disk (a few MiB of staged
// rows on the Device); a forced host table is refused, a forced disk one plans so whatever the RAM;
// an unread limit or one that holds the table plans it on the host as before.
void test_dry_run_host_ram_short() {
    rt::PlanDeviceFacts device;
    device.name               = "RTX 5070 Ti";
    device.total_bytes        = rt::plan_board_total_bytes(16);
    device.compute_capability = 120;
    rt::PlanModelFacts facts  = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0).model;
    facts.weight_bytes        = static_cast<std::uint64_t>(10.20 * kGiB);
    facts.host_table_bytes    = static_cast<std::uint64_t>(1.0 * kGiB);
    device.free_bytes         = facts.weight_bytes + static_cast<std::uint64_t>(0.3 * kGiB);
    EngineOptions o =
        pr::launch_options({.max_context = 0, .max_concurrency = 1, .spec = "none"}).options;
    // Unread, and a limit that holds the table: on the host, as before.
    const rt::DryRunPlan unread = rt::dry_run_plan(facts, device, o);
    check(unread.host_table_placement == "host" && !unread.host_ram_short,
          "an unread limit plans the host table as before");
    device.host_pin_limit      = static_cast<std::uint64_t>(2.0 * kGiB);
    const rt::DryRunPlan roomy = rt::dry_run_plan(facts, device, o);
    check(roomy.host_table_placement == "host" && !roomy.host_ram_short &&
              roomy.host_pin_limit == device.host_pin_limit,
          "a limit that holds the table: on the host");
    // Short: from the disk, as the host would hold it, plus the staged rows.
    device.host_pin_limit           = static_cast<std::uint64_t>(0.5 * kGiB);
    const rt::DryRunPlan short_auto = rt::dry_run_plan(facts, device, o);
    check(short_auto.host_table_placement == "disk" && !short_auto.host_ram_short &&
              short_auto.fits && short_auto.host_table_bytes == facts.host_table_bytes,
          "auto reads the table from the disk when the host cannot pin it, its bytes named");
    check(short_auto.weight_bytes == roomy.weight_bytes + rt::kDiskTableStagingBytes,
          "the disk placement holds the staged rows on the Device");
    o.host_table                  = HostTablePlacement::Disk;
    device.host_pin_limit         = static_cast<std::uint64_t>(2.0 * kGiB);
    const rt::DryRunPlan disk_ask = rt::dry_run_plan(facts, device, o);
    check(disk_ask.host_table_placement == "disk" && disk_ask.fits,
          "a forced disk table plans on the disk whatever the RAM");
    device.host_pin_limit         = static_cast<std::uint64_t>(0.5 * kGiB);
    o.host_table                  = HostTablePlacement::Host;
    const rt::DryRunPlan forced   = rt::dry_run_plan(facts, device, o);
    const pr::PlanReasonCode code = pr::plan_reason_code(forced);
    check(!forced.fits && forced.chosen() == nullptr && forced.refused_code == "host_ram_short" &&
              forced.reason.find("--host-table disk") != std::string::npos,
          "a forced host table the host cannot pin is refused");
    check(forced.fits_instead.empty(), "the refusal advises no host-placed concurrency");
    check(code.code == "host_ram_short" &&
              code.params.value("host_bytes", std::uint64_t{0}) == facts.host_table_bytes &&
              code.params.value("pin_limit_bytes", std::uint64_t{0}) == *device.host_pin_limit,
          "the refusal's code carries the table and the limit");
}

// Expert offload on a host that cannot pin every routed expert (#1574): the layers whose banks it
// can pin, in order, after the pinned host table and a bounce of the largest bank; the rest stay
// in the file. An unread limit or one that holds them all pins every layer.
void test_dry_run_expert_file_layers() {
    rt::PlanDeviceFacts device;
    device.name                   = "RTX 2080 Ti";
    device.total_bytes            = rt::plan_board_total_bytes(11);
    device.compute_capability     = 75;
    rt::PlanModelFacts facts      = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0).model;
    facts.weight_bytes            = static_cast<std::uint64_t>(14.0 * kGiB);
    facts.routed_expert_bytes     = static_cast<std::uint64_t>(10.0 * kGiB);
    facts.expert_layers           = {rt::PlanExpertLayers{}};
    facts.expert_layers[0].layers = 40;
    facts.expert_layers[0].bytes  = facts.routed_expert_bytes;
    device.free_bytes             = static_cast<std::uint64_t>(10.0 * kGiB);
    EngineOptions o =
        pr::launch_options({.max_context = 0, .max_concurrency = 1, .spec = "none"}).options;
    o.expert_offload   = ExpertOffload::Fixed;
    o.expert_cache_mib = 2048;
    const auto unread  = rt::dry_run_plan(facts, device, o);
    check(unread.expert_bank_layers == 40 && unread.expert_file_layers == 0 &&
              unread.expert_pinned_bytes == facts.routed_expert_bytes,
          "an unread pin limit pins every routed layer");
    device.host_pin_limit = static_cast<std::uint64_t>(12.0 * kGiB);
    check(rt::dry_run_plan(facts, device, o).expert_file_layers == 0,
          "a limit that holds every bank pins them all");
    // 5 GiB: a bounce of one layer's bank (256 MiB), then 19 of the 40 layers (4.75 GiB).
    device.host_pin_limit = static_cast<std::uint64_t>(5.0 * kGiB);
    const auto short_ram  = rt::dry_run_plan(facts, device, o);
    check(short_ram.expert_file_layers == 21 &&
              short_ram.expert_pinned_bytes == 19 * (facts.routed_expert_bytes / 40) &&
              short_ram.expert_fetch_bounce_bytes == facts.routed_expert_bytes / 40,
          "a short host pins the layers it can after the bounce; the rest stay in the file");
    // Layer order, not kinds (codex on #1586): banks of 1, 10, 1, 1, 10, 1 GiB under a 22 GiB
    // limit and a 10 GiB bounce pin the prefix 1 + 10 + 1 the loader pins; kinds expanded small
    // first would have counted four layers of 4 GiB.
    {
        auto mixed               = facts;
        mixed.routed_layer_bytes = {1, 10, 1, 1, 10, 1};
        for (auto& b : mixed.routed_layer_bytes) { b = static_cast<std::uint64_t>(b * kGiB); }
        mixed.routed_expert_bytes = static_cast<std::uint64_t>(24.0 * kGiB);
        auto d                    = device;
        d.host_pin_limit          = static_cast<std::uint64_t>(22.0 * kGiB);
        const auto plan           = rt::dry_run_plan(mixed, d, o);
        check(plan.expert_bank_layers == 6 && plan.expert_file_layers == 3 &&
                  plan.expert_pinned_bytes == static_cast<std::uint64_t>(12.0 * kGiB),
              "the pinned prefix in layer order");
    }
    // NVFP4 experts that share a tile of scales: a GiB of scales laid out anew is pinned beside the
    // banks, unless the cache holds every expert.
    {
        auto shared            = facts;
        shared.own_scale_bytes = static_cast<std::uint64_t>(1.0 * kGiB);
        auto d                 = device;
        d.host_pin_limit       = static_cast<std::uint64_t>(12.0 * kGiB);
        const auto roomy       = rt::dry_run_plan(shared, d, o);
        check(roomy.expert_file_layers == 0 &&
                  roomy.expert_pinned_bytes == static_cast<std::uint64_t>(11.0 * kGiB),
              "the scales laid out anew are counted beside the banks");
        d.host_pin_limit = static_cast<std::uint64_t>(10.5 * kGiB);
        check(rt::dry_run_plan(shared, d, o).expert_file_layers > 0 &&
                  rt::dry_run_plan(facts, d, o).expert_file_layers == 0,
              "a host that pins the banks alone does not hold them too");
        auto whole             = o;
        whole.expert_cache_mib = 10 * 1024;
        check(rt::dry_run_plan(shared, d, whole).expert_file_layers == 0,
              "a cache of every expert lays out none");
    }
    o.expert_offload = ExpertOffload::Off;
    check(rt::dry_run_plan(facts, device, o).expert_bank_layers == 0,
          "without offload no bank is placed on the host");
    // A host table stays on the disk where the host cannot pin it or the start asks for it: the
    // rule a start's drafters are resolved by (spec::GpuKey::block_drafters), the plan's own.
    facts.host_table_bytes = static_cast<std::uint64_t>(6.0 * kGiB);
    facts.weight_bytes += facts.host_table_bytes;
    for (const double limit : {5.0, 7.0}) {
        device.host_pin_limit = static_cast<std::uint64_t>(limit * kGiB);
        for (const auto asked :
             {HostTablePlacement::Auto, HostTablePlacement::Host, HostTablePlacement::Disk}) {
            o.host_table    = asked;
            const bool disk = asked == HostTablePlacement::Disk ||
                              (asked == HostTablePlacement::Auto && limit < 6);
            check(rt::host_table_on_disk(facts, device, asked) == disk &&
                      (rt::dry_run_plan(facts, device, o).host_table_placement == "disk") == disk,
                  "a host table's place at a limit of " + std::to_string(limit) + " GiB");
        }
    }
    facts.host_table_bytes = 0;
    check(!rt::host_table_on_disk(facts, device, HostTablePlacement::Disk),
          "a model without a host table has none on the disk");
}

// 18 GiB of experts in 40 layers beside 2 GiB of other weights, on a 16 GB board.
std::pair<rt::PlanModelFacts, rt::PlanDeviceFacts> experts_past_the_board() {
    rt::PlanDeviceFacts device;
    device.name                   = "RTX 5070 Ti";
    device.total_bytes            = rt::plan_board_total_bytes(16);
    device.compute_capability     = 120;
    device.free_bytes             = static_cast<std::uint64_t>(15.4 * kGiB);
    rt::PlanModelFacts facts      = pr::plan_facts_of_gguf_metadata(qwen27b_gguf(), 0).model;
    facts.weight_bytes            = static_cast<std::uint64_t>(20.0 * kGiB);
    facts.routed_expert_bytes     = static_cast<std::uint64_t>(18.0 * kGiB);
    facts.expert_layers           = {rt::PlanExpertLayers{}};
    facts.expert_layers[0].layers = 40;
    facts.expert_layers[0].bytes  = facts.routed_expert_bytes;
    return {facts, device};
}

// An automatic cache of experts leaves the pool a full request a lane: with one for four, the pool
// rule dropped a drafter whose tokens cost the cache next to nothing.
void test_dry_run_expert_cache_leaves_lanes() {
    const auto [facts, device]    = experts_past_the_board();
    std::uint32_t before          = 0;
    for (const std::uint32_t lanes : {4U, 1U}) {
        EngineOptions o =
            pr::launch_options({.max_context = 16384, .max_concurrency = lanes, .spec = "none"})
                .options;
        o.expert_offload = ExpertOffload::Auto;
        const auto plan  = rt::dry_run_plan(facts, device, o);
        check(plan.fits && plan.expert_cache_mib && *plan.expert_cache_mib > 1024 &&
                  plan.ladder[plan.rung].rung.kv_pages * 64 >= lanes * 16384,
              std::to_string(lanes) + " lanes: a pool of a full request each beside the cache");
        check(plan.expert_cache_mib.value_or(0) > before, "fewer lanes leave the cache more");
        before = plan.expert_cache_mib.value_or(0);
    }
}

// A board with room for every expert holds them all, to the last byte of a MiB begun, and no
// staging; where the CPU takes misses or the host cannot pin the banks the staging stays.
void test_dry_run_expert_cache_holds_all() {
    auto [facts, device] = experts_past_the_board();
    device.free_bytes    = static_cast<std::uint64_t>(23.4 * kGiB);
    device.total_bytes   = rt::plan_board_total_bytes(24);
    facts.routed_expert_bytes += 40;
    facts.weight_bytes += 40;
    facts.expert_layers[0].bytes = facts.routed_expert_bytes;
    EngineOptions o =
        pr::launch_options({.max_context = 16384, .max_concurrency = 1, .spec = "none"}).options;
    o.expert_offload = ExpertOffload::Auto;
    const auto whole = rt::dry_run_plan(facts, device, o);
    check(whole.fits && whole.expert_cache_mib == 18U * 1024 + 1 &&
              whole.weight_bytes == facts.weight_bytes,
          "every expert held: the plan of the model without an offload");
    o.expert_cpu          = true;
    const auto cpu        = rt::dry_run_plan(facts, device, o);
    o.expert_cpu          = false;
    device.host_pin_limit = static_cast<std::uint64_t>(6.0 * kGiB);
    const auto in_file    = rt::dry_run_plan(facts, device, o);
    check(cpu.weight_bytes > facts.weight_bytes && in_file.weight_bytes > facts.weight_bytes,
          "a cache whose misses go elsewhere keeps its staging");
}

// A wider prompt call under the expert offload: beside a cache of a given size it is taken only
// where the context, the pool and the cached states stay.
void test_dry_run_expert_width() {
    const auto [facts, device] = experts_past_the_board();
    const auto plan_at = [&](std::uint32_t chunk, ExpertOffload offload, std::uint32_t mib) {
        EngineOptions o =
            pr::launch_options({.max_context = 32768, .max_concurrency = 1, .spec = "none"})
                .options;
        o.prefill_chunk           = chunk;
        o.prefill_chunk_automatic = true;
        o.expert_offload          = offload;
        o.expert_cache_mib        = mib;
        return rt::dry_run_plan(facts, device, o);
    };
    const auto own           = plan_at(4096, ExpertOffload::Auto, 0);
    const std::uint32_t full = *own.expert_cache_mib;
    const auto roomy         = plan_at(4096, ExpertOffload::Fixed, full / 2);
    check(rt::plan_width_holds(roomy, 4096, roomy) && !rt::plan_width_holds(roomy, 8192, roomy) &&
              rt::plan_width_holds(plan_at(8192, ExpertOffload::Fixed, full / 2), 8192, roomy),
          "beside half the cache a wider call finds its workspace");
    const auto tight = plan_at(4096, ExpertOffload::Fixed, full + 256);
    check(!rt::plan_width_holds(plan_at(32768, ExpertOffload::Fixed, full + 256), 32768, tight),
          "a cache that fills the card leaves none for the widest");
}

void test_fits_instead() {
    // Contexts each concurrency fits: 1 -> 64K, 2 -> 32K, 3 -> 32K, 4 -> 8K.
    const rt::PlanLongestContextFn longest = [](std::uint32_t c,
                                                bool) -> std::optional<std::uint32_t> {
        switch (c) {
        case 1:
            return 65536U;
        case 2:
        case 3:
            return 32768U;
        case 4:
            return 8192U;
        }
        return std::nullopt;
    };
    const rt::PlanFitsInstead automatic = rt::plan_fits_instead(4, 131072, false, false, longest);
    check(automatic.fits.size() == 2 && automatic.fits[0].max_concurrency == 3 &&
              automatic.fits[1].max_concurrency == 1 && !automatic.narrowed,
          "automatic: the lower concurrencies that fit longer");
    const rt::PlanFitsInstead pinned = rt::plan_fits_instead(4, 131072, true, false, longest);
    check(pinned.fits.size() == 3 && pinned.fits[0].max_concurrency == 4 &&
              pinned.fits[1].max_concurrency == 3 && pinned.fits[2].max_concurrency == 1,
          "pinned: the asked concurrency first");
    const rt::PlanFitsInstead ceiling = rt::plan_fits_instead(4, 32768, false, false, longest);
    check(ceiling.fits.size() == 1 && ceiling.fits[0].max_concurrency == 3,
          "stops at the first that fits the ceiling");
    const rt::PlanLongestContextFn chunked = [](std::uint32_t c,
                                                bool kept) -> std::optional<std::uint32_t> {
        if (kept) { return std::nullopt; }
        return c == 1 ? std::optional<std::uint32_t>(4096U) : std::nullopt;
    };
    const rt::PlanFitsInstead narrowed = rt::plan_fits_instead(2, 131072, false, true, chunked);
    check(narrowed.narrowed && narrowed.fits.size() == 1, "an explicit chunk narrowed");
}

} // namespace

// #564: gpt-oss's drafter (eight full layers, YaRN scaled from 4096 of 131072) is planned as the
// runtime runs it (speculation::parse_dflash_config, test_dflash_config): every layer a sliding
// one over a ring of 4096, as published (rope_scaling), as converted (rope with the length) and
// as converted before the converter recorded it (rope with YaRN's attention factor alone).
void test_gptoss_drafter_rings() {
    json layers = json::array();
    for (int i = 0; i < 8; ++i) { layers.push_back("full_attention"); }
    const auto drafter = [&](const char* key, const json& rope) {
        json c = {{"architectures", {"DFlashDraftModel"}},
                  {"model_type", "dflash"},
                  {"num_hidden_layers", 8},
                  {"num_attention_heads", 64},
                  {"num_key_value_heads", 8},
                  {"head_dim", 64},
                  {"max_position_embeddings", 131072},
                  {"layer_types", layers},
                  {"dflash_config",
                   {{"target_layer_ids", {1, 6, 11, 16, 21}}, {"mask_token_id", 200000}}}};
        c[key] = rope;
        return pr::plan_drafter_state_of_config(c, 2880);
    };
    const double scaling = 0.1 * std::log(32.0) + 1.0;
    for (const auto& [key, rope] : std::vector<std::pair<const char*, json>>{
             {"rope_scaling",
              {{"rope_type", "yarn"},
               {"factor", 32.0},
               {"original_max_position_embeddings", 4096}}},
             {"rope",
              {{"rope_type", "yarn"},
               {"attention_scaling", scaling},
               {"original_max_position_embeddings", 4096}}},
             {"rope", {{"rope_type", "yarn"}, {"attention_scaling", scaling}}},
             {"rope_scaling", {{"rope_type", "yarn"}, {"factor", 32.0}}}}) {
        const auto state = drafter(key, rope);
        check(state && state->local_layers == 8 && state->full_layers == 0 && state->window == 4096,
              std::string("gpt-oss drafter rings from ") + key + " " + rope.dump());
    }
    const auto paged = drafter(
        "rope_scaling",
        {{"rope_type", "yarn"}, {"factor", 32.0}, {"original_max_position_embeddings", 3000}});
    check(paged && paged->local_layers == 0 && paged->full_layers == 8 && paged->window == 0,
          "a window no ring holds stays paged");
    // transformers-5 rope_parameters wins over a legacy rope_scaling, as the converter reads them:
    // flat or keyed by layer type, an unscaled rope there keeps the layers paged.
    const json yarn_4096 = {
        {"rope_type", "yarn"}, {"factor", 32.0}, {"original_max_position_embeddings", 4096}};
    const json plain = {{"rope_type", "default"}, {"rope_theta", 150000.0}};
    for (const json& parameters : {plain, json{{"full_attention", plain}}}) {
        json both = {{"rope_scaling", yarn_4096}, {"rope_parameters", parameters}};
        json c    = {{"architectures", {"DFlashDraftModel"}},
                     {"model_type", "dflash"},
                     {"num_hidden_layers", 8},
                     {"num_attention_heads", 64},
                     {"num_key_value_heads", 8},
                     {"head_dim", 64},
                     {"max_position_embeddings", 131072},
                     {"layer_types", layers},
                     {"dflash_config",
                      {{"target_layer_ids", {1, 6, 11, 16, 21}}, {"mask_token_id", 200000}}}};
        c.update(both);
        const auto state = pr::plan_drafter_state_of_config(c, 2880);
        check(state && state->local_layers == 0 && state->full_layers == 8,
              "rope_parameters over rope_scaling: " + parameters.dump());
    }
    // An attention factor of its own (not YaRN's default) tells no length: paged.
    for (const json& own :
         {json{{"rope_type", "yarn"}, {"factor", 32.0}, {"attention_factor", 1.2}},
          json{
              {"rope_type", "yarn"}, {"factor", 32.0}, {"mscale", 1.0}, {"mscale_all_dim", 1.0}}}) {
        const auto state = drafter("rope_scaling", own);
        check(state && state->local_layers == 0 && state->full_layers == 8,
              "an overridden YaRN attention factor stays paged: " + own.dump());
    }
    // Unset as the converter reads it (0, false, null), or set to YaRN's own default: the
    // converter writes the default scaling, the runtime tells 4096 from it, a ring.
    for (const json& as_default :
         {json{{"rope_type", "yarn"}, {"factor", 32.0}, {"attention_factor", 0}},
          json{{"rope_type", "yarn"}, {"factor", 32.0}, {"mscale", 1.0}, {"mscale_all_dim", 0}},
          json{{"rope_type", "yarn"}, {"factor", 32.0}, {"attention_factor", nullptr}},
          json{{"rope_type", "yarn"}, {"factor", 32.0}, {"attention_factor", scaling}}}) {
        const auto state = drafter("rope_scaling", as_default);
        check(state && state->local_layers == 8 && state->window == 4096,
              "a default YaRN attention factor rings: " + as_default.dump());
    }
    // Another rope with the same length bounds nothing (the converter records it for YaRN only);
    // the legacy key `type` names YaRN as rope_type does.
    const auto llama3 = drafter("rope_scaling", json{{"rope_type", "llama3"},
                                                     {"factor", 32.0},
                                                     {"original_max_position_embeddings", 4096}});
    check(llama3 && llama3->local_layers == 0 && llama3->full_layers == 8,
          "a llama3 rope with an original length stays paged");
    const auto legacy = drafter(
        "rope_scaling",
        json{{"type", "yarn"}, {"factor", 32.0}, {"original_max_position_embeddings", 4096}});
    check(legacy && legacy->local_layers == 8 && legacy->window == 4096,
          "a YaRN rope named by the legacy type rings");
    // The length beside rope_scaling (Phi-3's place), which the converter copies into the rope.
    {
        json c            = {{"architectures", {"DFlashDraftModel"}},
                             {"model_type", "dflash"},
                             {"num_hidden_layers", 8},
                             {"num_attention_heads", 64},
                             {"num_key_value_heads", 8},
                             {"head_dim", 64},
                             {"max_position_embeddings", 131072},
                             {"original_max_position_embeddings", 4096},
                             {"layer_types", layers},
                             {"rope_scaling", {{"type", "yarn"}, {"attention_factor", 1.2}}},
                             {"dflash_config",
                              {{"target_layer_ids", {1, 6, 11, 16, 21}}, {"mask_token_id", 200000}}}};
        const auto beside = pr::plan_drafter_state_of_config(c, 2880);
        check(beside && beside->local_layers == 8 && beside->window == 4096,
              "a YaRN length beside rope_scaling rings");
    }
    // rope_parameters alone (transformers 5, no rope_scaling): the DFlash converter resolves the
    // YaRN rope it names (#588), keyed by layer type or flat, and the drafter rings; a default
    // one stays unscaled, paged. With rope_scaling given, rope_parameters is still the rope.
    json flat_yarn          = yarn_4096;
    flat_yarn["rope_theta"] = 150000.0;
    for (const json& parameters : {json{{"full_attention", yarn_4096}}, flat_yarn}) {
        const auto alone = drafter("rope_parameters", parameters);
        check(alone && alone->local_layers == 8 && alone->window == 4096,
              "a YaRN rope in rope_parameters alone rings: " + parameters.dump());
    }
    const auto plain_alone = drafter("rope_parameters", plain);
    check(plain_alone && plain_alone->local_layers == 0 && plain_alone->full_layers == 8,
          "a default rope in rope_parameters alone stays paged");
    {
        const auto rope = ninferno::convert::dflash_rope(
            ninferno::convert::OJson{{"max_position_embeddings", 131072},
                                     {"rope_theta", 150000.0},
                                     {"rope_parameters",
                                      {{"rope_type", "yarn"},
                                       {"rope_theta", 150000.0},
                                       {"factor", 32.0},
                                       {"original_max_position_embeddings", 4096}}}},
            64, "drafter");
        check(rope && rope->value("rope_type", std::string()) == "yarn" &&
                  rope->value("original_max_position_embeddings", 0) == 4096,
              "the converter resolves a YaRN rope_parameters without rope_scaling");
    }
    {
        json c           = {{"architectures", {"DFlashDraftModel"}},
                            {"model_type", "dflash"},
                            {"num_hidden_layers", 8},
                            {"num_attention_heads", 64},
                            {"num_key_value_heads", 8},
                            {"head_dim", 64},
                            {"max_position_embeddings", 131072},
                            {"layer_types", layers},
                            {"rope_scaling", {{"rope_type", "default"}}},
                            {"rope_parameters", {{"full_attention", yarn_4096}}},
                            {"dflash_config",
                             {{"target_layer_ids", {1, 6, 11, 16, 21}}, {"mask_token_id", 200000}}}};
        const auto keyed = pr::plan_drafter_state_of_config(c, 2880);
        check(keyed && keyed->local_layers == 8 && keyed->window == 4096,
              "gpt-oss drafter rings from rope_parameters keyed by layer type");
    }
}

// The approximate estimate's rings at a context narrower than an MTP copy round (codex on #1283):
// the layout sizes a ring for window + its widest call - 1, the call never narrower than the
// draft window + 1 with the automatic copy window resolved (15 drafts: 16 columns), while the
// chunk is only 16 columns here. The estimate must not count fewer ring bytes than the planner.
void test_estimate_rings_copy_round(const std::vector<Subject>& all) {
    int checked = 0;
    for (const Subject& s : all) {
        if (!s.facts.offline_bytes || s.facts.window == 0 || s.facts.sliding_layers == 0) {
            continue;
        }
        if (std::find(s.spec.begin(), s.spec.end(), SpeculativeBackend::Mtp) == s.spec.end()) {
            continue;
        }
        EngineOptions o =
            pr::launch_options({.max_context = 32768, .max_concurrency = 1, .spec = "mtp"}).options;
        const EngineOptions shaped =
            options_of(1, SpeculativeBackend::Mtp, s.kv.front(), s.rings.front(),
                       s.recurrent ? RecurrentStateStorage::FP16 : RecurrentStateStorage::FP32);
        o.kv_cache                  = shaped.kv_cache;
        o.kv_cache_automatic        = false;
        o.sliding_kv_cache          = shaped.sliding_kv_cache;
        o.recurrent_state           = shaped.recurrent_state;
        o.recurrent_state_automatic = false;
        o.speculative.draft_tokens  = 3;
        o.max_context               = 16;
        o.prefill_chunk             = 16;
        const rt::PlanRung rung{.max_context   = 16,
                                .kv_pages      = rt::plan_context_pages(16),
                                .cached_states = 0,
                                .prefill_chunk = 16};
        rt::PlanModelFacts approximate   = s.facts;
        approximate.offline_bytes        = false;
        const rt::PlanRungBytes planner  = rt::plan_rung_bytes(s.facts, rung, o, 1, false);
        const rt::PlanRungBytes estimate = rt::plan_rung_estimate(approximate, rung, o, 1);
        check(estimate.rings >= planner.rings,
              s.name + ": the estimate's rings at a 16-token context under MTP (" +
                  std::to_string(estimate.rings) + ") cover the planner's (" +
                  std::to_string(planner.rings) + ")");
        ++checked;
    }
    check(checked > 0, "a sliding-window family with MTP was checked");
}

// The launch windows of a start fit its decode frame, for every family, with the copy window off
// and on: a Program lays each of them out in it as it starts (ProgramImpl). The copy window is the
// widest of all, so its frame hid one whose steps were as few as its columns: Gemma 4 did not start
// with
// --ngram-draft-tokens 0 once its chains drafted deeper than their launches verify (#2275).
void test_windows_fit_the_frame(const std::vector<Subject>& all) {
    std::size_t deeper = 0; // windows whose chains draft deeper than they verify, copies off
    for (const Subject& s : all) {
        for (const SpeculativeBackend spec : s.spec) {
            if (spec == SpeculativeBackend::None) { continue; }
            for (const std::uint32_t concurrency : {1U, 2U, 4U, 8U}) {
                for (const std::uint32_t copied :
                     {0U, ninferno::SpeculativeOptions::kCopyWindowAuto}) {
                    EngineOptions o = options_of(concurrency, spec, s.kv.front(), s.rings.front(),
                                                 s.recurrent ? RecurrentStateStorage::FP16
                                                             : RecurrentStateStorage::FP32);
                    o.max_context   = 4096;
                    o.prefill_chunk = 1024;
                    o.context_cache.device_state_slots = 0;
                    o.speculative.ngram_draft_tokens   = copied;
                    // Chains that stop themselves, where the family's do (resolve_windows): the
                    // fewer rows a launch has, the deeper, so the widest launch has room for a
                    // chain of one row's depth only where the frame counts its steps.
                    for (std::uint32_t rows = 1; rows <= concurrency; ++rows) {
                        o.speculative.sure_chains.push_back({.rows  = rows,
                                                             .most  = rows <= 2   ? 9U
                                                                      : rows <= 4 ? 5U
                                                                                  : 3U,
                                                             .floor = 0.5F});
                    }
                    const detail::ShapeExecution model(s.family);
                    auto planner     = detail::make_sequence_planner_impl(model, o, 0, false);
                    const auto pages = std::max(rt::plan_context_pages(4096), concurrency);
                    const auto plan =
                        detail::finalize_sequence_plan_impl(std::move(planner), pages);
                    // Addresses alone: nothing is read or written there.
                    const ninferno::DeviceSpan nowhere{
                        reinterpret_cast<void*>(std::uintptr_t{1} << 40U),
                        plan->device_reservation_bytes};
                    const m::qwen3_5::RoundState io(nowhere, plan->persistent.round);
                    for (std::size_t w = 0; w < plan->launch_windows.size(); ++w) {
                        const auto& shape = plan->launch_window_shapes[w];
                        const auto drafts = plan->launch_windows[w];
                        const auto rows   = static_cast<std::uint32_t>(
                            std::max(std::bit_width(plan->launch_window_batches[w]), 1));
                        const std::string where = s.name + " C" + std::to_string(concurrency) +
                                                  " copies " + (copied == 0 ? "off" : "auto") +
                                                  ", window of " + std::to_string(drafts) +
                                                  " drafts and " + std::to_string(rows) + " rows";
                        try {
                            if (io.mtp_decode) {
                                const std::uint32_t depth = detail::deepest_chain(
                                    plan->sure_chains,
                                    shape.alone ? 1U
                                                : detail::launch_window_depth(
                                                      plan->launch_window_shapes, w),
                                    shape.alone, rows);
                                deeper += copied == 0 && depth > drafts ? 1 : 0;
                                (void)io.mtp_decode->laid_out(rows, drafts, depth);
                            }
                            if (io.dflash_decode) {
                                const std::uint32_t chain =
                                    shape.alone ? 0U : detail::window_chain(shape);
                                (void)io.dflash_decode->laid_out(
                                    rows, drafts, chain, (shape.copies ? drafts : chain) + 1U);
                            }
                        } catch (const std::exception& error) {
                            check(false, where + ": " + error.what());
                        }
                    }
                }
            }
        }
    }
    check(deeper != 0, "chains that draft deeper than their launch verifies are covered");
}

int main() {
    const std::vector<Subject> all = subjects();
    test_attention_width();
    test_shapes(all);
    test_bytes(all);
    test_kv_rows_int8(all);
    test_frame_columns();
    test_default_copy_window(all);
    test_windows_fit_the_frame(all);
    test_estimate_rings_copy_round(all);
    test_what_the_estimate_missed();
    test_dry_run_basis();
    test_fits_instead();
    test_dry_run_forced_host_table();
    test_dry_run_host_ram_short();
    test_dry_run_expert_file_layers();
    test_dry_run_expert_cache_leaves_lanes();
    test_dry_run_expert_cache_holds_all();
    test_dry_run_expert_width();
    test_proposal_bytes_only_when_drafting();
    test_proposal_bytes_per_quant();
    test_default_proposal_possible();
    test_gptoss_drafter_rings();
    std::cout << "rung bytes compared: " << compared << '\n';
    check(compared > 1000, "many rungs compared");
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "plan bytes OK\n";
    return 0;
}
