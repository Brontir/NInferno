#pragma once

// The prepared forms of a Qwen 3.5 model's matrices, without the Model they borrow from: what a
// start binds (parameters.h, Parameters) and what a plan without the weights describes from the
// model's facts (program/planning/workspace_plan.h). Every byte the workspace planner sizes reads
// these forms alone, so this header carries no loader.

#include "artifact/table_rows.h"
#include "core/weight_view.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "ninferno/ops/qwen4_hc.h"
#include "ninferno/ops/qwen4_ple.h"
#include "ninferno/ops/weight_input.h"

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <variant>
#include <vector>

namespace ninferno::models::qwen3_5::execution {

using LinearParameters = ops::SingleProjectionWeight;

[[nodiscard]] inline std::int32_t dimension(std::uint64_t value) {
    if (value > std::uint64_t(std::numeric_limits<std::int32_t>::max())) {
        throw std::overflow_error("model dimension exceeds the Tensor integer domain");
    }
    return static_cast<std::int32_t>(value);
}

struct DenseParameters {
    LinearParameters gate_up; // one [2I, H] parent; unused when split_gate_up is set
    LinearParameters down;
    // Gate and up in separate parents (formats differ): [gate; up] through the generic segmented
    // projection, then silu_mul.
    std::optional<ops::SegmentedProjectionWeights> split_gate_up;
};

// A MoE layer on the generic moe Op: one SparseMoe does not admit (a GGUF's K-/i-quant expert
// banks, another geometry), or one that both read, by the width of the call.
struct GenericMoeParameters {
    ops::MoeWeights weights;
    ops::MoeConfig config;
    // The same stored banks as SparseMoe takes them (views, no second copy), for the calls its
    // prompt's kernels take (ops::sparse_moe_prompt_kernels_from).
    std::optional<ops::SparseMoeWeights> wide;
};

using FfnParameters = std::variant<DenseParameters, ops::SparseMoeWeights, GenericMoeParameters>;

struct AttentionParameters {
    ops::ProjectionWeights projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
};

struct GdnParameters {
    ops::ProjectionWeights projection;
    ops::ProjectionWeights control;
    Tensor a_log, dt_bias, convolution, norm;
    LinearParameters output;
};

struct BlockParameters {
    Tensor input_norm, post_attention_norm;
    std::variant<AttentionParameters, GdnParameters> mixer;
    FfnParameters ffn;
    ops::SparseMoeHints projection_prefetch;
};

struct TextParameters {
    Weight token_embedding;
    LinearParameters output_head;
    Tensor final_norm;
    std::vector<BlockParameters> layers;
};

struct MtpProjectionParameters {
    // Q, K, gate, V as one parent; absent when a published checkpoint stores them in separate
    // parents (a GGUF nextn block: Q6_K attn_q, Q8_0 attn_k/attn_v), which the dense rows serve.
    std::optional<LinearParameters> packed;
    // Dense MTP projects K/V and Q/gate independently in its incremental path.
    // MoE MTP uses its existing complete-parent Attention projection.
    std::optional<std::array<LinearParameters, 4>> rows;
};

struct MtpParameters {
    LinearParameters input_projection;
    Tensor embedding_norm, hidden_norm, input_norm, post_attention_norm, final_norm;
    MtpProjectionParameters projection;
    Tensor query_norm, key_norm;
    LinearParameters output;
    FfnParameters ffn;
    LinearParameters output_head;
};

struct NormParameters {
    Tensor weight, bias;
};

struct VisionBlockParameters {
    NormParameters norm1, norm2;
    LinearParameters qkv;
    Tensor qkv_bias;
    LinearParameters output, fc1, fc2;
    Tensor output_bias, fc1_bias, fc2_bias;
};

struct VisionParameters {
    LinearParameters patch_embedding;
    Tensor patch_embedding_bias, position_embedding;
    std::vector<VisionBlockParameters> layers;
    NormParameters merger_norm;
    LinearParameters merger_fc1, merger_fc2;
    Tensor merger_fc1_bias, merger_fc2_bias;
};

struct DynamicConvParameters {
    Tensor base_kernel;
    LinearParameters kernel_projection;
};

// Whether a drafter matrix is the profile its fused kernels read (attn_input_proj's Q/K/V,
// context_kv_materialize): one RowSplit Q8_G32_FP16 parent. Anything else (BF16, Q4, NVFP4, a
// published GGUF's blocks) runs the generic projections (draft.cpp; startup sizes them).
[[nodiscard]] inline bool fused_q8_weight(const Weight& weight) {
    return weight.qtype == QType::Q8_G32_FP16 && weight.layout == QuantLayout::RowSplit;
}

struct DraftBlockParameters {
    Tensor input_norm, post_attention_norm;
    LinearParameters query_key_value, context_key, context_value;
    // Query/key/value as slices of their parents: the generic projection of a drafter whose
    // matrices are not the fused Q8 profile (a published GGUF's Q4_0).
    ops::SegmentedProjectionWeights query_key_value_bank;
    Tensor query_norm, key_norm;
    LinearParameters output;
    DenseParameters mlp;
    std::optional<DynamicConvParameters> attention_conv, mlp_conv;
};

struct SelectorParameters {
    LinearParameters hidden_projection;
    Weight predecessor_codebook, successor_codebook;
};

struct DraftParameters {
    LinearParameters feature_projection;
    Tensor context_norm, final_norm;
    std::vector<DraftBlockParameters> layers;
    std::optional<SelectorParameters> selector;
    LinearParameters output_head;
};

struct ProposalParameters {
    LinearParameters head;
    std::optional<Tensor> token_ids;
    std::uint32_t rows = 0;
};

// Qwen4 (docs/maintainer/qwen4-model.md): what its blocks add to the Qwen 3.5 MoE block forms
// (TextParameters::layers keeps those: the mixers and the MoE, no norms).
struct Qwen4HcMixParameters {
    ops::Qwen4HcMixWeights weights; // gamma FP32 [S*H]; down [256 (+4), S*H]; up [S*H, 256]
    ops::LinearPolicy policy = ops::LinearPolicy::A16Only;
};

struct Qwen4IndexerParameters {
    LinearParameters query, key; // [512, H], [128, H]
    // query then key rows of one parent where the artifact keeps them so: one projection.
    std::optional<LinearParameters> query_key;
    Tensor query_norm, key_norm; // FP32 [128], the multiplier as stored
};

struct Qwen4PleParameters {
    LinearParameters key, value;               // [S*H, 2048], [H, 2048] (BF16 in the GGUF)
    std::optional<LinearParameters> key_value; // key then value rows of one parent
    ops::Qwen4PleWeights post;
};

struct Qwen4BlockParameters {
    Qwen4HcMixParameters hc_attention, hc_ffn;
    // GDN beta then alpha rows (the control without Qwen 3.5's fused input norm).
    std::optional<ops::ProjectionWeights> gdn_control;
    std::optional<Qwen4IndexerParameters> indexer;
    std::optional<Qwen4PleParameters> ple;
};

struct Qwen4TextParameters {
    Qwen4HcMixParameters head;
    std::vector<Qwen4BlockParameters> layers;
    std::optional<Weight> ple_table;
    bool ple_resident = false;
    // A table read from the artifact's file (--host-table disk; ple_table then empty): where its
    // rows lie and its encoding (Qwen4EngramStage).
    std::optional<artifact::TableRowsLayout> ple_file;
    std::optional<WeightGeometry> ple_file_geometry;
    float ple_table_scale = 1.0F;
    ops::Qwen4PleHash ple_hash;
    std::int32_t ple_layer   = -1;
    std::int32_t ple_missing = 0; // the token a missing predecessor reads
};

struct Qwen4MtpParameters {
    LinearParameters input_projection; // eh_proj [H, 2H]
    Tensor embedding_norm;             // FP32 [H]
    Tensor hidden_norm;                // FP32 [S*H]
    Qwen4HcMixParameters head;
    BlockParameters base; // its attention and MoE (no norms)
    Qwen4BlockParameters block;
};

// Every part's prepared forms (prepare.h, prepare_parameters): what Parameters owns for a start,
// and what a plan without the weights prepares over a described model.
struct PreparedParameters {
    TextParameters text;
    std::optional<MtpParameters> mtp;
    std::optional<VisionParameters> vision;
    std::optional<DraftParameters> draft;
    std::optional<ProposalParameters> proposal;
    std::optional<Qwen4TextParameters> qwen4;
    // Qwen4's MTP block: mtp keeps its attention/MoE forms (no norms), this its HC parts.
    std::optional<Qwen4MtpParameters> qwen4_mtp;
};

} // namespace ninferno::models::qwen3_5::execution
