#include "models/qwen3_5/execution/mtp.h"

#include "models/qwen3_5/execution/attention.h"
#include "ninferno/ops/rmsnorm_rope.h"
#include "core/layout.h"
#include "ninferno/ops/attn_input_proj.h"
#include "ninferno/ops/linear_pair.h"
#include "ninferno/ops/mtp_pack.h"

#include <algorithm>

namespace ninferno::models::qwen3_5::execution {

namespace {

std::size_t rows_linear_bytes(const LinearParameters& p, std::int32_t first, std::int32_t last) {
    const auto& w = p.weight;
    return ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, p.policy, first, last);
}

// Whether the fused Q/K/gate/V projection (attn_input_proj) reads the packed parent: its formats.
// A published GGUF's blocks (ggml K- and I-quants: an MoE model's MTP layer from unsloth's
// UD-IQ3_S) run the generic linear and the split instead.
// A format alone is not enough: the Op is registered for two geometries (the 27B's [14336,5120]
// and the 35B-A3B's [9216,2048]), so an MoE layer stored in BF16, NVFP4 or FP8 (nvidia's and
// RedHatAI's NVFP4 releases keep the MTP layer BF16) also takes the generic linear.
// FUSION-SITE: attn_input_proj
bool fused(const MtpProjectionParameters& parameters, const AttentionConfig& config) {
    if (parameters.rows) { return false; }
    return ops::attn_input_proj_fused_supported(
        parameters.packed->weight.qtype, parameters.packed->weight.k,
        dimension(config.query_width()), dimension(config.key_width()));
}

} // namespace

std::size_t mtp_projection_workspace_bytes(const MtpProjectionParameters& parameters,
                                           const AttentionConfig& config, std::int32_t first,
                                           std::int32_t last) {
    if (!parameters.packed) {
        // Separate parents: Q and gate one Linear each, K and V one pair (no workspace).
        const auto& rows = *parameters.rows;
        return std::max(rows_linear_bytes(rows[0], first, last),
                        rows_linear_bytes(rows[2], first, last));
    }
    const auto& p = *parameters.packed;
    const auto& w = p.weight;
    if (fused(parameters, config)) {
        return ops::attn_input_proj_workspace_capacity_bytes(w.qtype, w.n, w.k, p.policy, first,
                                                             last);
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {w.n, last});
    (void)layout.alloc_bytes(
        ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, p.policy, first, last));
    return layout.peak_bytes(1);
}

std::size_t mtp_kv_workspace_bytes(const MtpProjectionParameters& parameters,
                                   const AttentionConfig& config, std::int32_t first,
                                   std::int32_t last) {
    if (parameters.rows) {
        return ops::linear_pair_workspace_capacity_bytes((*parameters.rows)[1].weight,
                                                         (*parameters.rows)[3].weight, first, last);
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {dimension(config.query_width()), last});
    (void)layout.alloc(DType::BF16, {dimension(config.query_width()), last});
    (void)layout.alloc_bytes(mtp_projection_workspace_bytes(parameters, config, first, last));
    return layout.peak_bytes(1);
}

std::size_t mtp_query_gate_workspace_bytes(const MtpProjectionParameters& parameters,
                                           const AttentionConfig& config, std::int32_t first,
                                           std::int32_t last) {
    if (parameters.rows) {
        const auto bytes = [&](std::size_t index) {
            const auto& p = (*parameters.rows)[index];
            const auto& w = p.weight;
            return ops::linear_workspace_capacity_bytes(w.qtype, w.n, w.k, p.policy, first, last);
        };
        return std::max(bytes(0), bytes(2));
    }
    WorkspaceLayoutBuilder layout;
    (void)layout.alloc(DType::BF16, {dimension(config.key_width()), last});
    (void)layout.alloc(DType::BF16, {dimension(config.key_width()), last});
    (void)layout.alloc_bytes(mtp_projection_workspace_bytes(parameters, config, first, last));
    return layout.peak_bytes(1);
}

namespace {
bool generic_projection(const Tensor& hidden, const ops::SingleProjectionWeight& p,
                        const AttentionConfig& config, Tensor& query, Tensor& gate, Tensor& key,
                        Tensor& value, WorkspaceArena& workspace, cudaStream_t stream,
                        const MtpTextNormalization* norm, bool kv_only) {
    auto scope         = workspace.scope();
    const auto columns = hidden.ne[1];
    Tensor packed      = workspace.alloc(DType::BF16, {p.weight.n, columns});
    ops::linear(hidden, p.weight, packed, p.policy, workspace, stream);
    Tensor q =
        query.view({dimension(config.head_dim), dimension(config.num_attention_heads), columns});
    Tensor k =
        key.view({dimension(config.head_dim), dimension(config.num_key_value_heads), columns});
    Tensor g =
        gate.view({dimension(config.head_dim), dimension(config.num_attention_heads), columns});
    Tensor v =
        value.view({dimension(config.head_dim), dimension(config.num_key_value_heads), columns});
    if (kv_only && norm != nullptr &&
        packed.ne[0] == 2LL * (q.ne[1] + std::int64_t(k.ne[1])) * q.ne[0] &&
        supports_text_plane_rope(norm->positions, norm->rope, norm->eps) &&
        ops::try_mtp_unpack_kv(norm->positions, norm->key_gain, packed, k, v, stream))
        return true;
    if (norm != nullptr &&
        fused_text_qk_norm_rope(norm->positions, norm->rope, config, norm->eps, columns) &&
        ops::try_mtp_unpack_rope(norm->positions, norm->query_gain, norm->key_gain, packed, q, k, g,
                                 v, stream)) {
        return true;
    }
    ops::mtp_split_attn_in(packed, q, k, g, v, stream);
    return false;
}
} // namespace

bool mtp_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                    const AttentionConfig& config, Tensor& query, Tensor& gate, Tensor& key,
                    Tensor& value, WorkspaceArena& workspace, cudaStream_t stream,
                    const MtpTextNormalization* norm) {
    if (!parameters.packed) {
        mtp_query_gate_projection(hidden, parameters, config, query, gate, workspace, stream);
        mtp_kv_projection(hidden, parameters, config, key, value, workspace, stream);
        return false;
    }
    const auto& p = *parameters.packed;
    if (fused(parameters, config)) {
        ops::attn_input_proj(hidden, p.weight, query, gate, key, value, p.policy, workspace,
                             stream);
        return false;
    }
    return generic_projection(hidden, p, config, query, gate, key, value, workspace, stream, norm,
                              false);
}

bool mtp_kv_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                       const AttentionConfig& config, Tensor& key, Tensor& value,
                       WorkspaceArena& workspace, cudaStream_t stream,
                       const MtpTextNormalization* norm) {
    if (parameters.rows) {
        ops::linear_pair(hidden, (*parameters.rows)[1].weight, (*parameters.rows)[3].weight, key,
                         value, stream);
        return false;
    }
    auto scope   = workspace.scope();
    Tensor query = workspace.alloc(DType::BF16, {dimension(config.query_width()), hidden.ne[1]});
    Tensor gate  = workspace.alloc(DType::BF16, {dimension(config.query_width()), hidden.ne[1]});
    if (norm != nullptr && parameters.packed && !fused(parameters, config)) {
        return generic_projection(hidden, *parameters.packed, config, query, gate, key, value,
                                  workspace, stream, norm, true);
    }
    mtp_projection(hidden, parameters, config, query, gate, key, value, workspace, stream);
    return false;
}

void mtp_query_gate_projection(const Tensor& hidden, const MtpProjectionParameters& parameters,
                               const AttentionConfig& config, Tensor& query, Tensor& gate,
                               WorkspaceArena& workspace, cudaStream_t stream) {
    if (parameters.rows) {
        const auto& q = (*parameters.rows)[0];
        const auto& g = (*parameters.rows)[2];
        {
            auto scope = workspace.scope();
            ops::linear(hidden, q.weight, query, q.policy, workspace, stream);
        }
        ops::linear(hidden, g.weight, gate, g.policy, workspace, stream);
        return;
    }
    auto scope   = workspace.scope();
    Tensor key   = workspace.alloc(DType::BF16, {dimension(config.key_width()), hidden.ne[1]});
    Tensor value = workspace.alloc(DType::BF16, {dimension(config.key_width()), hidden.ne[1]});
    mtp_projection(hidden, parameters, config, query, gate, key, value, workspace, stream);
}

} // namespace ninferno::models::qwen3_5::execution
