#include "ninferno/ops/mtp_pack.h"
#include "ops/launcher/mtp_pack.h"

#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

void require_bf16_contiguous_nonnull(const Tensor& t, const char* op, const char* name) {
    if (t.dtype != DType::BF16) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be BF16");
    }
    if (!t.is_contiguous()) {
        throw std::invalid_argument(std::string(op) + ": " + name + " must be contiguous");
    }
    if (t.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": " + name + " data must be non-null");
    }
}

void require_shape(const Tensor& t, std::int32_t n0, std::int32_t n1, const char* op,
                   const char* name) {
    if (t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != 1 || t.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) + ": invalid shape for " + name);
    }
}

} // namespace

void mtp_pack_fc_input(const Tensor& embedding_norm, const Tensor& hidden_norm, Tensor& out,
                       cudaStream_t stream) {
    constexpr const char* op = "mtp_pack_fc_input";
    require_bf16_contiguous_nonnull(embedding_norm, op, "embedding_norm");
    require_bf16_contiguous_nonnull(hidden_norm, op, "hidden_norm");
    require_bf16_contiguous_nonnull(out, op, "out");
    const std::int32_t rows   = embedding_norm.ne[0];
    const std::int32_t tokens = embedding_norm.ne[1];
    if (rows <= 0) { throw std::invalid_argument("mtp_pack_fc_input: D must be positive"); }
    if (tokens <= 0) { throw std::invalid_argument("mtp_pack_fc_input: T must be positive"); }
    require_shape(embedding_norm, rows, tokens, op, "embedding_norm");
    require_shape(hidden_norm, rows, tokens, op, "hidden_norm");
    require_shape(out, 2 * rows, tokens, op, "out");

    detail::mtp_pack_fc_input_launch(embedding_norm, hidden_norm, out, stream);
}

void mtp_split_attn_in(const Tensor& attn_in, Tensor& q, Tensor& k, Tensor& gate, Tensor& v,
                       cudaStream_t stream) {
    constexpr const char* op = "mtp_split_attn_in";
    require_bf16_contiguous_nonnull(attn_in, op, "attn_in");
    require_bf16_contiguous_nonnull(q, op, "q");
    require_bf16_contiguous_nonnull(k, op, "k");
    require_bf16_contiguous_nonnull(gate, op, "gate");
    require_bf16_contiguous_nonnull(v, op, "v");
    const std::int32_t tokens = attn_in.ne[1];
    if (tokens <= 0) { throw std::invalid_argument("mtp_split_attn_in: T must be positive"); }
    const std::int32_t head_dim = q.ne[0];
    const std::int32_t q_heads  = q.ne[1];
    const std::int32_t kv_heads = k.ne[1];
    if (head_dim <= 0 || q_heads <= 0 || kv_heads <= 0 || q.ne[2] != tokens || q.ne[3] != 1) {
        throw std::invalid_argument("mtp_split_attn_in: invalid shape for q");
    }
    if (k.ne[0] != head_dim || k.ne[2] != tokens || k.ne[3] != 1) {
        throw std::invalid_argument("mtp_split_attn_in: invalid shape for k");
    }
    if (gate.ne[0] != head_dim || gate.ne[1] != q_heads || gate.ne[2] != tokens || gate.ne[3] != 1) {
        throw std::invalid_argument("mtp_split_attn_in: invalid shape for gate");
    }
    if (v.ne[0] != head_dim || v.ne[1] != kv_heads || v.ne[2] != tokens || v.ne[3] != 1) {
        throw std::invalid_argument("mtp_split_attn_in: invalid shape for v");
    }
    require_shape(attn_in, 2 * head_dim * (q_heads + kv_heads), tokens, op, "attn_in");

    detail::mtp_split_attn_in_launch(attn_in, q, k, gate, v, stream);
}

void mtp_collect_tail(const Tensor& residual, const Tensor& hidden, const Tensor& positions,
                      Tensor& last_residual, Tensor& last_hidden, Tensor* last_positions,
                      cudaStream_t stream) {
    constexpr const char* op = "mtp_collect_tail";
    const int d = residual.ne[0], t = residual.ne[1], axes = positions.ne[1];
    if (d < 1 || t < 1 || (axes != 1 && axes != 3) || (last_positions != nullptr) != (axes == 3))
        throw std::invalid_argument("mtp_collect_tail: invalid dimensions or positions");
    require_bf16_contiguous_nonnull(residual, op, "residual");
    require_bf16_contiguous_nonnull(hidden, op, "hidden");
    require_bf16_contiguous_nonnull(last_residual, op, "last residual");
    require_bf16_contiguous_nonnull(last_hidden, op, "last hidden");
    require_shape(residual, d, t, op, "residual");
    require_shape(hidden, d, t, op, "hidden");
    require_shape(last_residual, d, 1, op, "last residual");
    require_shape(last_hidden, d, 1, op, "last hidden");
    const auto check_positions = [&](const Tensor& x, int rows) {
        if (x.dtype != DType::I32 || !x.is_contiguous() || !aligned_to(x.data, 4))
            throw std::invalid_argument("mtp_collect_tail: invalid positions tensor");
        require_shape(x, rows, axes, op, "positions");
    };
    check_positions(positions, t);
    if (last_positions) check_positions(*last_positions, 1);
    const Tensor* destinations[] = {&last_residual, &last_hidden, last_positions};
    for (int i = 0; i < (last_positions ? 3 : 2); ++i) {
        for (const Tensor* x : {&residual, &hidden, &positions})
            if (overlaps(*destinations[i], *x))
                throw std::invalid_argument("mtp_collect_tail: output overlaps input");
        for (int j = 0; j < i; ++j)
            if (overlaps(*destinations[i], *destinations[j]))
                throw std::invalid_argument("mtp_collect_tail: outputs overlap");
    }
    detail::mtp_tail_launch(residual, hidden, positions, last_residual, last_hidden, last_positions,
                            stream);
}

} // namespace ninferno::ops
