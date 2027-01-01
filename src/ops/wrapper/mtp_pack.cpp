#include "ninferno/ops/mtp_pack.h"
#include "ops/launcher/mtp_pack.h"

#include <cmath>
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

bool try_mtp_residual_norm(Tensor& x, const Tensor& branch, const Tensor& weight, float eps,
                           Tensor& out, cudaStream_t stream) {
    const int d = x.ne[0], t = x.ne[1];
    if (t < 1 || t > 1024 || !(eps > 0) || !std::isfinite(eps)) return false;
    const auto valid = [d](const Tensor& a, int cols, int alignment) {
        return a.dtype == DType::BF16 && a.ne[0] == d && a.ne[1] == cols && a.ne[2] == 1 &&
               a.ne[3] == 1 && a.data && aligned_to(a.data, alignment) && a.is_contiguous();
    };
    if (!valid(x, t, 16) || !valid(branch, t, 16) || !valid(weight, 1, 4) || !valid(out, t, 4) ||
        overlaps(x, branch) || overlaps(x, weight) || overlaps(x, out) || overlaps(out, branch) ||
        overlaps(out, weight))
        return false;
    return detail::mtp_residual_norm_launch(x, branch, weight, eps, out, stream);
}

bool try_mtp_norm_pack(const Tensor& embedding, const Tensor& hidden, const Tensor& e_gain,
                       const Tensor& h_gain, float eps, Tensor& out, cudaStream_t stream) {
    const int d = embedding.ne[0], t = embedding.ne[1];
    if (d < 1024 || d > 8192 || d % 2 != 0 || t < 1 || t > 1024 || !(eps > 0) ||
        !std::isfinite(eps))
        return false;
    const auto valid = [](const Tensor& x, int rows, int cols) {
        return x.dtype == DType::BF16 && x.ne[0] == rows && x.ne[1] == cols && x.ne[2] == 1 &&
               x.ne[3] == 1 && aligned_to(x.data, 4) && x.is_contiguous();
    };
    if (!valid(embedding, d, t) || !valid(hidden, d, t) || !valid(e_gain, d, 1) ||
        !valid(h_gain, d, 1) || !valid(out, 2 * d, t) || overlaps(out, embedding) ||
        overlaps(out, hidden) || overlaps(out, e_gain) || overlaps(out, h_gain))
        return false;
    detail::mtp_norm_pack_launch(embedding, hidden, e_gain, h_gain, eps, out, stream);
    return true;
}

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

} // namespace ninferno::ops
