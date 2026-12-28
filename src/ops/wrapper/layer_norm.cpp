#include "ninferno/ops/layer_norm.h"

#include "ops/launcher/layer_norm.h"
#include "ops/common/tensor_checks.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace ninferno::ops {
namespace {

std::int64_t checked_numel(const Tensor& t) {
    std::int64_t n = 1;
    for (int i = 0; i < 4; ++i) {
        if (t.ne[i] < 0) { throw std::invalid_argument("layer_norm: negative dimension"); }
        if (t.ne[i] == 0) { return 0; }
        if (n > std::numeric_limits<std::int64_t>::max() / t.ne[i]) {
            throw std::overflow_error("layer_norm: tensor size overflows int64");
        }
        n *= t.ne[i];
    }
    return n;
}

bool vector_of(const Tensor& t, std::int32_t d) {
    return t.ne[0] == d && t.ne[1] == 1 && t.ne[2] == 1 && t.ne[3] == 1;
}

} // namespace

void layer_norm(const Tensor& x, const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                cudaStream_t stream) {
    if (x.dtype != DType::BF16 || weight.dtype != DType::BF16 || bias.dtype != DType::BF16 ||
        out.dtype != DType::BF16) {
        throw std::invalid_argument("layer_norm: x/weight/bias/out must be BF16");
    }
    if (!(eps > 0.0f) || !std::isfinite(eps)) {
        throw std::invalid_argument("layer_norm: eps must be positive and finite");
    }
    const std::int64_t n = checked_numel(x);
    (void)checked_numel(weight);
    (void)checked_numel(bias);
    (void)checked_numel(out);
    for (int i = 0; i < 4; ++i) {
        if (out.ne[i] != x.ne[i]) {
            throw std::invalid_argument("layer_norm: x/out shapes must match");
        }
    }
    if (!vector_of(weight, x.ne[0]) || !vector_of(bias, x.ne[0])) {
        throw std::invalid_argument("layer_norm: weight/bias must have shape [x.ne[0]]");
    }
    if (n == 0) { return; }
    if (!x.is_contiguous() || !weight.is_contiguous() || !bias.is_contiguous() ||
        !out.is_contiguous()) {
        throw std::invalid_argument("layer_norm: tensors must be contiguous");
    }
    if (x.data == nullptr || weight.data == nullptr || bias.data == nullptr ||
        out.data == nullptr) {
        throw std::invalid_argument("layer_norm: tensor data must be non-null");
    }
    detail::layer_norm_launch(x, weight, bias, eps, out, stream);
}

bool try_layer_norm_unshifted(const Tensor& x, const Tensor& weight, float eps, Tensor& out,
                              cudaStream_t stream) {
    const auto d = x.ne[0], rows = x.ne[1];
    if (d < 2048 || d > 8192 || d % 128 != 0 || rows < 1 || rows > 16 || !std::isfinite(eps) ||
        !(eps > 0)) {
        return false;
    }
    const auto valid = [&](const Tensor& tensor, int count) {
        return tensor.dtype == DType::BF16 && tensor.data && tensor.ne[0] == d &&
               tensor.ne[1] == count && tensor.ne[2] == 1 && tensor.ne[3] == 1 &&
               tensor.is_contiguous();
    };
    if (!valid(x, rows) || !valid(weight, 1) || !valid(out, rows) || overlaps(x, out) ||
        overlaps(weight, out)) {
        return false;
    }
    detail::layer_norm_unshifted_launch(x, weight, eps, out, stream);
    return true;
}

bool try_bias_residual_layer_norm(Tensor& x, const Tensor& projected, const Tensor& branch_bias,
                                  const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                                  cudaStream_t stream) {
    const int d = x.ne[0], t = x.ne[1];
    // The pairwise Welford chain of the 1152-wide warp needs
    // enough rows to hide the extra read and rounded branch add.
    if (d == 1152 && t < 64) return false;
    if ((d != 768 && d != 1024 && d != 1152) || t <= 0 || !std::isfinite(eps) || eps <= 0)
        return false;
    const auto valid = [&](const Tensor& a, int n) {
        return a.ne[0] == d && a.ne[1] == n && a.ne[2] == 1 && a.ne[3] == 1 &&
               a.dtype == DType::BF16 && a.is_contiguous() && a.data != nullptr &&
               (reinterpret_cast<std::uintptr_t>(a.data) & 3U) == 0;
    };
    if (!valid(x, t) || !valid(out, t) || !valid(projected, t) || !valid(branch_bias, 1) ||
        !valid(weight, 1) || !valid(bias, 1) || overlaps(x, out))
        return false;
    for (const auto* r : {&projected, &branch_bias, &weight, &bias}) {
        if (overlaps(x, *r) || overlaps(out, *r)) return false;
    }
    detail::bias_residual_layer_norm_launch(x, projected, branch_bias, weight, bias, eps, out,
                                            stream);
    return true;
}

} // namespace ninferno::ops
