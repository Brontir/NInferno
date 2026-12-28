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

bool try_patch_position_layer_norm(Tensor& x, const Tensor& table, const Tensor& indices,
                                   const Tensor& coefficients, const Tensor& patch_bias,
                                   const Tensor& weight, const Tensor& bias, float eps, Tensor& out,
                                   cudaStream_t stream) {
    const int d = x.ne[0], t = x.ne[1];
    // The pairwise warp carries all four interpolation rows through the
    // long Welford chain. Small patch grids do better as two stages.
    if (d == 1152 && t < 256) return false;
    if ((d != 768 && d != 1024 && d != 1152 && d != 1280) || t <= 0 || table.ne[1] <= 0 ||
        !std::isfinite(eps) || eps <= 0)
        return false;
    const auto valid = [](const Tensor& a, int width, int rows, DType dtype = DType::BF16) {
        return a.ne[0] == width && a.ne[1] == rows && a.ne[2] == 1 && a.ne[3] == 1 &&
               a.dtype == dtype && a.is_contiguous() && a.data &&
               (reinterpret_cast<std::uintptr_t>(a.data) & 3U) == 0;
    };
    if (!valid(x, d, t) || !valid(out, d, t) || !valid(table, d, table.ne[1]) ||
        !valid(indices, 4, t, DType::I32) || !valid(coefficients, 4, t, DType::FP32) ||
        !valid(patch_bias, d, 1) || !valid(weight, d, 1) || !valid(bias, d, 1) || overlaps(x, out))
        return false;
    for (const auto* input : {&table, &indices, &coefficients, &patch_bias, &weight, &bias})
        if (overlaps(x, *input) || overlaps(out, *input)) return false;
    detail::patch_position_layer_norm_launch(x, table, indices, coefficients, patch_bias, weight,
                                             bias, eps, out, stream);
    return true;
}

} // namespace ninferno::ops
