#include "ninferno/ops/add_bias.h"

#include "ops/launcher/add_bias.h"
#include "ops/common/tensor_checks.h"

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops {
namespace {

bool validate_bias(const Tensor& bias, const Tensor& x) {
    if (bias.dtype != DType::BF16 || x.dtype != DType::BF16) {
        throw std::invalid_argument("add_bias: bias/x must be BF16");
    }
    const std::int64_t n = numel_allow_zero(x, "add_bias", "x");
    (void)numel_allow_zero(bias, "add_bias", "bias");
    if (bias.ne[0] != x.ne[0] || bias.ne[1] != 1 || bias.ne[2] != 1 || bias.ne[3] != 1) {
        throw std::invalid_argument("add_bias: bias must have shape [x.ne[0]]");
    }
    if (n == 0) { return false; }
    if (!bias.is_contiguous() || !x.is_contiguous()) {
        throw std::invalid_argument("add_bias: bias/x must be contiguous");
    }
    if (bias.data == nullptr || x.data == nullptr) {
        throw std::invalid_argument("add_bias: bias/x data must be non-null");
    }
    return true;
}

} // namespace

void add_bias(const Tensor& bias, Tensor& x, cudaStream_t stream) {
    if (validate_bias(bias, x)) detail::add_bias_launch(bias, x, stream);
}

void add_bias_residual(const Tensor& bias, const Tensor& projected, Tensor& x,
                       cudaStream_t stream) {
    constexpr auto op = "add_bias_residual";
    require_shape(projected, x.ne[0], x.ne[1], x.ne[2], x.ne[3], op, "projected");
    if (projected.dtype != DType::BF16)
        throw std::invalid_argument("add_bias_residual: projected must be BF16");
    if (!validate_bias(bias, x)) return;
    require_contiguous_nonnull(projected, op, "projected");
    if (overlaps(x, projected) || overlaps(x, bias) || overlaps(projected, bias))
        throw std::invalid_argument("add_bias_residual: overlapping tensors");
    detail::add_bias_residual_launch(bias, projected, x, stream);
}

void add_bias_gelu(const Tensor& bias, Tensor& x, GeluMode mode, cudaStream_t stream) {
    if (!validate_bias(bias, x)) return;
    if (overlaps(x, bias)) throw std::invalid_argument("add_bias_gelu: overlapping tensors");
    detail::add_bias_gelu_launch(bias, x, mode, stream);
}

} // namespace ninferno::ops
