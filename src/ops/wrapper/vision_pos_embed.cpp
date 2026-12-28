#include "ninferno/ops/vision_pos_embed.h"

#include "ops/launcher/vision_pos_embed.h"
#include "ops/common/tensor_checks.h"

#include <stdexcept>

namespace ninferno::ops {

namespace {

bool validate_position_inputs(const Tensor& table, const Tensor& indices, const Tensor& weights,
                              const Tensor& x) {
    if (table.dtype != DType::BF16 || x.dtype != DType::BF16 || indices.dtype != DType::I32 ||
        weights.dtype != DType::FP32) {
        throw std::invalid_argument(
            "vision_pos_embed_add: table/x must be BF16, indices I32, weights FP32");
    }
    if (table.ne[2] != 1 || table.ne[3] != 1 || x.ne[2] != 1 || x.ne[3] != 1 ||
        indices.ne[0] != 4 || indices.ne[1] != x.ne[1] || indices.ne[2] != 1 ||
        indices.ne[3] != 1 || weights.ne[0] != 4 || weights.ne[1] != x.ne[1] ||
        weights.ne[2] != 1 || weights.ne[3] != 1 || table.ne[0] != x.ne[0]) {
        throw std::invalid_argument(
            "vision_pos_embed_add: expected table [D,R], controls [4,P], x [D,P]");
    }
    if (x.ne[0] < 0 || x.ne[1] < 0 || table.ne[1] <= 0) {
        throw std::invalid_argument("vision_pos_embed_add: invalid dimensions");
    }
    if (x.ne[0] == 0 || x.ne[1] == 0) { return false; }
    if (!table.is_contiguous() || !indices.is_contiguous() || !weights.is_contiguous() ||
        !x.is_contiguous()) {
        throw std::invalid_argument("vision_pos_embed_add: tensors must be contiguous");
    }
    if (table.data == nullptr || indices.data == nullptr || weights.data == nullptr ||
        x.data == nullptr) {
        throw std::invalid_argument("vision_pos_embed_add: tensor data must be non-null");
    }
    return true;
}

} // namespace

void vision_pos_embed_add(const Tensor& table, const Tensor& indices, const Tensor& weights,
                          Tensor& x, cudaStream_t stream) {
    if (validate_position_inputs(table, indices, weights, x)) {
        detail::vision_pos_embed_add_launch(table, indices, weights, x, stream);
    }
}

void vision_pos_embed_add_bias(const Tensor& table, const Tensor& indices, const Tensor& weights,
                               const Tensor& bias, Tensor& x, cudaStream_t stream) {
    constexpr auto op = "vision_pos_embed_add_bias";
    require_shape(bias, x.ne[0], 1, 1, 1, op, "bias");
    if (bias.dtype != DType::BF16) {
        throw std::invalid_argument("vision_pos_embed_add_bias: bias must be BF16");
    }
    if (!validate_position_inputs(table, indices, weights, x)) { return; }
    require_contiguous_nonnull(bias, op, "bias");
    if (overlaps(x, bias) || overlaps(x, table) || overlaps(x, indices) || overlaps(x, weights)) {
        throw std::invalid_argument("vision_pos_embed_add_bias: overlapping output");
    }
    detail::vision_pos_embed_add_bias_launch(table, indices, weights, bias, x, stream);
}

} // namespace ninferno::ops
