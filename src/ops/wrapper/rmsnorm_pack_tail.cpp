#include "ninferno/ops/rmsnorm_pack_tail.h"

#include "ops/launcher/rmsnorm_pack_tail.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

void require_bf16_contiguous_aligned(const Tensor& tensor, const char* name) {
    if (tensor.dtype != DType::BF16 || !tensor.is_contiguous() || tensor.data == nullptr ||
        (reinterpret_cast<std::uintptr_t>(tensor.data) & 15U) != 0) {
        throw std::invalid_argument(std::string("rmsnorm_pack_tail: ") + name +
                                    " must be contiguous 16-byte-aligned BF16");
    }
}

} // namespace

void rmsnorm_pack_tail(const Tensor& input, const Tensor& weight, Tensor& output,
                       cudaStream_t stream) {
    require_bf16_contiguous_aligned(input, "input");
    require_bf16_contiguous_aligned(weight, "weight");
    require_bf16_contiguous_aligned(output, "output");

    const std::int32_t batch  = input.ne[2];
    const std::int32_t width  = input.ne[1];
    const std::int32_t hidden = input.ne[0];
    if ((hidden != 5120 && hidden != 2048) || (width < 2 || width > 16) || batch < 1 || batch > 8 ||
        input.ne[3] != 1) {
        throw std::invalid_argument(
            "rmsnorm_pack_tail: input must have shape [H,W,B], H=5120 or 2048, W=2..16, B=1..8");
    }
    if (weight.ne[0] != hidden || weight.ne[1] != 1 || weight.ne[2] != 1 || weight.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm_pack_tail: weight must have shape [H]");
    }
    if (output.ne[0] != hidden || output.ne[1] != (width - 1) * batch || output.ne[2] != 1 ||
        output.ne[3] != 1) {
        throw std::invalid_argument("rmsnorm_pack_tail: output must have shape [H,(W-1)B]");
    }
    if (overlaps(input, weight) || overlaps(input, output) || overlaps(weight, output)) {
        throw std::invalid_argument("rmsnorm_pack_tail: tensors must not overlap");
    }

    detail::rmsnorm_pack_tail_launch(input, weight, output, stream);
}

} // namespace ninferno::ops
