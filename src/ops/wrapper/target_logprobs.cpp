// ninferno::ops - target_logprobs wrapper: public contract validation and launcher dispatch.
#include "ninferno/ops/target_logprobs.h"
#include "ninferno/ops/token_distribution.h"

#include "ops/launcher/target_logprobs.h"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

void require_rank_two(const Tensor& tensor, const char* label) {
    if (tensor.ne[0] <= 0 || tensor.ne[1] <= 0 || tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " must be rank-2 with positive dimensions");
    }
}

void require_vector(const Tensor& tensor, std::int32_t columns, const char* label) {
    if (tensor.ne[0] != columns || tensor.ne[1] != 1 || tensor.ne[2] != 1 || tensor.ne[3] != 1) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " must have shape [columns]");
    }
}

void require_accessible(const Tensor& tensor, std::size_t alignment, const char* label) {
    if (!tensor.is_contiguous()) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " must be contiguous");
    }
    if (tensor.data == nullptr) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " data must be non-null");
    }
    if ((reinterpret_cast<std::uintptr_t>(tensor.data) & (alignment - 1)) != 0) {
        throw std::invalid_argument(std::string("target_logprobs: ") + label +
                                    " data is not naturally aligned");
    }
}

void validate_target(const Tensor& logits, const Tensor& target_ids, std::int32_t valid_rows,
                     const Tensor& output) {
    if (logits.dtype != DType::BF16) {
        throw std::invalid_argument("target_logprobs: logits must be BF16");
    }
    if (target_ids.dtype != DType::I32) {
        throw std::invalid_argument("target_logprobs: target_ids must be I32");
    }
    if (output.dtype != DType::FP32) {
        throw std::invalid_argument("target_logprobs: output must be FP32");
    }

    require_rank_two(logits, "logits");
    const std::int32_t columns = logits.ne[1];
    require_vector(target_ids, columns, "target_ids");
    require_vector(output, columns, "output");
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("target_logprobs: valid_rows must be in [1, physical_rows]");
    }

    (void)logits.bytes();
    (void)target_ids.bytes();
    (void)output.bytes();
    require_accessible(logits, alignof(std::uint16_t), "logits");
    require_accessible(target_ids, alignof(std::int32_t), "target_ids");
    require_accessible(output, alignof(float), "output");
    if (overlaps(output, logits) || overlaps(output, target_ids)) {
        throw std::invalid_argument("target_logprobs: output must not overlap either input");
    }
}

} // namespace

void target_logprobs(const Tensor& logits, const Tensor& target_ids, std::int32_t valid_rows,
                     Tensor& output, cudaStream_t stream) {
    validate_target(logits, target_ids, valid_rows, output);
    detail::target_logprobs_launch(logits, target_ids, valid_rows, output, stream);
}

void target_logprobs(const Tensor& logits, const Tensor& target_ids, std::int32_t valid_rows,
                     Tensor& output, const Tensor& ids, Tensor& given, cudaStream_t stream) {
    validate_target(logits, target_ids, valid_rows, output);
    require_rank_two(ids, "ids");
    require_rank_two(given, "given");
    if (ids.dtype != DType::I32 || given.dtype != DType::FP32 || ids.ne[0] > kTokenTopkMax ||
        ids.ne[0] != given.ne[0] || ids.ne[1] != logits.ne[1] || given.ne[1] != logits.ne[1])
        throw std::invalid_argument("target_logprobs: invalid gathered id or value matrix");
    require_accessible(ids, alignof(std::int32_t), "ids");
    require_accessible(given, alignof(float), "given");
    if (overlaps(output, ids) || overlaps(given, output) || overlaps(given, ids) ||
        overlaps(given, logits) || overlaps(given, target_ids))
        throw std::invalid_argument("target_logprobs: gathered outputs overlap");
    detail::target_logprobs_launch(logits, target_ids, valid_rows, output, ids, given, stream);
}

} // namespace ninferno::ops
