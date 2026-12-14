// ninferno::ops - argmax wrapper: public api validation and launcher dispatch.
#include "ninferno/ops/argmax.h"

#include "ops/common/tensor_checks.h"
#include "ops/launcher/argmax.h" // detail::argmax_launch

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
void argmax(const Tensor& logits, Tensor& out, std::int32_t valid_rows, cudaStream_t stream) {
    if (logits.dtype != DType::BF16) { throw std::invalid_argument("argmax: logits must be BF16"); }
    if (out.dtype != DType::I32) { throw std::invalid_argument("argmax: out must be I32"); }

    const std::int64_t logits_n = numel_allow_zero(logits, "argmax", "logits");
    (void)numel_allow_zero(out, "argmax", "out");

    if (logits.ne[2] != 1 || logits.ne[3] != 1) {
        throw std::invalid_argument("argmax: logits must be rank-2 [vocab,T]");
    }
    if (out.ne[1] != 1 || out.ne[2] != 1 || out.ne[3] != 1) {
        throw std::invalid_argument("argmax: out must be rank-1 [T]");
    }
    if (logits.ne[0] <= 0) {
        throw std::invalid_argument("argmax: physical rows must be positive");
    }
    if (valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("argmax: valid_rows must be in [1, logits.ne[0]]");
    }
    if (out.ne[0] != logits.ne[1]) {
        throw std::invalid_argument("argmax: out shape must be [logits.ne[1]]");
    }
    if (logits_n == 0) { return; }

    if (!logits.is_contiguous() || !out.is_contiguous()) {
        throw std::invalid_argument("argmax: logits/out must be contiguous");
    }
    if (logits.data == nullptr || out.data == nullptr) {
        throw std::invalid_argument("argmax: logits/out data must be non-null");
    }

    detail::argmax_launch(logits, out, valid_rows, stream);
}

void argmax_probability(const Tensor& logits, const Tensor& ids, Tensor& probability,
                        std::int32_t valid_rows, cudaStream_t stream) {
    const char* op = "argmax_probability";
    if (logits.dtype != DType::BF16 || ids.dtype != DType::I32 ||
        probability.dtype != DType::FP32) {
        throw std::invalid_argument(std::string(op) + ": logits BF16, ids I32, probability FP32");
    }
    if (logits.ne[2] != 1 || logits.ne[3] != 1 || ids.ne[1] != 1 || ids.ne[2] != 1 ||
        ids.ne[3] != 1 || probability.ne[1] != 1 || probability.ne[2] != 1 ||
        probability.ne[3] != 1) {
        throw std::invalid_argument(std::string(op) +
                                    ": logits [vocab,T], ids and probability [T]");
    }
    if (logits.ne[0] <= 0 || valid_rows <= 0 || valid_rows > logits.ne[0]) {
        throw std::invalid_argument(std::string(op) + ": valid_rows must be in [1, logits.ne[0]]");
    }
    if (ids.ne[0] != logits.ne[1] || probability.ne[0] != logits.ne[1]) {
        throw std::invalid_argument(std::string(op) +
                                    ": ids and probability must be [logits.ne[1]]");
    }
    if (logits.ne[1] == 0) { return; }
    if (!logits.is_contiguous() || !ids.is_contiguous() || !probability.is_contiguous() ||
        logits.data == nullptr || ids.data == nullptr || probability.data == nullptr) {
        throw std::invalid_argument(std::string(op) + ": contiguous, non-null tensors");
    }
    detail::argmax_probability_launch(logits, ids, probability, valid_rows, stream);
}

} // namespace ninferno::ops
