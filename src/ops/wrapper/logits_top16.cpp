// ninferno::ops - logits_top16 wrapper: public api validation and launcher dispatch.
#include "ninferno/ops/logits_top16.h"

#include "ops/launcher/logits_top16.h" // detail::logits_top16_launch

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops {

namespace {
void validate_top16(const Tensor& logits, std::int32_t valid_rows, const Tensor& ids,
                    const Tensor& scores) {
    constexpr std::int32_t kTop = 16;
    if (logits.dtype != DType::BF16 || ids.dtype != DType::I32 || scores.dtype != DType::FP32) {
        throw std::invalid_argument("logits_top16: BF16 logits, I32 ids and FP32 scores expected");
    }
    if (logits.ne[2] != 1 || logits.ne[3] != 1 || !logits.is_contiguous() ||
        logits.data == nullptr) {
        throw std::invalid_argument("logits_top16: logits must be contiguous [rows,T]");
    }
    if (valid_rows < kTop || valid_rows > logits.ne[0]) {
        throw std::invalid_argument("logits_top16: valid_rows must be in [16, logits.ne[0]]");
    }
    for (const Tensor* out : {&ids, &scores}) {
        if (out->ne[0] != kTop || out->ne[1] != logits.ne[1] || out->ne[2] != 1 ||
            out->ne[3] != 1 || !out->is_contiguous() || out->data == nullptr) {
            throw std::invalid_argument("logits_top16: outputs must be contiguous [16,T]");
        }
    }
}
} // namespace

void logits_top16(const Tensor& logits, std::int32_t valid_rows, Tensor& ids, Tensor& scores,
                  cudaStream_t stream) {
    validate_top16(logits, valid_rows, ids, scores);
    detail::logits_top16_launch(logits, valid_rows, ids, scores, stream);
}

void logits_top16(const Tensor& logits, std::int32_t valid_rows, Tensor& ids, Tensor& scores,
                  WorkspaceArena& work, cudaStream_t stream) {
    validate_top16(logits, valid_rows, ids, scores);
    const int columns = logits.ne[1], ranges = detail::top16_ranges(columns);
    if (valid_rows >= 65536 && columns > 0 && ranges > 1) {
        constexpr std::size_t alignment = alignof(std::uint64_t);
        const auto bytes = static_cast<std::size_t>(columns) * ranges * 16 * sizeof(std::uint64_t);
        if (work.capacity() - work.used() >= bytes + alignment - 1) {
            auto scope = work.scope();
            auto lists = work.alloc_bytes(bytes, alignment);
            detail::logits_top16_ranges_launch(logits, valid_rows, ids, scores,
                                               static_cast<std::uint64_t*>(lists.data), stream);
            return;
        }
    }
    detail::logits_top16_launch(logits, valid_rows, ids, scores, stream);
}

} // namespace ninferno::ops
