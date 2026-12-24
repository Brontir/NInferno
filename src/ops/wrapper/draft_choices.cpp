// ninferno::ops - draft_choices wrapper: public api validation and launcher dispatch.
#include "ninferno/ops/draft_choices.h"

#include "ops/common/math.h"
#include "ops/launcher/draft_choices.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace {

[[noreturn]] void fail(const std::string& message) {
    throw std::invalid_argument("draft_choices: " + message);
}

void require(const Tensor& t, DType dtype, std::int32_t n0, std::int32_t n1, const char* what) {
    if (t.dtype != dtype || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != 1 || t.ne[3] != 1 ||
        !t.is_contiguous() || t.data == nullptr) {
        fail(std::string("invalid ") + what);
    }
}

void require_rows(std::int32_t rows) {
    if (rows < kDraftChoices || rows > detail::kDraftChoiceTile * detail::kDraftChoiceMaxTiles) {
        fail("rows must be in [8, 2^20]");
    }
}

} // namespace

std::size_t draft_choices_workspace_bytes(std::int32_t rows, std::int32_t batch) {
    require_rows(rows);
    if (batch < 1) { fail("the batch must be positive"); }
    return detail::kDraftChoiceRecordBytes * static_cast<std::size_t>(batch) *
           static_cast<std::size_t>(ops::div_up(rows, detail::kDraftChoiceTile));
}

void draft_choices(const Tensor& logits, const std::int32_t* id_map, Tensor& next, Tensor& tokens,
                   Tensor& probabilities, Tensor& arrived, WorkspaceArena& workspace,
                   cudaStream_t stream) {
    const std::int32_t rows = logits.ne[0], batch = logits.ne[1];
    require_rows(rows);
    require(logits, DType::BF16, rows, batch, "logits");
    require(next, DType::I32, batch, 1, "next");
    require(tokens, DType::I32, kDraftChoices, batch, "tokens");
    require(probabilities, DType::FP32, kDraftChoices, batch, "probabilities");
    if (arrived.ne[0] < batch) { fail("arrived holds fewer counters than columns"); }
    require(arrived, DType::I32, arrived.ne[0], 1, "arrived");
    auto scope    = workspace.scope();
    void* records = workspace.alloc_bytes(draft_choices_workspace_bytes(rows, batch)).data;
    detail::draft_choices_launch(logits, id_map, next, tokens, probabilities, arrived, records,
                                 stream);
}

} // namespace ninferno::ops
