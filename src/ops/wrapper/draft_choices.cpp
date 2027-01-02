// ninferno::ops - draft_choices wrapper: public api validation and launcher dispatch.
#include "ninferno/ops/draft_choices.h"

#include "ops/common/math.h"
#include "ops/launcher/draft_choices.h"

#include <cstdint>
#include <cmath>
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

namespace {
void require_choices(const Tensor& logits, std::int32_t rows, const Tensor& next,
                     const DraftChoices& choices) {
    const std::int32_t batch = logits.ne[1];
    require_rows(rows);
    require(logits, DType::BF16, logits.ne[0], batch, "logits");
    if (rows > logits.ne[0]) { fail("fewer logits than rows"); }
    require(next, DType::I32, batch, 1, "next");
    require(choices.tokens, DType::I32, kDraftChoices, batch, "tokens");
    require(choices.probabilities, DType::FP32, kDraftChoices, batch, "probabilities");
    const std::int32_t counters = choices.arrived.ne[0];
    if (counters < batch) { fail("arrived holds fewer counters than columns"); }
    require(choices.arrived, DType::I32, counters, 1, "arrived");
    if (choices.noise.configs != nullptr) {
        const std::int32_t steps = choices.noise.steps;
        if (steps < 1 || batch % steps != 0) { fail("the columns are not whole rows of steps"); }
        require(choices.noise.positions, DType::I32, batch / steps, 1, "noise positions");
    }
}
} // namespace

bool try_capped_draft_choices(const Tensor& logits, std::int32_t rows, const std::int32_t* id_map,
                              Tensor& next, DraftChoices& choices, WorkspaceArena& workspace,
                              float cap, float scale, cudaStream_t stream) {
    require_choices(logits, rows, next, choices);
    if (!(cap > 0.0F) || !std::isfinite(cap) || !(scale > 0.0F) || !std::isfinite(scale)) {
        fail("cap and scale must be finite and positive");
    }
    const auto full_tiles =
        static_cast<std::int64_t>(rows / detail::kDraftChoiceTile) * logits.ne[1];
    if (full_tiles < 512) return false;
    auto scope    = workspace.scope();
    void* records = workspace.alloc_bytes(draft_choices_workspace_bytes(rows, logits.ne[1])).data;
    detail::capped_draft_choices_launch(logits, rows, id_map, next, choices, records, cap, scale,
                                        stream);
    return true;
}

void draft_choices(const Tensor& logits, std::int32_t rows, const std::int32_t* id_map,
                   Tensor& next, DraftChoices& choices, WorkspaceArena& workspace,
                   cudaStream_t stream) {
    require_choices(logits, rows, next, choices);
    const auto batch = logits.ne[1];
    auto scope    = workspace.scope();
    void* records = workspace.alloc_bytes(draft_choices_workspace_bytes(rows, batch)).data;
    detail::draft_choices_launch(logits, rows, id_map, next, choices, records, stream);
}

void draft_chain_continue(const Tensor& probabilities, std::int32_t done, float floor,
                          float row_floor, const Tensor& caps, const Tensor& run_all, Tensor& held,
                          Tensor& extents, cudaGraphConditionalHandle next, cudaStream_t stream) {
    const std::int32_t batch = probabilities.ne[1];
    if (batch < 1 || done < 1) { fail("a chain goes on after a step of at least one row"); }
    require(probabilities, DType::FP32, kDraftChoices, batch, "probabilities");
    require(held, DType::FP32, batch, 1, "held");
    require(extents, DType::I32, batch, 1, "extents");
    require(caps, DType::I32, batch, 1, "caps");
    require(run_all, DType::I32, 1, 1, "run_all");
    detail::draft_chain_continue_launch(probabilities, done, floor, row_floor, caps, run_all, held,
                                        extents, next, stream);
}

} // namespace ninferno::ops
