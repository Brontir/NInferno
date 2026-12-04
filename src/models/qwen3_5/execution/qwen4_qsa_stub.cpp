// Until the QSA Ops (src/ops/qwen4_qsa, agent C) are merged: the symbols, refusing, and
// qwen4_qsa_available() false so Qwen4 attends densely (exact up to the dense context, 2051 keys).
// Deleted when the Ops land.
#include "models/qwen3_5/execution/qwen4.h"
#include "ninferno/ops/qwen4_qsa.h"

#include <stdexcept>

namespace ninferno::models::qwen3_5::execution {
bool qwen4_qsa_available() noexcept { return false; }
} // namespace ninferno::models::qwen3_5::execution

namespace ninferno::ops {
namespace {
[[noreturn]] void missing() { throw std::logic_error("Qwen4 QSA Ops are not built in"); }
} // namespace

void qwen4_qsa_index_prepare(const Tensor&, const Tensor&, const Qwen4QsaIndexNorms&,
                             const Qwen4QsaRows&, const Qwen4QsaIndexCache&, Tensor&,
                             cudaStream_t) {
    missing();
}

std::size_t qwen4_qsa_selection_bytes(std::int32_t, std::int32_t, std::int32_t) { return 0; }

Qwen4QsaSelection qwen4_qsa_allocate_selection(WorkspaceArena&, std::int32_t, std::int32_t,
                                               std::int32_t) {
    missing();
}

void qwen4_qsa_index_select(const Tensor&, const Qwen4QsaRows&, const Qwen4QsaIndexCache&,
                            const Qwen4QsaSelection&, cudaStream_t) {
    missing();
}

void qwen4_qsa_sparse_attention(const Tensor&, const Tensor&, const Tensor&, const Qwen4QsaRows&,
                                const Qwen4QsaSelection&, PagedKVBatchLayerView, WorkspaceArena&,
                                Tensor&, DeviceExecutionView, const Tensor*) {
    missing();
}

std::size_t qwen4_qsa_sparse_attention_workspace_bytes(std::int32_t, std::int32_t, std::int32_t,
                                                       DeviceExecutionView) {
    return 0;
}

void qwen4_qsa_masked_attention(const Tensor&, const Tensor&, const Tensor&, const Qwen4QsaRows&,
                                const Qwen4QsaSelection&, PagedKVBatchLayerView,
                                CausalAttentionExecutionEnvelope, WorkspaceArena&, Tensor&,
                                DeviceExecutionView, const Tensor*) {
    missing();
}

void qwen4_qsa_commit(std::span<const Tensor>, std::span<const Qwen4QsaIndexCache>,
                      const Qwen4QsaRows&, const Tensor&, cudaStream_t) {
    missing();
}
} // namespace ninferno::ops
