// ninferno::ops - Qwen4 QSA attention through the dense BF16 causal kernels with the selection's
// per-row block bitmap as a key mask (M2a): any width, prefill included.
#include "ninferno/ops/prefill_routes.h"
#include "ninferno/ops/qwen4_qsa.h"
#include "ninferno/ops/sigmoid_mul.h"

#include "core/device.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/qwen4_qsa/rows.h"
#include "ops/qwen4_qsa/sparse_attention.h"
#include "ops/softmax_attention/common/key_block_mask.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/template_launch.cuh"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace ninferno::ops {
namespace detail::qsa {
namespace {

using G = CausalGeometry<kCausalHeadDim, 16, 2>;

template <Bf16KvInstance Instance, bool MultiBatch, bool Masked>
void grouped(const CausalAttentionOperands& p, Bf16KvReadView cache, const Bf16KvCausalPlan& plan,
             CausalPartialView partial, CausalKeyBlockMask mask, cudaStream_t stream) {
    using S = typename Bf16KvInstanceTraits<Instance>::Schedule;
    launch_bf16_kv_grouped_mma<G, S, MultiBatch, Masked, false, CausalCachedInput, false, true>(
        p, cache, CausalCachedInput{}, plan.partition, partial, stream, mask);
    launch_bf16_kv_merge<G, Bf16KvMergeSchedule<256>, MultiBatch, Masked, false, false>(
        p, cache, plan.partition, partial, stream);
}

template <Bf16KvInstance Instance>
void grouped_instance(const CausalAttentionOperands& p, Bf16KvReadView cache,
                      const Bf16KvCausalPlan& plan, CausalPartialView partial,
                      CausalKeyBlockMask mask, cudaStream_t stream) {
    if (p.batch == 1) {
        if (cache.valid_columns)
            grouped<Instance, false, true>(p, cache, plan, partial, mask, stream);
        else
            grouped<Instance, false, false>(p, cache, plan, partial, mask, stream);
    } else {
        if (cache.valid_columns)
            grouped<Instance, true, true>(p, cache, plan, partial, mask, stream);
        else
            grouped<Instance, true, false>(p, cache, plan, partial, mask, stream);
    }
}

constexpr int kChunk = kQwen4QsaMaxSparseRows;

// FP8 / INT8 KV (the dense kernels take no key mask there): the rows' K/V appended once, then the
// union-sparse attention over column chunks of 16 rows of each sequence, from the same selection.
void quantized_masked_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Qwen4QsaRows& rows, const Qwen4QsaSelection& selection,
                                const PagedKVBatchLayerView& cache, WorkspaceArena& workspace,
                                Tensor& out, DeviceExecutionView execution, const Tensor* gate) {
    constexpr const char* op = "qwen4_qsa_masked_attention";
    const int width = q.ne[2], batch = q.ne[3];
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || cache.head_dim != 256 || cache.num_kv_heads != 2 ||
        (gate && gate->dtype != DType::BF16))
        throw std::invalid_argument(std::string(op) + ": invalid operands");
    require_shape(q, 256, 16, width, batch, op, "q");
    require_shape(out, 256, 16, width, batch, op, "out");
    require_shape(k, 256, 2, width, batch, op, "k");
    require_shape(v, 256, 2, width, batch, op, "v");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(out, op, "out");
    if (gate) {
        require_shape(*gate, 256, 16, width, batch, op, "gate");
        require_contiguous_nonnull(*gate, op, "gate");
    }
    const auto all = rows_view(rows, width, batch, op);
    const auto s   = selection_view(selection, width, batch, op);
    kv_cache_append_batch_launch(k, v, rows.positions, rows.valid_columns, rows.table_rows, cache,
                                 execution.stream);
    auto scope     = workspace.scope();
    auto* count    = static_cast<std::int32_t*>(workspace.alloc(DType::I32, {1}).data);
    const auto* qp = static_cast<const __nv_bfloat16*>(q.data);
    auto* op_out   = static_cast<__nv_bfloat16*>(out.data);
    const auto* gp = gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr;
    for (int b = 0; b < batch; ++b)
        for (int c0 = 0; c0 < width; c0 += kChunk) {
            auto inner            = workspace.scope();
            RowsView r            = all;
            r.width               = std::min(kChunk, width - c0);
            r.batch               = 1;
            r.column0             = c0;
            r.positions           = all.positions + b * width + c0;
            r.valid               = all.valid ? all.valid + b : nullptr;
            r.table_rows          = all.table_rows + b;
            const std::int64_t at = (std::int64_t(b) * width + c0) * 16 * 256;
            sparse_attention_cached(qp + at, r,
                                    s.row_blocks + (std::int64_t(b) * width + c0) * s.words,
                                    s.words, count, selection.max_keys, cache, workspace,
                                    gp ? gp + at : nullptr, op_out + at, execution);
        }
}

} // namespace
} // namespace detail::qsa

std::size_t qwen4_qsa_masked_attention_workspace_bytes(KvCacheStorage storage,
                                                       CausalAttentionExecutionEnvelope envelope,
                                                       std::int32_t width, std::int32_t batch,
                                                       DeviceExecutionView execution) {
    if (storage != KvCacheStorage::BFloat16)
        return 256 + detail::qsa::sparse_attention_cached_bytes(
                         static_cast<std::int32_t>(envelope.max_visible_keys),
                         std::min(width, kQwen4QsaMaxSparseRows), 1, execution);
    if (width > 256) return 0; // the tiled kernels take no workspace
    return causal_softmax_attention_workspace_capacity_bytes({256, 16, 2}, storage, envelope, batch,
                                                             width, width, execution);
}

void qwen4_qsa_masked_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                const Qwen4QsaRows& rows, const Qwen4QsaSelection& selection,
                                PagedKVBatchLayerView cache,
                                CausalAttentionExecutionEnvelope envelope,
                                WorkspaceArena& workspace, Tensor& out,
                                DeviceExecutionView execution, const Tensor* gate) {
    using namespace detail;
    using namespace detail::qsa;
    constexpr const char* op = "qwen4_qsa_masked_attention";
    const int width = q.ne[2], batch = q.ne[3];
    if (cache.storage != KvCacheStorage::BFloat16) {
        quantized_masked_attention(q, k, v, rows, selection, cache, workspace, out, execution,
                                   gate);
        return;
    }
    if (invariant_routes_active())
        throw std::invalid_argument(std::string(op) + ": not under the invariant route profile");
    (void)rows_view(rows, width, batch, op);
    const auto s = selection_view(selection, width, batch, op);
    if (static_cast<std::int64_t>(envelope.max_visible_keys) > selection.max_keys)
        throw std::invalid_argument(std::string(op) +
                                    ": the selection is shorter than the envelope");
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16)
        throw std::invalid_argument(std::string(op) + ": q/k/v/out must be BF16");
    require_shape(q, 256, 16, width, batch, op, "q");
    require_shape(out, 256, 16, width, batch, op, "out");
    require_shape(k, 256, 2, width, batch, op, "k");
    require_shape(v, 256, 2, width, batch, op, "v");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(out, op, "out");
    if (cache.head_dim != 256 || cache.num_kv_heads != 2 ||
        envelope.max_visible_keys > static_cast<std::uint32_t>(cache.block_tables.ne[0]) * 64U ||
        envelope.min_visible_keys == 0 || envelope.min_visible_keys > envelope.max_visible_keys)
        throw std::invalid_argument(std::string(op) + ": invalid cache or envelope");

    const cudaStream_t stream = execution.stream;
    kv_cache_append_batch_launch(k, v, rows.positions, rows.valid_columns, rows.table_rows, cache,
                                 stream);
    const CausalKeyBlockMask mask{s.row_blocks, s.words};
    const auto plan =
        make_bf16_kv_causal_plan(16, 2, width, batch, envelope, execution.multiprocessor_count);
    const Tensor* valid = rows.valid_columns.data ? &rows.valid_columns : nullptr;
    if (!plan.grouped()) {
        // The tiled kernels take one sequence a launch.
        for (int b = 0; b < batch; ++b) {
            const std::int64_t q_offset = std::int64_t(b) * width * 16 * 256;
            CausalAttentionOperands p{static_cast<const __nv_bfloat16*>(q.data) + q_offset,
                                      static_cast<const std::int32_t*>(rows.positions.data) +
                                          std::int64_t(b) * width,
                                      static_cast<__nv_bfloat16*>(out.data) + q_offset,
                                      0.0625F,
                                      width,
                                      1,
                                      static_cast<int>(envelope.max_visible_keys),
                                      256,
                                      16,
                                      2};
            auto view = bf16_kv_cache_view<false>(cache, valid, &rows.table_rows);
            view.table_rows += b;
            if (view.valid_columns) view.valid_columns += b;
            CausalKeyBlockMask row_mask = mask;
            row_mask.bits += std::int64_t(b) * width * s.words;
            if (plan.instance == Bf16KvInstance::Tiled128)
                launch_bf16_kv_tiled_mma<
                    G, Bf16KvInstanceTraits<Bf16KvInstance::Tiled128>::Schedule, true>(
                    p, view, stream, row_mask);
            else
                launch_bf16_kv_tiled_mma<G, Bf16KvInstanceTraits<Bf16KvInstance::Tiled64>::Schedule,
                                         true>(p, view, stream, row_mask);
        }
    } else {
        if (plan.launch_columns < width || plan.partition.aligned)
            throw std::logic_error(std::string(op) + ": chunked or aligned plan");
        auto scope = workspace.scope();
        auto storage =
            allocate_causal_partials(workspace, 16, width, plan.partition.capacity, batch);
        const auto p =
            make_causal_operands(q, rows.positions, out, 0.0625F, envelope.max_visible_keys, 2);
        const auto view = bf16_kv_cache_view<false>(cache, valid, &rows.table_rows);
        switch (plan.instance) {
        case Bf16KvInstance::GroupedDecode:
            grouped_instance<Bf16KvInstance::GroupedDecode>(p, view, plan, storage.view(), mask,
                                                            stream);
            break;
        case Bf16KvInstance::Grouped32:
            grouped_instance<Bf16KvInstance::Grouped32>(p, view, plan, storage.view(), mask,
                                                        stream);
            break;
        default:
            grouped_instance<Bf16KvInstance::Grouped64>(p, view, plan, storage.view(), mask,
                                                        stream);
            break;
        }
    }
    if (gate) sigmoid_mul(*gate, out, stream);
}

} // namespace ninferno::ops
