// ninferno::ops - Qwen4 QSA attention through the dense kernels with the selection's per-row
// block bitmap as a key mask, or through the sparse kernels over the selected blocks only.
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
#include "ops/softmax_attention/common/causal_tiled_merge.cuh"
#include "ops/softmax_attention/common/mxfp8_tiled_launch.cuh"
#include "ops/softmax_attention/dense/causal_cache/fp8/instances.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/operands.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/tile_io.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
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

// The path of a call over FP8 keys, a fixed rule of its shape (never of the data): the kernel that
// multiplies less. The dense prompt kernel with the key mask multiplies a row by every visible key,
// N - W / 2 of them on average in a call of W rows ending at N keys, and does no less for a few
// rows than for half a tile's 64. The union-sparse kernel takes 8 rows at a time over the union of
// their blocks: for rows choosing their 513 blocks independently (a real text's neighbours overlap
// more) U(N) = N (1 - (1 - 2052 / N)^8) keys. A row by a key costs it 1.5x. Measured on the RTX
// 4070 Ti and the RTX 4060 Ti, 244 shapes of 16 to 2048 rows, 1.5K to 24K keys, rows choosing
// nearly alike and far apart; us, dense / sparse on the RTX 4070 Ti at 6K keys, rows far apart:
//   W   16:  163 /   71
//   W   48:  157 /  187
//   W  256:  339 /  807
//   W 2048: 2785 / 4809
// Any ratio from 1.4 to 1.6 loses 5.4 % to the better kernel by the mean of the shapes, the
// union-sparse kernel alone 33 %.
//
// INT8 keys have the row kernel at every width and length: a row's bytes then follow the row alone.
constexpr int kDenseMaskedLeastRows      = kMxfp8TiledQueryRows / 2;
constexpr int kSparseGroupRows           = 8;
constexpr double kSparseOverDenseProduct = 1.5;

bool dense_masked_takes(KvCacheStorage storage, int width, std::uint32_t max_visible) {
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if (invariant_routes_active() || storage != KvCacheStorage::Fp8E4M3Row256) { return false; }
    const double n      = std::max<double>(max_visible, 1.0);
    const double row    = std::min(n, 4.0 * (kQwen4QsaTopPools + 1));
    const double unions = n * (1.0 - std::pow(1.0 - row / n, kSparseGroupRows));
    const int grouped   = (width + kSparseGroupRows - 1) / kSparseGroupRows * kSparseGroupRows;
    return kSparseOverDenseProduct * grouped * unions >=
           std::max(width, kDenseMaskedLeastRows) * std::max(1.0, n - width / 2.0);
#else
    (void)storage, (void)width, (void)max_visible;
    return false; // the tiled kernel needs sm_80
#endif
}

#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
// The MXFP8 tiled prompt kernel and its merge with the selection as a key mask, one sequence a
// launch. The caller appended the rows.
void fp8_dense_masked(const Tensor& q, const Qwen4QsaRows& rows, const SelectionView& s,
                      const PagedKVBatchLayerView& cache, std::uint32_t max_visible,
                      WorkspaceArena& workspace, Tensor& out, DeviceExecutionView execution) {
    const int width = q.ne[2], batch = q.ne[3];
    const Tensor* valid = rows.valid_columns.data ? &rows.valid_columns : nullptr;
    for (int b = 0; b < batch; ++b) {
        const std::int64_t q_offset = std::int64_t(b) * width * 16 * 256;
        const CausalAttentionOperands p{static_cast<const __nv_bfloat16*>(q.data) + q_offset,
                                        static_cast<const std::int32_t*>(rows.positions.data) +
                                            std::int64_t(b) * width,
                                        static_cast<__nv_bfloat16*>(out.data) + q_offset,
                                        0.0625F,
                                        width,
                                        1,
                                        static_cast<int>(max_visible),
                                        256,
                                        16,
                                        2};
        const CausalKeyBlockMask mask{s.row_blocks + std::int64_t(b) * width * s.words, s.words};
        auto view = make_quantized_causal_cache_view<Fp8KvReadView>(cache, valid, &rows.table_rows);
        view.table_rows += b;
        if (view.valid_columns) view.valid_columns += b;
        auto scope           = workspace.scope();
        auto partition       = mxfp8_tiled_partition(16, width, static_cast<int>(max_visible),
                                                     execution.multiprocessor_count);
        // Never an exact call's (dense_masked_takes), whose bytes must not follow the scratch.
        partition.target =
            std::max(splits_in(workspace, std::int64_t(16) * width, partition.capacity), 1);
        partition.capacity = partition.active(static_cast<int>(max_visible));
        const auto partial = allocate_causal_partials(workspace, 16, width, partition.capacity, 1);
        launch_mxfp8_kv_tiled_mma<G, Fp8KvTiledInstance, Fp8KvTiledValues, Fp8KvReadView, true>(
            p, view, partition, partial.view(), execution.stream, mask);
        launch_causal_tiled_merge<G, false>(p, view.valid_columns, partition, partial.view(),
                                            execution.stream);
    }
}
#endif

// FP8 / INT8 KV (and any storage at 24 query heads): the rows' K/V appended once, then the
// storage's sparse kernel or, over FP8 keys with 16 heads, the dense prompt kernel with the key
// mask, from the same selection.
void sparse_or_quantized_masked_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                                          const Qwen4QsaRows& rows,
                                          const Qwen4QsaSelection& selection,
                                          const PagedKVBatchLayerView& cache,
                                          WorkspaceArena& workspace,
                                          CausalAttentionExecutionEnvelope envelope, Tensor& out,
                                          DeviceExecutionView execution, const Tensor* gate) {
    constexpr const char* op = "qwen4_qsa_masked_attention";
    const int width = q.ne[2], batch = q.ne[3], heads = q.ne[1];
    if (q.dtype != DType::BF16 || k.dtype != DType::BF16 || v.dtype != DType::BF16 ||
        out.dtype != DType::BF16 || cache.head_dim != 256 || cache.num_kv_heads != 2 ||
        (heads != 16 && heads != 24) || (gate && gate->dtype != DType::BF16) ||
        static_cast<std::int64_t>(envelope.max_visible_keys) > selection.max_keys)
        throw std::invalid_argument(std::string(op) + ": invalid operands");
    require_shape(q, 256, heads, width, batch, op, "q");
    require_shape(out, 256, heads, width, batch, op, "out");
    require_shape(k, 256, 2, width, batch, op, "k");
    require_shape(v, 256, 2, width, batch, op, "v");
    require_contiguous_nonnull(q, op, "q");
    require_contiguous_nonnull(out, op, "out");
    if (gate) {
        require_shape(*gate, 256, heads, width, batch, op, "gate");
        require_contiguous_nonnull(*gate, op, "gate");
    }
    const auto r = rows_view(rows, width, batch, op);
    const auto s = selection_view(selection, width, batch, op);
    kv_cache_append_batch_launch(k, v, rows.positions, rows.valid_columns, rows.table_rows, cache,
                                 execution.stream);
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if (heads == 16 && dense_masked_takes(cache.storage, width, envelope.max_visible_keys)) {
        fp8_dense_masked(q, rows, s, cache, envelope.max_visible_keys, workspace, out, execution);
        if (gate) sigmoid_mul(*gate, out, execution.stream);
        return;
    }
#endif
    auto scope = workspace.scope();
    sparse_attention_cached(static_cast<const __nv_bfloat16*>(q.data), heads, r, s.row_blocks,
                            s.words, selection.max_keys, cache, workspace,
                            gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr,
                            static_cast<__nv_bfloat16*>(out.data), execution);
}

} // namespace
} // namespace detail::qsa

std::size_t qwen4_qsa_masked_attention_workspace_bytes(KvCacheStorage storage,
                                                       CausalAttentionExecutionEnvelope envelope,
                                                       std::int32_t width, std::int32_t batch,
                                                       std::int32_t heads,
                                                       DeviceExecutionView execution) {
    const std::size_t sparse = detail::qsa::sparse_attention_cached_bytes(
        storage, static_cast<std::int32_t>(envelope.max_visible_keys), width, batch, heads,
        execution);
    if (heads != 16) return sparse; // the sparse kernel at every storage and width
    if (storage == KvCacheStorage::Int8Group64) return sparse; // the dense path takes none
    if (storage == KvCacheStorage::Fp8E4M3Row256)
        return std::max(sparse,
                        // the FP8 dense path's split partials (one sequence a launch)
                        detail::mxfp8_tiled_workspace_bytes(
                            16, width, width, static_cast<int>(envelope.max_visible_keys),
                            execution.multiprocessor_count));
    if (width > 256) return 0; // the tiled kernels take no workspace
    return detail::bf16_kv_plan_workspace_bytes(16, 2, batch, width, width, envelope,
                                                execution.multiprocessor_count);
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
    if (cache.storage != KvCacheStorage::BFloat16 || q.ne[1] != 16) {
        sparse_or_quantized_masked_attention(q, k, v, rows, selection, cache, workspace, envelope,
                                             out, execution, gate);
        return;
    }
    if (invariant_routes_active())
        throw std::invalid_argument(std::string(op) + ": not under the invariant route profile");
    const auto r = rows_view(rows, width, batch, op);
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
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    // AQ: two rows' union takes at most twice a row's blocks. Four warps repeat QK and
    // divide PV, at most five rows' worth of products. Leave room for scattered page reads
    // and for enough pairs (two CTAs each) to fill the board.
    constexpr int kKeysPerRow = (kTopPools + 1) * kPool;
    if (batch == 1 && width >= 512 &&
        std::int64_t(envelope.max_visible_keys) * 2 - width >= 48 * kKeysPerRow) {
        bf16_pair_attention_cached(q, r, s, cache, out, stream);
        if (gate) sigmoid_mul(*gate, out, stream);
        return;
    }
#else
    (void)r;
#endif
    const CausalKeyBlockMask mask{s.row_blocks, s.words};
    const auto plan =
        make_bf16_kv_causal_plan(16, 2, width, batch, envelope, execution.multiprocessor_count);
    const Tensor* valid = rows.valid_columns.data ? &rows.valid_columns : nullptr;
    // A narrow call whose partials the scratch of the widest does not hold runs without any. Not an
    // exact call (refused above): this one's bytes may follow the scratch.
    const std::int64_t partial_rows = std::int64_t(16) * width * batch;
    if (!plan.grouped() ||
        splits_in(workspace, partial_rows, plan.partition.capacity) < plan.partition.capacity) {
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
