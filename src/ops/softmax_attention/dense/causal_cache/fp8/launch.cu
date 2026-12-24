#include "ops/softmax_attention/dense/causal_cache/fp8/launch.h"
#include "ops/softmax_attention/common/causal_column_chunks.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/instances.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/template_launch.cuh"
#include "ops/softmax_attention/dense/causal_cache/fp8/tiled_launch.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/softmax_attention/dense/causal_cache/fp8/prompt_launch.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"

namespace ninferno::ops::detail {
namespace {

template <class G, int Tokens, class Input, bool Writable>
void grouped(const CausalAttentionOperands& p, Fp8KvCacheView<Writable> cache, Input input,
             CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = Fp8KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_fp8_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked>(
            p, cache, input, partition, partial, stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, false>(
            p, cache.valid_columns, partition, partial, stream);
    };
    if (p.batch == 1) {
        if (cache.valid_columns)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    } else {
        if (cache.valid_columns)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    }
}

template <class G, class Input, bool Writable>
void grouped_instance(const CausalAttentionOperands& p, Fp8KvCacheView<Writable> cache, Input input,
                      CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    switch (p.width) {
#define NINFERNO_FP8_GROUPED(T)                                                                    \
    case T:                                                                                        \
        return grouped<G, T>(p, cache, input, partition, partial, stream)
        NINFERNO_FP8_GROUPED(1);
        NINFERNO_FP8_GROUPED(2);
        NINFERNO_FP8_GROUPED(3);
        NINFERNO_FP8_GROUPED(4);
        NINFERNO_FP8_GROUPED(5);
        NINFERNO_FP8_GROUPED(6);
        NINFERNO_FP8_GROUPED(7);
        NINFERNO_FP8_GROUPED(8);
#undef NINFERNO_FP8_GROUPED
    }
    throw std::logic_error("FP8 grouped plan exceeds the selected token tile");
}

template <class Input>
void execute_grouped(const Tensor& q, const Tensor& positions, float scale,
                     PagedKVBatchLayerView cache, const Tensor* valid, const Tensor* rows,
                     Input input, const Fp8KvCausalPlan& plan, WorkspaceArena& workspace,
                     Tensor& out, cudaStream_t stream, const __nv_bfloat16* gate = nullptr) {
    const auto view =
        make_quantized_causal_cache_view<Fp8KvCacheView<Input::writes_cache>>(cache, valid, rows);
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                                  plan.partition.capacity, plan.batch);
    auto p = make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys,
                                  cache.num_kv_heads);
    p.gate = gate;
    with_causal_geometry(plan.query_heads, plan.kv_heads, [&]<class G>() {
        grouped_instance<G>(p, view, input, plan.partition, partial.view(), stream);
    });
}

template <class G, int Tokens>
void parallel_grouped(const CausalAttentionOperands& p, Fp8KvReadView cache,
                      CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = Fp8KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_fp8_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked, false,
                                  CausalCachedInput, true>(p, cache, {}, partition, partial,
                                                           stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, false, true>(
            p, cache.valid_columns, partition, partial, stream);
    };
    if (p.places != nullptr) {
        // Columns beside a chain: one instance, whatever the rows.
        if constexpr (Tokens == Fp8KvCausalPlan::kTokenTile) {
            if (cache.valid_columns == nullptr)
                throw std::invalid_argument("FP8 attention: places need the live columns");
            launch_fp8_kv_grouped_mma<G, typename Instance::Schedule, true, true, false,
                                      CausalCachedInput, true, true>(p, cache, {}, partition,
                                                                     partial, stream);
            const auto merge = [&]<bool MultiBatch>() {
                launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, true, false,
                                            true>(p, cache.valid_columns, partition, partial,
                                                  stream);
            };
            return p.batch == 1 ? merge.template operator()<false>()
                                : merge.template operator()<true>();
        }
        throw std::logic_error("FP8 attention: places take the widest token tile");
    }
    if (p.batch == 1) {
        if (cache.valid_columns)
            invoke.template operator()<false, true>();
        else
            invoke.template operator()<false, false>();
    } else {
        if (cache.valid_columns)
            invoke.template operator()<true, true>();
        else
            invoke.template operator()<true, false>();
    }
}

void execute_parallel(const CausalAttentionOperands& p, Fp8KvReadView cache,
                      const Fp8KvCausalPlan& plan, WorkspaceArena& workspace, cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.launch_columns,
                                                  plan.partition.capacity, plan.batch);
    for_each_causal_column_chunk(
        p, cache.valid_columns, plan.launch_columns, workspace, stream,
        [&](const CausalAttentionOperands& part, const std::int32_t* valid) {
            auto view          = cache;
            view.valid_columns = valid;
            with_causal_geometry(plan.query_heads, plan.kv_heads, [&]<class G>() {
                parallel_grouped<G, Fp8KvCausalPlan::kTokenTile>(part, view, plan.partition,
                                                                 partial.view(), stream);
            });
        });
}

} // namespace

bool fp8_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                             const Tensor& positions, const Tensor& valid, const Tensor& rows,
                             float scale, PagedKVBatchLayerView cache,
                             CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                             Tensor& out, DeviceExecutionView execution, const Tensor* gate,
                             const Tensor* places) {
    const cudaStream_t stream = execution.stream;
    const auto* gate_data     = gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr;
    if (places == nullptr && causal_prompt_takes(KvCacheStorage::Fp8E4M3Row256, q.ne[3], q.ne[2],
                                                 kFp8KvGroupedMaxWidth)) {
        kv_cache_append_batch_launch(k, v, positions, valid, rows, cache, stream);
        fp8_kv_prompt(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                           cache.num_kv_heads),
                      make_quantized_causal_cache_view<Fp8KvCacheView<false>>(cache, &valid, &rows),
                      execution.multiprocessor_count, workspace, stream);
        return false;
    }
    auto plan = make_fp8_kv_causal_plan(q.ne[1], cache.num_kv_heads, q.ne[2], q.ne[3], envelope,
                                        execution.multiprocessor_count);
    // The same tiles and splits as the plan's own, over the cache.
    if (places != nullptr) { plan.family = Fp8KvFamily::ParallelGrouped; }
    if (plan.family != Fp8KvFamily::Grouped) {
        kv_cache_append_batch_launch(k, v, positions, valid, rows, cache, stream);
        auto p = make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                      cache.num_kv_heads);
        if (places) p.places = static_cast<const std::int32_t*>(places->data);
        const auto view =
            make_quantized_causal_cache_view<Fp8KvCacheView<false>>(cache, &valid, &rows);
        if (plan.family == Fp8KvFamily::Tiled) {
            fp8_kv_tiled_attention(p, view, plan.partition, workspace, stream);
            return false;
        }
        // The merge applies the gate as it stores (the BF16 and INT8 caches' store).
        p.gate = gate_data;
        execute_parallel(p, view, plan, workspace, stream);
        return true;
    }
    execute_grouped(q, positions, scale, cache, &valid, &rows,
                    CausalAppendInput{static_cast<const __nv_bfloat16*>(k.data),
                                      static_cast<const __nv_bfloat16*>(v.data)},
                    plan, workspace, out, stream, gate_data);
    return true;
}

void fp8_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                             const PagedKVLayerView& cache,
                             CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                             Tensor& out, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto view           = single_row_paged_kv_batch_view(cache);
    if (causal_prompt_takes(KvCacheStorage::Fp8E4M3Row256, 1, q.ne[2], kFp8KvGroupedMaxWidth)) {
        fp8_kv_prompt(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                           cache.num_kv_heads),
                      make_quantized_causal_cache_view<Fp8KvCacheView<false>>(view),
                      execution.multiprocessor_count, workspace, stream);
        return;
    }
    const auto plan = make_fp8_kv_causal_plan(q.ne[1], cache.num_kv_heads, q.ne[2], 1, envelope,
                                              execution.multiprocessor_count);
    if (plan.family == Fp8KvFamily::Tiled)
        fp8_kv_tiled_attention(make_causal_operands(q, positions, out, scale,
                                                    envelope.max_visible_keys, cache.num_kv_heads),
                               make_quantized_causal_cache_view<Fp8KvCacheView<false>>(view),
                               plan.partition, workspace, stream);
    else if (plan.family == Fp8KvFamily::ParallelGrouped)
        execute_parallel(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                              cache.num_kv_heads),
                         make_quantized_causal_cache_view<Fp8KvCacheView<false>>(view), plan,
                         workspace, stream);
    else
        execute_grouped(q, positions, scale, view, nullptr, nullptr, CausalCachedInput{}, plan,
                        workspace, out, stream);
}

} // namespace ninferno::ops::detail
