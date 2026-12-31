#include "ops/softmax_attention/dense/causal_cache/bf16/launch.h"
#include "ops/softmax_attention/common/causal_column_chunks.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/narrow_split.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/template_launch.cuh"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/kv_cache/append/launch.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/prompt_launch.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"

namespace ninferno::ops::detail {
namespace {

template <class G, Bf16KvInstance Instance, bool Writable, class Input>
void grouped(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache, Input input,
             const Bf16KvCausalPlan& plan, CausalPartialView partial, cudaStream_t stream) {
    using S           = typename Bf16KvInstanceTraits<Instance>::Schedule;
    // The invariant route profile runs Grouped32 only (make_bf16_kv_causal_plan).
    constexpr bool aligned_capable = Instance == Bf16KvInstance::Grouped32;
    // Volta has no BF16 MMA: its width-1 decode takes the key-major kernel (#877), with the same
    // partials and merge.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH < 75
    constexpr bool volta = Instance == Bf16KvInstance::GroupedDecode && kBf16KvVoltaKeyMajor<G>;
#else
    constexpr bool volta = false;
#endif
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        if constexpr (volta) {
            launch_bf16_kv_key_major_volta<G, MultiBatch, Masked, Writable, Input>(
                p, cache, input, plan.partition, partial, stream);
        } else {
#if NINFERNO_BUILD_ARCH >= 80
            if constexpr (aligned_capable) {
                if (plan.narrow_split)
                    launch_causal_narrow_split<Bf16NarrowSplit<G>, MultiBatch, Masked, Writable>(
                        p, cache, input, plan.partition.capacity, partial, stream);
            }
#endif
            if (!plan.narrow_split)
                launch_bf16_kv_grouped_mma<G, S, MultiBatch, Masked, Writable, Input,
                                           aligned_capable>(p, cache, input, plan.partition,
                                                            partial, stream);
        }
        launch_bf16_kv_merge<G, Bf16KvMergeSchedule<256>, MultiBatch, Masked, Writable,
                             aligned_capable>(p, cache, plan.partition, partial, stream);
    };
    if (p.places != nullptr) {
        // Columns beside a chain: one instance, whatever the rows.
        if constexpr (Writable && Instance != Bf16KvInstance::GroupedDecode) {
            if (cache.valid_columns == nullptr)
                throw std::invalid_argument("BF16 attention: places need the live columns");
            launch_bf16_kv_grouped_mma<G, S, true, true, Writable, Input, false, false, true>(
                p, cache, input, plan.partition, partial, stream);
            const auto merge = [&]<bool MultiBatch>() {
                launch_bf16_kv_merge<G, Bf16KvMergeSchedule<256>, MultiBatch, true, Writable,
                                     aligned_capable>(p, cache, plan.partition, partial, stream);
            };
            return p.batch == 1 ? merge.template operator()<false>()
                                : merge.template operator()<true>();
        }
        throw std::logic_error("BF16 attention: places need a call that appends two columns");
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

template <class G, bool Writable, class Input>
void grouped_instance(const CausalAttentionOperands& p, Bf16KvCacheView<Writable> cache,
                      Input input, const Bf16KvCausalPlan& plan, CausalPartialView partial,
                      cudaStream_t stream) {
    switch (plan.instance) {
    case Bf16KvInstance::GroupedDecode:
        return grouped<G, Bf16KvInstance::GroupedDecode>(p, cache, input, plan, partial, stream);
    case Bf16KvInstance::Grouped32:
        return grouped<G, Bf16KvInstance::Grouped32>(p, cache, input, plan, partial, stream);
    case Bf16KvInstance::Grouped64:
        return grouped<G, Bf16KvInstance::Grouped64>(p, cache, input, plan, partial, stream);
    default:
        throw std::logic_error("BF16 grouped launch received a tiled plan");
    }
}

// The tiled plans, below sm_80 alone: from there on the prompt kernel takes their calls
// (causal_prompt_takes).
void tiled(const CausalAttentionOperands& p, Bf16KvReadView cache, const Bf16KvCausalPlan& plan,
           cudaStream_t stream) {
#if NINFERNO_BUILD_ARCH < 80
    const auto invoke = [&]<class G>() {
        if (plan.instance == Bf16KvInstance::Tiled128)
            launch_bf16_kv_tiled_mma<
                G, typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled128>::Schedule>(p, cache,
                                                                                      stream);
        else
            launch_bf16_kv_tiled_mma<
                G, typename Bf16KvInstanceTraits<Bf16KvInstance::Tiled64>::Schedule>(p, cache,
                                                                                     stream);
    };
    with_causal_geometry(p.query_heads, p.kv_heads, invoke);
#else
    (void)p, (void)cache, (void)plan, (void)stream;
    throw std::logic_error("BF16 attention: a tiled plan where the prompt kernel serves");
#endif
}

template <class Input>
void execute_grouped(const Tensor& q, Input input, const Tensor& positions, float scale,
                     PagedKVBatchLayerView cache, const Tensor* valid, const Tensor* rows,
                     const Bf16KvCausalPlan& plan, WorkspaceArena& workspace, Tensor& out,
                     cudaStream_t stream, const __nv_bfloat16* gate = nullptr,
                     const std::int32_t* places = nullptr) {
    auto scope      = workspace.scope();
    auto storage    = allocate_causal_partials(workspace, plan.query_heads, plan.launch_columns,
                                               plan.partition.capacity, plan.batch);
    auto p          = make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys,
                                           cache.num_kv_heads);
    p.gate          = gate;
    p.places           = places;
    const auto view = bf16_kv_cache_view<Input::writes_cache>(cache, valid, rows);
    const auto partial = storage.view();
    // A chunked call reads its keys from the cache (bf16_kv_append_attention appends them first).
    if constexpr (Input::writes_cache) {
        if (plan.launch_columns < plan.width)
            throw std::logic_error("BF16 chunked attention appends its keys before the chunks");
    }
    for_each_causal_column_chunk(
        p, view.valid_columns, plan.launch_columns, workspace, stream,
        [&](const CausalAttentionOperands& part, const std::int32_t* valid_columns) {
            auto chunk_view          = view;
            chunk_view.valid_columns = valid_columns;
            with_causal_geometry(p.query_heads, p.kv_heads, [&]<class G>() {
                grouped_instance<G>(part, chunk_view, input, plan, partial, stream);
            });
        });
}
} // namespace

bool bf16_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                              const Tensor& positions, const Tensor& valid_columns,
                              const Tensor& table_rows, float scale, PagedKVBatchLayerView cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution, const Tensor* gate,
                              const Tensor* places) {
    const cudaStream_t stream = execution.stream;
    if (causal_prompt_takes(KvCacheStorage::BFloat16, q.ne[3], q.ne[2],
                            bf16_kv_grouped_max_width(q.ne[3]))) {
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
        bf16_kv_prompt(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                            cache.num_kv_heads),
                       bf16_kv_cache_view<false>(cache, &valid_columns, &table_rows),
                       execution.multiprocessor_count, workspace, stream);
        return false;
    }
    const auto plan = make_bf16_kv_causal_plan(q.ne[1], cache.num_kv_heads, q.ne[2], q.ne[3],
                                               envelope, execution.multiprocessor_count);
    if (!plan.grouped()) {
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
        tiled(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                   cache.num_kv_heads),
              bf16_kv_cache_view<false>(cache, &valid_columns, &table_rows), plan, stream);
        return false;
    }
    if (plan.launch_columns < plan.width) {
        kv_cache_append_batch_launch(k, v, positions, valid_columns, table_rows, cache, stream);
        execute_grouped(q, CausalCachedInput{}, positions, scale, cache, &valid_columns,
                        &table_rows, plan, workspace, out, stream,
                        gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr);
        return true;
    }
    execute_grouped(q,
                    CausalAppendInput{static_cast<const __nv_bfloat16*>(k.data),
                                      static_cast<const __nv_bfloat16*>(v.data)},
                    positions, scale, cache, &valid_columns, &table_rows, plan, workspace, out,
                    stream, gate ? static_cast<const __nv_bfloat16*>(gate->data) : nullptr,
                    places ? static_cast<const std::int32_t*>(places->data) : nullptr);
    return true;
}

void bf16_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                              const PagedKVLayerView& cache,
                              CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                              Tensor& out, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto view           = single_row_paged_kv_batch_view(cache);
    if (causal_prompt_takes(KvCacheStorage::BFloat16, 1, q.ne[2], bf16_kv_grouped_max_width(1))) {
        bf16_kv_prompt(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                            cache.num_kv_heads),
                       bf16_kv_cache_view<false>(view), execution.multiprocessor_count, workspace,
                       stream);
        return;
    }
    const auto plan = make_bf16_kv_causal_plan(q.ne[1], cache.num_kv_heads, q.ne[2], 1, envelope,
                                               execution.multiprocessor_count);
    if (!plan.grouped()) {
        tiled(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                   cache.num_kv_heads),
              bf16_kv_cache_view<false>(view), plan, stream);
    } else {
        execute_grouped(q, CausalCachedInput{}, positions, scale, view, nullptr, nullptr, plan,
                        workspace, out, stream);
    }
}
} // namespace ninferno::ops::detail
