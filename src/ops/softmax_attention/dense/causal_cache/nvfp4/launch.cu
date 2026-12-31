#include "ops/softmax_attention/dense/causal_cache/nvfp4/launch.h"
#include "ops/softmax_attention/common/causal_column_chunks.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/instances.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/plan.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/template_launch.cuh"
#include "ops/kv_cache/append/launch.h"
#include "ops/softmax_attention/dense/causal_cache/nvfp4/prompt_launch.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"

#include <string>
#include <utility>

namespace ninferno::ops::detail {
namespace {

template <class G, int Tokens, class Input, bool Writable>
void grouped(const CausalAttentionOperands& p, Nvfp4KvCacheView<Writable> cache, Input input,
             CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = Nvfp4KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_nvfp4_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked>(
            p, cache, input, partition, partial, stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, true>(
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
void grouped_instance(const CausalAttentionOperands& p, Nvfp4KvCacheView<Writable> cache,
                      Input input, CausalKvPartition partition, CausalPartialView partial,
                      cudaStream_t stream) {
    switch (p.width) {
#define NINFERNO_NVFP4_GROUPED(T)                                                                  \
    case T:                                                                                        \
        return grouped<G, T>(p, cache, input, partition, partial, stream)
        NINFERNO_NVFP4_GROUPED(1);
        NINFERNO_NVFP4_GROUPED(2);
        NINFERNO_NVFP4_GROUPED(3);
        NINFERNO_NVFP4_GROUPED(4);
        NINFERNO_NVFP4_GROUPED(5);
        NINFERNO_NVFP4_GROUPED(6);
        NINFERNO_NVFP4_GROUPED(7);
        NINFERNO_NVFP4_GROUPED(8);
#undef NINFERNO_NVFP4_GROUPED
    }
    throw std::logic_error("NVFP4 grouped plan exceeds the selected token tile");
}

template <class Input>
void execute_grouped(const Tensor& q, const Tensor& positions, float scale,
                     PagedKVBatchLayerView cache, const Tensor* valid, const Tensor* rows,
                     Input input, const Nvfp4KvCausalPlan& plan, WorkspaceArena& workspace,
                     Tensor& out, cudaStream_t stream) {
    const auto view =
        make_quantized_causal_cache_view<Nvfp4KvCacheView<Input::writes_cache>>(cache, valid, rows);
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.width,
                                                  plan.partition.capacity, plan.batch);
    const auto p = make_causal_operands(q, positions, out, scale, plan.envelope.max_visible_keys,
                                        cache.num_kv_heads);
    with_causal_geometry(plan.query_heads, plan.kv_heads, [&]<class G>() {
        grouped_instance<G>(p, view, input, plan.partition, partial.view(), stream);
    });
}

template <class G, int Tokens>
void parallel_grouped(const CausalAttentionOperands& p, Nvfp4KvReadView cache,
                      CausalKvPartition partition, CausalPartialView partial, cudaStream_t stream) {
    using Instance    = Nvfp4KvGroupedInstance<G, Tokens>;
    const auto invoke = [&]<bool MultiBatch, bool Masked>() {
        launch_nvfp4_kv_grouped_mma<G, typename Instance::Schedule, MultiBatch, Masked, false,
                                    CausalCachedInput, true>(p, cache, {}, partition, partial,
                                                             stream);
        launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, Masked, true, true>(
            p, cache.valid_columns, partition, partial, stream);
    };
    if (p.places != nullptr) {
        // Columns beside a chain: one instance, whatever the rows.
        if constexpr (Tokens == Nvfp4KvCausalPlan::kTokenTile) {
            if (cache.valid_columns == nullptr)
                throw std::invalid_argument("NVFP4 attention: places need the live columns");
            launch_nvfp4_kv_grouped_mma<G, typename Instance::Schedule, true, true, false,
                                        CausalCachedInput, true, true>(p, cache, {}, partition,
                                                                       partial, stream);
            const auto merge = [&]<bool MultiBatch>() {
                launch_causal_natural_merge<G, typename Instance::Merge, MultiBatch, true, true,
                                            true>(p, cache.valid_columns, partition, partial,
                                                  stream);
            };
            return p.batch == 1 ? merge.template operator()<false>()
                                : merge.template operator()<true>();
        }
        throw std::logic_error("NVFP4 attention: places take the widest token tile");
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

template <class G>
void parallel_query_tile(int query_tile, const CausalAttentionOperands& p, Nvfp4KvReadView cache,
                         CausalKvPartition partition, CausalPartialView partial,
                         cudaStream_t stream) {
    switch (query_tile) {
#define NINFERNO_NVFP4_PARALLEL(T)                                                                 \
    case T:                                                                                        \
        return parallel_grouped<G, T>(p, cache, partition, partial, stream)
        NINFERNO_NVFP4_PARALLEL(5);
        NINFERNO_NVFP4_PARALLEL(6);
        NINFERNO_NVFP4_PARALLEL(7);
        NINFERNO_NVFP4_PARALLEL(8);
#undef NINFERNO_NVFP4_PARALLEL
    }
    throw std::logic_error("NVFP4 parallel plan exceeds its query tiles");
}

void execute_parallel(const CausalAttentionOperands& p, Nvfp4KvReadView cache,
                      const Nvfp4KvCausalPlan& plan, WorkspaceArena& workspace,
                      cudaStream_t stream) {
    auto scope         = workspace.scope();
    const auto partial = allocate_causal_partials(workspace, plan.query_heads, plan.launch_columns,
                                                  plan.partition.capacity, plan.batch);
    for_each_causal_column_chunk(
        p, cache.valid_columns, plan.launch_columns, workspace, stream,
        [&](const CausalAttentionOperands& part, const std::int32_t* valid) {
            auto view          = cache;
            view.valid_columns = valid;
            with_causal_geometry(plan.query_heads, plan.kv_heads, [&]<class G>() {
                parallel_query_tile<G>(plan.query_tile, part, view, plan.partition, partial.view(),
                                       stream);
            });
        });
}

template <class G, int Tokens, bool MultiBatch, bool Masked, class Input, bool ParallelQueries>
void slab_resources(std::vector<Nvfp4KvSlabKernelResources>& out) {
    using Instance = Nvfp4KvGroupedInstance<G, Tokens>;
    if constexpr (Instance::kSlab) {
        using S = typename Instance::Schedule;
        const auto kernel =
            nvfp4_kv_slab_mma_kernel<G, S, MultiBatch, Masked, Input, ParallelQueries>;
        Nvfp4KvSlabKernelResources r;
        r.name = "h" + std::to_string(G::QHeads) + "/" + std::to_string(G::KVHeads) +
                 " T=" + std::to_string(Tokens) + (Input::writes_cache ? " append" : " cached") +
                 (MultiBatch ? " batch" : "") + (Masked ? " masked" : "") +
                 (ParallelQueries ? " parallel" : "");
        r.dynamic_shared_bytes = S::kArenaBytes;
        r.threads              = S::kThreads;
        r.min_blocks           = S::kMinBlocks;
        cudaFuncAttributes attributes{};
        r.status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                        S::kArenaBytes);
        if (r.status == cudaSuccess) r.status = cudaFuncGetAttributes(&attributes, kernel);
        if (r.status == cudaSuccess)
            r.status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&r.blocks_per_sm, kernel,
                                                                     S::kThreads, S::kArenaBytes);
        r.registers           = attributes.numRegs;
        r.local_bytes         = attributes.localSizeBytes;
        r.static_shared_bytes = attributes.sharedSizeBytes;
        out.push_back(std::move(r));
    }
}

} // namespace

void nvfp4_kv_append_attention(const Tensor& q, const Tensor& k, const Tensor& v,
                               const Tensor& positions, const Tensor& valid, const Tensor& rows,
                               float scale, PagedKVBatchLayerView cache,
                               CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                               Tensor& out, DeviceExecutionView execution, const Tensor* places) {
    const cudaStream_t stream = execution.stream;
    if (causal_prompt_takes(KvCacheStorage::Nvfp4Group16, q.ne[3], q.ne[2],
                            kNvfp4KvGroupedMaxWidth)) {
        kv_cache_append_batch_launch(k, v, positions, valid, rows, cache, stream);
        nvfp4_kv_prompt(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                             cache.num_kv_heads),
                        make_quantized_causal_cache_view<Nvfp4KvReadView>(cache, &valid, &rows),
                        execution.multiprocessor_count, workspace, stream);
        return;
    }
    auto plan = make_nvfp4_kv_causal_plan(q.ne[1], cache.num_kv_heads, q.ne[2], q.ne[3], envelope,
                                          execution.multiprocessor_count);
    // The same tiles and splits as the plan's own, over the cache.
    if (places != nullptr) {
        plan.family     = Nvfp4KvFamily::ParallelGrouped;
        plan.query_tile = Nvfp4KvCausalPlan::kTokenTile;
    }
    if (plan.family != Nvfp4KvFamily::Grouped) {
        kv_cache_append_batch_launch(k, v, positions, valid, rows, cache, stream);
        auto p = make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                      cache.num_kv_heads);
        if (places) p.places = static_cast<const std::int32_t*>(places->data);
        const auto view =
            make_quantized_causal_cache_view<Nvfp4KvCacheView<false>>(cache, &valid, &rows);
        execute_parallel(p, view, plan, workspace, stream);
    } else {
        execute_grouped(q, positions, scale, cache, &valid, &rows,
                        CausalAppendInput{static_cast<const __nv_bfloat16*>(k.data),
                                          static_cast<const __nv_bfloat16*>(v.data)},
                        plan, workspace, out, stream);
    }
}

void nvfp4_kv_cached_attention(const Tensor& q, const Tensor& positions, float scale,
                               const PagedKVLayerView& cache,
                               CausalAttentionExecutionEnvelope envelope, WorkspaceArena& workspace,
                               Tensor& out, DeviceExecutionView execution) {
    const cudaStream_t stream = execution.stream;
    const auto view           = single_row_paged_kv_batch_view(cache);
    if (causal_prompt_takes(KvCacheStorage::Nvfp4Group16, 1, q.ne[2], kNvfp4KvGroupedMaxWidth)) {
        nvfp4_kv_prompt(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                             cache.num_kv_heads),
                        make_quantized_causal_cache_view<Nvfp4KvReadView>(view),
                        execution.multiprocessor_count, workspace, stream);
        return;
    }
    const auto plan = make_nvfp4_kv_causal_plan(q.ne[1], cache.num_kv_heads, q.ne[2], 1, envelope,
                                                execution.multiprocessor_count);
    if (plan.family == Nvfp4KvFamily::ParallelGrouped)
        execute_parallel(make_causal_operands(q, positions, out, scale, envelope.max_visible_keys,
                                              cache.num_kv_heads),
                         make_quantized_causal_cache_view<Nvfp4KvCacheView<false>>(view), plan,
                         workspace, stream);
    else
        execute_grouped(q, positions, scale, view, nullptr, nullptr, CausalCachedInput{}, plan,
                        workspace, out, stream);
}

std::vector<Nvfp4KvSlabKernelResources> nvfp4_kv_slab_kernel_resources() {
    std::vector<Nvfp4KvSlabKernelResources> out;
    // The instances grouped_instance (tokens 1..8, append and cached) and parallel_query_tile
    // (5..8, cached) launch, as their variants (multi-batch, masked).
    const auto variants = [&]<class G, int Tokens, class Input, bool ParallelQueries>() {
        slab_resources<G, Tokens, false, false, Input, ParallelQueries>(out);
        slab_resources<G, Tokens, false, true, Input, ParallelQueries>(out);
        slab_resources<G, Tokens, true, false, Input, ParallelQueries>(out);
        slab_resources<G, Tokens, true, true, Input, ParallelQueries>(out);
    };
    const auto geometry = [&]<class G>() {
        [&]<int... T>(std::integer_sequence<int, T...>) {
            (variants.template operator()<G, T + 1, CausalAppendInput, false>(), ...);
            (variants.template operator()<G, T + 1, CausalCachedInput, false>(), ...);
        }(std::make_integer_sequence<int, Nvfp4KvCausalPlan::kTokenTile>{});
        [&]<int... T>(std::integer_sequence<int, T...>) {
            (variants.template operator()<G, T + 5, CausalCachedInput, true>(), ...);
        }(std::make_integer_sequence<int, 4>{});
    };
#define NINFERNO_NVFP4_SLAB_GEOMETRY(Q, KV)                                                        \
    geometry.template operator()<CausalGeometry<kCausalHeadDim, (Q), (KV)>>();
    NINFERNO_CAUSAL_GEOMETRIES(NINFERNO_NVFP4_SLAB_GEOMETRY)
#undef NINFERNO_NVFP4_SLAB_GEOMETRY
    return out;
}

} // namespace ninferno::ops::detail
