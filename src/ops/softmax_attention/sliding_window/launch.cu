#include "ops/softmax_attention/sliding_window/launch.h"
#include "ops/softmax_attention/sliding_window/route.h"

#include "core/device.h"
#include "ops/softmax_attention/sliding_window/kernel.cuh"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail {
namespace {

template <class Geo, int Tokens, class Launch>
void dispatch_token_case(Launch&& launch) {
    launch.template operator()<Tokens, kContextQueryWarps<Geo, Tokens>>();
}

template <class Geo, class Launch>
void dispatch_tokens(std::int32_t tokens, Launch&& launch) {
    switch (tokens) {
#define NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(TOKENS)                                       \
    case TOKENS:                                                                                   \
        dispatch_token_case<Geo, TOKENS>(launch);                                                  \
        return
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(1);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(2);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(3);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(4);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(5);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(6);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(7);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(8);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(9);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(10);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(11);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(12);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(13);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(14);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(15);
        NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE(16);
#undef NINFERNO_SLIDING_WINDOW_ATTENTION_TOKEN_CASE
    default:
        throw std::invalid_argument("sliding_window_attention: unsupported T");
    }
}

} // namespace

SlidingWindowAttentionPlan
sliding_window_attention_resolve_plan(std::uint32_t window, std::int32_t tokens, std::int32_t batch,
                                      SlidingWindowAttentionExecutionEnvelope envelope,
                                      AttentionHeadGeometry geometry) {
    if (window != 2048 && window != 4096) {
        throw std::invalid_argument("sliding_window_attention plan: unsupported window");
    }
    if (tokens < 1 || tokens > 16 || batch < 1 || batch > 8) {
        throw std::invalid_argument(
            "sliding_window_attention plan: T must be 1..16 and B must be 1..8");
    }
    if (envelope.min_context > envelope.max_context) {
        throw std::invalid_argument("sliding_window_attention plan: invalid envelope");
    }
    // Keep enough independent KV-head CTAs for small batches, but limit repeated Q loads,
    // FP32 partial writes and merge traffic as the batch/query block grows.
    const bool direct =
        envelope.max_context <= sliding_window_direct_context(window, tokens, batch);
    const int key_block =
        sliding_window_key_block(geometry.query_heads / geometry.kv_heads, tokens);
    const int reduce_warps           = window == 2048 ? 4 : 1;
    const std::uint32_t context_rows = std::min(envelope.max_context, window - 1u);
    const std::int32_t context_tiles = (context_rows + key_block - 1u) / key_block;
    int split_limit                  = 32;
    if (window == 2048) {
        if (tokens <= 4) {
            split_limit = batch <= 2 ? 32 : batch <= 6 ? 16 : 8;
        } else if (tokens <= 8) {
            split_limit = batch == 1 ? 32 : batch == 2 ? 16 : 8;
            if (batch >= 6) split_limit = std::min(split_limit, std::max(4, context_tiles / 4));
        } else {
            split_limit = batch <= 2 ? 16 : batch <= 5 ? 8 : 4;
            if (batch >= 2) {
                const int tiles_per_split = batch == 2 ? 2 : 4;
                split_limit = std::min(split_limit, std::max(4, context_tiles / tiles_per_split));
            }
        }
    }
    return {
        .route =
            direct ? SlidingWindowAttentionRoute::Direct : SlidingWindowAttentionRoute::SplitKv,
        .tokens         = tokens,
        .key_block      = key_block,
        .reduce_warps   = reduce_warps,
        .split_capacity = direct ? 1 : std::min(split_limit, std::max(1, context_tiles)),
        .max_context    = static_cast<std::int32_t>(envelope.max_context),
        .window         = static_cast<std::int32_t>(window),
    };
}

const char* sliding_window_attention_route_name(SlidingWindowAttentionRoute route) {
    switch (route) {
    case SlidingWindowAttentionRoute::Direct:
        return "direct";
    case SlidingWindowAttentionRoute::SplitKv:
        return "split_kv";
    }
    return "unknown";
}

namespace {

template <class Geo>
void launch_profile(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                    const Tensor& positions, const Tensor& valid_columns, const Tensor& lanes,
                    float scale, const CyclicKVCacheLayerView& context,
                    const SlidingWindowAttentionPlan& plan, Tensor& partial_acc, Tensor& partial_m,
                    Tensor& partial_l, Tensor& out, cudaStream_t stream, bool causal_block) {
    const bool direct = plan.route == SlidingWindowAttentionRoute::Direct;
    dispatch_tokens<Geo>(q.ne[2], [&]<int Tokens, int Warps>() {
        constexpr int KeyBlock          = sliding_window_key_block(Geo::Group, Tokens);
        constexpr std::size_t SmemBytes = 2u * KeyBlock * Geo::D * sizeof(__nv_bfloat16);
        // Window determines visibility and ring addressing, not the MMA storage layout.
        const auto partial_typed = [&]<bool Direct, typename KT, typename VT>() {
            const dim3 grid(Geo::Hkv, Direct ? 1 : plan.split_capacity, q.ne[3]);
            constexpr std::size_t Bytes =
                SmemBytes +
                (std::is_same_v<KT, std::int8_t> ? kContextQueryInt8StageBytes<Geo::D, KeyBlock>
                                                 : 0u);
            sliding_window_attention_split_partial_kernel<Geo, Tokens, Warps, KeyBlock, Direct, KT,
                                                          VT><<<grid, Warps * 32, Bytes, stream>>>(
                static_cast<const __nv_bfloat16*>(q.data),
                static_cast<const __nv_bfloat16*>(query_k.data),
                static_cast<const __nv_bfloat16*>(query_v.data),
                static_cast<const std::int32_t*>(positions.data),
                static_cast<const std::int32_t*>(valid_columns.data),
                static_cast<const std::int32_t*>(lanes.data),
                static_cast<const KT*>(context.k.data), static_cast<const VT*>(context.v.data),
                static_cast<int>(context.padded_capacity), plan.window - 1, plan.max_context,
                Direct ? 1 : plan.split_capacity, scale, static_cast<float*>(partial_acc.data),
                static_cast<float*>(partial_m.data), static_cast<float*>(partial_l.data),
                static_cast<__nv_bfloat16*>(out.data), causal_block);
            CUDA_CHECK(cudaGetLastError());
        };
        const auto partial = [&]<bool Direct>() {
            if constexpr (std::is_same_v<Geo, ContextQueryD128>) {
                if (context.int8) {
                    partial_typed.template operator()<Direct, std::int8_t, std::int8_t>();
                    return;
                }
            }
            partial_typed.template operator()<Direct, __nv_bfloat16, __half>();
        };
        if (direct) {
            partial.template operator()<true>();
            return;
        }
        partial.template operator()<false>();
        if (plan.split_capacity <= 4 &&
            (reinterpret_cast<std::uintptr_t>(partial_acc.data) & 15U) == 0 &&
            (reinterpret_cast<std::uintptr_t>(out.data) & 7U) == 0) {
            constexpr int lanes = Geo::D / 4;
            const dim3 grid(Geo::Hq * Tokens / (128 / lanes), 1, q.ne[3]);
            ring_parallel_fold_kernel<Geo, Tokens, KeyBlock, lanes><<<grid, 128, 0, stream>>>(
                static_cast<const float*>(partial_acc.data),
                static_cast<const float*>(partial_m.data),
                static_cast<const float*>(partial_l.data),
                static_cast<const std::int32_t*>(positions.data),
                static_cast<const std::int32_t*>(valid_columns.data), plan.window - 1,
                plan.max_context, plan.split_capacity, static_cast<__nv_bfloat16*>(out.data));
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        const auto reduce = [&]<int ReduceWarps>() {
            constexpr int Rows = Geo::Hq * Tokens;
            const dim3 grid((Rows + ReduceWarps - 1) / ReduceWarps, 1, q.ne[3]);
            static_assert(kSlidingWindowMaxSplits <= 32);
            const auto fold = [&]<bool Packed>() {
                sliding_window_attention_reduce_kernel<Geo, Tokens, KeyBlock, ReduceWarps, Packed>
                    <<<grid, ReduceWarps * 32, 0, stream>>>(
                        static_cast<const float*>(partial_acc.data),
                        static_cast<const float*>(partial_m.data),
                        static_cast<const float*>(partial_l.data),
                        static_cast<const std::int32_t*>(positions.data),
                        static_cast<const std::int32_t*>(valid_columns.data), plan.window - 1,
                        plan.max_context, plan.split_capacity,
                        static_cast<__nv_bfloat16*>(out.data));
            };
            // The one-pass fold trades independent split loads for shorter
            // trips through the loop. Use it for small D128 grids only.
            if constexpr (Geo::D == 128) {
                if (Rows * q.ne[3] <= 512)
                    fold.template operator()<true>();
                else
                    fold.template operator()<false>();
            } else
                fold.template operator()<false>();
            CUDA_CHECK(cudaGetLastError());
        };
        if (plan.reduce_warps == 4)
            reduce.template operator()<4>();
        else
            reduce.template operator()<1>();
    });
}

} // namespace

void sliding_window_attention_launch(const Tensor& q, const Tensor& query_k, const Tensor& query_v,
                                     const Tensor& positions, const Tensor& valid_columns,
                                     const Tensor& lanes, AttentionHeadGeometry geometry,
                                     float scale, const CyclicKVCacheLayerView& context,
                                     const SlidingWindowAttentionPlan& plan, Tensor& partial_acc,
                                     Tensor& partial_m, Tensor& partial_l, Tensor& out,
                                     cudaStream_t stream, bool causal_block) {
    const bool direct = plan.route == SlidingWindowAttentionRoute::Direct;
    if ((plan.window != 2048 && plan.window != 4096) ||
        context.capacity != static_cast<std::uint32_t>(plan.window) || geometry.kv_heads <= 0 ||
        plan.key_block !=
            sliding_window_key_block(geometry.query_heads / geometry.kv_heads, plan.tokens) ||
        plan.reduce_warps != (plan.window == 2048 ? 4 : 1) || plan.split_capacity < 1 ||
        plan.split_capacity > kSlidingWindowMaxSplits || (direct && plan.split_capacity != 1) ||
        plan.tokens != q.ne[2]) {
        throw std::invalid_argument("sliding_window_attention: inconsistent plan");
    }
    if (geometry.head_dim == 128 && geometry.query_heads == 32 && geometry.kv_heads == 8) {
        launch_profile<ContextQueryD128>(q, query_k, query_v, positions, valid_columns, lanes,
                                         scale, context, plan, partial_acc, partial_m, partial_l,
                                         out, stream, causal_block);
    } else if (geometry.head_dim == 128 && geometry.query_heads == 16 && geometry.kv_heads == 2 &&
               !context.int8) {
        launch_profile<ContextQueryD128G8>(q, query_k, query_v, positions, valid_columns, lanes,
                                           scale, context, plan, partial_acc, partial_m, partial_l,
                                           out, stream, causal_block);
    } else if (geometry.head_dim == 64 && geometry.query_heads == 64 && geometry.kv_heads == 8 &&
               !context.int8) {
        launch_profile<ContextQueryD64>(q, query_k, query_v, positions, valid_columns, lanes, scale,
                                        context, plan, partial_acc, partial_m, partial_l, out,
                                        stream, causal_block);
    } else {
        throw std::invalid_argument("sliding_window_attention: unsupported head geometry");
    }
}

} // namespace ninferno::ops::detail
