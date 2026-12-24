#pragma once

// The kernels' arguments of an attention call (launch.cu, narrow.cu).

#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/launch.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail {

// The layer's KV heads: a page pool keeps them on its fourth axis.
inline std::int32_t gemma4_kv_heads(const Gemma4AttentionLaunch& launch) {
    return launch.address.tables != nullptr ? launch.cache_k.ne[3] : launch.cache_k.ne[2];
}

inline Gemma4AttentionArgs gemma4_attention_args(const Gemma4AttentionLaunch& launch) {
    const Gemma4KvLayer* const own = launch.call_rows;
    const bool own_codes           = own != nullptr && own->k_scale.data != nullptr;
    return {
        .q       = static_cast<const __nv_bfloat16*>(launch.q.data),
        .cache_k = launch.cache_k.data,
        .cache_v = launch.cache_v.data,
        .k_scale =
            launch.k_scale != nullptr ? static_cast<const float*>(launch.k_scale->data) : nullptr,
        .v_scale =
            launch.v_scale != nullptr ? static_cast<const float*>(launch.v_scale->data) : nullptr,
        .positions   = static_cast<const std::int32_t*>(launch.positions.data),
        .out         = static_cast<__nv_bfloat16*>(launch.out.data),
        .partial_acc = nullptr,
        .partial_m   = nullptr,
        .partial_l   = nullptr,
        .tokens      = launch.q.ne[2],
        .capacity    = launch.address.capacity,
        .window      = launch.window,
        .block       = launch.block ? 1 : 0,
        .splits      = 1,
        .scale_log2  = launch.scale * 1.4426950408889634074f,
        .q_heads     = launch.q.ne[1],
        .kv_heads    = gemma4_kv_heads(launch),
        .kv          = launch.address,
        .batch_row   = 0,
        .sinks = launch.sinks != nullptr ? static_cast<const float*>(launch.sinks->data) : nullptr,
        .chain_ticket = nullptr,
        .chain_flags  = nullptr,
        .chain_state  = nullptr,
        .chain_blocks = 0,
        .chain_spans  = 0,
        .places = launch.places != nullptr ? static_cast<const std::int32_t*>(launch.places->data)
                                           : nullptr,
        .call_k = own != nullptr ? own->k.data : nullptr,
        .call_v = own != nullptr ? own->v.data : nullptr,
        .call_k_scale  = own_codes ? static_cast<const float*>(own->k_scale.data) : nullptr,
        .call_v_scale  = own_codes ? static_cast<const float*>(own->v_scale.data) : nullptr,
        .call_capacity = own != nullptr ? own->k.ne[1] : 0,
    };
}

// Batch row b of a batched call: its slice of q, positions, places and out, and its binding.
inline Gemma4AttentionArgs gemma4_batch_row_args(Gemma4AttentionArgs args, std::int32_t b,
                                                 std::int32_t head_dim) {
    const std::int64_t columns = static_cast<std::int64_t>(b) * args.tokens;
    const std::int64_t q_row   = columns * args.q_heads * head_dim;
    args.q                     = args.q + q_row;
    args.out                   = args.out + q_row;
    args.positions             = args.positions + columns;
    if (args.places != nullptr) { args.places += columns; }
    args.batch_row = b;
    return args;
}

} // namespace ninferno::ops::detail
