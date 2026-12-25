#pragma once

#include "ninferno/ops/softmax_attention.h"
#include "ops/softmax_attention/common/causal_partition.h"

namespace ninferno::ops::detail {

// The widest call of the grouped tiles.
inline constexpr int kInt8KvGroupedMaxWidth = 256;

// The plan of a call that the prompt kernel does not take (prompt/schedule.h causal_prompt_takes).
// Tiled: below sm_80 alone.
enum class Int8KvFamily { Grouped, ParallelGrouped, Tiled };

struct Int8KvCausalPlan {
    static constexpr int kTokenTile = 8;
    Int8KvFamily family;
    int query_heads, kv_heads, width, batch;
    CausalAttentionExecutionEnvelope envelope;
    CausalKvPartition partition;
    int launch_columns; // the columns of one kernel launch (causal_launch_columns)
    // Grouped: the decode graph's tile, one CTA an SM; else the tile of the other families
    // (Int8KvGroupedInstance).
    bool one_cta_per_sm = false;
    // ParallelGrouped under the invariant route profile: the kernel of its narrow calls
    // (causal_cache/narrow_split.cuh), which writes the call's keys itself.
    bool narrow_split = false;
};

// The tiles a build has for a decode graph: the one alone on its SM but on Volta, the one of two
// CTAs an SM but on Turing, whose shared memory holds one, and from Ada on for calls of several
// sequences alone.
inline constexpr bool kInt8KvOneCtaTile = NINFERNO_BUILD_ARCH >= 75;

[[nodiscard]] constexpr bool int8_kv_two_cta_tile(bool several_sequences) noexcept {
    return NINFERNO_BUILD_ARCH < 75 ||
           (NINFERNO_BUILD_ARCH >= 80 && (NINFERNO_BUILD_ARCH < 89 || several_sequences));
}

// The CTAs an SM holds of the parallel token tiles (Int8KvGroupedInstance::Schedule::kMinBlocks):
// tiles of 64 keys and rows take 64 KB of shared memory each.
[[nodiscard]] constexpr int int8_kv_token_tile_ctas_per_sm(int group) noexcept {
    return group == 8 ? 1 : 2;
}

// The invariant route profile aligns the splits to each token's own position
// (CausalKvPartition::aligned_to_positions), never to the call's KV row.
Int8KvCausalPlan make_int8_kv_causal_plan(int heads, int kv_heads, int width, int batch,
                                          CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count);
std::size_t int8_kv_workspace_bytes(int heads, int kv_heads, int batch, int min_width,
                                    int max_width, CausalAttentionExecutionEnvelope envelope, int multiprocessor_count);

} // namespace ninferno::ops::detail
