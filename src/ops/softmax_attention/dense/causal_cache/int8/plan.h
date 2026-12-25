#pragma once

#include "ops/softmax_attention/dense/causal_cache/plan_rules.h"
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

// The narrow split's kernel against the other tile of the invariant route profile. A CTA of that
// tile has the rows of eight tokens over a split, 50 to 60 us at 512 keys however few they are; the
// narrow split's has sixteen rows, for a fifth to a third of it. The other tile is the faster one
// only where its CTAs are full of rows and the call needs more turns of the card than this many, in
// halves, for each of the other tile's: 4.5 on GDDR6, 3 on GDDR7. On 1792 calls of eight boards (3
// to 16 tokens, 1 to 28 thousand keys, four geometries) three are 2 to 3 % slower than with the
// other tile, none more, and all together take 0.3 % more than with the better one of each.
inline constexpr int kInt8NarrowSplitHalfTurns = NINFERNO_BUILD_ARCH >= 120 ? 6 : 9;

inline bool int8_kv_narrow_split_takes(int width, int group, int kv_heads, int batch, int splits,
                                       int multiprocessor_count) {
    constexpr int tokens  = Int8KvCausalPlan::kTokenTile;
    const int tiles       = causal_narrow_split_tiles(width, group);
    const int token_tiles = (width + tokens - 1) / tokens;
    if (tiles == 0) return false;
    if (16 * tiles < tokens * group * token_tiles) return true;
    const std::int64_t share = std::int64_t{batch} * kv_heads * splits;
    const std::int64_t held =
        std::int64_t{int8_kv_token_tile_ctas_per_sm(group)} * multiprocessor_count;
    const std::int64_t turns = (share * token_tiles + held - 1) / held; // the other tile's
    return 2 * share * tiles <= kInt8NarrowSplitHalfTurns * turns * multiprocessor_count;
}

} // namespace ninferno::ops::detail
