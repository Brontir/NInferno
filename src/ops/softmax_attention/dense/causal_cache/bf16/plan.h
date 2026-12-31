#pragma once

#include "ops/softmax_attention/dense/causal_cache/plan_rules.h"
#include "ninferno/ops/softmax_attention.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/instances.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/split_policy.h"

namespace ninferno::ops::detail {

// The widest call of the grouped tiles.
// The widest call of `batch` rows that the grouped kernels take; the tiles past it have one row.
// Volta's grouped kernels multiply in FP32: its tile (tiled_volta.cuh) is as fast at 17 tokens and nine
// times as fast at 256 (DECISIONS 374).
[[nodiscard]] constexpr int bf16_kv_grouped_max_width(int batch) {
    return NINFERNO_BUILD_ARCH < 75 && batch == 1 ? 16 : 256;
}

// The plan of a call that the prompt kernel does not take (prompt/schedule.h causal_prompt_takes).
struct Bf16KvCausalPlan {
    Bf16KvInstance instance;
    Bf16KvPartition partition;
    int query_heads;
    int kv_heads;
    int width;
    int batch;
    CausalAttentionExecutionEnvelope envelope;
    int launch_columns; // the columns of one kernel launch (causal_launch_columns)
    // Under the invariant route profile: the kernel of its narrow calls
    // (causal_cache/narrow_split.cuh).
    bool narrow_split = false;

    bool grouped() const { return bf16_kv_instance_description(instance).grouped; }
};

// The invariant route profile aligns the splits to each token's own position
// (CausalKvPartition::aligned_to_positions), never to the call's KV row.
Bf16KvCausalPlan make_bf16_kv_causal_plan(int query_heads, int kv_heads, int width, int batch,
                                          CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count);
// The workspace of those plans, and of every call of the Op: the prompt kernel's too.
std::size_t bf16_kv_plan_workspace_bytes(int query_heads, int kv_heads, int batch, int min_width,
                                         int max_width, CausalAttentionExecutionEnvelope envelope,
                                         int multiprocessor_count);
std::size_t bf16_kv_workspace_bytes(int query_heads, int kv_heads, int batch, int min_width,
                                    int max_width, CausalAttentionExecutionEnvelope envelope,
                                    int multiprocessor_count);

// The narrow split's kernel against the other tile of the invariant route profile, whose CTAs have
// 32 rows: the faster one at every depth, but on an RTX 4060 Ti where the call fills those rows
// (24/4 heads, sixteen tokens: 23 turns of the card 357 us for 334, 17 of them 261 for 258). The
// other boards of sm_89 at hand lose nothing with one sequence to this many turns.
inline constexpr int kBf16NarrowSplitMaxTurns = 20;

inline bool bf16_kv_narrow_split_takes(int width, int group, int kv_heads, int batch, int splits,
                                       int multiprocessor_count) {
    const int tiles = causal_narrow_split_tiles(width, group);
    if (tiles == 0 || NINFERNO_BUILD_ARCH != 89) return tiles > 0;
    if (tiles % 2 != 0) return true; // half a CTA of the other tile stays empty
    return std::int64_t{batch} * kv_heads * splits * tiles <=
           std::int64_t{kBf16NarrowSplitMaxTurns} * multiprocessor_count;
}

} // namespace ninferno::ops::detail
