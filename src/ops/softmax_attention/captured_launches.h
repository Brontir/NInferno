#pragma once

// How many kernels an attention call of a captured round launches, by the keys its graph covers.
// CUDA updates an executable in place to a graph of the same nodes alone, so along the context a
// start instantiates one for every count, and its plan keeps memory for as many: both read these
// (models/qwen3_5/program/planning/graph_profiles.h). Plain C++: each is the launch path's own rule
// for the call, held to the kernels by tests/ops/test_captured_launches.cpp.

#include "ops/common/math.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/gemma4/prompt_cut.h"
#include "ops/softmax_attention/gemma4/row_codec.h"

#include <algorithm>

namespace ninferno::ops {

// A call of `batch` rows of `tokens` columns, whose graph covers positions below `keys`.
struct CapturedAttention {
    int compute_capability = 0; // major * 10 + minor
    int sms                = 1;
    int query_heads        = 0;
    int kv_heads           = 0;
    int head_dim           = 0;
    int window             = 0; // of a sliding layer
    int batch              = 1;
    int tokens             = 1;
    int keys               = 0;
    bool exact             = false; // the invariant route profile
};

// gemma4_attention. `coded_rows`: Gemma 4's own rows of one-byte codes, of E4M3 with values of unit
// length (Gemma4AttentionEnvelope::unit_values) or of INT8 with turned keys (Gemma4KvLayer).
[[nodiscard]] constexpr int gemma4_captured_launches(const CapturedAttention& c, bool coded_rows) {
    const int group     = c.kv_heads > 0 ? c.query_heads / c.kv_heads : 0;
    const auto two_fold = [](int n) { return n > 0 && (n & (n - 1)) == 0; };
    if (c.exact) {
        // The two kernels of the narrow calls (gemma4/narrow.h), or the prefill's one.
        const bool narrow = c.compute_capability >= 80 &&
                            (c.head_dim == 256 || c.head_dim == 512) && two_fold(group) &&
                            group <= 16 && two_fold(c.kv_heads) && c.tokens <= kGemma4DecodeColumns;
        if (!narrow || (c.batch == 1 && c.keys <= kGemma4NarrowFewKeys)) { return c.batch; }
        // A launch takes as many rows as the arena has room for the scores of: all of them but
        // over the longest contexts, for which the plan keeps a graph more.
        return c.batch > 1 && c.keys > kGemma4NarrowSureKeys ? 4 : 2;
    }
    if (c.tokens <= kGemma4DecodeColumns) { return 2; } // the splits and their join
    if (!coded_rows || c.compute_capability < kGemma4PromptCapability ||
        !gemma4_prompt_geometry(c.head_dim, c.query_heads, c.kv_heads, c.window)) {
        return c.batch;
    }
    return c.batch * gemma4_prompt_launches(gemma4_prompt_schedule(
                         c.head_dim, c.tokens, group, c.kv_heads, c.keys, std::max(c.sms, 1),
                         gemma4_rows_int8_on(c.compute_capability)));
}

// causal_softmax_attention over keys and values of `storage`, the write of the call's own included.
[[nodiscard]] inline int causal_captured_launches(const CapturedAttention& c,
                                                  KvCacheStorage storage) {
    if (!c.exact || c.kv_heads <= 0) {
        return c.tokens <= detail::Int8KvCausalPlan::kTokenTile ? 2 : 3;
    }
    const int group  = c.query_heads / c.kv_heads;
    const int splits = detail::CausalKvPartition::aligned_capacity(std::max(c.keys, 1));
    const int sms    = std::max(c.sms, 1);
    const bool own_write =
        (storage == KvCacheStorage::Int8Group64 &&
         detail::int8_kv_narrow_split_takes(c.tokens, group, c.kv_heads, c.batch, splits, sms)) ||
        (storage == KvCacheStorage::BFloat16 &&
         detail::bf16_kv_narrow_split_takes(c.tokens, group, c.kv_heads, c.batch, splits, sms));
    return own_write ? 2 : 3;
}

} // namespace ninferno::ops
