#include "ops/softmax_attention/dense/causal_cache/int8/plan.h"
#include "ops/softmax_attention/dense/causal_cache/int8/operands.h"
#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_layout.h"
#include "ops/softmax_attention/dense/causal_cache/int8/volta_splitd.h"
#include "ops/softmax_attention/dense/causal_cache/plan_rules.h"
#include "ninferno/ops/prefill_routes.h"
#include <algorithm>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {
constexpr int kGroupedPrefillMaxWidth = 256;
// The wave rules' two CTAs an SM, measured on four and two KV heads (make_int8_kv_causal_plan):
// four KV heads at every width, other geometries through this width.
constexpr int kTwoCtasPerSmMaxWidth = 4;
// The tile alone on its SM serves a decode graph up to these key tiles of the window an SM, for one
// to four row tiles: Ampere's SMs work through the keys faster with two CTAs, by a quarter at 28
// thousand keys on an RTX 3060. Even on an RTX 3090 and an RTX 3060: past 30 tiles an SM and at 17
// for one token, at 12 and 9 for five, at 15 for six, past 27 for eight.
constexpr int kOneCtaKeyTiles[] = {16, 9, 20, 20};

// Calls of several sequences divide into whole splits of each sequence's KV heads, and three or
// four row tiles over a deep window keep the SMs of a wave busy to its end: there each SM the wave
// leaves idle costs its share. Up to these key tiles an SM such a call takes a wave that leaves
// more than a fifteenth of them. An RTX 5070 Ti, 64 of its 70 SMs, eight tokens: against two CTAs
// an SM 11 and 5 % faster at 29 and 57 tiles, 1 % slower at 114, 2 to 5 % from 100 to 400 of the
// longest.
constexpr int kUnevenWaveKeyTiles = 75;

// Whether a decode graph's call takes the tile alone on its SM: where one wave of them fills the
// SMs. 8 sequences on the 60 SMs of an RTX 4070 Ti fill 32 of them, or 60 and then 36, 12 % slower
// at 28 thousand keys each than two CTAs an SM.
bool one_cta_per_sm(int row_tiles, int batch, int independent_tiles, int keys,
                    int multiprocessor_count) {
    if (!kInt8KvOneCtaTile || !int8_kv_two_cta_tile(batch > 1)) return kInt8KvOneCtaTile;
    const std::int64_t sms = multiprocessor_count;
    if (!causal_wave_fills(independent_tiles, multiprocessor_count)) return false;
    const std::int64_t key_tiles = std::int64_t{independent_tiles} * keys / 32;
    if (NINFERNO_BUILD_ARCH < 89) return key_tiles <= kOneCtaKeyTiles[row_tiles - 1] * sms;
    return row_tiles < 3 || key_tiles <= kUnevenWaveKeyTiles * sms ||
           15 * causal_wave_sms(independent_tiles, multiprocessor_count) >= 14 * sms;
}

// The narrow split's kernel against the other tile of the invariant route profile. A CTA of that
// tile has the rows of eight tokens over a split, 50 to 60 us at 512 keys however few they are; the
// narrow split's has sixteen rows, for a fifth to a third of it. The other tile is the faster one
// only where its CTAs are full of rows and the call needs more turns of the card than this many, in
// halves, for each of the other tile's: 4.5 on GDDR6, 3 on GDDR7. On 1792 calls of eight boards (3
// to 16 tokens, 1 to 28 thousand keys, four geometries) three are 2 to 3 % slower than with the
// other tile, none more, and all together take 0.3 % more than with the better one of each.
constexpr int kNarrowSplitHalfTurns = NINFERNO_BUILD_ARCH >= 120 ? 6 : 9;

bool narrow_split_takes(int width, int group, int kv_heads, int batch, int splits,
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
    return 2 * share * tiles <= kNarrowSplitHalfTurns * turns * multiprocessor_count;
}

// Whether a call of any width takes the prompt kernel (int8/prompt_fast.cuh): a prefill's.
bool prompt_kernel_at_every_width(int batch) {
    return batch == 1 && prefill_routes_active() &&
           prefill_attention_ignores_width(KvCacheStorage::Int8Group64, NINFERNO_BUILD_ARCH);
}
} // namespace

Int8KvCausalPlan make_int8_kv_causal_plan(int heads, int kv_heads, int width, int batch,
                                          CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count) {
    require_causal_plan_inputs("INT8", heads, kv_heads, width, batch, envelope);
    if (multiprocessor_count <= 0) throw std::invalid_argument("INT8 attention: invalid SM count");
    constexpr int grouped_limit = Int8KvCausalPlan::kTokenTile;
    const bool invariant        = invariant_routes_active();
    const int launch_columns    = causal_launch_columns(width, invariant);
    // Under the invariant route profile (prefill_routes.h) every width takes the parallel token
    // tiles, a call wider than one launch in chunks of it: one kernel instance, so a column's
    // arithmetic does not follow the call's width or the rows beside it; splits aligned to keys.
    if (invariant) {
        const auto partition = CausalKvPartition::aligned_to_positions(envelope.max_visible_keys);
        const bool narrow    = narrow_split_takes(width, heads / kv_heads, kv_heads, batch,
                                                  partition.capacity, multiprocessor_count);
        return {.family         = Int8KvFamily::ParallelGrouped,
                .query_heads    = heads,
                .kv_heads       = kv_heads,
                .width          = width,
                .batch          = batch,
                .envelope       = envelope,
                .partition      = partition,
                .launch_columns = launch_columns,
                .narrow_split   = narrow};
    }
    const auto family = prompt_kernel_at_every_width(batch) ? Int8KvFamily::Tiled
                        : width <= grouped_limit            ? Int8KvFamily::Grouped
                        : width <= kGroupedPrefillMaxWidth  ? Int8KvFamily::ParallelGrouped
                                                            : Int8KvFamily::Tiled;
    const int tiles =
        family == Int8KvFamily::ParallelGrouped ? (width + grouped_limit - 1) / grouped_limit : 1;
    const int independent_tiles = batch * kv_heads * tiles;
    // NINFERNO-SPECIAL(geometry:24/4,16/2): the wave rules were measured on four and two KV
    // heads; the other geometries take the rules of their KV head count.
    const bool one_cta =
        family == Int8KvFamily::Grouped &&
        one_cta_per_sm((width * (heads / kv_heads) + 15) / 16, batch, independent_tiles,
                       static_cast<int>(envelope.max_visible_keys), multiprocessor_count);
    const bool two_ctas_per_sm = (kv_heads == 4 || width <= kTwoCtasPerSmMaxWidth) && !one_cta;
    const auto partition       = causal_wave_partition(independent_tiles, two_ctas_per_sm,
                                                       envelope.max_visible_keys, multiprocessor_count);
    return {family, heads, kv_heads, width, batch, envelope, partition, launch_columns, one_cta};
}

std::size_t int8_kv_workspace_bytes(int heads, int kv_heads, int batch, int min_width,
                                    int max_width, CausalAttentionExecutionEnvelope envelope,
                                    int multiprocessor_count) {
    std::size_t maximum  = 0;
    const bool invariant = invariant_routes_active();
    const auto widths =
        causal_grouped_workspace_widths(min_width, max_width, kGroupedPrefillMaxWidth, invariant);
    for (int width = widths.first; width <= widths.last; ++width) {
        const auto plan = make_int8_kv_causal_plan(heads, kv_heads, width, batch, envelope,
                                                   multiprocessor_count);
        if (plan.family == Int8KvFamily::Tiled) continue;
        const int splits = plan.partition.capacity;
        WorkspaceLayoutBuilder layout;
        (void)allocate_causal_partials(layout, heads, width, splits, batch);
        if (widths.chunks) allocate_causal_chunk_metadata(layout);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    // From sm_80 on the tiled family is the prompt kernel.
    if (NINFERNO_BUILD_ARCH >= 80 && batch == 1 && !invariant &&
        (prompt_kernel_at_every_width(batch) || max_width > kGroupedPrefillMaxWidth)) {
        maximum = std::max(maximum,
                           int8_prompt_workspace_bytes(heads, kv_heads, max_width,
                                                       static_cast<int>(envelope.max_visible_keys),
                                                       multiprocessor_count));
    }
    // A Volta prefill call wider than the grouped tiles takes split-D flash attention. A run's
    // envelope is exact (its visible keys), a plan's spans 1..capacity: size the widest exact run,
    // or the call finds no room and keeps the tiled kernel.
    const CausalAttentionExecutionEnvelope exact{envelope.max_visible_keys,
                                                 envelope.max_visible_keys};
    if (int8_volta_splitd_takes(heads, kv_heads, max_width, batch, exact)) {
        maximum = std::max(maximum, int8_volta_splitd_workspace_bytes(heads, kv_heads, max_width,
                                                                      envelope.max_visible_keys));
    }
    return maximum;
}

} // namespace ninferno::ops::detail
