#include "ops/softmax_attention/dense/causal_cache/bf16/plan.h"
#include "ops/softmax_attention/dense/causal_cache/bf16/operands.h"
#include "ops/softmax_attention/dense/causal_cache/plan_rules.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/softmax_attention/common/causal_partition.h"
#include "core/device_class.h"
#include "ops/softmax_attention/dense/causal_cache/prompt/schedule.h"
#include <algorithm>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {
// NINFERNO-SPECIAL(geometry:16/2): the 128-row prefill tiles, measured only for Qwen3.5 group 8,
// from this width and with at least this many keys before the call's first column (and the width
// a multiple of the 128-row tile, coverage).
constexpr int kTiled128MinWidth    = 1024;
constexpr int kTiled128MinPastKeys = 8192;
// Small-query partitions: half the device's SMs a tile (upstream tuned 85 CTAs per tile on the
// RTX 5090, 170 SMs), at most six waves.
constexpr int kLongCtaSmDivisor   = 2;
constexpr int kSmallQueryMaxWaves = 6;
// The narrow split's kernel against the other tile of the invariant route profile, whose CTAs have
// 32 rows: the faster one at every depth, but on an RTX 4060 Ti where the call fills those rows
// (24/4 heads, sixteen tokens: 23 turns of the card 357 us for 334, 17 of them 261 for 258). The
// other boards of sm_89 at hand lose nothing with one sequence to this many turns.
constexpr int kNarrowSplitMaxTurns = 20;

bool narrow_split_takes(int width, int group, int kv_heads, int batch, int splits,
                        int multiprocessor_count) {
    const int tiles = causal_narrow_split_tiles(width, group);
    if (tiles == 0 || NINFERNO_BUILD_ARCH != 89) return tiles > 0;
    if (tiles % 2 != 0) return true; // half a CTA of the other tile stays empty
    return std::int64_t{batch} * kv_heads * splits * tiles <=
           std::int64_t{kNarrowSplitMaxTurns} * multiprocessor_count;
}
} // namespace

Bf16KvCausalPlan make_bf16_kv_causal_plan(int heads, int kv_heads, int width, int batch,
                                          CausalAttentionExecutionEnvelope envelope,
                                          int multiprocessor_count) {
    require_causal_plan_inputs("BF16", heads, kv_heads, width, batch, envelope);
    if (multiprocessor_count <= 0) throw std::invalid_argument("BF16 attention: invalid SM count");
    const int group     = heads / kv_heads;
    const int visible   = envelope.max_visible_keys;
    const bool invariant = invariant_routes_active();
    if (width > kBf16KvGroupedMaxWidth && !invariant) {
        // NINFERNO-SPECIAL(geometry:16/2): 128-row tiles measured only for Qwen3.5 group 8.
        const auto instance = heads == 16 && kv_heads == 2 && width >= kTiled128MinWidth &&
                                      width % 128 == 0 && visible - width >= kTiled128MinPastKeys
                                  ? Bf16KvInstance::Tiled128
                                  : Bf16KvInstance::Tiled64;
        return {instance, {}, heads, kv_heads, width, batch, envelope, width};
    }
    const int rows                  = width * group;
    // Under the invariant route profile one instance serves every width (a column's arithmetic
    // does not follow the call's width; wider calls run in chunks, causal_column_chunks.h) and
    // the splits are aligned to the keys.
    const auto instance             = invariant    ? Bf16KvInstance::Grouped32
                                      : width == 1 ? Bf16KvInstance::GroupedDecode
                                      : rows <= 32 ? Bf16KvInstance::Grouped32
                                                   : Bf16KvInstance::Grouped64;
    const auto description          = bf16_kv_instance_description(instance);
    const int tiles                 = div_up(rows, description.query_rows);
    const int independent_tiles     = batch * kv_heads * tiles;
    const int sms                   = multiprocessor_count;
    const bool many_memory_tiles    = description.query_rows == 32 && independent_tiles >= 16;
    const bool multiple_query_tiles = tiles > 1;
    // Small-query partitions may use up to six waves; wider prefill targets two. Upstream tuned
    // 85 CTAs per tile on the RTX 5090 (170 SMs); half the device's SMs keeps the waves.
    const int long_ctas = width <= 128 / group && (many_memory_tiles || multiple_query_tiles)
                              ? std::clamp(sms / kLongCtaSmDivisor * independent_tiles, 2 * sms,
                                           kSmallQueryMaxWaves * sms)
                              : 2 * sms;
    Bf16KvPartition partition{1, causal_partition_target(2 * sms, independent_tiles),
                              causal_partition_target(long_ctas, independent_tiles),
                              description.key_rows};
    // The envelope bounds the largest live row. Other batch rows may be shorter, and a masked row
    // (fewer valid columns than the width) ends its window up to width - 1 keys before the
    // envelope's minimum. The rounded partition is not monotonic in the window, so the capacity
    // covers every window a call can reach (on 128 SMs, W 11 at 2056 keys splits 22 ways, 2046
    // keys 32).
    const int low = batch == 1
                        ? std::max(1, static_cast<int>(envelope.min_visible_keys) - (width - 1))
                        : 1;
    partition.capacity = std::max(
        partition.interval_capacity(low, std::min(visible, 32767), partition.normal_target),
        partition.interval_capacity(std::max(low, 32768), visible, partition.long_target));
    if (invariant) {
        // Splits aligned to each token's own position, as CausalKvPartition::aligned_to_positions.
        partition.aligned  = true;
        partition.capacity = CausalKvPartition::aligned_capacity(visible);
    }
    const bool narrow =
        invariant && narrow_split_takes(width, group, kv_heads, batch, partition.capacity, sms);
    return {instance, partition, heads,    kv_heads,
            width,    batch,     envelope, causal_launch_columns(width, invariant),
            narrow};
}

std::size_t bf16_kv_workspace_bytes(int heads, int kv_heads, int batch, int min_width,
                                    int max_width, CausalAttentionExecutionEnvelope envelope,
                                    int multiprocessor_count) {
    const auto prompt = [&](int width) {
        return causal_prompt_takes(KvCacheStorage::BFloat16, batch, width, kBf16KvGroupedMaxWidth);
    };
    return std::max(prompt(max_width) ? causal_prompt_workspace_bytes(heads, kv_heads, max_width,
                                                                      envelope.max_visible_keys,
                                                                      multiprocessor_count)
                                      : 0,
                    prompt(min_width)
                        ? 0
                        : bf16_kv_plan_workspace_bytes(heads, kv_heads, batch, min_width, max_width,
                                                       envelope, multiprocessor_count));
}

std::size_t bf16_kv_plan_workspace_bytes(int heads, int kv_heads, int batch, int min_width,
                                         int max_width, CausalAttentionExecutionEnvelope envelope,
                                         int multiprocessor_count) {
    std::size_t maximum = 0;
    const auto widths   = causal_grouped_workspace_widths(
        min_width, max_width, kBf16KvGroupedMaxWidth, invariant_routes_active());
    for (int width = widths.first; width <= widths.last; ++width) {
        const auto plan = make_bf16_kv_causal_plan(heads, kv_heads, width, batch, envelope,
                                                   multiprocessor_count);
        WorkspaceLayoutBuilder layout;
        (void)allocate_causal_partials(layout, heads, width, plan.partition.capacity, batch);
        if (widths.chunks) allocate_causal_chunk_metadata(layout);
        maximum = std::max(maximum, layout.peak_bytes(1));
    }
    return maximum;
}

} // namespace ninferno::ops::detail
