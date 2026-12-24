#pragma once

// How a call of the INT8 prompt kernel (int8/prompt_fast.cuh) shares its rows and keys among CTAs:
// host arithmetic for the plan and the launch. Only the cuts of the keys (Int8PromptCuts) are in a
// row's bytes.

#include "core/layout.h"
#include "ops/common/math.h"
#include "ops/softmax_attention/common/causal_operands.h"
#include "ops/softmax_attention/dense/causal_cache/int8/prompt_fast_cost.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <vector>

namespace ninferno::ops::detail {

// A full CTA's query rows, and the rows of one warp.
inline constexpr int kInt8PromptCtaRows  = 128;
inline constexpr int kInt8PromptWarpRows = 16;
inline constexpr int kInt8PromptTileKeys = 64;

// Where the blocks of a KV head's keys begin, in key tiles. Every block holds 2048 keys but the
// second: from the third on a KV head's blocks begin 8 tiles before the KV head before's, so that a
// sweep's CTAs, which run in step, do not all move their state through the L2 at once. A launch
// passes the two figures, never others: with them as constants ptxas orders the kernel's PV worse
// (1.5-2 % of a sweep on the RTX 4070 Ti and the RTX 3090).
struct Int8PromptCuts {
    int tiles = 32;
    int phase = 8;

    __host__ __device__ constexpr int begin(int block, int kv_head) const {
        return block * tiles - (block > 1 ? (kv_head & 3) * phase : 0);
    }

    // The blocks of the KV head that has the most in `keys` keys.
    [[nodiscard]] constexpr int count(int keys, int kv_heads) const {
        const int key_tiles = div_up(std::max(keys, 1), kInt8PromptTileKeys);
        int blocks          = 1;
        while (begin(blocks, std::min(kv_heads, 4) - 1) < key_tiles) ++blocks;
        return blocks;
    }

    // `keys` in blocks.
    [[nodiscard]] constexpr double share(int keys) const {
        return static_cast<double>(keys) / (tiles * kInt8PromptTileKeys);
    }
};

inline constexpr Int8PromptCuts kInt8PromptCuts;

// A sweep's state between two blocks, vectors of 16 bytes a lane: one a 16-dimension block and one
// of its two rows' maxima and sums.
inline constexpr int kInt8PromptStateVectors = 17;

[[nodiscard]] inline std::size_t int8_prompt_state_bytes(int query_heads, int width) {
    return std::size_t(query_heads) * div_up(width, kInt8PromptWarpRows) * kInt8PromptStateVectors *
           32 * 16;
}

// Both prompt-fast shapes run one CTA per SM and every CTA of a launch sweeps a similar key range.
// A four-warp CTA, or an eight-warp CTA owning only 64 rows, sweeps in kInt8PromptHalfCtaPercent
// (int8/prompt_fast_cost.h, the one definition the choice's estimate reads too) of a full
// eight-warp CTA's time but covers half the rows.
struct Int8PromptFastLayout {
    bool narrow      = false; // four-warp CTAs throughout
    int narrow_slots = 0;     // eight-warp launch: leading 64-row slots run as half-height CTAs
    long long cost   = 0;     // the time of its CTAs, in percent of one full CTA's sweep
};

// Makespan of an eight-warp launch, in percent of one full CTA's sweep: wide CTAs issue first,
// then the half-height ones, each to the SM that frees first. The SMs are of two kinds, by whether
// they took one of the last wide CTAs, and those of a kind free together: an eager launch asks for
// this some twenty times, and a CTA at a time took a tenth of a millisecond of the host on 170 SMs.
[[nodiscard]] constexpr long long int8_prompt_fast_makespan(int wide, int narrow,
                                                            int multiprocessors) {
    const int partial    = wide % multiprocessors;
    const long long full = 100LL * (wide / multiprocessors);
    long long early = full, late = full + 100; // when the SMs of either kind free
    long long end = partial > 0 ? late : full;
    while (narrow > 0) {
        const bool first = partial == 0 || early <= late;
        long long& free  = first ? early : late;
        free += ::ninferno::ops::kInt8PromptHalfCtaPercent;
        narrow -= first ? multiprocessors - partial : partial;
        end = std::max(end, free);
    }
    return end;
}

inline Int8PromptFastLayout int8_prompt_fast_layout(int width, int query_heads,
                                                    int multiprocessors) {
    constexpr int kRows = kInt8PromptCtaRows;
    constexpr int kHalf = kRows / 2;
    Int8PromptFastLayout best;
    best.cost = int8_prompt_fast_makespan(div_up(width, kRows) * query_heads, 0, multiprocessors);
    // Half-height slots only help the last wave: past two SM-fulls of them nothing changes.
    const int max_slots =
        std::min(div_up(width, kHalf), 2 * div_up(2 * multiprocessors, query_heads));
    for (int slots = 1; slots <= max_slots; ++slots) {
        const int wide = div_up(std::max(width - slots * kHalf, 0), kRows);
        const long long cost =
            int8_prompt_fast_makespan(wide * query_heads, slots * query_heads, multiprocessors);
        if (cost < best.cost) {
            best.cost         = cost;
            best.narrow_slots = slots;
        }
    }
    const long long narrow_cost =
        static_cast<long long>(::ninferno::ops::kInt8PromptHalfCtaPercent) *
        div_up(div_up(width, kHalf) * query_heads, multiprocessors);
    if (narrow_cost <= best.cost) return {true, 0, narrow_cost};
    return best;
}

// A parallel launch: a CTA of four warps takes 64 of the (token, query head) rows of a KV head over
// one block, two CTAs an SM.
inline constexpr int kInt8PromptParallelRows = 64;

[[nodiscard]] inline int int8_prompt_parallel_ctas(int query_heads, int kv_heads, int width) {
    return div_up(query_heads / kv_heads * width, kInt8PromptParallelRows);
}

// The partials its CTAs leave for int8_prompt_block_merge_kernel.
[[nodiscard]] inline std::size_t int8_prompt_partial_bytes(int query_heads, int width, int blocks) {
    WorkspaceLayoutBuilder layout;
    (void)allocate_causal_partials(layout, query_heads, width, blocks, 1);
    return layout.peak_bytes(1);
}

// The key blocks a parallel launch takes at a time where `available` bytes hold the partials of so
// many, and the rows' state beside them where they are not all of the call's `blocks`; 0: not
// one's.
[[nodiscard]] inline int int8_prompt_blocks_at_once(int query_heads, int width, int blocks,
                                                    std::size_t available) {
    if (blocks == 1 || int8_prompt_partial_bytes(query_heads, width, blocks) <= available)
        return blocks;
    int held = blocks - 1;
    while (held > 0 && int8_prompt_partial_bytes(query_heads, width, held + 1) > available) --held;
    // Launches of one size: their CTAs end together.
    return held > 0 ? div_up(blocks, div_up(blocks, held)) : 0;
}

// The key blocks a launch takes where the call runs side by side; 0 where a sweep ends sooner or
// the scratch holds no block's partials.
[[nodiscard]] inline int int8_prompt_parallel_blocks(int query_heads, int kv_heads, int width,
                                                     int keys, int multiprocessors,
                                                     std::size_t available) {
    constexpr auto kCost = kInt8PromptScheduleCost;
    const int blocks     = kInt8PromptCuts.count(keys, kv_heads);
    const double share   = kInt8PromptCuts.share(keys);
    const int at_once    = int8_prompt_blocks_at_once(query_heads, width, blocks, available);
    if (at_once == 0) return 0;
    const int ctas  = kv_heads * int8_prompt_parallel_ctas(query_heads, kv_heads, width);
    double parallel = 0;
    for (double left = share; left > 0; left -= at_once) {
        const double part = std::min<double>(left, at_once); // the last launch's keys end it
        parallel += kCost.parallel + (blocks > 1 ? kCost.merge : 0) +
                    (ctas * part > multiprocessors
                         ? kCost.wave * std::max(ctas * part / (2 * multiprocessors), 1.0)
                         : kCost.block * std::min(part, 1.0));
    }
    const double sweep =
        kCost.sweep +
        static_cast<double>(int8_prompt_fast_layout(width, query_heads, multiprocessors).cost) *
            share;
    return parallel < sweep ? at_once : 0;
}

// The scratch a call of `width` columns over `keys` visible keys takes: room for a sweep's state or
// for the partials of two waves of parallel CTAs, whichever is more. It grows with the width, so
// the widest call's holds every other's.
[[nodiscard]] inline std::size_t int8_prompt_workspace_bytes(int query_heads, int kv_heads,
                                                             int width, int keys,
                                                             int multiprocessors) {
    const int blocks = kInt8PromptCuts.count(keys, kv_heads);
    if (blocks == 1) return 0;
    const int rows = 4 * multiprocessors * kInt8PromptParallelRows; // over one block each
    return std::max(int8_prompt_state_bytes(query_heads, width),
                    std::min(int8_prompt_partial_bytes(query_heads, width, blocks),
                             int8_prompt_partial_bytes(1, rows, 1)));
}

} // namespace ninferno::ops::detail
