#pragma once

// How a call of Gemma 4's prompt kernel shares its rows and keys among CTAs. Plain C++: the launch
// (prompt.cu), the kernel and the configuration choice's estimate (product/choice/choice.cpp) read
// the same definitions.
//
// An item is 64 rows of a KV head, or 16 where a call has a few tokens. The keys of a full layer
// are cut into blocks by their place in the text. A row's sums of every block start from zero and
// join in the order of the text, so who sums which block, and when, is not in the bytes. A sweep is
// a CTA over all blocks of an item, one after the other. A part is one over a single block;
// gemma4_prompt_merge_kernel joins an item's. A call sweeps as many items as fill whole waves of
// the board, and the blocks of those left over, its tail, are parts.

#include "ops/common/math.h"

#include <algorithm>
#include <cstddef>

namespace ninferno::ops {

inline constexpr int kGemma4PromptItemRows   = 64;
inline constexpr int kGemma4PromptNarrowRows = 16;
inline constexpr int kGemma4PromptTileKeys   = 32;
inline constexpr int kGemma4PromptBlockTiles = 64;
inline constexpr int kGemma4PromptBlockKeys  = kGemma4PromptBlockTiles * kGemma4PromptTileKeys;
inline constexpr int kGemma4PromptCutHeadDim = 512; // of the full layers
inline constexpr int kGemma4PromptCapability = 75;  // the first build with the kernel

// The most columns of the decode kernels' calls: outside a prefill a wider one is the prompt
// kernel's, or the prefill's where that does not serve the layer.
inline constexpr int kGemma4DecodeColumns = 16;
// The keys up to which one sequence's narrow call of the invariant route profile takes the prefill
// kernel (narrow.cu).
inline constexpr int kGemma4NarrowFewKeys = 128;
// The keys over which a launch of theirs is sure to take every row of a round: past them it may
// lack room in the arena.
inline constexpr int kGemma4NarrowSureKeys = 32768;

// Whether the kernel serves a layer's heads: 256 wide, or 512 on a full layer, a power of two of
// them a KV head.
[[nodiscard]] constexpr bool gemma4_prompt_geometry(int head_dim, int q_heads, int kv_heads,
                                                    int window) {
    const int group = kv_heads > 0 ? q_heads / kv_heads : 0;
    return (head_dim == 256 || (head_dim == kGemma4PromptCutHeadDim && window == 0)) && group > 0 &&
           (group & (group - 1)) == 0;
}

[[nodiscard]] constexpr int gemma4_prompt_blocks(int keys) {
    return div_up(std::max(keys, 1), kGemma4PromptBlockKeys);
}

// Whether a call over at most `keys` keys has more than one block.
[[nodiscard]] constexpr bool gemma4_prompt_cuts(int head_dim, int window, int keys) {
    return head_dim == kGemma4PromptCutHeadDim && window == 0 && gemma4_prompt_blocks(keys) > 1;
}

// The items of a call a KV head.
[[nodiscard]] constexpr int gemma4_prompt_row_blocks(int tokens, int group,
                                                     int rows = kGemma4PromptItemRows) {
    return div_up(tokens * group, rows);
}

struct Gemma4PromptSchedule {
    int rows;     // of an item: 64, or 16
    int items;    // of the call
    int sweeps;   // the first of them; a call that is not cut sweeps none
    int parts;    // of the items after them, block by block
    int a_launch; // and how many of the parts go at a time: their sums wait for the merge
};

// A call of `tokens` with `group` rows a KV head each, over at most `keys` keys, on `slots` SMs.
// Heads of 256 are a sliding layer's: its window is a single block. `int8`: the rows are of int8
// codes (prompt_int8.cuh), not of E4M3 ones.
[[nodiscard]] constexpr Gemma4PromptSchedule gemma4_prompt_schedule(int head_dim, int tokens,
                                                                    int group, int kv_heads,
                                                                    int keys, int slots,
                                                                    bool int8) {
    const bool full  = head_dim == kGemma4PromptCutHeadDim;
    const int blocks = full ? gemma4_prompt_blocks(keys) : 1;
    const int wide   = gemma4_prompt_row_blocks(tokens, group) * kv_heads;
    const int narrow = gemma4_prompt_row_blocks(tokens, group, kGemma4PromptNarrowRows) * kv_heads;
    // A wave of items of 16 rows takes two fifths of the time of one of 64, in a full layer over
    // int8 rows three, but there are four for one, and an SM runs two of 64 side by side where the
    // heads are of 256. So those of 16 are for a call that leaves much of the board idle. The last
    // block counts if it is more than half of one.
    const int fifths = int8 && full ? 3 : 2;
    const int whole = blocks > 1 ? (keys + kGemma4PromptBlockKeys / 2) / kGemma4PromptBlockKeys : 1;
    if (fifths * div_up(narrow * whole, slots) <
        5 * div_up(wide * whole, full ? slots : 2 * slots)) {
        const int parts = blocks > 1 ? narrow * blocks : 0;
        return {kGemma4PromptNarrowRows, narrow, 0, parts, std::min(parts, 3 * slots)};
    }
    // Parts take more than a sweep over the same keys, a twentieth of a block each for their start,
    // and a launch of them ends with some of the board idle, for 0.4 of a block. Three waves a
    // launch keep that in bounds, and a tail of nearly a wave is swept.
    const int tail     = wide % slots;
    const int parts    = tail * blocks;
    const int a_launch = std::min(parts, 3 * slots);
    const double sweep = static_cast<double>(keys) / kGemma4PromptBlockKeys;
    const double side =
        parts > 0 ? (sweep + 0.05 * blocks) * tail / slots + 0.4 * div_up(parts, a_launch) : 0.0;
    if (blocks == 1 || side >= sweep) {
        return {kGemma4PromptItemRows, wide, blocks > 1 ? wide : 0, 0, 0};
    }
    return {kGemma4PromptItemRows, wide, wide - tail, parts, a_launch};
}

// A decode call over int8 rows takes items of 16 rows as well, one an SM, and cuts the keys of each
// into splits: into as many as let all of them, over the call's KV heads and batch rows, run at
// once. But
//   - a sliding layer's has two tiles at least;
//   - a full layer's first items, one of each KV head and batch row, read as fast as the DRAM gives
//     from 9/20 of the SMs on, and past them a split is more sums to join. Not on Turing, whose
//     items load a tile only between two (prompt_walk.cuh Held): there every SM adds to the rate,
//     and one token of the 12B after 32K takes 82.6 us in 68 splits, 101.1 in 31;
//   - where a full layer's fill less than 7/10 of the SMs for as long as they run, an item is cut
//     into up to three.
// On the RTX 3060 and 3090 this is 1.9 % off the best of eight counts in the mean of 231 calls (1
// to 8 batch rows of 1 to 6 tokens after 128 to 16K). Splits by the SMs a batch row are 25 % off.
inline constexpr int kGemma4StepFill = 3;

// `heads`: KV heads by batch rows. `ahead`: an item loads its next tile while it works on one.
[[nodiscard]] constexpr int gemma4_step_splits(int row_blocks, int heads, int window, int tokens,
                                               int slots, bool ahead) {
    const int items = row_blocks * heads;
    int splits      = std::max(slots / items, 1);
    if (window > 0) {
        const int tiles = div_up(window + tokens - 1, kGemma4PromptTileKeys);
        return std::min(splits, std::max(tiles / 2, 1));
    }
    if (ahead) { splits = std::min(splits, div_up(9 * slots, 20 * heads)); }
    while (splits < kGemma4StepFill &&
           10 * items * splits < 7 * slots * div_up(items * splits, slots)) {
        ++splits;
    }
    return splits;
}

// The kernels a batch row of the call launches: one that sweeps, or whose keys are one block; else
// one for every `a_launch` parts, the first with the sweeps, and the merge behind each.
[[nodiscard]] constexpr int gemma4_prompt_launches(const Gemma4PromptSchedule& schedule) {
    return schedule.parts > 0 ? 2 * div_up(schedule.parts, schedule.a_launch) : 1;
}

// The sums of an item in memory: 17 vectors a lane, its rows' `head_dim` values in FP16 and, of
// each lane's two rows, the weights' sum and exponent.
inline constexpr int kGemma4PromptSumVectors = 17;

[[nodiscard]] constexpr std::size_t gemma4_prompt_sum_bytes(int rows) {
    return std::size_t(kGemma4PromptSumVectors) * 16 * (rows / 16 * kGemma4PromptCutHeadDim / 8);
}

// What calls of up to `tokens` over up to `keys` keys hold: an item's sums up to the block in hand,
// and those of a launch's parts. Those of 16 rows, four for one of 64, take no more.
[[nodiscard]] constexpr std::size_t gemma4_prompt_sums_bytes(int tokens, int group, int kv_heads,
                                                             int keys, int slots) {
    const int items = gemma4_prompt_row_blocks(tokens, group) * kv_heads;
    const int parts = std::min(3 * slots, std::min(items, slots) * gemma4_prompt_blocks(keys));
    return (items + parts) * gemma4_prompt_sum_bytes(kGemma4PromptItemRows);
}

} // namespace ninferno::ops
