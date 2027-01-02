#pragma once

// How a call of the prompt kernel (prompt/kernel.cuh) shares its rows and keys among CTAs, in plain
// C++: the launch (prompt/launch.cuh) runs this schedule and the configuration choice
// (product/choice/choice.cpp) prices a prompt by it. Only the cuts of the keys (CausalPromptCuts)
// are in a row's bytes.

#include "ninferno/ops/prefill_routes.h"
#include "ops/common/math.h"

#include <algorithm>
#include <cstddef>

#if defined(__CUDACC__)
#    define NINFERNO_PROMPT_HD __host__ __device__
#else
#    define NINFERNO_PROMPT_HD
#endif

namespace ninferno::ops {

inline constexpr int kCausalPromptTileKeys = 64;
inline constexpr int kCausalPromptWarpRows = 16;
// The query rows of a CTA of a parallel launch.
inline constexpr int kCausalPromptParallelRows = 64;

// Where the blocks of a KV head's keys begin, in key tiles: `small` blocks of 1024 keys, then
// blocks of 2048. The second block holds fewer: from the third on a KV head's blocks begin 4 tiles
// before the KV head before's, so that a sweep's CTAs, which run in step, do not all move their
// state through the L2 at once. A launch passes the figures, never others: with them as constants
// ptxas orders the kernel's PV worse (1.5-2 % of a sweep on the RTX 4070 Ti and the RTX 3090).
struct CausalPromptCuts {
    int tiles = 16;
    int small = 8;
    int phase = 4;

    NINFERNO_PROMPT_HD constexpr int begin(int block, int kv_head) const {
        return (block + (block > small ? block - small : 0)) * tiles -
               (block > 1 ? (kv_head & 3) * phase : 0);
    }

    // The blocks of the KV head that has the most in `keys` keys.
    [[nodiscard]] constexpr int count(int keys, int kv_heads) const {
        const int key_tiles = div_up(std::max(keys, 1), kCausalPromptTileKeys);
        int blocks          = 1;
        while (begin(blocks, std::min(kv_heads, 4) - 1) < key_tiles) ++blocks;
        return blocks;
    }
};

inline constexpr CausalPromptCuts kCausalPromptCuts;

// The prompt kernel's CTAs by codec.
struct CausalPromptCtas {
    int rows;   // the query rows of a sweep's, one an SM
    int paired; // of a parallel launch, that an SM holds
    int half;   // the time of a sweep's of half the rows or of 64, in percent of a full one's
    int parallel_rows = kCausalPromptParallelRows; // the query rows of a parallel launch's
    // The rows of a launch's with SMs to spare (causal_prompt_few), 0: as any other's; and the time
    // of one, in percent of a sweep's.
    int few_rows  = 0;
    int few_alone = 0;
};

inline constexpr CausalPromptCtas kBf16PromptCtas{128, 1, 65, 128, 64, 45};
inline constexpr CausalPromptCtas kNvfp4PromptCtas = kBf16PromptCtas; // its rows come as BF16's do
inline constexpr CausalPromptCtas kFp8PromptCtas{128, 2, 65};
inline constexpr CausalPromptCtas kInt8PromptCtas{128, 2, 65};
inline constexpr CausalPromptCtas kK8v4PromptCtas = kFp8PromptCtas; // a tile of the same bytes

[[nodiscard]] constexpr CausalPromptCtas causal_prompt_ctas(KvCacheStorage storage) {
    return storage == KvCacheStorage::BFloat16           ? kBf16PromptCtas
           : storage == KvCacheStorage::Fp8E4M3Row256    ? kFp8PromptCtas
           : storage == KvCacheStorage::Nvfp4Group16     ? kNvfp4PromptCtas
           : storage == KvCacheStorage::Fp8KeyNvfp4Value ? kK8v4PromptCtas
                                                         : kInt8PromptCtas;
}

// What a schedule's time has beside the keys of its rows, in percent of the time that a sweep's CTA
// takes over 2048 keys, the same for every codec and board (tools/fits/prefill/
// fit_prompt_attention.py): of a launch, a sweep of a call or a parallel launch with its merge, and
// of a CTA of a parallel launch, whose partials are written and read again.
inline constexpr int kCausalPromptLaunchPercent   = 18;
inline constexpr int kCausalPromptParallelPercent = 7;

namespace detail {

// Whether a call runs the prompt kernel, builds of sm_80 and later: one of any width in a prefill,
// and outside the prefill route profile one wider than the storage's grouped tiles.
[[nodiscard]] inline bool causal_prompt_takes(KvCacheStorage storage, int batch, int width,
                                              int grouped_width) {
    return batch == 1 && !invariant_routes_active() &&
           prefill_attention_ignores_width(storage, NINFERNO_BUILD_ARCH) &&
           (prefill_routes_active() || width > grouped_width);
}

} // namespace detail

// The state of the rows that sweeps take, between two blocks: vectors of 16 bytes a lane, one a
// 16-dimension block and one of the lane's two rows' maxima and sums.
inline constexpr int kCausalPromptStateVectors = 17;

[[nodiscard]] constexpr std::size_t causal_prompt_state_bytes(int query_heads, int width) {
    return std::size_t(query_heads) * div_up(width, kCausalPromptWarpRows) *
           kCausalPromptStateVectors * 32 * 16;
}

// What the CTAs of a parallel launch leave: a row's 256 means of a block in FP16, then the maxima
// and sums of all of them.
inline constexpr int kCausalPromptPartialValues = 256 * 2;
inline constexpr int kCausalPromptPartialStats  = 8;

[[nodiscard]] constexpr std::size_t causal_prompt_partial_bytes(int query_heads, int width,
                                                                int blocks) {
    return std::size_t(query_heads) * width * blocks *
           (kCausalPromptPartialValues + kCausalPromptPartialStats);
}

// The CTAs a KV head's rows of `width` tokens are in a parallel launch, over one block.
[[nodiscard]] constexpr int causal_prompt_parallel_ctas(const CausalPromptCtas& ctas,
                                                        int query_heads, int kv_heads, int width) {
    return div_up(query_heads / kv_heads * width, ctas.parallel_rows);
}

// Whether a parallel launch of `width` tokens over `blocks` key blocks takes CTAs of `few_rows`:
// where all of them run side by side, one an SM. Over one block, whose rows differ most in their
// keys, two waves of them still end before one of the taller.
[[nodiscard]] constexpr bool causal_prompt_few(const CausalPromptCtas& ctas, int query_heads,
                                               int kv_heads, int width, int blocks,
                                               int multiprocessors) {
    return ctas.few_rows > 0 &&
           div_up(query_heads / kv_heads * width, ctas.few_rows) * kv_heads * blocks <=
               multiprocessors * (blocks == 1 ? 2 : 1);
}

// The key blocks that a parallel launch of `width` tokens takes at a time where `available` bytes
// hold the partials of so many, and the rows' state beside them where they are not all of the
// call's `blocks`; 0: they hold no block's.
[[nodiscard]] constexpr int causal_prompt_blocks_at_once(int query_heads, int width, int blocks,
                                                         std::size_t available) {
    const std::size_t block = causal_prompt_partial_bytes(query_heads, width, 1);
    if (blocks == 1 || block * blocks <= available) return blocks;
    const int held = static_cast<int>(available / block) - 1;
    // Launches of one size: their CTAs end together.
    return held > 0 ? div_up(blocks, div_up(blocks, held)) : 0;
}

// The scratch a call of `width` columns over `keys` visible keys takes: room for the state of a
// sweep of all of them or for the partials of eight waves of parallel CTAs, two an SM, whichever is
// more. It grows with the width, so the widest call's holds every other's.
[[nodiscard]] constexpr std::size_t causal_prompt_workspace_bytes(int query_heads, int kv_heads,
                                                                  int width, int keys,
                                                                  int multiprocessors) {
    const int blocks = kCausalPromptCuts.count(keys, kv_heads);
    if (blocks == 1) return 0;
    const int rows = 16 * multiprocessors * kCausalPromptParallelRows; // over one block each
    return std::max(causal_prompt_state_bytes(query_heads, width),
                    std::min(causal_prompt_partial_bytes(query_heads, width, blocks),
                             causal_prompt_partial_bytes(1, rows, 1)));
}

// The time of a sweep's CTAs, one an SM, in percent of a full one's: `full` of them issue first,
// then `half` of half the height, `half_percent` each, every one to the SM that frees first. The
// SMs are of two kinds, by whether they took one of the last full CTAs, and those of a kind free
// together: a CTA at a time took a tenth of a millisecond of the host on 170 SMs.
[[nodiscard]] constexpr long long causal_prompt_makespan(int full, int half, int half_percent,
                                                         int multiprocessors) {
    const int partial     = full % multiprocessors;
    const long long waves = 100LL * (full / multiprocessors);
    long long early = waves, late = waves + 100; // when the SMs of either kind free
    long long end = partial > 0 ? late : waves;
    while (half > 0) {
        const bool first = partial == 0 || early <= late;
        long long& free  = first ? early : late;
        free += half_percent;
        half -= first ? multiprocessors - partial : partial;
        end = std::max(end, free);
    }
    return end;
}

// Half-height CTAs only help a sweep's last wave: past two SM-fulls of them nothing changes, but
// for a call that has no others.
[[nodiscard]] constexpr int causal_prompt_most_half_slots(int query_heads, int multiprocessors) {
    return 2 * div_up(2 * multiprocessors, query_heads);
}

// How a call runs: its first `swept` tokens in CTAs that go through every block of their keys, the
// first `half_slots` of every head in CTAs of half the height, the others with their blocks side by
// side, `at_once` of them a launch.
struct CausalPromptSchedule {
    int swept      = 0;
    int half_slots = 0;
    int at_once    = 0;
    double cost    = 0; // in percent of the time of a sweep's CTA over 2048 keys
};

// The schedule of the least time: the tokens of the sweeps from none to all, half a CTA's rows at a
// time, and the tokens they leave in parallel launches. The CTAs of a call of one block have
// nothing to hand on: all side by side. `keys`: before the call's first token and its own.
[[nodiscard]] constexpr CausalPromptSchedule
causal_prompt_schedule(const CausalPromptCtas& ctas, int query_heads, int kv_heads, int width,
                       int keys, int multiprocessors, std::size_t available) {
    const int blocks    = kCausalPromptCuts.count(keys, kv_heads);
    const double before = std::max(keys - width, 0);
    const int half_rows = ctas.rows / 2;
    CausalPromptSchedule best;
    for (int halves = 0; halves <= (blocks > 1 ? div_up(width, half_rows) : 0); ++halves) {
        CausalPromptSchedule s;
        s.swept        = std::min(halves * half_rows, width);
        const int rest = width - s.swept;
        if (s.swept > 0) {
            if (causal_prompt_state_bytes(query_heads, s.swept) > available) break;
            // An odd count of halves has one at least; a last row block that is not full is one.
            long long least = 0;
            const int most =
                std::min(halves, causal_prompt_most_half_slots(query_heads, multiprocessors));
            for (int half = halves % 2; half <= most; half += 2) {
                const long long time =
                    causal_prompt_makespan((halves - half) / 2 * query_heads, half * query_heads,
                                           ctas.half, multiprocessors);
                if (least == 0 || time < least) {
                    least        = time;
                    s.half_slots = half;
                }
            }
            // Longest first: a wave begins an SM-full of CTAs further from the last row than the
            // one before it.
            const double waves = least / 100.0;
            const double load  = halves * query_heads / 2.0 / multiprocessors; // the CTAs an SM
            const double own   = waves - std::max(waves - 1, 0.0) * waves / (2 * load);
            s.cost += kCausalPromptLaunchPercent + 100 / 2048.0 * (waves * before + own * s.swept);
        }
        if (rest > 0) {
            s.at_once = causal_prompt_blocks_at_once(query_heads, rest, blocks, available);
            if (s.at_once == 0) continue;
            const int launches = div_up(blocks, s.at_once);
            // The CTAs of a block that an SM gets, and the 2048s of keys that a row has and that
            // its longest block has. The launches take their load of an SM, each no less than one
            // CTA does alone.
            const bool few =
                causal_prompt_few(ctas, query_heads, kv_heads, rest, s.at_once, multiprocessors);
            const int count    = few ? div_up(query_heads / kv_heads * rest, ctas.few_rows)
                                     : causal_prompt_parallel_ctas(ctas, query_heads, kv_heads, rest);
            const double block = double(kv_heads * count) / multiprocessors;
            const int alone    = few ? ctas.few_alone : ctas.paired > 1 ? ctas.half : 100;
            const double taken = (before + s.swept + rest / 2.0) / 2048;
            const double longest =
                std::min(keys / 2048.0, blocks > kCausalPromptCuts.small + 1 ? 1.0 : 0.5);
            s.cost += kCausalPromptLaunchPercent * launches +
                      std::max(block * ((few ? alone : 100.0 / ctas.paired) * taken +
                                        kCausalPromptParallelPercent * blocks),
                               launches * alone * longest);
        }
        if (best.cost == 0 || s.cost < best.cost) best = s;
    }
    return best;
}

} // namespace ninferno::ops

#undef NINFERNO_PROMPT_HD
