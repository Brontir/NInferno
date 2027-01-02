#pragma once

// How many blocks a column's top-k selection takes (dsa.cu), from the keys, the columns and the
// SMs and native reduction support, and so how many kernels dsa_select launches. The launch and the
// plan of a captured round both read it (models/qwen3_5/program/planning/graph_profiles.h). Plain
// C++, held to the kernels by tests/ops/test_dsa.cpp.

#include <algorithm>
#include <cstdint>

namespace ninferno::ops {

struct DsaSelectSplit {
    int chunks = 1; // blocks a column; one: the kernel that walks the column alone
    int keys   = 0; // the scores a chunk takes
    bool resident = false; // one block with 16 scores per lane
};

inline constexpr int kDsaChunkStep       = 1024; // a key a thread
inline constexpr int kDsaMinChunkKeys    = 4 * kDsaChunkStep;
inline constexpr int kDsaSplitPasses     = 5;    // a split's launches: four digits and the set
inline constexpr int kDsaSplitMaxWaves   = 4;    // the most blocks of a split an SM is given
inline constexpr int kDsaSplitLaunchKeys = 8192; // the walk its four further launches cost

// Both forms walk a column's scores five times, so the split wins by the longest walk an SM is
// given: its blocks times their keys, a block's start and its sums over the chunks counted as the
// least chunk.
[[nodiscard]] constexpr DsaSelectSplit dsa_select_split(int max_keys, int columns, int sms,
                                                        int cc = 0) {
    DsaSelectSplit best{1, max_keys};
    if (sms < 1 || columns < 1 || max_keys < 1) return best;
    const auto walk = [&](int chunks, int keys) {
        const std::int64_t blocks = std::int64_t{columns} * chunks;
        return ((blocks - 1) / sms + 1) * (keys + kDsaMinChunkKeys);
    };
    std::int64_t shortest = walk(1, max_keys) - kDsaSplitLaunchKeys;
    for (int waves = 1; waves <= kDsaSplitMaxWaves; ++waves) {
        const int most   = (max_keys - 1) / kDsaMinChunkKeys + 1;
        const int chunks = std::min(waves * sms / columns, most);
        if (chunks < 2) continue;
        const int keys = ((max_keys - 1) / (chunks * kDsaChunkStep) + 1) * kDsaChunkStep;
        if (walk(chunks, keys) < shortest) {
            best     = {(max_keys - 1) / keys + 1, keys};
            shortest = walk(chunks, keys);
        }
    }
    // Up to 16 scores a thread fit the resident selector. Replace
    // five passes only where the walk model would otherwise split.
    // Three passes over 4096/1024/1024 buckets rely on native warp sums.
    if (cc >= 80 && best.chunks > 1 && max_keys <= 16 * kDsaChunkStep) return {1, max_keys, true};
    return best;
}

// The kernels of a dsa_select call whose scores fit one tile: the scores, then the selection.
[[nodiscard]] constexpr int dsa_select_launches(int max_keys, int columns, int sms, int cc = 0) {
    return 1 + (dsa_select_split(max_keys, columns, sms, cc).chunks > 1 ? kDsaSplitPasses : 1);
}

} // namespace ninferno::ops
