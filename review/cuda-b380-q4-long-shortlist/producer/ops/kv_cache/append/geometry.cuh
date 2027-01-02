#pragma once

#include <cstdint>

namespace ninferno::ops {

inline constexpr int kKVCacheAppendFullHeadDim = 256;

// Both rotated formats use two or four heads, so each two-warp CTA
// covers whole row pairs. Splitting K and V costs one CTA per input row.
// Bound the split grid to one such CTA per SM warp scheduler.
inline constexpr int kKVRotatedSplitWarps = 2;

constexpr bool kv_split_rotated_planes(std::int64_t rows, int sms) { return rows <= 4LL * sms; }

template <int KVHeadsValue>
struct KVCacheAppendFullGeometry {
    static_assert(KVHeadsValue == 4 || KVHeadsValue == 2);
    static_assert(KVHeadsValue % kKVRotatedSplitWarps == 0);
    static constexpr int KVHeads = KVHeadsValue;
};

using KVCacheAppendD256Kv4 = KVCacheAppendFullGeometry<4>;
using KVCacheAppendD256Kv2 = KVCacheAppendFullGeometry<2>;

} // namespace ninferno::ops
