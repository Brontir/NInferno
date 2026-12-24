#pragma once

#include "ops/softmax_attention/dense/causal_cache/int8/schedule.cuh"

namespace ninferno::ops::detail {

template <class G, int Tokens>
struct Int8KvGroupedInstance {
    static_assert(Tokens > 0 && Tokens * G::GroupSize <= 64);
    static constexpr int kRowTiles  = (Tokens * G::GroupSize + 15) / 16;
    // 64-key tiles take a 64 KiB arena: under the limit of every build but Turing's.
    static constexpr bool kWideKeys = G::GroupSize == 8 && kRowTiles >= 3 &&
                                      4 * 64 * 256 < kMaxSharedBytesPerBlock;
    // Of the invariant route profile and of prompts; of a decode graph whose one CTA an SM would
    // not fill the card (Int8KvCausalPlan::one_cta_per_sm).
    using Schedule = Int8KvGroupedMmaSchedule<Tokens,
                                              kWideKeys        ? 4 * kRowTiles
                                              : kRowTiles <= 2 ? 8
                                                               : 2 * kRowTiles,
                                              kWideKeys ? 64 : 32, kWideKeys ? 1 : 2>;
    // Of a decode graph: one CTA an SM, of as many warps as share a row tile's output columns
    // evenly (eight are enough for one row tile). What a CTA does before its first key it does for
    // the whole window's share of an SM; two CTAs an SM, or two waves of one, do it twice.
    using DecodeSchedule = Int8KvGroupedMmaSchedule<Tokens,
                                                    kRowTiles == 1   ? 8
                                                    : kRowTiles == 3 ? 12
                                                                     : 16,
                                                    kWideKeys ? 64 : 32, 1, true>;
    using Merge          = Int8KvMergeSchedule<G::KVHeads == 4 ? 256 : 64>;
};

// 90 KiB tuned; Turing's 64 KiB takes 32-key tiles (54 KiB).
using Int8KvTiledInstance = fitting_schedule<Int8KvTiledMmaSchedule<64, 64, 128>,
                                             Int8KvTiledMmaSchedule<64, 32, 128>>;

} // namespace ninferno::ops::detail
