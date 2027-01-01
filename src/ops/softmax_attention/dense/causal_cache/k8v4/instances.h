#pragma once

#include "ops/softmax_attention/dense/causal_cache/k8v4/schedule.cuh"

namespace ninferno::ops::detail {

template <class G, int Tokens>
struct K8V4KvGroupedInstance {
    static_assert(Tokens > 0 && Tokens * G::GroupSize <= 64);
    static constexpr int kRowTiles = (Tokens * G::GroupSize + 15) / 16;
    // 64-key tiles: the 7 * 64 * 256 / 2 B arena plus the static Q, P and scale tiles. Turing's
    // 64 KiB takes 32-key tiles, two blocks an SM.
    static constexpr bool kWideKeys =
        Tokens != 1 &&
        std::size_t{7 * 64 * 256 / 2} + std::size_t{kRowTiles} * 16 * (256 + 2 * 64 + 4) + 64 * 4 <=
            kMaxSharedBytesPerBlock;
    using Schedule = K8V4KvGroupedMmaSchedule<Tokens,
                                              kRowTiles == 4   ? 16
                                              : kRowTiles == 3 ? 12
                                                               : 8,
                                              kWideKeys ? 64 : 32, kWideKeys ? 1 : 2>;

    // Before native FP8 a score tile widens the operands and executes
    // two FP16 MMAs per dot step. Give these CTAs eight warps per row tile.
    struct Stripe : K8V4KvGroupedMmaSchedule<Tokens, kRowTiles == 1 ? 8 : 16, kWideKeys ? 64 : 32,
                                             kWideKeys ? 1 : 2> {
        // Leave six or more warps to widen V. One row tile has eight total
        // warps, two have sixteen. Each score stripe covers whole 8-key tiles.
        static constexpr int kScoreWarps = kRowTiles == 1 ? 2 : 4;
    };
#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 89
    using Decode = std::conditional_t<kRowTiles <= 2, Stripe, Schedule>;
#else
    using Decode = Schedule;
#endif
    using Merge                    = K8V4KvMergeSchedule;
};

// 128 x 64 tuned; Volta's 96 KiB and Turing's 64 KiB take the first smaller tile that fits (the
// split plan still counts 128-row tiles, which only changes how many KV splits it picks).
using K8V4KvTiledInstance =
    fitting_schedule<K8V4KvTiledMmaSchedule<kMxfp8TiledQueryRows, 64>,
                     fitting_schedule<K8V4KvTiledMmaSchedule<kMxfp8TiledQueryRows, 32>,
                                      K8V4KvTiledMmaSchedule<64, 32>>>;

} // namespace ninferno::ops::detail
