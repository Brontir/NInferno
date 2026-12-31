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
    using Schedule                 = K8V4KvGroupedMmaSchedule<Tokens,
                                              kRowTiles == 4   ? 16
                                                              : kRowTiles == 3 ? 12
                                                                               : 8,
                                              kWideKeys ? 64 : 32, kWideKeys ? 1 : 2>;
    using Merge                    = K8V4KvMergeSchedule;
};

// 128 x 64 tuned; Volta's 96 KiB and Turing's 64 KiB take the first smaller tile that fits (the
// split plan still counts 128-row tiles, which only changes how many KV splits it picks).
using K8V4KvTiledInstance =
    fitting_schedule<K8V4KvTiledMmaSchedule<kMxfp8TiledQueryRows, 64>,
                     fitting_schedule<K8V4KvTiledMmaSchedule<kMxfp8TiledQueryRows, 32>,
                                      K8V4KvTiledMmaSchedule<64, 32>>>;

// Both 64-key tiles fit one CTA per SM. Halve the query rows if every smaller CTA
// still fits that wave, without changing the KV partition or a row's arithmetic.
template <class Launch>
void with_k8v4_kv_tile(int heads, int width, int splits, int sms, Launch launch) {
    using Half = K8V4KvTiledMmaSchedule<64, 64>;
    if constexpr (K8V4KvTiledInstance::kKeyRows == 64) {
        const auto tiles =
            (static_cast<std::int64_t>(width) + Half::kQueryRows - 1) / Half::kQueryRows;
        if (tiles * heads * splits <= sms) return launch.template operator()<Half>();
    }
    launch.template operator()<K8V4KvTiledInstance>();
}

} // namespace ninferno::ops::detail
