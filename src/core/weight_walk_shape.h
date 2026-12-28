#pragma once

// Which boards run a companion beside their decode graphs, and how much of one it takes: the host's
// part of core/weight_walk.h, without CUDA's headers, for the dispatch to read.

#include <cstdint>
#include <optional>

namespace ninferno {

struct DeviceClass;

// How much of a device the companion takes, by the device's facts (weight_walk_rule).
struct WeightWalkShape {
    std::int32_t blocks = 0; // CTAs, one an SM
    std::int32_t warps  = 0; // of a CTA
    // The window: the weight it may be ahead of the graph's own reads. With what other kernels read
    // in between, twice as much.
    std::int64_t ahead_bytes = 0;
    // The replays of a graph's trial, after which it stays or goes; none: it always runs.
    std::int32_t trial = 0;

    friend constexpr bool operator==(const WeightWalkShape&, const WeightWalkShape&) = default;
};

// The companion's shape on a board, none where it does not pay.
[[nodiscard]] std::optional<WeightWalkShape> weight_walk_rule(const DeviceClass& board) noexcept;

} // namespace ninferno
