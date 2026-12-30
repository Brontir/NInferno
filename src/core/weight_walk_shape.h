#pragma once

// Which boards run a companion beside their decode graphs, and how much of one it takes: the host's
// part of core/weight_walk.h, without CUDA's headers, for the dispatch to read.

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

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

// What a followed call of a graph finds read when it begins and when it ends: the bytes of the
// followed calls, and those of the dense calls between them that are not followed.
struct WalkReads {
    double before = 0, after = 0, dense = 0;
};

// How many of a graph's followed calls its companion goes along with; `dense`: the bytes of all the
// graph's dense calls that are not followed. It reads nothing across more than two windows of
// them, only holds SMs from those calls. So it stops before the first such gap from which on more
// of the graph's dense bytes are theirs than are left to follow. That is a model's head before a
// round's drafting: with one or two small matrices of a drafter's four on the tile the companion
// stayed to the end of the round, and the head and the drafter took the longer for it (Gemma 4 12B
// NVFP4: four sequences on an RTX 5070 Ti 1.6 % of the tokens a second, one with nine drafts on an
// RTX 4070 Ti SUPER 15.3 ms a round for 14.4). Attention's keys and values are no part of this: a
// layer's lie before its weights at every layer alike, and what follows them is followed.
[[nodiscard]] std::size_t walk_reach(std::span<const WalkReads> calls, double dense,
                                     double window) noexcept;

} // namespace ninferno
