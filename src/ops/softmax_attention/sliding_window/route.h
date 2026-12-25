#pragma once

// Which route a sliding_window_attention call takes, in plain C++: its plan (launch.cu) and the
// graphs a start captures (models/qwen3_5/program/planning/graph_profiles.cpp) read it.

#include <cstdint>

namespace ninferno::ops::detail {

// The context up to which a call runs direct, one kernel; past it the splits of the keys and their
// reduce, two.
[[nodiscard]] constexpr std::uint32_t sliding_window_direct_context(std::uint32_t window,
                                                                    int tokens, int batch) {
    return window == 2048 && tokens > 8 && batch >= 6 ? 128U : 96U;
}

} // namespace ninferno::ops::detail
