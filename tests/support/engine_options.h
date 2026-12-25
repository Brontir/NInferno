#pragma once

// The options a test's engine starts from: the release's, without the kernel timings of a start
// (--start-timing, --round-tiles). Two engines of a test and two runs of it then launch the same
// kernels, and none reads or writes the user's cache of winners and verdicts.

#include "ninferno/types.h"

namespace ninferno::test {

[[nodiscard]] inline EngineOptions engine_options() {
    EngineOptions options;
    options.maintainer.start_timing = StartTiming::Off;
    options.maintainer.round_tiles  = RoundTiles::Off;
    return options;
}

} // namespace ninferno::test
