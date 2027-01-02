#pragma once

// The cost of a kernel's launch in a captured graph, one definition for every model that reads it.
// Its provenance is recorded in the route cost model's registry.

#include <string_view>

namespace ninferno {

// The cost of a kernel launch node inside graph replay: the one place a launch is priced (#617
// step B). Reader: through its `launch_seconds` argument, the chain pricing
// (ops/common/projection_chain.h). Other
// launch-like numbers are different facts and keep their own names, all pinned in
// tests/test_launch_node.cpp:
//   - route_cost::kQuantLaunchSeconds (1.7e-6, Fitted): the A8 activation quantizer kernel, its
//     launch plus its scale and sum planes, inside the route model; not a bare node.
//   - choice kKernelCost: a kernel's residual beyond its bytes (ramp and epilogue included), not a
//     launch.
//   - core/pdl.cuh: a captured node with the programmatic attribute takes 1.3-1.5 us against
//     0.84-0.96 us without it (RTX 3090); a comment, read by no model.
// A generation without a row is unknown (0): launches then only break a tie.
// Provenance (Fact / Counted / Fitted) is recorded in the route cost model's registry:
// route_cost::kLaunchNodeAda (ops/generic/route_cost_constants.h, listed there). The row is the
// per-launch t0 fitted from the Ada census, three cards (RTX 4060 Ti, 4070 Ti, 4090), without
// PDL; its holdout record is h_launch_node (core/fitted_holdouts.h). Not yet carried: a pdl axis
// and the compiled-kernel hash.
struct LaunchNode {
    std::string_view generation;
    double seconds;
    int cards;
};

inline constexpr LaunchNode kLaunchNode[] = {
    {"ada", 1.5e-6, 3},
};

[[nodiscard]] constexpr double launch_node_seconds(std::string_view generation) noexcept {
    for (const auto& n : kLaunchNode) {
        if (n.generation == generation) { return n.seconds; }
    }
    return 0.0;
}

} // namespace ninferno
