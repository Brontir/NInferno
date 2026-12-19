#pragma once

#include "ops/generic/route_analyzer.h"

#include <cstdint>
#include <optional>
#include <string>

namespace ninferno::ops::route_analyzer {

// One residency wave of the classic W4A8 kernel. The SM terms are for the busiest SM,
// the bus term is for all CTAs in this wave. An absent wave has zero terms.
struct ResidencyWave {
    double bus_ns = 0, sm_ns = 0, issue_ns = 0, tensor_ns = 0, critical_ns = 0, ns = 0;
};

struct ResidencyCost {
    std::optional<double> ns;
    std::string reason; // empty exactly when priced
    int resident_ctas  = 0;
    std::uint64_t ctas = 0, full_waves = 0, tail_ctas = 0, k_steps = 0;
    double quant_ns = 0, quant_launch_ns = 0; // quant_ns includes its launch
    double launch_ns = 0, output_ns = 0;      // product launch, then output and residual traffic
    bool launch_extrapolated = false;
    ResidencyWave full, tail;
    std::optional<double> finite_launch_ns; // opt-in alternative, including both launches
};

// Diagnostic hypothesis for one explicit, standalone, aligned AllowA8 projection with
// ample workspace. No selector or ranker consumes it. Full row tiles and one token tile
// give one cold read of the weight rows, with the quantized activation served from cache.
// The classic tile has one resident CTA per SM. Its K-loop schedule is a proxy for the
// critical path. No spill cost, inter-wave overlap or outside-loop issue is inferred.
[[nodiscard]] ResidencyCost residency_cost(const DeviceClass& device, const Call& call,
                                           detail::generic::Route route,
                                           const Settings& settings = {},
                                           bool finite_launch       = false);

} // namespace ninferno::ops::route_analyzer
