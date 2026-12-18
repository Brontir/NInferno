#pragma once

#include "core/device_class.h"
#include "ops/generic/generic_gemm.h"

#include <array>
#include <optional>

namespace ninferno::ops::detail::generic {

// Shared by offline fitting and the host selector. No timing, GPU name or model identity.
using RelativeInputs = std::array<float, 50>;
[[nodiscard]] std::optional<RelativeInputs>
relative_inputs(const DeviceClass& d, const Problem& problem, int tokens, Route route);

// Lower is better, only within one call. An absent score defers to the other authorities.
[[nodiscard]] std::optional<float> relative_score(const DeviceClass& d, const Problem& problem,
                                                  int tokens, Route route);

} // namespace ninferno::ops::detail::generic
