#pragma once

#include "core/device_class.h"
#include "ops/generic/generic_gemm.h"

#include <array>
#include <optional>
#include <string_view>

namespace ninferno::ops::detail::generic {

// Shared by offline fitting and the host selector. No timing, GPU name or model identity.
using RelativeInputs = std::array<float, 54>;
[[nodiscard]] std::optional<RelativeInputs>
relative_inputs(const DeviceClass& d, const Problem& problem, int tokens, Route route);

// Build identity of the native feature exporter, independent of the stored model.
[[nodiscard]] std::string_view relative_source_digest();
[[nodiscard]] std::string_view relative_kernel_digest();
[[nodiscard]] std::string_view relative_fit_status();

// Lower is better, only within one call. An absent score defers to the other authorities.
[[nodiscard]] std::optional<float> relative_score(const DeviceClass& d, const Problem& problem,
                                                  int tokens, Route route);

} // namespace ninferno::ops::detail::generic
