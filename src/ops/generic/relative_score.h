#pragma once

#include "core/device_class.h"
#include "ops/generic/generic_gemm.h"

#include <array>
#include <optional>
#include <string_view>

namespace ninferno::ops::detail::generic {

// Shared by offline fitting and the host selector. No timing, GPU name or model identity.
// The inputs describe any call the build's kernels and the board's facts can describe. They
// carry no list of architectures, formats or widths: what the stored trees may score is the
// fit's own scope below, so new races extend the ranker without a change here.
using RelativeInputs = std::array<float, 54>;
[[nodiscard]] std::optional<RelativeInputs>
relative_inputs(const DeviceClass& d, const Problem& problem, int tokens, Route route);

// The stored fit's scope on this build's architecture, generated with the trees from the races
// that trained them (relative_model.inc kFitCells). The widest measured call of a weight format,
// 0 for a format the races do not hold. Independent of whether the fit is stale.
[[nodiscard]] int relative_fit_tokens(QType qtype);
// The widest call whose ranked answer the engine serves: the widths that passed the end-to-end
// gate when the fit was accepted. Wider measured widths answer diagnostic queries only.
[[nodiscard]] int relative_serve_tokens();

// Build identity of the native feature exporter, independent of the stored model.
[[nodiscard]] std::string_view relative_source_digest();
[[nodiscard]] std::string_view relative_kernel_digest();
[[nodiscard]] std::string_view relative_fit_status();

// Lower is better, only within one call. An absent score defers to the other authorities:
// no active fit, a call outside the fit's scope, or one the inputs cannot describe.
[[nodiscard]] std::optional<float> relative_score(const DeviceClass& d, const Problem& problem,
                                                  int tokens, Route route);

} // namespace ninferno::ops::detail::generic
