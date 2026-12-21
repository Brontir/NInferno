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
using RelativeInputs = std::array<float, 65>;
[[nodiscard]] std::optional<RelativeInputs>
relative_inputs(const DeviceClass& d, const Problem& problem, int tokens, Route route);

// The stored fit's scope on this build's architecture, generated with the trees from the races
// that trained them (relative_model.inc kFitCells). The widest measured call of a weight format,
// 0 for a format the races do not hold. Independent of whether the fit is stale.
[[nodiscard]] int relative_fit_tokens(QType qtype);
// The score lead below which the ranking leaves an evidence walk's route of another kernel
// family in place (relative_model.inc kFitMargin). The fitter reads it off races no tree of
// the scoring fit saw: the lead at which the walk's route is typically the fitter's
// --margin-percent slower than a first candidate of another family.
[[nodiscard]] float relative_fit_margin();

// The build's two identities, independent of the stored model.
// Kernels: the dense projection CUDA sources and the dense kernel facts embedded for the build
// architecture. It is what a timing belongs to: races and measured tables carry it, and stay
// valid for as long as those kernels do.
// Features: the admitted menus and input vectors of fixed native probes. It is what the trees
// belong to. A change of the inputs or of admission needs a refit from the stored races, on a
// CPU, and no new measurement.
[[nodiscard]] std::string_view relative_source_digest();
[[nodiscard]] std::string_view relative_kernel_digest();
[[nodiscard]] std::string_view relative_feature_digest();
// "active": the stored fit's trees read this build's inputs, and it ranks. "stale": they do
// not, and every call keeps Evidence. "unsupported": the races hold no call of the build's
// architecture.
[[nodiscard]] std::string_view relative_fit_status();
// Whether the active fit's races timed this build's kernels. A fit whose kernels changed since
// keeps ranking: its order is that of the earlier kernels, as a measured table's would be, and
// every route it can name is still admitted by this build. The start says a refit is due.
[[nodiscard]] bool relative_fit_raced();

// Lower is better, only within one call. An absent score defers to the other authorities:
// no active fit, a call outside the fit's scope, or one the inputs cannot describe.
[[nodiscard]] std::optional<float> relative_score(const DeviceClass& d, const Problem& problem,
                                                  int tokens, Route route);

} // namespace ninferno::ops::detail::generic
