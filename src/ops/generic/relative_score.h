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
using RelativeInputs = std::array<float, 68>;
// What the inputs read of the board itself, the same for every call and candidate:
// multiprocessors, DRAM GB/s, reference clock GHz, L2 bytes a multiprocessor, and whether the
// BF16 MMA is emulated and slow. Two boards equal in these are one board to the trees,
// whatever their chip, PCI id or memory size. nullopt where relative_inputs has none.
using RelativeBoard = std::array<float, 6>;
[[nodiscard]] std::optional<RelativeBoard> relative_board(const DeviceClass& d);
[[nodiscard]] std::optional<RelativeInputs>
relative_inputs(const DeviceClass& d, const Problem& problem, int tokens, Route route);

// The stored fit's scope on this build's architecture, generated with the trees from the races
// that trained them (relative_model.inc kFitCells). The widest measured call of a weight format,
// 0 for a format the races do not hold. Independent of whether the fit is stale.
[[nodiscard]] int relative_fit_tokens(QType qtype);
// Whether the races timed this board (relative_model.inc kFitBoards): one the trees read the
// same inputs of (relative_board), so its ranking is the measured one. The fit ranks such a
// board at every width of its scope.
[[nodiscard]] bool relative_fit_holds(const DeviceClass& d);
// Whether the fit is carried at this width to a board of the build's architecture it has no
// race of (kFitCarried). The fitter holds every raced board out in turn and keeps the width
// bands where each of them, ranked by the fit of the others, beat the evidence walk on the
// same races. An architecture of one raced board has no such measurement and carries
// nothing: the ranking then serves that board alone.
[[nodiscard]] bool relative_fit_carries(int tokens);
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
// every route it can name is still admitted by this build.
[[nodiscard]] bool relative_fit_raced();

// The ring tile's sources. The ranking orders the tile, and no race records which one it timed.
[[nodiscard]] std::string_view relative_ring_digest();

// Whether relative_fit_aged.txt lists this build: its kernels where they are not those of the
// races, and its ring tile always. A line there is a reviewed statement that the change reorders
// nothing the fit ranks.
[[nodiscard]] bool relative_fit_reviewed();

// Lower is better, only within one call. An absent score defers to the other authorities:
// no active fit, a call outside the fit's scope, or one the inputs cannot describe.
[[nodiscard]] std::optional<float> relative_score(const DeviceClass& d, const Problem& problem,
                                                  int tokens, Route route);

} // namespace ninferno::ops::detail::generic
