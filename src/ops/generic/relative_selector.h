#pragma once

#include "ops/generic/route_authorities.h"

#include <optional>
#include <string>
#include <vector>

namespace ninferno::ops::detail::generic {

// Width and workspace band shared by the ranked selector and the explicit lab screen.
[[nodiscard]] bool candidate_speed_width(Family family, const Problem& problem,
                                         const Weight& weight, int tokens);

// Fixed host probes use physical admission directly, independent of the fit,
// process route pins and policy. Never ask the selector recursively here.
void append_relative_probe(std::string& bytes, const DeviceClass& d, const Problem& p,
                           const Weight& w, int tokens);
[[nodiscard]] std::string relative_probe_digest();

struct RelativeCandidate {
    Route route;
    float score; // Lower is better for this call. No unit or meaning across calls.
};

// The opt-in speed authority's order, with this weight's actual admission and the workspace
// guaranteed at the exact width. Empty where it defers to the release's evidence walk.
[[nodiscard]] std::vector<RelativeCandidate>
relative_candidates(const Ask& ask, const Problem& problem, const Weight& weight);

// Offline training uses the same admission and feature support even without a current fit.
// Never pass this unordered set to dispatch.
[[nodiscard]] std::vector<Route> relative_fit_candidates(const Ask& ask, const Problem& problem,
                                                         const Weight& weight);

// The first candidate, without copying the list on the selection path.
[[nodiscard]] std::optional<Route> relative_route(const Ask& ask, const Problem& problem,
                                                  const Weight& weight);

} // namespace ninferno::ops::detail::generic
