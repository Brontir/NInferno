#pragma once

#include "ops/generic/route_authorities.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::ops::detail::generic {

// Width and workspace band shared by the ranked selector and the explicit lab screen. The band
// is each family's launch contract. How wide a call the ranker scores is the fit's scope.
[[nodiscard]] bool candidate_speed_width(Family family, const Problem& problem,
                                         const Weight& weight, int tokens);

// Fixed host probes use physical admission directly, independent of the fit,
// process route pins and policy. Never ask the selector recursively here.
void append_relative_probe(std::string& bytes, const DeviceClass& d, const Problem& p,
                           const Weight& w, int tokens);
[[nodiscard]] std::string relative_probe_digest();

// Why the relative authority leaves a call to the release's evidence walk. Every abstention has
// one named reason, so a coverage report reads the gaps from the engine itself.
enum class RelativeAbstain : std::uint8_t {
    None,    // it ranks the call
    Policy,  // the route policy is not `relative`
    Profile, // a prefill or invariant call: their summation contracts have other authorities
    Call,    // a shape, activation policy, epilogue or weight layout the ranker does not describe
    Pin,     // a maintainer's route pin or probe decides the call
    Device,  // no bound device, or a build of another architecture
    Facts,   // the board lacks the facts the inputs read (the roofline's clocks and bus)
    Architecture, // the races hold no board of this build's architecture
    Stale,        // the build's dense kernels are not the ones the races timed
    Format,       // the races hold no weight of this format
    Width,        // wider than the widest race of this format
    Lanes,        // a round of several sequences under the measured MMQ verify boundary
    Menu,         // no admitted candidate has a score
    Unserved,     // ranked for diagnosis only: past the served width, or on unverified facts
};

[[nodiscard]] std::string_view relative_abstain_name(RelativeAbstain reason) noexcept;

// The reason the engine would not take the ranked answer for this call; None where it does.
[[nodiscard]] RelativeAbstain relative_abstain(const Ask& ask, const Problem& problem,
                                               const Weight& weight);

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
