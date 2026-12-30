#pragma once

#include "ops/generic/route_authorities.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::ops::detail::generic {

// Width and workspace band shared by the ranked selector and the explicit lab screen. The band
// is each route's launch contract. How wide a call the ranker scores is the fit's scope.
[[nodiscard]] bool candidate_speed_width(Route route, const Problem& problem, const Weight& weight,
                                         int tokens);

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
    Profile, // a prefill or invariant call, or a wide NVFP4 A16 one the prefill profile's
             // route takes: summation contracts, other authorities
    Call,    // a shape, activation policy, epilogue or weight layout the ranker does not describe
    Pin,     // a maintainer's probe changes what the call computes in
    Device,  // no bound device, or a build of another architecture
    Facts,   // the board lacks the facts the inputs read (the roofline's clocks and bus)
    Architecture, // the races hold no board of this build's architecture
    Stale,        // the stored fit's trees read other inputs than this build's
    Format,       // the races hold no weight of this format
    Width,        // wider than the widest race of this format
    Board,        // the races do not hold this board, and the held-out boards of its
                  // architecture did not carry this width
    Lanes,        // a round of several sequences: the measured MMQ verify boundary, or a
                  // walk's ggml matrix kernel the ranking would leave
    Menu,         // no admitted candidate has a score
    Unverified,   // ranked for diagnosis only: the board's facts are not its reference row
    Margin,       // the evidence walk's route, of another kernel family than the first
                  // candidate, ranks within the fit's margin of it
    Tuned,        // the dense tuner timed the call on this board (--dense-tune)
};

// Whether the ranking answers a call that the ring tile's rule would give `ring`: it has the tile
// among its candidates and a route it trusts (relative_route), the tile itself or another.
[[nodiscard]] bool ranking_answers_ring(const Ask& ask, const Problem& problem,
                                        const Weight& weight, Route ring);
[[nodiscard]] std::string_view relative_abstain_name(RelativeAbstain reason) noexcept;

// The reason the engine would not take the ranked answer for this call; None where it does.
[[nodiscard]] RelativeAbstain relative_abstain(const Ask& ask, const Problem& problem,
                                               const Weight& weight);

struct RelativeCandidate {
    Route route;
    float score; // Lower is better for this call. No unit or meaning across calls.
};

// The ranking's order, with this weight's actual admission and the workspace
// guaranteed at the exact width. Empty where it defers to the release's evidence walk.
[[nodiscard]] std::vector<RelativeCandidate>
relative_candidates(const Ask& ask, const Problem& problem, const Weight& weight);

// The same order for a timing (route_duel.h). It also orders the calls of a board no race holds,
// which relative_candidates leaves out: there a timing, and not the order, picks the route.
[[nodiscard]] std::vector<RelativeCandidate>
relative_shortlist(const Ask& ask, const Problem& problem, const Weight& weight);

// Whether a round of several sequences keeps the evidence walk's ggml matrix kernel, whatever a
// score or a timing of the call alone says for `other`.
[[nodiscard]] bool round_keeps_matrix(const Ask& ask, Route walk, Route other);

// Offline training uses the same admission and feature support even without a current fit.
// Never pass this unordered set to dispatch.
[[nodiscard]] std::vector<Route> relative_fit_candidates(const Ask& ask, const Problem& problem,
                                                         const Weight& weight);

// The route the ranking gives the call: its first candidate. Where that is a kernel of another
// family than the evidence walk's route, it needs a lead over the walk's route of the fit's
// margin (relative_fit_margin): isolated races order the kernels of two families inside a
// round only to a few percent. A narrower lead leaves the walk's route, which nullopt stands
// for, as every abstention does. A schedule of the walk's own family, and a walk's route the
// ranking does not hold, need no lead.
[[nodiscard]] std::optional<Route> relative_route(const Ask& ask, const Problem& problem,
                                                  const Weight& weight);

} // namespace ninferno::ops::detail::generic
