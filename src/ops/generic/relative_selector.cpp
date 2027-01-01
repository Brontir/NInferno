#include "ops/generic/relative_selector.h"

#include "core/device_class.h"
#include "ninferno/types.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/route_duel.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/relative_score.h"
#include "ops/generic/route_authorities.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <exception>
#include <map>
#include <span>
#include <string>
#include <tuple>
#include <type_traits>

namespace ninferno::ops::detail::generic {

// route-tune measures some schedules outside their dispatch bands. In particular W4A8
// gets a full arena in a sweep even at widths where the engine reserves no such planes.
bool candidate_speed_width(Route route, const Problem& p, const Weight& w, int tokens) {
    if (tokens < 1) return false;
    switch (route.family) {
    case Family::RegisterMma:
        return true;
    case Family::R8Mma:
        if (tokens == 1) return r8_call_refusal(p, w, tokens) == R8CallRefusal::None;
        return tokens <= kR8VerifyTokens &&
               (r8_verify_tunable(w, p.policy, tokens) || r8_fits(w.qtype, w.k, tokens));
    case Family::GgmlVec:
        return vec_call(w, p.policy, tokens);
    case Family::GgmlMmq:
        if (tokens < kMmqMinTokens) return false;
        return tokens <= kMmqMaxTokens
                   ? mmq_call(w, p.policy, p.n, tokens)
                   : p.n % ggml_mmq::kRowMultiple == 0 && mmq_admits(w, p.policy);
    case Family::RingMma:
        // Past a pass the rule alone gives it a call (ring_round_whole): no race of the fit holds
        // the tile there.
        return tokens <= ring_pass_tokens(route.schedule) &&
               ring_dispatched(route.schedule, p, tokens);
    case Family::W4a8Mma:
    case Family::W4a4Mma:
    case Family::StagedMma:
    case Family::TiledMma:
    case Family::Nvfp4TiledMma:
    case Family::I8Mma:
    case Family::WideMma:
        return tokens >= kPrefillBandMinTokens;
    default:
        return false;
    }
}

namespace {

// `k_warps`: only the register-MMA schedules of this K split (a wide NVFP4 A16 call's one
// summation order, nvfp4_wide_k_warps); 0: every admitted route.
template <class Visit>
void admitted(const Problem& p, const Weight& w, int tokens, int k_warps, Visit visit) {
    const auto capacity = workspace_capacity_bytes(p, &w, tokens, tokens);
    // As in route_query, select for a contiguous, aligned engine call. The actual launch
    // still resolves its own stride, segments, alignment and remaining arena.
    const CallLayout call{.ldx            = p.k,
                          .tokens         = tokens,
                          .rows           = p.n,
                          .epilogue       = p.epilogue,
                          .workspace_free = capacity};
    const auto consider = [&](Family family, int schedules) {
        for (int i = 0; i < schedules; ++i) {
            const Route r{family, static_cast<std::uint8_t>(i)};
            if (k_warps != 0 &&
                (family != Family::RegisterMma || rmma_schedule_info(i).warps_k != k_warps))
                continue;
            if (!route_admits(r, w, p.policy)) continue;
            if (!candidate_speed_width(r, p, w, tokens)) continue;
            const auto resolved = resolve_route(r, w, call);
            if (resolved.reason != Demotion::None || !(resolved.executed == r)) continue;
            if (executed_workspace_bytes(r, resolved.r8_prequantized, p.qtype, p.k, p.n, p.epilogue,
                                         tokens) > capacity)
                continue;
            visit(r);
        }
    };
    // The schedule lists of route_tune_tool.cpp. route_admits checks the compiled tile,
    // features (including clusters), policy, actual plane alignment and K step.
    consider(Family::RegisterMma, rmma_schedule_count());
    consider(Family::W4a4Mma, w4a4_schedule_count());
    consider(Family::W4a8Mma, w4a8_schedule_count());
    consider(Family::R8Mma, r8_schedule_count());
    consider(Family::StagedMma, staged_schedule_count());
    consider(Family::TiledMma, tiled_schedule_count());
    consider(Family::Nvfp4TiledMma, nvfp4_tiled_schedule_count());
    consider(Family::I8Mma, i8_schedule_count());
    consider(Family::GgmlVec, ggml_vec_schedule_count());
    consider(Family::GgmlMmq, 1);
    consider(Family::RingMma, ring_schedule_count());
}

std::vector<RelativeCandidate> rank(const DeviceClass& d, const Problem& p, const Weight& w,
                                    int tokens, int k_warps) {
    std::vector<RelativeCandidate> candidates;
    admitted(p, w, tokens, k_warps, [&](Route r) {
        // No race holds the kernel of 4-bit activations, and no round takes it (w4a4_rule).
        if (r.family == Family::W4a4Mma) return;
        // Beside a companion the rounds decide about the ring tile (rounds_tile).
        if (followed_by_companion(r)) return;
        const auto score = relative_score(d, p, tokens, r);
        if (score && std::isfinite(*score)) candidates.push_back({r, *score});
    });
    std::sort(candidates.begin(), candidates.end(),
              [](const RelativeCandidate& a, const RelativeCandidate& b) {
                  return a.score == b.score ? route_name(a.route) < route_name(b.route)
                                            : a.score < b.score;
              });
    return candidates;
}

// Same plane offsets as a decision replay, with a separate value for an absent plane.
// No address or contents of a weight are retained.
int alignment(const void* plane) {
    return plane ? static_cast<int>(reinterpret_cast<std::uintptr_t>(plane) % 16) : 16;
}

struct Eligibility {
    const DeviceClass* device = nullptr;
    RelativeAbstain reason    = RelativeAbstain::None;
};

// Whether a kernel of 4-bit activations can take the call. No race holds one. A call without it
// is under AllowA4 what it is under AllowA8, as every call on a build without those kernels.
bool a4_candidate(const Problem& p, const Weight& w, int tokens) {
    for (int i = 0; i < w4a4_schedule_count(); ++i) {
        const Route r{Family::W4a4Mma, static_cast<std::uint8_t>(i)};
        if (route_admits(r, w, p.policy) && candidate_speed_width(r, p, w, tokens)) return true;
    }
    return false;
}

// What the inputs and the admission can describe at all, whatever the stored fit holds. The
// races of a new fit are collected through this half alone (relative_fit_candidates).
Eligibility describable(const Ask& ask, const Problem& p, const Weight& w) {
    using enum RelativeAbstain;
    constexpr int max_dim = 1 << 24; // as in execution_tool: keep the launch indices representable
    if (ask.policy != RoutePolicy::Relative) return {nullptr, Policy};
    if (ask.profile != Profile::Speed) return {nullptr, Profile};
    if (ask.tokens < 1 || ask.lanes < 0 || ask.lanes > ask.tokens ||
        ask.lanes > static_cast<int>(kMaximumConcurrency) ||
        (ask.lanes == 0 && a4_candidate(p, w, ask.tokens)) ||
        (p.epilogue != Epilogue::Store && p.epilogue != Epilogue::AddResidual &&
         p.epilogue != Epilogue::SwiGlu) ||
        p.n < 1 || p.n > max_dim || p.k < 1 || p.k > max_dim || w.qtype != p.qtype || w.k != p.k ||
        w.n < call_weight_rows(p) || w.k_order != nullptr || !supports(w))
        return {nullptr, Call};
    // A probe changes what a call computes in, which no race describes. A route pin needs no
    // word here: it answers ahead of the ranking where its family can compute the call
    // (route-pin), and leaves every other call on its automatic route, the ranking's included.
    if (route_probe_state.quantized_act >= 0 || route_probe_state.tokens_as != 0)
        return {nullptr, Pin};
    const DeviceClass* device;
    try {
        device = &device_class();
    } catch (const std::exception&) {
        return {nullptr, Device}; // A CPU caller with neither a device nor a scoped board.
    }
    const auto& d = *device;
    if (d.compute_capability() != NINFERNO_BUILD_ARCH) return {nullptr, Device};
    // An emulated or slow BF16 MMA is an input of the ranking, not a refusal: the races of
    // such a board teach its order.
    if (!d.facts.has_roofline() || d.sms < 1) return {nullptr, Facts};
    // A wide NVFP4 A16 call keeps one summation order at every width. Where that is a
    // register MMA's K split, the schedules of the split are the menu (wide_k_warps);
    // where it is the prefill profile's route, the call is that profile's.
    if (nvfp4_wide_k_warps(ask, p, w) == 0) return {nullptr, Profile};
    // Isolated timings have no round context. Preserve the measured several-sequence
    // verify boundary where the evidence walk runs it: there the round's matrix kernel
    // holds what one timed call does not show. Where another authority of the walk answers
    // ahead of the rule (the analyzer's lists on the verify chips), no boundary is kept
    // and the call is ranked. Elsewhere lanes change neither the launch nor its admission.
    if (ask.lanes > 1 && mmq_verify_rule(w, p.policy, p.n, ask.tokens, ask.lanes) &&
        evidence_route(ask, p, w).family == Family::GgmlMmq)
        return {nullptr, Lanes};
    return {device, None};
}

// The describable calls the stored fit's trees can order at all: its architecture, the inputs
// they read, its formats and their widths, all read from the fit (relative_score.h).
Eligibility scorable(const Ask& ask, const Problem& p, const Weight& w) {
    using enum RelativeAbstain;
    const auto base = describable(ask, p, w);
    if (!base.device) return base;
    const auto status = relative_fit_status();
    if (status == "unsupported") return {nullptr, Architecture};
    if (status != "active") return {nullptr, Stale};
    const int widest = relative_fit_tokens(p.qtype);
    if (widest == 0) return {nullptr, Format};
    if (ask.tokens > widest) return {nullptr, Width};
    return base;
}

// The scorable calls whose order is trusted without a timing: a board the races hold, or one
// the fit is carried to at this width.
Eligibility eligible(const Ask& ask, const Problem& p, const Weight& w) {
    const auto base = scorable(ask, p, w);
    if (base.device && !relative_fit_holds(*base.device) && !relative_fit_carries(ask.tokens))
        return {nullptr, RelativeAbstain::Board};
    return base;
}

// The ranked list of a call `d` can run and the fit can score, kept for the thread.
std::span<const RelativeCandidate> ranked(const DeviceClass& d, const Ask& ask, const Problem& p,
                                          const Weight& w) {
    // Same shapes recur across layers before graph capture. Bound the thread's cache and
    // discard it on a device change. Substitutes are keyed by content, never by address.
    const auto key = std::tuple{p.qtype,
                                p.policy,
                                p.epilogue,
                                p.n,
                                p.k,
                                ask.tokens,
                                w.n,
                                w.layout,
                                alignment(w.qdata),
                                alignment(w.qhigh),
                                alignment(w.scales),
                                group_sums_plane_enabled(),
                                beside_companion()};

    struct Cache {
        int ordinal = -1;
        std::string substitute;
        std::map<std::remove_const_t<decltype(key)>, std::vector<RelativeCandidate>> lists;
    };

    thread_local Cache cache;
    const auto* substitute = substituted_device_class_key();
    if (cache.ordinal != d.device ||
        (substitute ? cache.substitute != *substitute : !cache.substitute.empty())) {
        cache.lists.clear();
        cache.ordinal    = d.device;
        cache.substitute = substitute ? *substitute : std::string{};
    }
    if (const auto it = cache.lists.find(key); it != cache.lists.end()) return it->second;
    if (cache.lists.size() >= 512) cache.lists.clear();
    return cache.lists
        .emplace(key, rank(d, p, w, ask.tokens, nvfp4_wide_k_warps(ask, p, w).value_or(0)))
        .first->second;
}

// The one decision of the authority: why it leaves the call to the evidence walk, and the
// ranked list it would otherwise take the first of (empty where nothing is ranked).
struct Decision {
    RelativeAbstain reason;
    std::span<const RelativeCandidate> list;
};

Decision decide(const Ask& ask, const Problem& problem, const Weight& weight) {
    const auto scope = eligible(ask, problem, weight);
    if (!scope.device) return {scope.reason, {}};
    if (dense_tuned_here(ask, problem, weight)) return {RelativeAbstain::Tuned, {}};
    const auto list = ranked(*scope.device, ask, problem, weight);
    if (list.empty()) return {RelativeAbstain::Menu, list};
    // Synthetic or extrapolated boards can still inspect the diagnostic ranking. Serving
    // consumes only verified reference facts.
    if (scope.device->facts.source != FactSource::Verified)
        return {RelativeAbstain::Unverified, list};
    // The margin guards a change of kernel family, and nothing else. A race times a kernel
    // alone, and what it leaves out belongs to the family: the kernel a round runs before it
    // (ggml's vector kernel of a K = 17408 projection took 6 to 7 us more behind another
    // family's kernel than behind its own on an RTX 4090, 4 us on an RTX 5090), and the
    // activation preparation a family shares across the projections of a round. Two
    // schedules of one family run the same code over the same prepared input, so their raced
    // order is the round's and the first candidate needs no lead.
    const Route walk  = evidence_route(ask, problem, weight);
    const auto& first = list.front();
    if (round_keeps_matrix(ask, walk, first.route)) return {RelativeAbstain::Lanes, list};
    if (walk.family != first.route.family) {
        const auto held = std::ranges::find(list, walk, &RelativeCandidate::route);
        if (held != list.end() && held->score - first.score < relative_fit_margin())
            return {RelativeAbstain::Margin, list};
    }
    return {RelativeAbstain::None, list};
}

} // namespace

// End to end the walk's matrix kernel holds what one timed call does not show
// (generic_select.cpp, the MMQ verify band), and a profiled round repeats that: on an RTX 3090
// (Qwen3.8-27B UD-Q4_K_S, eight sequences) the register MMA raced level with it or 12 % ahead on
// the 1024x5120 projections at T 32, with score leads of 1.9 and 3.3. Inside the round it took 14
// to 16 % longer than in its race, and the matrix kernel ran as raced. No margin separates those
// leads from the changes towards the matrix kernel that gain 8 to 13 % of a round on an RTX 4090
// at leads of 2.1 to 2.6.
bool round_keeps_matrix(const Ask& ask, Route walk, Route other) {
    return ask.lanes > 1 && walk.family == Family::GgmlMmq && other.family != walk.family;
}

void append_relative_probe(std::string& bytes, const DeviceClass& d, const Problem& p,
                           const Weight& w, int tokens) {
    // Use float32 bits as consumed by the trees. The byte order is fixed on all hosts.
    admitted(p, w, tokens, 0, [&](Route route) {
        const auto inputs = relative_inputs(d, p, tokens, route);
        if (!inputs) return;
        bytes += route_name(route);
        bytes += '\0';
        for (const auto value : *inputs) {
            const auto word = std::bit_cast<std::uint32_t>(value);
            for (int shift = 0; shift < 32; shift += 8)
                bytes += static_cast<char>((word >> shift) & 255);
        }
    });
    bytes += '\n';
}

std::vector<Route> relative_fit_candidates(const Ask& ask, const Problem& p, const Weight& w) {
    const auto* device = describable(ask, p, w).device;
    if (!device) return {};
    std::vector<Route> routes;
    admitted(p, w, ask.tokens, nvfp4_wide_k_warps(ask, p, w).value_or(0), [&](Route r) {
        if (relative_inputs(*device, p, ask.tokens, r)) routes.push_back(r);
    });
    return routes;
}

std::vector<RelativeCandidate> relative_candidates(const Ask& ask, const Problem& problem,
                                                   const Weight& weight) {
    const auto* device = eligible(ask, problem, weight).device;
    if (!device) return {};
    const auto list = ranked(*device, ask, problem, weight);
    return {list.begin(), list.end()};
}

std::vector<RelativeCandidate> relative_shortlist(const Ask& ask, const Problem& problem,
                                                  const Weight& weight) {
    const auto* device = scorable(ask, problem, weight).device;
    if (!device) return {};
    const auto list = ranked(*device, ask, problem, weight);
    return {list.begin(), list.end()};
}

bool ranking_answers_ring(const Ask& ask, const Problem& problem, const Weight& weight,
                          Route ring) {
    // The companion follows the tile's marks, and no other kernel leaves it any.
    if (ask.followed && ring.schedule != kRingExact) return false;
    if (!relative_route(ask, problem, weight)) return false;
    const auto list = relative_candidates(ask, problem, weight);
    return std::ranges::find(list, ring, &RelativeCandidate::route) != list.end();
}

std::string_view relative_abstain_name(RelativeAbstain reason) noexcept {
    using enum RelativeAbstain;
    switch (reason) {
    case None:
        return "none";
    case Policy:
        return "policy";
    case Profile:
        return "profile";
    case Call:
        return "call";
    case Pin:
        return "pin";
    case Device:
        return "device";
    case Facts:
        return "facts";
    case Architecture:
        return "architecture";
    case Stale:
        return "stale";
    case Format:
        return "format";
    case Width:
        return "width";
    case Board:
        return "board";
    case Lanes:
        return "lanes";
    case Menu:
        return "menu";
    case Unverified:
        return "unverified";
    case Margin:
        return "margin";
    case Tuned:
        return "tuned";
    }
    return "none";
}

RelativeAbstain relative_abstain(const Ask& ask, const Problem& problem, const Weight& weight) {
    return decide(ask, problem, weight).reason;
}

std::optional<Route> relative_route(const Ask& ask, const Problem& problem, const Weight& weight) {
    const auto decision = decide(ask, problem, weight);
    if (decision.reason != RelativeAbstain::None) return std::nullopt;
    return decision.list.front().route;
}

} // namespace ninferno::ops::detail::generic
