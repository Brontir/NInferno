#include "ops/generic/relative_selector.h"

#include "core/device_class.h"
#include "ninferno/types.h"
#include "ops/common/route_probe.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/relative_score.h"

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
bool candidate_speed_width(Family family, const Problem& p, const Weight& w, int tokens) {
    if (tokens < 1 || tokens > 32) return false;
    switch (family) {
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
    case Family::W4a8Mma:
    case Family::W4a4Mma:
    case Family::StagedMma:
    case Family::TiledMma:
    case Family::Nvfp4TiledMma:
        return tokens >= kPrefillBandMinTokens;
    default:
        return false;
    }
}

namespace {

template <class Visit>
void admitted(const Problem& p, const Weight& w, int tokens, Visit visit) {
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
            if (!route_admits(r, w, p.policy)) continue;
            if (!candidate_speed_width(family, p, w, tokens)) return;
            const auto resolved = resolve_route(r, w, call);
            if (resolved.reason != Demotion::None || !(resolved.executed == r)) continue;
            if (executed_workspace_bytes(r, resolved.r8_prequantized, p.k, p.n, p.epilogue,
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
    consider(Family::GgmlVec, ggml_vec_schedule_count());
    consider(Family::GgmlMmq, 1);
}

std::vector<RelativeCandidate> rank(const DeviceClass& d, const Problem& p, const Weight& w,
                                    int tokens) {
    std::vector<RelativeCandidate> candidates;
    admitted(p, w, tokens, [&](Route r) {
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

const DeviceClass* eligible_device(const Ask& ask, const Problem& p, const Weight& w) {
    constexpr int max_dim = 1 << 24; // as in execution_tool: keep the launch indices representable
    if (ask.policy != RoutePolicy::Relative || ask.profile != Profile::Speed || ask.tokens < 1 ||
        ask.tokens > 32 || ask.lanes < 0 || ask.lanes > ask.tokens ||
        ask.lanes > static_cast<int>(kMaximumConcurrency) ||
        (p.policy != LinearPolicy::AllowA8 && p.policy != LinearPolicy::A16Only) ||
        (p.epilogue != Epilogue::Store && p.epilogue != Epilogue::AddResidual &&
         p.epilogue != Epilogue::SwiGlu) ||
        p.n < 1 || p.n > max_dim || p.k < 1 || p.k > max_dim || w.qtype != p.qtype || w.k != p.k ||
        w.n < call_weight_rows(p) || w.k_order != nullptr || !supports(w))
        return {};
    const auto pins = route_pins();
    if (route_probe_state.quantized_act >= 0 || route_probe_state.tokens_as != 0 ||
        (ask.tokens <= kDecodePinMaxTokens ? pins.decode != DecodeRoute::Auto
                                           : pins.prefill != PrefillRoute::Auto))
        return {};
    const DeviceClass* device;
    try {
        device = &device_class();
    } catch (const std::exception&) {
        return {}; // A CPU caller with neither a device nor a scoped board.
    }
    const auto& d = *device;
    const int cc  = d.compute_capability();
    if (cc != NINFERNO_BUILD_ARCH || (cc != 86 && cc != 89 && cc != 120) ||
        !d.facts.has_roofline() || !d.features.mma_bf16_native || d.features.mma_slow || d.sms < 1)
        return {};
    // Isolated timings have no round context. Preserve the measured several-sequence
    // verify boundary. Elsewhere lanes change neither the launch nor its admission.
    if (ask.lanes > 1 && mmq_verify_rule(w, p.policy, p.n, ask.tokens, ask.lanes)) return {};

    return device;
}

std::span<const RelativeCandidate> lookup(const Ask& ask, const Problem& p, const Weight& w) {
    const auto* device = eligible_device(ask, p, w);
    if (!device || relative_fit_status() != "active") return {};
    const auto& d = *device;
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
                                group_sums_plane_enabled()};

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
    return cache.lists.emplace(key, rank(d, p, w, ask.tokens)).first->second;
}

} // namespace

void append_relative_probe(std::string& bytes, const DeviceClass& d, const Problem& p,
                           const Weight& w, int tokens) {
    // Use float32 bits as consumed by the trees. The byte order is fixed on all hosts.
    admitted(p, w, tokens, [&](Route route) {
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
    const auto* device = eligible_device(ask, p, w);
    if (!device) return {};
    std::vector<Route> routes;
    admitted(p, w, ask.tokens, [&](Route r) {
        if (relative_inputs(*device, p, ask.tokens, r)) routes.push_back(r);
    });
    return routes;
}

std::vector<RelativeCandidate> relative_candidates(const Ask& ask, const Problem& problem,
                                                   const Weight& weight) {
    const auto list = lookup(ask, problem, weight);
    return {list.begin(), list.end()};
}

std::optional<Route> relative_route(const Ask& ask, const Problem& problem, const Weight& weight) {
    const auto list = lookup(ask, problem, weight);
    // Synthetic or extrapolated boards can still inspect the diagnostic ranking. Serving
    // consumes only verified reference facts, at the widths in the decision inventory.
    if (list.empty() || ask.tokens > 16 || device_class().facts.source != FactSource::Verified)
        return std::nullopt;
    return list.front().route;
}

} // namespace ninferno::ops::detail::generic
