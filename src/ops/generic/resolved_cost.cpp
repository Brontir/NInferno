#include "ops/generic/resolved_cost.h"

#include "core/mmq_columns.h"
#include "ops/generic/route_query.h"

#include <cmath>

namespace ninferno::ops::route_analyzer {

ResolvedCost resolved_cost(const Card* card, const Call& call,
                           const detail::generic::RouteDescription& execution,
                           const Settings& settings, bool allow_selector) {
    const auto positive = [](double x) { return x > 0 && std::isfinite(x); };
    if (!card || !positive(card->sms) || !positive(card->clk) || !positive(card->bus) ||
        card->floor.size() < 2 || call.n <= 0 || call.k <= 0 || call.tokens <= 0) {
        return {};
    }

    // launch_ns substitutes the graph node for a missing stream measurement. A stream report
    // must not silently use that substitution.
    if (settings.launch == LaunchMode::Stream && (!card->stream || !positive(*card->stream))) {
        return {};
    }

    // The route name alone does not identify these variants. The analyzer prices R8 at T > 1
    // with an activation pre-pass. Neither model includes the optional group-sums plane.
    const auto& resolved = execution.resolved;
    const auto ran       = resolved.executed;
    if (resolved.group_sums || (ran.family == detail::generic::Family::R8Mma &&
                                resolved.r8_prequantized != (call.tokens > 1))) {
        return {};
    }

    if (call.tokens <= kMaxTokens) {
        auto launch        = settings;
        launch.mmq_columns = 0;
        if (ran.family == detail::generic::Family::GgmlMmq) {
            // Same width table and launch law as ggml_mmq::select_launch. SwiGLU
            // launches two independent products of n rows. T can differ from J.
            const int major = card->cc / 10, minor = card->cc % 10;
            const mmq_columns::LaunchFacts facts{call.n, call.k, static_cast<int>(card->sms),
                                                 card->clk * 1e9, card->bus * 1e9};
            launch.mmq_columns = mmq_columns::pick(
                call.tokens, major, minor, mmq_columns::work_tiles_format(call.qtype, major, minor),
                mmq_columns::widest_tile(call.qtype, major, minor), facts);
            if (launch.mmq_columns <= 0) return {};
        }
        const auto ns = price_ns(*card, call, detail::generic::route_name(ran), launch);
        if (ns && positive(*ns)) return {ns, PriceSource::Analyzer, launch.mmq_columns};
    }

    // describe_resolved already asked price_routes for this exact family and schedule. Its
    // launch terms assume graph nodes. Never reuse the selector's cost for a stream launch.
    if (allow_selector && settings.launch == LaunchMode::Graph && execution.cost_seconds) {
        const double ns = *execution.cost_seconds * 1e9;
        if (positive(ns)) return {ns, PriceSource::Selector};
    }
    return {};
}

} // namespace ninferno::ops::route_analyzer
