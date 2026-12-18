#include "ops/generic/execution_analysis.h"

#include "core/generation.h"
#include "core/mmq_columns.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/rmma_counted_terms.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace ninferno::ops::route_analyzer {
namespace g = detail::generic;

namespace {
// Preserve the original scope of the comparison's separate residency report.
bool report_residency(const ExecutionQuery& q) {
    return !q.parent_rows && !q.lanes &&
           q.workspace_free == std::numeric_limits<std::size_t>::max();
}

std::optional<ResidencyCost> residency_for(const DeviceClass& d, const ExecutionQuery& q,
                                           const g::RouteDescription& execution,
                                           const Settings& settings) {
    const auto route = execution.resolved.executed;
    if (q.lab_timing || route.family != g::Family::W4a8Mma || q.policy != LinearPolicy::AllowA8 ||
        q.prefill || !q.workspace_free || *q.workspace_free < execution.workspace_bytes)
        return std::nullopt;
    // Lanes can change selection. Once resolved, the same full matrix, schedule and
    // token width launch the same grid with any workspace large enough for its planes.
    const auto rows = std::int64_t(q.call.n) * (q.call.epilogue == g::Epilogue::SwiGlu ? 2 : 1);
    if (q.parent_rows && q.parent_rows != rows) return std::nullopt;
    return residency_cost(d, q.call, route, settings, q.finite_launch);
}

// Keep the original estimate for families outside this experiment. A valid W4A8
// residency model can also price a stream launch for which the graph-only selector
// supplied no estimate. Neither result feeds the ranker or the comparison minimum.
std::optional<double> finite_cost(const Card& card, const Call& call, g::Route route,
                                  const Settings& settings, const ResolvedCost& cost,
                                  const std::optional<ResidencyCost>& residency) {
    if (residency && residency->finite_launch_ns) return residency->finite_launch_ns;
    if (cost.source == PriceSource::Analyzer &&
        (route.family == g::Family::RegisterMma || route.family == g::Family::R8Mma))
        return price_ns(card, call, g::route_name(route), settings, true);
    return cost.ns;
}

// Compare the union of the two models' offers and the actual execution. A price in
// either model is not authorization to run that schedule under this call's policy.
std::vector<Alternative> alternatives(const DeviceClass& d, const ExecutionQuery& q,
                                      const Card& card, const g::RouteDescription& selected,
                                      const Settings& settings, const std::vector<Priced>& ranked) {
    const auto& c     = q.call;
    const auto actual = selected.resolved.executed;
    std::map<std::string, g::Route> offers;
    offers.emplace(g::route_name(actual), actual);
    for (const auto& r : ranked) {
        if (auto route = g::parse_route(r.route)) offers.emplace(r.route, *route);
    }
    for (const auto& r :
         g::priced_routes_query(d, c.qtype, q.policy, c.epilogue, c.n, c.k, c.tokens))
        offers.emplace(g::route_name(r.route), r.route);

    std::vector<Alternative> result;
    result.reserve(offers.size());
    for (const auto& [name, route] : offers) {
        auto& row = result.emplace_back();
        row.route = name;
        const auto candidate =
            route == actual ? std::optional{selected}
                            : g::describe_route(d, route, c.qtype, q.policy, c.epilogue, c.n, c.k,
                                                c.tokens, q.workspace_free, q.parent_rows);
        if (!candidate) {
            row.reason = "not_admitted";
            continue;
        }
        row.executed = g::route_name(candidate->resolved.executed);
        if (!(candidate->resolved.executed == route)) {
            row.reason = "demoted";
            continue;
        }
        // summation_order assumes the prefill/invariant profile. Decode RMMA tiles
        // can switch how they add a decoder's min term as token width changes.
        if (q.prefill || route == actual) row.same_summation = g::same_summation(actual, route);
        row.workspace_bytes = candidate->workspace_bytes;
        if (candidate->workspace_bytes > q.workspace_free.value_or(0)) {
            row.reason = "insufficient_workspace";
            continue;
        }
        if (q.prefill && !row.same_summation.value_or(false)) {
            row.reason = "prefill_summation";
            continue;
        }
        row.cost = resolved_cost(&card, c, *candidate, settings, !q.lab_timing);
        if (!row.cost.ns) row.reason = "unpriced_execution";
        if (q.finite_launch || report_residency(q)) {
            auto wave = residency_for(d, q, *candidate, settings);
            if (q.finite_launch)
                row.finite_launch_ns = finite_cost(card, c, route, settings, row.cost, wave);
            if (report_residency(q)) row.residency = std::move(wave);
        }
    }
    return result;
}
} // namespace

ExecutionAnalysis analyze_execution(const DeviceClass& d, const ExecutionQuery& q,
                                    const Settings& settings) {
    const Call& c   = q.call;
    const auto rows = std::int64_t(c.n) * (c.epilogue == g::Epilogue::SwiGlu ? 2 : 1);
    if (c.n <= 0 || c.k <= 0 || c.tokens <= 0 || rows > std::numeric_limits<int>::max() ||
        q.lanes < 0 || q.lanes > 8 || q.lanes > c.tokens ||
        (q.parent_rows != 0 && q.parent_rows < rows)) {
        throw std::invalid_argument("invalid projection shape, parent or round lanes");
    }
    // The width picker uses signed int launch units. Check the narrowest tile, one SM
    // and a full slice before entering either the selector or the unconstrained ranker.
    constexpr auto max  = std::numeric_limits<int>::max();
    const auto ceil_div = [](std::int64_t n, int block) { return 1 + (n - 1) / block; };
    const auto tiles =
        ceil_div(c.n, mmq_columns::kTile) *
        ceil_div(std::min(c.tokens, g::kMmqPrefillSlice), mmq_columns::kTilesEverywhere[0]);
    if (tiles * ceil_div(c.k, mmq_columns::kUnitK) > max ||
        std::int64_t(std::max(c.n, c.k)) * c.tokens > max || c.n > max - 1024 || c.k > max - 1024 ||
        c.tokens > max - 1024) {
        throw std::invalid_argument("projection exceeds launch indexing range");
    }
    ExecutionAnalysis out;
    out.device = analysis_device(d);
    if (q.lab_timing) {
        const auto& timing = *q.lab_timing;
        if (out.device.reason != "missing_timing_facts" || timing.cc != d.compute_capability() ||
            timing.sms != d.sms || timing.bus != d.dram_gbps() ||
            timing.clk != d.facts.reference_clock_khz * 1e-3 * 1e-3 || timing.floor.size() < 2 ||
            timing.latency.size() < 2 || !(timing.p_sm > 0) ||
            g::kernel_facts::sass_arch_of(d, true) != timing.arch)
            throw std::invalid_argument(
                "lab timing requires a matching board without timing facts");
        out.device.card   = timing;
        out.device.reason = {};
    }
    out.reason = out.device.reason;
    if (d.dram_gbps() > 0) {
        const double bytes =
            g::described_bytes_per_weight(c.qtype, q.policy, c.epilogue, c.n, c.k, q.parent_rows);
        out.cold_weight_ns = bytes * c.n * c.k / d.dram_gbps();
    }
    // A selector walk with invented architecture limits is misleading even without a price.
    if (out.reason == "unlisted_architecture" || d.sms <= 0) return out;
    const ScopedRoundLanes round(q.lanes);
    out.execution = g::describe_call(d, c.qtype, q.policy, c.epilogue, c.n, c.k, c.tokens,
                                     q.workspace_free, q.prefill, q.parent_rows);
    if (!out.execution) {
        out.reason = "unsupported_projection";
        return out;
    }
    out.product = tile_work(d, c, *out.execution);
    if (!out.device.card) return out;
    const auto& card = *out.device.card;
    if (settings.launch == LaunchMode::Stream && (!card.stream || *card.stream <= 0)) {
        out.reason = "missing_stream_launch";
        return out;
    }
    // Recover the launch variant in the same scope as describe_call. A prefill call can
    // select the same schedule as decode and still execute different instructions.
    const ScopedDeviceClass device(d);
    const ScopedPrefillRoutes prefill(q.prefill);
    Settings launch        = settings;
    launch.allow_rmma_adds = g::rmma_add_sums();
    out.cost               = resolved_cost(&card, c, *out.execution, launch, !q.lab_timing);
    if (!out.cost.ns) out.reason = "unpriced_execution";
    if (q.finite_launch) {
        const auto ran       = out.execution->resolved.executed;
        const auto wave      = residency_for(d, q, *out.execution, launch);
        out.w4a8_finite_wave = wave && wave->finite_launch_ns.has_value();
        out.finite_launch_ns = finite_cost(card, c, ran, launch, out.cost, wave);
    }
    const auto ranked = c.tokens <= kMaxTokens ? rank(card, c, launch) : std::vector<Priced>{};
    if (!ranked.empty()) out.rank_first = ranked.front();
    if (q.compare) out.alternatives = alternatives(d, q, card, *out.execution, launch, ranked);
    return out;
}

namespace {
LaunchGeometry launch_geometry(const DeviceClass& d, const LaunchWork& work, bool listed) {
    LaunchGeometry out;
    if (work.ctas && d.sms > 0) {
        out.sm_rounds       = 1 + (work.ctas - 1) / d.sms;
        out.last_round_ctas = 1 + (work.ctas - 1) % d.sms;
    }
    if (!work.resources) return out;

    const auto& k = *work.resources;
    if (k.threads <= 0 || k.registers <= 0)
        throw std::invalid_argument("threads and registers must be positive");
    out.status = ResourceStatus::Unknown;
    if (!listed) {
        out.reason = "unlisted_architecture";
    } else if (d.sms <= 0) {
        out.reason = "missing_sm_count";
    } else if (d.max_threads_per_sm <= 0 || d.registers_per_sm <= 0 || !d.smem_per_sm ||
               (k.dynamic_shared_opt_in && !d.smem_per_block_optin)) {
        out.reason = "missing_resource_limits";
    } else {
        // Only classify hard violations here. A zero from cuda_occupancy.h can also mean
        // this toolkit does not know the architecture or its allocation granularities.
        const auto shared_limit =
            k.dynamic_shared_opt_in ? d.smem_per_block_optin : kAssumedSharedPerBlock;
        out.status = ResourceStatus::ExceedsLimits;
        if (k.threads > std::min(kAssumedMaxThreadsPerBlock, d.max_threads_per_sm)) {
            out.reason = "threads_per_block";
        } else if (k.registers > 255) {
            out.reason = "registers_per_thread";
        } else if (((k.threads + kAssumedWarpSize - 1) / kAssumedWarpSize) * kAssumedWarpSize *
                       k.registers >
                   std::min(kAssumedRegsPerBlock, d.registers_per_sm)) {
            out.reason = "registers_per_block";
        } else if (k.static_shared_bytes > kAssumedSharedPerBlock ||
                   k.static_shared_bytes > shared_limit ||
                   k.dynamic_shared_bytes > shared_limit - k.static_shared_bytes) {
            out.reason = "shared_bytes_per_block";
        } else if (const int resident = resident_ctas_per_sm(d, k); resident > 0) {
            out.status               = ResourceStatus::Fits;
            out.resident_ctas_per_sm = resident;
            out.wave_capacity        = d.wave(resident);
            if (work.ctas) {
                out.waves          = 1 + (work.ctas - 1) / out.wave_capacity;
                out.last_wave_ctas = 1 + (work.ctas - 1) % out.wave_capacity;
            }
        } else {
            out.status = ResourceStatus::Unknown;
            out.reason = "residency_unavailable";
        }
    }
    return out;
}
} // namespace

LaunchRoofline launch_roofline(const DeviceClass& d, const LaunchWork& work) {
    LaunchRoofline out;
    const auto& gen   = generation_row(d.major, d.minor);
    const bool listed = d.major > 0 && d.minor >= 0 && d.minor <= 9 &&
                        d.major <= (std::numeric_limits<int>::max() - d.minor) / 10 &&
                        arch_registry::listed(d.compute_capability());
    out.geometry = launch_geometry(d, work, listed);
    std::string_view sm_reason;
    if (!listed)
        sm_reason = "unlisted_architecture";
    else if (!generation_known(d.major, d.minor))
        sm_reason = "lent_generation";
    else if (d.sms <= 0)
        sm_reason = "missing_sm_count";
    else if (d.facts.reference_clock_khz <= 0)
        sm_reason = "missing_sm_clock";
    auto tensor_reason = sm_reason;
    if (tensor_reason.empty()) {
        if (d.features.mma_slow)
            tensor_reason = "mma_slow";
        else if (!d.features.mma_tensor)
            tensor_reason = "missing_tensor_cores";
    }
    auto bf16_reason = tensor_reason;
    if (bf16_reason.empty() && !d.features.mma_bf16_native) bf16_reason = "missing_native_bf16";

    // At least one SM takes ceil(ctas / sms) equal CTAs, independent of residency.
    const double active =
        out.geometry.sm_rounds ? static_cast<double>(work.ctas) / out.geometry.sm_rounds : d.sms;
    const double clocks = active * d.facts.reference_clock_khz * 1e-6;
    double longest      = 0;
    const auto term     = [&](std::uint64_t count, double rate, std::string_view name,
                          std::optional<double>& part, std::string_view reason) {
        if (count == 0) return;
        if (!reason.empty() || !(rate > 0) || !std::isfinite(rate)) {
            out.missing_rates.emplace_back(name, reason.empty() ? "missing_rate" : reason);
            return;
        }
        part = static_cast<double>(count) / rate;
        if (*part > longest) {
            longest           = *part;
            out.limiting_term = name;
        }
    };
    term(work.dram_bytes, d.dram_gbps(), "dram", out.dram_ns,
         d.dram_gbps() > 0 ? "" : "missing_bandwidth");
    term(work.fp32_fma, clocks * gen.fp32_fma, "fp32", out.fp32_ns, sm_reason);
    term(work.bf16_ops, clocks * gen.bf16, "bf16", out.bf16_ns, bf16_reason);
    term(work.s8_ops, clocks * gen.s8, "s8", out.s8_ns, tensor_reason);
    term(work.warp_instructions, clocks * g::rmma_counted::kSchedulersPerSm, "issue", out.issue_ns,
         sm_reason);
    if (out.missing_rates.empty() && out.geometry.reason.empty() && longest > 0)
        out.ideal_ns = longest;
    else
        out.limiting_term = {};
    return out;
}

} // namespace ninferno::ops::route_analyzer
