#pragma once

#include "core/kernel_occupancy.h"
#include "ops/generic/analysis_device.h"
#include "ops/generic/residency_cost.h"
#include "ops/generic/resolved_cost.h"
#include "ops/generic/route_query.h"
#include "ops/generic/tile_work.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno::ops::route_analyzer {

// One default-layout projection. A missing workspace differs from an exhausted one.
// lanes = 0 is an unscoped query, as in route_tune. Inference sets it to the round's batch.
struct ExecutionQuery {
    Call call;
    LinearPolicy policy                       = LinearPolicy::AllowA8;
    int lanes                                 = 0;
    bool prefill                              = false;
    int parent_rows                           = 0;
    std::optional<std::size_t> workspace_free = std::numeric_limits<std::size_t>::max();
    bool compare                              = false;
    // Supplied only by the offline lab importer, already matched to a complete physical board.
    const Card* lab_timing = nullptr;
    bool finite_launch     = false; // diagnostic only, never a ranking input
};

// Alternatives are diagnostic. Only a price for the named execution may compete.
// In particular, never attach the fallback's time to the kernel that was demoted.
struct Alternative {
    std::string route;
    std::string executed;
    std::string_view reason;
    std::optional<std::size_t> workspace_bytes;
    std::optional<bool> same_summation; // cross-route equivalence is defined for prefill only
    ResolvedCost cost;
    std::optional<ResidencyCost> residency; // independent hypothesis, not a ranking input
    std::optional<double> finite_launch_ns;
};

struct ExecutionAnalysis {
    AnalysisDevice device;
    std::optional<detail::generic::RouteDescription> execution;
    ResolvedCost cost;
    std::optional<Priced> rank_first;     // unconstrained comparator only
    std::optional<double> cold_weight_ns; // one pass at nominal bandwidth, no cache
    std::optional<TileWork> product;      // grid and main-loop work of the executed route, if known
    std::string_view reason;              // why no point estimate
    std::vector<Alternative> alternatives;
    std::optional<double> finite_launch_ns;
    bool w4a8_finite_wave = false; // selected W4A8 has a wave estimate, not just a selector price
};

// Diagnostic query. Uses the caller's route policy and build, including the selector's tables.
// Do not call from a selector authority: describe_call itself walks those authorities.
[[nodiscard]] ExecutionAnalysis analyze_execution(const DeviceClass& device,
                                                  const ExecutionQuery& query,
                                                  const Settings& settings = {});

// Selected-call diagnostic only. The physical estimate and the selector's
// decision remain separately observable even when a fitted residual exists.
struct ExecutionForecast {
    std::optional<double> ns;
    std::string_view method = "unavailable";
    std::string_view family;
    std::array<double, 42> inputs{};
};

[[nodiscard]] ExecutionForecast execution_forecast(const ExecutionQuery& query,
                                                   const Settings& settings,
                                                   const ExecutionAnalysis& analysis);

// A data-only projection of an unimplemented launch. Explicit totals for a uniform grid,
// independent of decoder, tile names and route registration. Count DRAM bytes separately
// from logical loads, one tensor multiply-add as two operations and one FP32 FMA as one.
struct LaunchWork {
    std::uint64_t dram_bytes             = 0;
    std::uint64_t fp32_fma               = 0;
    std::uint64_t bf16_ops               = 0;
    std::uint64_t s8_ops                 = 0;
    std::uint64_t ctas                   = 0; // 0: assume ample parallelism
    std::uint64_t warp_instructions      = 0;
    std::optional<KernelShape> resources = std::nullopt;
};

enum class ResourceStatus { NotRequested, Fits, ExceedsLimits, Unknown };

// A round gives each SM one CTA. A resident wave can hold several CTAs per SM. Neither
// describes the timing of a scheduler. Zero denotes an unknown or unspecified count.
struct LaunchGeometry {
    std::uint64_t sm_rounds = 0, last_round_ctas = 0;
    int resident_ctas_per_sm    = 0;
    std::uint64_t wave_capacity = 0, waves = 0, last_wave_ctas = 0;
    ResourceStatus status = ResourceStatus::NotRequested;
    std::string_view reason;
};

struct LaunchRoofline {
    std::optional<double> dram_ns, fp32_ns, bf16_ns, s8_ns, issue_ns;
    std::optional<double> ideal_ns; // requires all requested rates and any declared shape to fit
    std::string_view limiting_term;
    LaunchGeometry geometry;
    std::vector<std::pair<std::string_view, std::string_view>> missing_rates;
};

// Nominal throughput only. A missing rate or unresolved resource check leaves independent
// terms visible. Residency does not multiply the SM's arithmetic or issue throughput.
[[nodiscard]] LaunchRoofline launch_roofline(const DeviceClass& device, const LaunchWork& work);

} // namespace ninferno::ops::route_analyzer
