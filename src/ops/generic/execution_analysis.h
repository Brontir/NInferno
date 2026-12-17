#pragma once

#include "ops/generic/analysis_device.h"
#include "ops/generic/resolved_cost.h"
#include "ops/generic/route_query.h"
#include "ops/generic/tile_work.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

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
};

struct ExecutionAnalysis {
    AnalysisDevice device;
    std::optional<detail::generic::RouteDescription> execution;
    ResolvedCost cost;
    std::optional<Priced> rank_first;     // unconstrained comparator only
    std::optional<double> cold_weight_ns; // one pass at nominal bandwidth, no cache
    std::optional<TileWork> product;      // grid and main-loop work of the executed route, if known
    std::string_view reason;              // why no point estimate
};

// Diagnostic query. Uses the caller's route policy and build, including the selector's tables.
// Do not call from a selector authority: describe_call itself walks those authorities.
[[nodiscard]] ExecutionAnalysis analyze_execution(const DeviceClass& device,
                                                  const ExecutionQuery& query,
                                                  const Settings& settings = {});

// A data-only projection of an unimplemented launch. Explicit totals for a uniform grid,
// independent of decoder, tile names and route registration. Count DRAM bytes separately
// from logical loads, one tensor multiply-add as two operations and one FP32 FMA as one.
struct LaunchWork {
    std::uint64_t dram_bytes        = 0;
    std::uint64_t fp32_fma          = 0;
    std::uint64_t bf16_ops          = 0;
    std::uint64_t s8_ops            = 0;
    std::uint64_t ctas              = 0; // 0: assume ample parallelism
    std::uint64_t warp_instructions = 0;
};

struct LaunchRoofline {
    std::optional<double> dram_ns, fp32_ns, bf16_ns, s8_ns, issue_ns;
    std::optional<double> ideal_ns; // max of all requested terms, absent if any is unknown
    std::string_view limiting_term;
};

// Nominal throughput only. This is neither a route price nor a statement about occupancy,
// scheduling or clock boost. A missing rate leaves the independent terms visible.
[[nodiscard]] LaunchRoofline launch_roofline(const DeviceClass& device, const LaunchWork& work);

} // namespace ninferno::ops::route_analyzer
