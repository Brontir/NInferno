#include "ops/generic/execution_analysis.h"

#include "core/generation.h"
#include "core/mmq_columns.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/generic/generic_ggml_internal.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/rmma_counted_terms.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace ninferno::ops::route_analyzer {
namespace g = detail::generic;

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
    out.cost               = resolved_cost(&card, c, *out.execution, launch);
    if (!out.cost.ns) out.reason = "unpriced_execution";
    if (c.tokens <= kMaxTokens) {
        const auto ranked = rank(card, c, launch);
        if (!ranked.empty()) out.rank_first = ranked.front();
    }
    return out;
}

LaunchRoofline launch_roofline(const DeviceClass& d, const LaunchWork& work) {
    LaunchRoofline out;
    const auto& gen = generation_row(d.major, d.minor);
    const bool known =
        arch_registry::listed(d.compute_capability()) && generation_known(d.major, d.minor);
    const bool tensor = known && d.features.mma_tensor && !d.features.mma_slow;
    // At least one SM takes ceil(ctas / sms) equal CTAs, including an incomplete last wave.
    double active = d.sms;
    if (work.ctas && d.sms > 0) {
        const auto busiest = 1 + (work.ctas - 1) / static_cast<unsigned>(d.sms);
        active             = static_cast<double>(work.ctas) / static_cast<double>(busiest);
    }
    const double clocks = known && d.sms > 0 ? active * d.facts.reference_clock_khz * 1e-6 : 0;
    bool complete       = true;
    double longest      = 0;
    const auto term     = [&](std::uint64_t count, double rate, std::string_view name,
                          std::optional<double>& part) {
        if (count == 0) return;
        if (!(rate > 0) || !std::isfinite(rate)) {
            complete = false;
            return;
        }
        part = static_cast<double>(count) / rate;
        if (*part > longest) {
            longest           = *part;
            out.limiting_term = name;
        }
    };
    term(work.dram_bytes, d.dram_gbps(), "dram", out.dram_ns);
    term(work.fp32_fma, clocks * gen.fp32_fma, "fp32", out.fp32_ns);
    term(work.bf16_ops, tensor && d.features.mma_bf16_native ? clocks * gen.bf16 : 0, "bf16",
         out.bf16_ns);
    term(work.s8_ops, tensor ? clocks * gen.s8 : 0, "s8", out.s8_ns);
    term(work.warp_instructions, clocks * g::rmma_counted::kSchedulersPerSm, "issue", out.issue_ns);
    if (complete && longest > 0)
        out.ideal_ns = longest;
    else
        out.limiting_term = {};
    return out;
}

} // namespace ninferno::ops::route_analyzer
