#include "ops/generic/residency_cost.h"

#include "core/dram_latency_facts.h"
#include "core/generation.h"
#include "core/kernel_occupancy.h"
#include "core/launch_facts.h"
#include "core/mmq_columns.h"
#include "ops/generic/analysis_device.h"
#include "ops/generic/codec_traits.h"
#include "ops/generic/generic_gemm_internal.h"
#include "ops/generic/kernel_roofline.h"
#include "ops/generic/tile_work.h"
#include "ops/generic/w4a8_unit.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ninferno::ops::route_analyzer {
namespace g  = detail::generic;
namespace kr = g::kernel_roofline;
namespace rc = g::route_cost;

namespace {
// Bytes between two rows in the primary code plane. Kept whole blocks do not
// have a separate plane. Skip the stride hypothesis when the layout is unknown.
std::uint64_t code_pitch(const Call& c) {
    const auto plane = ggml_plane_bytes(c.qtype);
    if (plane.values) return std::uint64_t(c.k) * plane.code / plane.values;
    switch (c.qtype) {
    case QType::Q4_G64_FP16:
    case QType::Q5_G64_FP16:
    case QType::Q6_G64_FP16:
        return c.k / 2;
    case QType::Q8_G32_FP16:
        return c.k;
    default:
        return 0;
    }
}
} // namespace

ResidencyCost residency_cost(const DeviceClass& d, const Call& c, g::Route route,
                             const Settings& settings, bool finite_launch) {
    ResidencyCost out;
    const auto refuse = [&](std::string_view reason) {
        out.reason = reason;
        return out;
    };
    if (route.family != g::Family::W4a8Mma || route.schedule >= g::w4a8_schedule_count())
        return refuse("unsupported_route");
    const auto schedule = g::w4a8_schedule_info(route.schedule);
    if (schedule.producers) return refuse("producer_warps");
    if (c.tokens <= 0 || c.n <= 0 || c.k <= 0) return refuse("invalid_shape");
    const auto tile = g::route_tile(route, c.epilogue, c.tokens);
    if (!tile || c.n % tile->out_rows != 0) return refuse("partial_row_tile");
    if (c.tokens > tile->tokens) return refuse("multiple_token_tiles");

    // describe_route also prices competing MMQ widths. As in analyze_execution,
    // keep the narrowest tile's launch units and padded indices in signed range.
    constexpr auto max = std::numeric_limits<int>::max();
    const auto tiles   = [](int n, int block) -> std::int64_t { return 1 + (n - 1) / block; };
    const auto units   = tiles(c.n, mmq_columns::kTile) *
                       tiles(c.tokens, mmq_columns::kTilesEverywhere[0]) *
                       tiles(c.k, mmq_columns::kUnitK);
    if (units > max || std::int64_t(std::max(c.n, c.k)) * c.tokens > max ||
        c.n > (max - 1024) / (c.epilogue == g::Epilogue::SwiGlu ? 2 : 1) || c.k > max - 1024)
        return refuse("launch_index_overflow");
    const auto codec = format_facts(c.qtype).codec;
    if (!codec || !g::w4a8_supports(c.qtype) || !g::w4a8_k_admits(c.qtype, c.k))
        return refuse("unsupported_format_or_k");

    const auto device = analysis_device(d);
    if (!device.card) return refuse(device.reason);
    if (device.sm_rate_transfer_refuted) return refuse("sm_rate_transfer_refuted");
    const auto& card = *device.card;
    const auto& gen  = generation_row(d.major, d.minor);
    if (!generation_known(d.major, d.minor) || !d.features.mma_tensor || !(gen.s8 > 0))
        return refuse("missing_int8_rate");
    const auto chip = kr::chip_facts_of(d);
    if (kr::legacy_dram(chip) || !chip.sm_warp_fill_bytes_per_clock)
        return refuse("missing_sm_rate");
    if (!(card.smem_lat > 0)) return refuse("missing_shared_latency");

    // Admission and traffic are for the explicit candidate. The selected route's price,
    // and the selector cost that describe_route also reports, play no part in this estimate.
    std::optional<g::RouteDescription> desc;
    try {
        desc = g::describe_route(d, route, c.qtype, LinearPolicy::AllowA8, c.epilogue, c.n, c.k,
                                 c.tokens, std::numeric_limits<std::size_t>::max());
    } catch (const std::invalid_argument&) { return refuse("unsupported_layout"); }
    if (!desc || !(desc->resolved.executed == route)) return refuse("route_not_executed");
    if (!desc->traffic || !(desc->traffic->weight_bytes > 0)) return refuse("missing_traffic");
    const auto key = w4a8_unit::kernel_key_of(route.schedule, g::w4a8_decoder_name(*codec),
                                              c.epilogue, card.arch);
    if (!key) return refuse("missing_kernel_key");
    const auto facts = g::kernel_facts::w4a8_facts(card.arch, *key);
    if (!facts || facts->registers <= 0) return refuse("missing_kernel_facts");

    // W4a8BufferOf has an extra pair of floats per 32 weights for a half-min decoder.
    constexpr auto family = g::kW4a8MmaFacts;
    const int extra       = g::codec_traits(*codec).half_min ? schedule.block_n * 32 : 0;
    const int smem        = family.stages * (schedule.block_n * family.stage_row_bytes +
                                      schedule.block_m * family.stage_token_bytes + extra);
    const int warps       = key->warps_m * key->warps_n;
    const KernelShape shape{facts->registers, facts->static_shared_bytes, warps * 32,
                            static_cast<std::size_t>(smem), true};
    out.resident_ctas = resident_ctas_per_sm(d, shape);
    if (out.resident_ctas != 1)
        return refuse(out.resident_ctas == 0 ? "unknown_or_infeasible_occupancy"
                                             : "multiple_resident_ctas");
    if (!facts->loop || !facts->loop->schedule || !facts->loop->pipes)
        return refuse("missing_loop_schedule");
    const auto& loop = *facts->loop;
    if (facts->spill_bytes() || loop.local_bytes) return refuse("spills");
    const auto& sched = *loop.schedule;
    const int waits   = sched.sb_waits - loop.pipes->sb_waits_global;
    const auto work   = tile_work(d, c, *desc);
    if (!work || !work->warp_instructions || !work->s8_ops || !work->ctas || sched.stall_sum <= 0 ||
        waits < 0)
        return refuse("ambiguous_loop_counts");
    const int ld   = g::w4a8_ld(c.k);
    out.k_steps    = ld / family.step_k;
    out.ctas       = work->ctas;
    out.full_waves = out.ctas / d.sms;
    out.tail_ctas  = out.ctas % d.sms;

    // Both launches use <<<>>>. Add the dispatch ramp to the measured launch kind once
    // per grid. Never substitute a graph node for a missing stream measurement.
    const auto base = settings.launch == LaunchMode::Graph ? std::optional{card.node} : card.stream;
    if (!base || !(*base > 0) || !chip.launch_ramp) return refuse("missing_launch");
    const double t = c.tokens, k = c.k, ctas = static_cast<double>(out.ctas);
    const auto quant =
        ramp_from(*chip.launch_ramp, std::ceil(t * ld / 32 / rc::kQuantThreadsPerCta.value()));
    const auto launch = ramp_from(*chip.launch_ramp, ctas);
    if (!quant || !launch) return refuse("missing_dispatch_ramp");
    out.launch_extrapolated  = quant->extrapolated || launch->extrapolated;
    out.quant_launch_ns      = *base + std::max(0.0, quant->seconds * 1e9);
    const double quant_bytes = t * (k * rc::kQuantW4a8BytesPerValue.value() +
                                    (ld - k) * rc::kQuantW4a8PadBytesPerValue.value());
    out.quant_ns             = out.quant_launch_ns + quant_bytes / card.bus;
    out.launch_ns            = *base + std::max(0.0, launch->seconds * 1e9);
    out.output_ns =
        desc->traffic->output_bytes / card.bus * (c.epilogue == g::Epilogue::AddResidual ? 2 : 1);

    // The classic tile prefetches one K step of weight rows per CTA across all warps.
    // The static schedule of one warp, non-global scoreboard waits at shared latency,
    // and the other warps on that scheduler form an alternative to serial issue + memory.
    constexpr double schedulers = g::rmma_counted::kSchedulersPerSm;
    const double bytes          = desc->traffic->weight_bytes / ctas;
    // The final step skips loads beyond K. Average only the bytes that each warp
    // actually reads, including when even the first step is partial.
    const double in_flight = bytes / out.k_steps / warps;
    const auto wave        = [&](std::uint64_t count) {
        ResidencyWave w;
        if (!count) return w;
        const auto mem =
            kr::dram_terms(chip, static_cast<double>(count), 1, warps, bytes, in_flight, true);
        w.bus_ns    = mem.bus * 1e9;
        w.sm_ns     = mem.sm * 1e9;
        w.issue_ns  = static_cast<double>(*work->warp_instructions) / ctas / schedulers / card.clk;
        w.tensor_ns = static_cast<double>(work->s8_ops) / ctas / gen.s8 / card.clk;
        w.critical_ns =
            static_cast<double>(out.k_steps) *
            (sched.stall_sum + waits * card.smem_lat + (warps / schedulers - 1) * loop.total) /
            card.clk;
        const double serial = std::max(w.bus_ns, w.sm_ns) + std::max(w.issue_ns, w.tensor_ns);
        w.ns                = std::max(w.critical_ns, serial);
        return w;
    };
    if (out.full_waves) out.full = wave(d.sms);
    out.tail           = wave(out.tail_ctas);
    const double total = out.quant_ns + out.launch_ns + out.output_ns +
                         static_cast<double>(out.full_waves) * out.full.ns + out.tail.ns;
    if (!(total > 0) || !std::isfinite(total)) return refuse("invalid_estimate");
    out.ns = total;
    if (!finite_launch || !(card.l1 >= 1)) return out;

    // Test whether synchronized rows revisit the same cache offsets. The primary
    // plane's stride is a proxy for aliasing, not a measured cache mapping.
    const auto pitch = code_pitch(c);
    double visit     = 1;
    if (pitch && pitch * schedule.block_n % static_cast<std::uint64_t>(card.l1) == 0 &&
        !card.visit.empty()) {
        visit = card.ceil * visit_share(card.visit, static_cast<double>(pitch) / out.k_steps);
    }
    if (!(visit > 0)) return out;

    // Whole-block decoders request some header words repeatedly. Test the pressure
    // of those requests as the working set grows beyond the per-stage cache budget.
    // Requested LDG bytes are not a count of physical DRAM transactions.
    const double requested = g::codec_traits(*codec).block_bytes
                                 ? warps * static_cast<double>(loop.ldg_bytes) *
                                       (k / family.step_k) / card.bus *
                                       std::min(1.0, bytes / (family.stages * card.l1))
                                 : 0.0;
    const auto finite_wave = [&](const ResidencyWave& w, std::uint64_t count) {
        if (!count) return 0.0;
        // A single wave exposes both memory and issue. A longer grid amortizes
        // the shorter of the two over its waves. Each CTA still pays its own
        // code outside the loop on the single-resident SM.
        const double memory = std::max(w.bus_ns, w.sm_ns);
        const double issue  = std::max(w.issue_ns, w.tensor_ns);
        const double pipeline =
            std::max(memory, issue) + std::min(memory, issue) * std::min(1.0, card.sms / ctas);
        return std::max({std::max(w.critical_ns, pipeline) + sched.outside_stall / card.clk,
                         requested * count, w.bus_ns / visit});
    };
    const double estimate = out.quant_ns + out.launch_ns + out.output_ns +
                            static_cast<double>(out.full_waves) * finite_wave(out.full, d.sms) +
                            finite_wave(out.tail, out.tail_ctas);
    if (estimate > 0 && std::isfinite(estimate)) out.finite_launch_ns = estimate;
    return out;
}

} // namespace ninferno::ops::route_analyzer
