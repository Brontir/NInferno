// Host side of the int8 ring tile (generic_ring.h): its admission, its launch's geometry and its
// workspace. A host object of the selector's closure (host_sources.cmake), beside the workspace
// sizing that asks it.

#include "ops/generic/generic_ring.h"

#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/layout.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_select_internal.h"

#include <algorithm>
#include <exception>
#include <stdexcept>

namespace ninferno::ops::detail::generic {
namespace {

static_assert(kRingMmaFacts.stage_k == kRingStageK);

// Whether a device answers and has the tile's instructions: its grid, and so its workspace, is the
// board's (device_class, a selector's substitute included).
bool ring_on_device() {
    try {
        return has_features(device_class().features, route_requires(Route{Family::RingMma, 0}));
    } catch (const std::exception&) { return false; }
}

bool on_16_bytes(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

// A unit of the tile is a pair of superblocks: a K of one alone would leave half of every CTA idle.
bool ring_k(std::int32_t k) { return (k % kRingStageK) == 0 && k >= 2 * kRingStageK; }

RingCodec shared_of(WeightCodec codec) {
    for (const RingCompiledCodec& c : kCompiledRingCodecs) {
        if (c.codec == codec) return {c.row_bytes, c.mins, c.table_bytes};
    }
    throw std::invalid_argument("generic ring: the format has no ring codec");
}

} // namespace

bool ring_supports(QType qtype) { return compiled(Variant::Ring, qtype); }

int ring_schedule_count() noexcept { return kRingSchedules; }

bool ring_schedule_runs(int schedule, QType qtype, std::int32_t tokens) {
    return ring_compiled(shared_of(*format_facts(qtype).codec), schedule,
                         (std::min(tokens, kRingMaxColumns) + 7) / 8 * 8);
}

ScheduleRefusal ring_refusal(int index, const Weight& w, LinearPolicy policy) {
    if (index < 0 || index >= ring_schedule_count()) return ScheduleRefusal::NotDeclared;
    if (!supports(w) || !ring_supports(w.qtype)) return ScheduleRefusal::Format;
    if (!allows_a8(policy)) return ScheduleRefusal::Policy;
    if (!ring_on_device()) return ScheduleRefusal::Instruction;
    if (!on_16_bytes(w.qdata) || !on_16_bytes(w.qhigh) || !on_16_bytes(w.scales)) {
        return ScheduleRefusal::Alignment;
    }
    return ring_k(w.k) ? ScheduleRefusal::None : ScheduleRefusal::Extent;
}

RingLaunch ring_launch(int schedule, WeightCodec codec, std::int32_t k, std::int32_t rows,
                       Epilogue epilogue, std::int32_t tokens) {
    const DeviceClass& board = device_class();
    RingLaunch out{.codec = shared_of(codec)};
    out.tile = ring_tile(out.codec, schedule, tokens);
    out.grid =
        ring_grid(out.codec, out.tile, epilogue == Epilogue::SwiGlu ? (rows + 7) / 8 * 16 : rows, k,
                  board.sms, static_cast<int>(board.smem_per_sm));
    return out;
}

RingPlanes ring_planes(const RingLaunch& launch, std::int32_t k) {
    const auto columns = static_cast<std::size_t>(launch.tile.columns);
    const auto blocks  = static_cast<std::size_t>(k / 32) * columns;
    return {.codes  = blocks * 32,
            .scales = blocks * sizeof(float),
            .sums   = launch.codec.mins ? blocks * sizeof(std::uint16_t) : 0,
            .parts  = static_cast<std::size_t>(launch.grid.ctas) * columns *
                     static_cast<std::size_t>(launch.tile.rows) * sizeof(float)};
}

std::size_t ring_workspace_bytes(int schedule, WeightCodec codec, std::int32_t k, std::int32_t rows,
                                 Epilogue epilogue, std::int32_t tokens) {
    const RingPlanes p = ring_planes(
        ring_launch(schedule, codec, k, rows, epilogue, std::min(tokens, kRingMaxColumns)), k);
    WorkspaceLayoutBuilder layout;
    for (const std::size_t bytes : {p.codes, p.scales, p.sums, p.parts}) {
        (void)layout.alloc_bytes(bytes, 256);
    }
    return layout.peak_bytes(1);
}

std::size_t ring_capacity_bytes(const Problem& p, const Weight* weight, std::int32_t min_tokens,
                                std::int32_t max_tokens) {
    const bool takes =
        weight != nullptr
            ? ring_refusal(0, *weight, p.policy) == ScheduleRefusal::None
            : ring_supports(p.qtype) && allows_a8(p.policy) && ring_k(p.k) && ring_on_device();
    if (!takes) return 0;
    // Every width: the CTAs, and with them the parts, need not grow with the call.
    std::size_t most = 0;
    for (std::int32_t t = std::max(min_tokens, kRingMinTokens);
         t <= std::min(max_tokens, kRingMaxColumns); ++t) {
        for (int schedule = 0; schedule < ring_schedule_count(); ++schedule) {
            most = std::max(most, ring_workspace_bytes(schedule, *format_facts(p.qtype).codec, p.k,
                                                       p.n, p.epilogue, t));
        }
    }
    return most;
}

} // namespace ninferno::ops::detail::generic
