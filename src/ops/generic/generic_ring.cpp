// Host side of the int8 ring tile (generic_ring.h): its admission, its launch's geometry and its
// workspace. A host object of the selector's closure (host_sources.cmake), beside the workspace
// sizing that asks it.

#include "ops/generic/generic_ring.h"

#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/layout.h"
#include "ninferno/ops/prefill_routes.h"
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
// A 16-bit activation has a widest K besides.
bool ring_k(int schedule, std::int32_t k) {
    return (k % kRingStageK) == 0 && k >= 2 * kRingStageK &&
           (schedule != kRingExact || k <= kRingExactMostK);
}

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
    if (!ring_supports(qtype)) return false;
    if (schedule != kRingSplit) return true;
    return ring_split_compiled(
        shared_of(*format_facts(qtype).codec),
        ring_columns(schedule, std::min(tokens, ring_pass_tokens(schedule))));
}

ScheduleRefusal ring_refusal(int index, const Weight& w, LinearPolicy policy) {
    if (index < 0 || index >= ring_schedule_count()) return ScheduleRefusal::NotDeclared;
    if (!supports(w) || !ring_supports(w.qtype)) return ScheduleRefusal::Format;
    if (index != kRingExact && !allows_a8(policy)) return ScheduleRefusal::Policy;
    if (!ring_on_device()) return ScheduleRefusal::Instruction;
    if (!on_16_bytes(w.qdata) || !on_16_bytes(w.qhigh) || !on_16_bytes(w.scales)) {
        return ScheduleRefusal::Alignment;
    }
    return ring_k(index, w.k) ? ScheduleRefusal::None : ScheduleRefusal::Extent;
}

RingLaunch ring_launch(int schedule, WeightCodec codec, std::int32_t k, std::int32_t rows,
                       Epilogue epilogue, std::int32_t tokens) {
    const DeviceClass& board = device_class();
    RingLaunch out{.codec = shared_of(codec)};
    out.tile = ring_schedule_tile(out.codec, schedule, ring_columns(schedule, tokens));
    out.grid =
        ring_grid(out.codec, out.tile, epilogue == Epilogue::SwiGlu ? (rows + 7) / 8 * 16 : rows, k,
                  board.sms, static_cast<int>(board.smem_per_sm));
    return out;
}

RingPlanes ring_planes(const RingLaunch& launch, std::int32_t k) {
    const RingTile& tile = launch.tile;
    const auto columns   = static_cast<std::size_t>(tile.columns);
    const auto stages    = static_cast<std::size_t>(k / kRingStageK) * columns; // of a column
    return {.codes  = stages * kRingStageK,
            .scales = stages * static_cast<std::size_t>(ring_scale_bytes(tile.planes)),
            .sums   = stages * static_cast<std::size_t>(ring_sum_bytes(launch.codec, tile.planes)),
            .parts  = static_cast<std::size_t>(launch.grid.ctas) * columns *
                     static_cast<std::size_t>(tile.rows) * sizeof(float)};
}

std::size_t ring_signal_bytes() {
    if (!ring_on_device()) return 0;
    const DeviceClass& board = device_class();
    std::size_t most         = 0;
    for (const RingCompiledCodec& c : kCompiledRingCodecs) {
        RingLaunch full{.codec = shared_of(c.codec), .tile = ring_pair_tile(kRingDirectColumns, 1)};
        full.grid.ctas =
            ring_most_ctas(full.codec, full.tile, board.sms, static_cast<int>(board.smem_per_sm));
        most = std::max(most, ring_planes(full, 0).parts);
    }
    return most;
}

std::size_t ring_workspace_bytes(int schedule, WeightCodec codec, std::int32_t k, std::int32_t rows,
                                 Epilogue epilogue, std::int32_t tokens) {
    const auto pass_bytes = [&](std::int32_t pass) {
        const RingPlanes p = ring_planes(ring_launch(schedule, codec, k, rows, epilogue, pass), k);
        WorkspaceLayoutBuilder layout;
        for (const std::size_t bytes : {p.codes, p.scales, p.sums, p.parts}) {
            (void)layout.alloc_bytes(bytes, 256);
        }
        return layout.peak_bytes(1);
    };
    const std::int32_t most = ring_pass_tokens(schedule), rest = tokens % most;
    const std::size_t whole = pass_bytes(std::min(tokens, most));
    // The last pass of a wide call may take more: its tile has 128 rows where a block does not hold
    // as many of the codec's beside a whole pass's activation (Q8_0, 32 and 24 tokens of 16 bits).
    return tokens > most && rest > 0 ? std::max(whole, pass_bytes(rest)) : whole;
}

std::size_t ring_capacity_bytes(const Problem& p, const Weight* weight, std::int32_t min_tokens,
                                std::int32_t max_tokens) {
    const auto takes = [&](int schedule) {
        if (weight != nullptr) {
            return ring_refusal(schedule, *weight, p.policy) == ScheduleRefusal::None;
        }
        return ring_supports(p.qtype) && (schedule == kRingExact || allows_a8(p.policy)) &&
               ring_k(schedule, p.k) && ring_on_device();
    };
    std::size_t most = 0;
    for (int schedule = 0; schedule < ring_schedule_count(); ++schedule) {
        // The invariant profile runs the 16-bit schedule at every width, a pass at a time.
        const bool every        = schedule == kRingExact && invariant_routes_active();
        const std::int32_t from = every ? 1 : std::max(min_tokens, kRingMinTokens);
        const std::int32_t to   = std::min(max_tokens, ring_pass_tokens(schedule));
        if (from > to || !takes(schedule)) continue;
        // Every width of tile: the CTAs, and with them the parts, need not grow with the call.
        for (int columns = ring_columns(schedule, from); columns <= ring_columns(schedule, to);
             columns += 8) {
            most = std::max(most,
                            ring_workspace_bytes(schedule, *format_facts(p.qtype).codec, p.k, p.n,
                                                 p.epilogue, columns / ring_planes_of(schedule)));
        }
    }
    return most;
}

} // namespace ninferno::ops::detail::generic
