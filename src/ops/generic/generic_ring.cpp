// Host side of the int8 ring tile (generic_ring.h): its admission and its workspace. A host object
// of the selector's closure (host_sources.cmake), beside the workspace sizing that asks it.

#include "ops/generic/generic_ring.h"

#include "core/device_class.h"
#include "core/layout.h"
#include "ops/generic/compiled_codecs.h"
#include "ops/generic/generic_select_internal.h"
#include "ops/generic/route_table.h"

#include <algorithm>
#include <exception>

namespace ninferno::ops::detail::generic {
namespace {

static_assert(kRingMmaFacts.stage_k == kRingStageK);
static_assert(kRingMaxColumns == kExactMaxTokens); // the widest speculative verify

// Whether a device answers and has the tile's instructions: its grid, and so its workspace, is the
// board's (device_class, a selector's substitute included).
bool ring_on_device() {
    try {
        return has_features(device_class().features, route_requires(Route{Family::RingMma, 0}));
    } catch (const std::exception&) { return false; }
}

bool on_16_bytes(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

} // namespace

bool ring_supports(QType qtype) { return compiled(Variant::Ring, qtype); }

int ring_schedule_count() noexcept { return 1; }

ScheduleRefusal ring_refusal(int index, const Weight& w, LinearPolicy policy) {
    if (index < 0 || index >= ring_schedule_count()) return ScheduleRefusal::NotDeclared;
    if (!supports(w) || !ring_supports(w.qtype)) return ScheduleRefusal::Format;
    if (!allows_a8(policy)) return ScheduleRefusal::Policy;
    if (!ring_on_device()) return ScheduleRefusal::Instruction;
    if (!on_16_bytes(w.qdata) || !on_16_bytes(w.qhigh) || !on_16_bytes(w.scales)) {
        return ScheduleRefusal::Alignment;
    }
    return (w.k % kRingStageK) == 0 ? ScheduleRefusal::None : ScheduleRefusal::Extent;
}

RingLaunch ring_launch(std::int32_t k, std::int32_t rows, Epilogue epilogue, std::int32_t tokens) {
    const DeviceClass& board = device_class();
    const int grid           = epilogue == Epilogue::SwiGlu ? (rows + 7) / 8 * 16 : rows;
    RingLaunch out{.columns = ring_columns(tokens)};
    out.shape = ring_shape(grid, k, tokens, board.sms, static_cast<int>(board.smem_per_sm));
    out.tiles = out.shape.tiles(grid);
    return out;
}

RingPlanes ring_planes(const RingLaunch& launch, std::int32_t k) {
    const auto columns = static_cast<std::size_t>(launch.columns);
    const auto blocks  = static_cast<std::size_t>(k / 32) * columns;
    RingPlanes planes{.codes  = blocks * 32,
                      .scales = blocks * sizeof(float),
                      .sums   = blocks * sizeof(std::uint16_t)};
    if (launch.shape.parts > 1) {
        const auto tiles  = static_cast<std::size_t>(launch.tiles);
        const auto others = static_cast<std::size_t>(launch.shape.parts - 1);
        const auto values = static_cast<std::size_t>(launch.shape.tile_rows()) * columns;
        planes.parts      = tiles * others * values * sizeof(float);
        planes.flags      = tiles * sizeof(int);
    }
    return planes;
}

std::size_t ring_workspace_bytes(std::int32_t k, std::int32_t rows, Epilogue epilogue,
                                 std::int32_t tokens) {
    const RingPlanes p =
        ring_planes(ring_launch(k, rows, epilogue, std::min(tokens, kRingMaxColumns)), k);
    WorkspaceLayoutBuilder layout;
    for (const std::size_t bytes : {p.codes, p.scales, p.sums, p.parts, p.flags}) {
        (void)layout.alloc_bytes(bytes, 256);
    }
    return layout.peak_bytes(1);
}

std::size_t ring_capacity_bytes(const Problem& p, const Weight* weight, std::int32_t min_tokens,
                                std::int32_t max_tokens) {
    const bool takes = weight != nullptr
                           ? ring_refusal(0, *weight, p.policy) == ScheduleRefusal::None
                           : ring_supports(p.qtype) && allows_a8(p.policy) &&
                                 (p.k % kRingStageK) == 0 && ring_on_device();
    if (!takes) return 0;
    // Every width: the shape, and with it the parts' sums, need not grow with the call.
    std::size_t most = 0;
    for (std::int32_t t = std::max(min_tokens, kRingMinTokens);
         t <= std::min(max_tokens, kRingMaxColumns); ++t) {
        most = std::max(most, ring_workspace_bytes(p.k, p.n, p.epilogue, t));
    }
    return most;
}

} // namespace ninferno::ops::detail::generic
