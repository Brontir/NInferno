// Host side of the int8 ring tile (generic_ring.h): its admission, its launch's geometry and its
// workspace. A host object of the selector's closure (host_sources.cmake), beside the workspace
// sizing that asks it.

#include "ops/generic/generic_ring.h"

#include "core/device_class.h"
#include "core/format_facts.h"
#include "core/layout.h"
#include "ninferno/ops/prefill_routes.h"
#include "ops/common/arch_limits.h"
#include "ops/generic/generic_select_internal.h"

#include <algorithm>
#include <exception>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace ninferno::ops::detail::generic {
namespace {

static_assert(kRingMmaFacts.stage_k == kRingStageK);

// The shape's shared memory of an SM (ring_sm_bytes, what the kernels are compiled to hold their
// CTAs in) is the architecture table's, at every architecture the tile's instructions exist on.
constexpr bool ring_sm_bytes_are_the_table() {
    for (const int arch : {80, 86, 87, 89, 90, 100, 107, 110, 120, 121}) {
        if (static_cast<std::size_t>(ring_sm_bytes(arch)) != shared_bytes_per_sm_for_arch(arch)) {
            return false;
        }
    }
    return true;
}

static_assert(ring_sm_bytes_are_the_table());

bool on_16_bytes(const void* p) { return (reinterpret_cast<std::uintptr_t>(p) & 15U) == 0; }

const RingCompiledCodec& compiled_of(WeightCodec codec) {
    for (const RingCompiledCodec& c : kCompiledRingCodecs) {
        if (c.codec == codec) return c;
    }
    throw std::invalid_argument("generic ring: the format has no ring codec");
}

// (Here, not beside the struct: the kernels are compiled over its header.)
bool same_board(const RingBoard& a, const RingBoard& b) noexcept {
    const auto fields = [](const RingBoard& board) {
        const auto& [sms, shared_per_sm, bytes_a_clock, banks, arch] = board;
        return std::tuple(sms, shared_per_sm, bytes_a_clock, banks, arch);
    };
    return fields(a) == fields(b);
}

// An SM's share of the board's memory, bytes a clock; 0 where the board's facts have no rates.
double sm_dram_bytes(const DeviceClass& board) {
    if (!board.facts.has_roofline() || board.sms < 1) return 0;
    return board.facts.dram_bytes_per_s() / (board.facts.reference_clock_hz() * board.sms);
}

// The bytes of 256 values of a row in each plane of the codec's format.
std::array<std::int32_t, 3> plane_bytes_of(WeightCodec codec) {
    for (const FormatFacts& f : kFormatFacts) {
        if (f.codec != codec) continue;
        if (f.whole_block_bytes != 0) return {f.whole_block_bytes, 0, 0};
        if (const int g = f.u4_zp_group; g != 0) return {128, kRingStageK / g, kRingStageK / g * 2};
        if (f.planes.code == 0) break;
        const std::int32_t blocks = kRingStageK / f.block_values;
        return {f.planes.code * blocks, f.planes.high * blocks, f.planes.scale * blocks};
    }
    // Its scales lie in tiles of 128 rows (nvfp4_scale_offset), which no walk by rows follows.
    if (codec == WeightCodec::Nvfp4) return {kRingStageK / 2, 0, 0};
    if (codec == WeightCodec::Q8) return {kRingStageK, 0, kRingStageK / 32 * 2}; // q8_g32_fp16
    if (codec == WeightCodec::Q4) return {kRingStageK / 2, 0, kRingStageK / 64 * 2}; // q4_g64_fp16
    throw std::invalid_argument("generic ring: a format of unknown planes");
}

} // namespace

RingCodec ring_codec(WeightCodec codec) {
    const RingCompiledCodec& c = compiled_of(codec);
    return {c.row_bytes, c.mins, c.table_bytes, {c.group, c.decode}};
}

RingWork ring_work(WeightCodec codec) {
    const RingCompiledCodec& c = compiled_of(codec);
    return {c.group, c.decode};
}

bool ring_on_device() {
    try {
        return has_features(device_class().features, route_requires(Route{Family::RingMma, 0}));
    } catch (const std::exception&) { return false; }
}

// A unit of the tile is a pair of superblocks: a K of one alone would leave half of every CTA idle.
bool ring_k(std::int32_t k) { return (k % kRingStageK) == 0 && k >= 2 * kRingStageK; }

bool ring_supports(QType qtype) {
    const auto codec = format_facts(qtype).codec;
    return codec.has_value() && ring_compiled(*codec);
}

int ring_schedule_count() noexcept { return kRingSchedules; }

bool ring_schedule_runs(int schedule, QType qtype, std::int32_t tokens, int arch) {
    if (!ring_supports(qtype)) return false;
    if (schedule != kRingSplit) return true;
    return ring_split_compiled(ring_codec(*format_facts(qtype).codec),
                               ring_columns(schedule, std::min(tokens, ring_pass_tokens(schedule))),
                               arch);
}

ScheduleRefusal ring_refusal(int index, const Weight& w, LinearPolicy policy) {
    if (index < 0 || index >= ring_schedule_count()) return ScheduleRefusal::NotDeclared;
    if (!supports(w) || !ring_supports(w.qtype)) return ScheduleRefusal::Format;
    if (index != kRingExact && !allows_a8(policy)) return ScheduleRefusal::Policy;
    if (!ring_on_device()) return ScheduleRefusal::Instruction;
    if (!on_16_bytes(w.qdata) || !on_16_bytes(w.qhigh) || !on_16_bytes(w.scales)) {
        return ScheduleRefusal::Alignment;
    }
    return ring_k(w.k) ? ScheduleRefusal::None : ScheduleRefusal::Extent;
}

RingBoard ring_board(const DeviceClass& board) {
    // A slice of a board (MIG) has its memory's share of the banks.
    const MachineFacts& f = board.facts;
    const int banks       = f.memory_clock_khz > 0
                                ? ring_dram_banks(f.memory_bus_bits,
                                                  dram_channel_bits(f.memory_type, f.memory_clock_khz))
                                : 0;
    return {.sms           = board.sms,
            .shared_per_sm = static_cast<int>(board.smem_per_sm),
            .bytes_a_clock = sm_dram_bytes(board),
            .banks         = static_cast<int>(banks * f.memory_share)};
}

RingLaunch ring_launch(int schedule, WeightCodec codec, std::int32_t k, std::int32_t rows,
                       Epilogue epilogue, std::int32_t tokens) {
    const DeviceClass& device = device_class();
    const RingBoard board     = ring_board(device);
    const int pass            = ring_next_pass(schedule, tokens);
    RingLaunch out{.codec = ring_codec(codec), .plane_bytes = plane_bytes_of(codec)};
    out.tile = ring_schedule_tile(out.codec, schedule, ring_columns(schedule, pass), k);
    out.grid = ring_grid(out.codec, ring_work(codec), out.tile,
                         epilogue == Epilogue::SwiGlu ? (rows + 7) / 8 * 16 : rows, k, board);
    if (const int most = ring_batch_passes(
            schedule, tokens, ring_pass_bytes(out.codec, out.tile, k), class_l2_bytes(device));
        most > 1) {
        const RingTogether together = ring_passes_together(
            out.grid, ring_most_ctas(out.codec, ring_work(codec), out.tile, board, out.grid.tiles),
            most);
        out.passes    = together.passes;
        out.grid.ctas = together.ctas;
    }
    out.block_bytes = ring_block_bytes(out.codec, ring_work(codec), out.tile, board, out.grid.ctas);
    // A 16-bit tile's form is its architecture's (RingExactForm).
    out.direct = ring_direct(out.codec, out.tile) &&
                 (out.tile.planes == 2 ||
                  ring_hides_quantizer(out.codec, ring_work(codec), out.tile, board));
    return out;
}

bool ring_verify_takes(int schedule, WeightCodec codec, std::int32_t k, std::int32_t rows,
                       Epilogue epilogue, std::int32_t tokens) {
    // The board's own tile, whatever build asks, as heuristic_ring does: a rule's answer for a
    // board is one in every build (a golden set serves several).
    const DeviceClass& device = device_class();
    RingBoard board           = ring_board(device);
    board.arch                = device.compute_capability();
    return ring_verify_pays(ring_codec(codec), ring_work(codec), schedule,
                            epilogue == Epilogue::SwiGlu ? (rows + 7) / 8 * 16 : rows, k, tokens,
                            board);
}

RingPlanes ring_planes(const RingLaunch& launch, std::int32_t k) {
    const RingTile& tile = launch.tile;
    const auto columns   = static_cast<std::size_t>(tile.columns);
    // Of the columns; a 16-bit tile that quantizes its own activation has no launch before it.
    const auto stages = tile.planes == 2 && ring_direct(launch.codec, tile)
                            ? std::size_t{0}
                            : static_cast<std::size_t>(k / kRingStageK) * columns *
                                  static_cast<std::size_t>(launch.passes);
    return {.codes  = stages * kRingStageK,
            .scales = stages * static_cast<std::size_t>(ring_scale_bytes(tile.planes)),
            .sums   = stages * static_cast<std::size_t>(ring_sum_bytes(launch.codec)),
            .parts  = static_cast<std::size_t>(launch.grid.ctas) * columns *
                     static_cast<std::size_t>(tile.rows) * sizeof(float)};
}

std::size_t ring_signal_bytes() {
    if (!ring_on_device()) return 0;
    const RingBoard board = ring_board(device_class());
    // Every codec, width and schedule for one number of the board: kept for the last one asked
    // (a plan asks at each rung of each ladder).
    thread_local std::optional<std::pair<RingBoard, std::size_t>> kept;
    if (kept && same_board(kept->first, board)) return kept->second;
    std::size_t most = 0;
    for (const RingCompiledCodec& c : kCompiledRingCodecs) {
        for (const int schedule : {kRingA8, kRingExact}) {
            for (int columns = 8; columns <= ring_max_columns(schedule); columns += 8) {
                for (const int k : {2 * kRingStageK, kRingAnyK}) {
                    RingLaunch full{.codec = ring_codec(c.codec)};
                    full.tile = ring_schedule_tile(full.codec, schedule, columns, k);
                    if (!ring_sets_back(full.tile, ring_direct(full.codec, full.tile))) continue;
                    full.grid.ctas =
                        ring_most_ctas(full.codec, {c.group, c.decode}, full.tile, board);
                    most = std::max(most, ring_planes(full, 0).parts);
                }
            }
        }
    }
    kept.emplace(board, most);
    return most;
}

std::size_t ring_workspace_bytes(int schedule, WeightCodec codec, std::int32_t k, std::int32_t rows,
                                 Epilogue epilogue, std::int32_t tokens) {
    // With `left` tokens to go, as launch_ring launches them.
    const auto pass_bytes = [&](std::int32_t left) {
        const RingPlanes p = ring_planes(ring_launch(schedule, codec, k, rows, epilogue, left), k);
        WorkspaceLayoutBuilder layout;
        for (const std::size_t bytes : {p.codes, p.scales, p.sums, p.parts}) {
            (void)layout.alloc_bytes(bytes, 256);
        }
        return layout.peak_bytes(1);
    };
    // The passes of a call are its last and, of a wider one, those before it (ring_next_pass).
    // The last may take more than they do, narrower or wider: its tile has 128 rows where a block
    // does not hold as many of the codec's beside a whole pass's activation (Q8_0, 32 and 24
    // tokens of 16 bits). So may fewer passes together than the first launch's: of a K of 512 their
    // activation is less than the sums of a few CTAs more (ring_passes_together). As many whole
    // passes as go into the tokens, not those of this call alone: a capacity for 65 tokens also
    // serves a call of 64, two whole passes together.
    const int last = ring_last_pass(schedule, tokens), whole = ring_next_pass(schedule, tokens);
    std::size_t most = pass_bytes(last);
    if (tokens <= ring_pass_tokens(schedule)) return most;
    for (int i = 1; i <= std::min(tokens / whole, kRingBatchPasses); ++i) {
        most = std::max(most, pass_bytes(i * whole));
    }
    return most;
}

std::size_t ring_capacity_bytes(const Problem& p, const Weight* weight, std::int32_t min_tokens,
                                std::int32_t max_tokens) {
    const auto takes = [&](int schedule) {
        if (weight != nullptr) {
            return ring_refusal(schedule, *weight, p.policy) == ScheduleRefusal::None;
        }
        return ring_supports(p.qtype) && (schedule == kRingExact || allows_a8(p.policy)) &&
               ring_k(p.k) && ring_on_device();
    };
    // The invariant profile runs a call of any width, a pass at a time: the last is any width too.
    const std::int32_t from = invariant_routes_active() ? 1 : min_tokens;
    std::size_t most        = 0;
    for (int schedule = 0; schedule < ring_schedule_count(); ++schedule) {
        if (!takes(schedule)) continue;
        // Each width a rule or the ranking can give the tile: the CTAs, and with them the parts,
        // need not grow with the call.
        const int widest = invariant_routes_active() || ring_planes_of(schedule) == 1
                               ? ring_pass_tokens(schedule)
                               : kRingRoundTokens;
        for (std::int32_t t = from; t <= std::min(max_tokens, widest); ++t) {
            if (!ring_dispatched(schedule, p, t)) continue;
            most = std::max(most, ring_workspace_bytes(schedule, *format_facts(p.qtype).codec, p.k,
                                                       p.n, p.epilogue, t));
        }
        // And the passes a longer call has quantized together.
        if (max_tokens > ring_pass_tokens(schedule) && ring_dispatched(schedule, p, max_tokens)) {
            most = std::max(most, ring_workspace_bytes(schedule, *format_facts(p.qtype).codec, p.k,
                                                       p.n, p.epilogue, max_tokens));
        }
    }
    return most;
}

} // namespace ninferno::ops::detail::generic
