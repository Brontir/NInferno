#include "ops/generic/relative_score.h"
#include "core/format_facts.h"
#include "core/sha256.h"
#include "ops/generic/generic_ring.h"
#include "ops/generic/kernel_facts.h"
#include "ops/generic/relative_selector.h"
#include "ops/generic/route_analyzer.h"
#include "ops/generic/route_query.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::ops::detail::generic {
namespace {

// Only a host query with no driver L2 and a missing registry entry needs this.
// Estimate the input from the median cache per SM in the build's architecture.
// Keep this estimate private to ranking, never to layout or workspace sizing.
double estimated_cache_per_sm() {
    static const double bytes = [] {
        std::vector<double> samples;
        for (const auto& board : gpu_facts_table()) {
            if (board.major * 10 + board.minor == NINFERNO_BUILD_ARCH && board.sms > 0 &&
                board.l2_mib > 0)
                samples.push_back(board.l2_mib * 1048576 / board.sms);
        }
        if (samples.empty()) return 0.0;
        std::sort(samples.begin(), samples.end());
        return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) / 2;
    }();
    return bytes;
}

// Bytes of 256 encoded weights, including scales. A ggml block format's come from the format
// table. Any other format's are the payload of a described weight, the layout the engine
// stores. Zero for a format the generic path does not multiply. A decoder the races never
// timed is refused by the fit's scope, not here, so a format does not inherit a measured
// decoder's order from its bit width alone.
int block_bytes(QType q) {
    if (const auto values = ggml_block_values(q))
        return static_cast<int>(ggml_block_bytes(q) * 256 / values);
    if (!format_facts(q).codec) return 0;
    constexpr int rows = 256, k = 1024;
    return static_cast<int>(described_weight_bytes(q, Epilogue::Store, rows, k, 0) / k);
}

// The lattice-codebook formats: a group's values are read through a table in shared memory,
// which the plain block decoders do not pay (route_analyzer.h kHeldFormats).
bool codebook(QType q) {
    return std::find(std::begin(route_analyzer::kHeldFormats),
                     std::end(route_analyzer::kHeldFormats),
                     q) != std::end(route_analyzer::kHeldFormats);
}

struct Node {
    float value; // split threshold or leaf contribution
    std::uint16_t right;
    std::int16_t feature; // -1 at a leaf, otherwise the left child follows this node
};

// What the fit was made with on one build architecture (relative_score.h): the kernels its
// races timed and the feature exporter its trees read.
struct FitIdentity {
    int arch;
    std::string_view kernels, features;
};

// One cell of the races' scope: a build architecture, a weight format by its route spelling
// (core/format_facts.h) and the widest token count measured for it.
struct FitCell {
    int arch;
    std::string_view format;
    int tokens;
};

// A board the races timed: its build architecture and what the trees read of it
// (relative_score.h RelativeBoard).
struct FitBoard {
    int arch;
    RelativeBoard inputs;
};

// A band of widths the fit is carried to a board of an architecture it has no race of
// (relative_score.h relative_fit_carries); `high` 0 has no upper bound.
struct FitCarry {
    int arch;
    int low, high;
};

#include "ops/generic/relative_model.inc"

} // namespace

namespace {

// What the inputs read of the board, whatever the call: the one definition behind a
// candidate's inputs (relative_inputs) and the board's own (relative_board).
struct BoardFacts {
    double sm, bw, ghz, l2; // multiprocessors, DRAM GB/s, reference clock GHz, L2 bytes
    double emulated, slow;  // the BF16 MMA: 1 where emulated, 1 where slow
};

std::optional<BoardFacts> board_facts(const DeviceClass& d) {
    if (d.compute_capability() != NINFERNO_BUILD_ARCH || !d.facts.has_roofline() || d.sms <= 0)
        return std::nullopt;
    const double sm = d.sms;
    const double bw = d.facts.dram_gbps(), ghz = d.facts.reference_clock_hz() / 1e9;
    const double cache = static_cast<double>(class_l2_bytes(d));
    const double l2    = cache > 0 ? cache : estimated_cache_per_sm() * sm;
    if (!(bw > 0 && ghz > 0 && l2 > 0)) return std::nullopt;
    return BoardFacts{
        sm, bw, ghz, l2, d.features.mma_bf16_native ? 0.0 : 1.0, d.features.mma_slow ? 1.0 : 0.0};
}

} // namespace

std::optional<RelativeBoard> relative_board(const DeviceClass& d) {
    const auto b = board_facts(d);
    if (!b) return std::nullopt;
    return RelativeBoard{float(b->sm),         float(b->bw),       float(b->ghz),
                         float(b->l2 / b->sm), float(b->emulated), float(b->slow)};
}

std::optional<RelativeInputs> relative_inputs(const DeviceClass& d, const Problem& p, int tokens,
                                              Route r) {
    const int cc     = d.compute_capability();
    const int bytes  = block_bytes(p.qtype);
    const auto board = board_facts(d);
    if (!board || !bytes || p.n <= 0 || p.k <= 0 || tokens < 1) return std::nullopt;

    const double n = p.n, k = p.k, t = tokens, sm = board->sm;
    const double swiglu = p.epilogue == Epilogue::SwiGlu ? 1 : 0;
    const double planes = 1 + swiglu;
    const double bw = board->bw, ghz = board->ghz, l2 = board->l2;

    // Tile geometry, not a route number. MMQ uses a persistent grid, so express its
    // work in logical row tiles, not in the number of CTAs resident in the launch.
    double mt = 1, nt = 1, wm = 1, wk = 1, rows = 1, warps = 4, columns = 8, producers = 0;
    double m = n, cluster = 1;
    double rmma = 0, r8 = 0, vec = 0, mma_vec = 0, mmq = 0, w4 = 0;
    double tiled = 0, staged = 0, w4a4 = 0, nvfp4_tiled = 0, i8 = 0, stages = 0;
    double ring = 0, ring_planes = 0, ring_held = 0, ring_share = 0, ring_code = 0;
    switch (r.family) {
    case Family::RegisterMma: {
        const auto s = rmma_schedule_info(r.schedule);
        // Each cooperating CTA handles one K slice. The group retires one
        // output tile and reduces its partial accumulators across the cluster.
        cluster = s.cluster;
        rmma    = 1;
        mt      = s.m_tiles;
        nt      = s.n_tiles;
        wm      = s.warps_m;
        wk      = s.warps_k;
        rows    = 16 * mt * wm;
        warps   = wm * wk;
        columns = 8 * nt;
        break;
    }
    case Family::R8Mma: {
        const auto s = r8_schedule_info(r.schedule);
        r8           = 1;
        warps        = s.warps;
        mt           = s.rows;
        rows         = warps * mt;
        break;
    }
    case Family::GgmlVec:
        vec     = 1;
        mma_vec = r.schedule == 1 ? 1 : 0;
        rows    = mma_vec ? 16 : 8;
        break;
    case Family::GgmlMmq:
        mmq     = 1;
        warps   = 8;
        rows    = 128;
        columns = 32;
        m *= planes;
        break;
    case Family::W4a8Mma: {
        const auto s = w4a8_schedule_info(r.schedule);
        w4           = 1;
        producers    = s.producers;
        rows         = s.block_n;
        columns      = s.block_m;
        warps        = (rows == 64 && columns == 64 ? 4 : 8) + producers;
        m *= planes;
        break;
    }
    // The shared-memory tiles: rows by tokens per CTA, the K tiles a CTA keeps in flight where
    // the schedule names them. SwiGLU's two planes are separate rows of the grid.
    case Family::TiledMma: {
        const auto s = tiled_schedule_info(r.schedule);
        tiled        = 1;
        rows         = s.block_n;
        columns      = s.block_m;
        warps        = 8;
        m *= planes;
        break;
    }
    case Family::StagedMma: {
        const auto s = staged_schedule_info(r.schedule);
        staged       = 1;
        rows         = s.rows;
        columns      = s.tokens;
        wm           = s.warps_m;
        wk           = s.warps_n;
        warps        = wm * wk;
        stages       = s.stages;
        m *= planes; // one CTA stages the gate and up rows together
        break;
    }
    case Family::W4a4Mma: {
        const auto s = w4a4_schedule_info(r.schedule);
        w4a4         = 1;
        rows         = s.block_n;
        columns      = s.block_m;
        warps        = 8;
        m *= planes;
        break;
    }
    case Family::Nvfp4TiledMma: {
        const auto s = nvfp4_tiled_schedule_info(r.schedule);
        nvfp4_tiled  = 1;
        rows         = s.block_n;
        columns      = s.block_m;
        wk           = s.classes;
        warps        = 8;
        m *= planes;
        break;
    }
    case Family::I8Mma: {
        const auto s = i8_schedule_info(r.schedule);
        i8           = 1;
        rows         = s.block_n;
        columns      = s.block_m;
        warps        = s.threads / 32;
        stages       = s.stages;
        m *= planes;
        break;
    }
    // The ring tile's grid is the board's: so many CTAs hold units of work until none is left.
    case Family::RingMma: {
        const auto codec = format_facts(p.qtype).codec;
        if (!codec || !ring_supports(p.qtype) || !ring_k(p.k)) return std::nullopt;
        const int pass        = std::min(tokens, ring_pass_tokens(r.schedule));
        const RingCodec shape = ring_codec(*codec);
        const RingWork work   = ring_work(*codec);
        const RingTile tile =
            ring_schedule_tile(shape, r.schedule, ring_columns(r.schedule, pass), p.k, cc);
        const RingGrid grid =
            ring_grid(shape, work, tile, static_cast<int>(call_weight_rows(p)), p.k, ring_board(d));
        if (grid.ctas <= 0) return std::nullopt;
        ring        = 1;
        ring_planes = tile.planes;
        rows        = tile.rows;
        columns     = static_cast<double>(tile.columns) / tile.planes;
        warps       = tile.threads() / 32.0;
        wk          = tile.superblocks;
        m           = static_cast<double>(call_weight_rows(p));
        ring_held   = grid.ctas / sm;
        ring_share  = static_cast<double>(grid.tiles) * grid.steps / grid.ctas;
        // A warp's instructions for a byte of the weight it reads.
        ring_code = ring_warp_instructions(work, tile) / (16.0 * bytes);
        break;
    }
    default:
        return std::nullopt;
    }
    const double copies    = std::ceil(t / columns);
    const double grid      = std::ceil(m / rows) * copies * cluster;
    const double waves     = grid / sm;
    const double weight    = n * planes * k * bytes / 256;
    const double rate      = bw / (sm * ghz);
    const double depth     = k / (wk * cluster * 256);
    const double fragments = mt * nt * planes;
    const double tiles     = n / (16 * sm);
    const double busy      = std::min(waves, 1.0);
    const double active    = waves * warps;
    // Contrast with a fixed reference tile. This uses the counted instruction and
    // memory costs even on a board without a prior winner for this shape.
    namespace ra    = route_analyzer;
    const auto card = ra::card_of(d);
    // Price and residency are features of the fitted schedule. Replacing a
    // bit-equivalent kernel body or operand packet must not change the order the trees select.
    const ra::Call call{p.qtype, p.epilogue, p.n, p.k, tokens, ra::KernelView::ScheduleEvidence};
    const ra::Settings graph{.launch = ra::LaunchMode::Graph};
    const auto price = [&](std::string_view name) {
        return card ? ra::price_ns(*card, call, name, graph, true).value_or(0) : 0;
    };
    const double reference = price("rmma.m1.n1.w1x4");
    // The staged schedules had no price when the trees were grown, and keep that input until they
    // are grown again: the documented fit writes the stored file byte for byte (#2579).
    const double cost      = r.family == Family::StagedMma ? 0 : price(route_name(r));
    const double stream    = weight / bw;
    // The pieces of weight that the CTAs held by all SMs read at once, for each bank of the DRAM.
    // A bank keeps one row of the memory open, and no other input tells how many ask for one: a
    // head of 248320 x 5120 values in Q4_G64 takes twice the time on an RTX 4070 Ti SUPER with
    // seven CTAs an SM (1.8 pieces a bank) as with four, the DRAM 39 % busy for 74 %. CTAs of one
    // row tile and different tokens read one piece.
    const double resident = ring != 0 ? ring_held
                            : card    ? ra::resident_ctas(*card, call, route_name(r)).value_or(0)
                                      : 0;
    const double pieces   = std::min(sm * resident / copies, std::ceil(n / rows) * cluster);
    const double open     = card && card->banks > 0 ? pieces / card->banks : 0;
    // Rounding at one explicit boundary keeps fitting and native comparisons identical.
    // The board enters through what it does to the call (waves, tiles, weight over the cache and
    // over the bus, bus over issue rate), never as its own multiprocessors, bandwidth, clock or
    // cache: those four name the board, and trees that split on them carried to an unraced
    // board the order of the raced one nearest in size. With an RTX 4070 Ti held out of the fit
    // that lost 6.5 % of the time at 9 to 16 tokens, more than the evidence walk; without them
    // 4.5 %.
    const std::array raw{
        double(cc), rate, weight / l2, weight / bw, tiles, k, t, double(bytes), swiglu,
        p.epilogue == Epilogue::AddResidual ? 1.0 : 0.0, rmma, r8, vec, mma_vec, mmq, w4, producers,
        mt, nt, wm, wk, rows, columns, warps, fragments, depth, copies, t / (columns * copies),
        waves, active, waves / std::ceil(waves), waves / (2 * std::ceil(waves / 2)),
        waves / (4 * std::ceil(waves / 4)), busy * warps, rate / active, copies * weight / bw,
        depth * fragments, depth * fragments * std::ceil(waves), fragments * warps,
        k * bytes / (256 * wk * cluster), tiles * planes, k / (tiles * 256),
        reference > 0 ? cost / reference : 0, cost / stream, reference / stream,
        (cost - reference) / (stream + 1000), cluster, waves / cluster,
        std::ceil(grid / cluster) / std::max(1.0, std::floor(sm / cluster)),
        (cluster - 1) * fragments / depth,
        // Appended with the wider scope. A fit reads inputs by index.
        tiled, staged, w4a4, nvfp4_tiled, i8, stages, has_subblock_scales(p.qtype) ? 1.0 : 0.0,
        codebook(p.qtype) ? 1.0 : 0.0, format_facts(p.qtype).int8_input ? 1.0 : 0.0,
        board->emulated, board->slow, open, resident > 0 ? waves / resident : 0,
        // The ring tile.
        ring, ring_planes, ring_held, ring_share, ring_code};
    RelativeInputs inputs;
    static_assert(raw.size() == inputs.size());
    std::transform(raw.begin(), raw.end(), inputs.begin(), [](double v) { return float(v); });
    return inputs;
}

std::string_view relative_source_digest() { return NINFERNO_RELATIVE_KERNEL_SHA256; }

std::string_view relative_kernel_digest() {
    static const std::string identity = [] {
        const auto arch  = kernel_facts::build_arch();
        const auto facts = kernel_facts::projection_sha256(arch);
        if (facts.empty()) return std::string{};
        return sha256_hex(std::string("projection-kernels/1\n") + std::string(arch) + "\n" +
                          std::string(relative_source_digest()) + "\n" + facts);
    }();
    return identity;
}

std::string_view relative_feature_digest() {
    static const std::string identity =
        sha256_hex(std::string("projection-features/1\n") +
                   std::string(kernel_facts::build_arch()) + "\n" + relative_probe_digest());
    return identity;
}

namespace {

// The format whose races open the ranking to one that had none. U4 with a zero point for 32 or 64
// values is ranked like that for 128: the inputs hold a format's own bits and its own kernels'
// instructions. Scored on calls of seven boards that no fit has seen (DECISIONS 516).
constexpr QType raced_format(QType qtype) {
    return qtype == QType::U4_G32_ZP_FP16 || qtype == QType::U4_G64_ZP_FP16 ? QType::U4_G128_ZP_FP16
                                                                            : qtype;
}

} // namespace

int relative_fit_tokens(QType qtype) {
    const auto format = format_facts(raced_format(qtype)).route;
    if (format.empty()) return 0;
    for (const auto& cell : kFitCells)
        if (cell.arch == NINFERNO_BUILD_ARCH && cell.format == format) return cell.tokens;
    return 0;
}

bool relative_fit_holds(const DeviceClass& d) {
    return std::ranges::any_of(kFitBoards, [&](const FitBoard& b) {
        return b.arch == NINFERNO_BUILD_ARCH && b.inputs == relative_board(d);
    });
}

bool relative_fit_carries(int tokens) {
    return std::ranges::any_of(kFitCarried, [&](const FitCarry& c) {
        return c.arch == NINFERNO_BUILD_ARCH && tokens >= c.low &&
               (c.high == 0 || tokens <= c.high);
    });
}

namespace {

// The stored fit of this build: its architecture and its feature exporter. nullptr where the
// trees would read other inputs than they were grown on.
const FitIdentity* build_fit() {
    static const FitIdentity* const fit = [] {
        const auto features = relative_feature_digest();
        const auto* found   = std::find_if(
            std::begin(kFitIdentities), std::end(kFitIdentities), [&](const FitIdentity& f) {
                return f.arch == NINFERNO_BUILD_ARCH && f.features == features;
            });
        return found == std::end(kFitIdentities) ? nullptr : found;
    }();
    return fit;
}

} // namespace

float relative_fit_margin() { return kFitMargin; }

std::string_view relative_fit_status() {
    // An architecture the races never measured has no cell, whatever the build compiles.
    static const bool fitted =
        std::any_of(std::begin(kFitCells), std::end(kFitCells),
                    [](const FitCell& c) { return c.arch == NINFERNO_BUILD_ARCH; });
    if (!fitted) return "unsupported";
    return build_fit() ? "active" : "stale";
}

bool relative_fit_raced() {
    const auto* fit = build_fit();
    return fit && fit->kernels == relative_kernel_digest();
}

std::string_view relative_ring_digest() { return NINFERNO_RING_SHA256; }

bool relative_fit_reviewed() {
    static const bool reviewed = [] {
        const auto listed = [](const std::string& of, std::string_view identity) {
            return std::string_view{NINFERNO_RELATIVE_REVIEWED}.find(
                       of + ':' + std::string(identity) + ',') != std::string_view::npos;
        };
        return listed("ring", relative_ring_digest()) &&
               (relative_fit_raced() ||
                listed(std::to_string(NINFERNO_BUILD_ARCH), relative_kernel_digest()));
    }();
    return reviewed;
}

std::optional<float> relative_score(const DeviceClass& d, const Problem& p, int tokens, Route r) {
    if (relative_fit_status() != "active" || tokens > relative_fit_tokens(p.qtype))
        return std::nullopt;
    const auto x = relative_inputs(d, p, tokens, r);
    if (!x) return std::nullopt;
    float sum = 0;
    for (const auto root : kRoots) {
        auto i = root;
        while (kNodes[i].feature >= 0) {
            const auto& node = kNodes[i];
            i                = (*x)[node.feature] <= node.value ? i + 1 : node.right;
        }
        sum += kNodes[i].value;
    }
    // The trees alone: the fit's validation and its margin score exactly this sum, and the
    // races hold the long grids an analytical prior once stood in for.
    return sum;
}

} // namespace ninferno::ops::detail::generic
