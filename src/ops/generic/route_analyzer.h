#pragma once

// The route analyzer of decode and verify widths (T 1-8; T 9-16 on kVerifyChips): it prices every
// route of one call from counted chip and kernel facts, and the cheapest wins (analyzer rounds
// 15-20, owner 25.11: the one decision source at these widths, part of the engine, no Python on the
// decision path). It prices any shape the build's kernels take, so a model nobody measured is
// routed by the same law as a release model.
//
// Inputs, all compiled-in facts: the board's SMs, reference clock and DRAM bus (machine facts);
// its architecture's register, thread, block and shared-memory limits (arch_registry); the DRAM
// latency L0 and a warp's fill rate (sm_rate_facts); the launch facts; the MMA latency and cycles,
// ALU latencies and the L1 / L2 / shared latencies (isa_facts); the narrow-load facts and the
// die's DRAM read ceiling (rowprobe, route_analyzer.cpp kDramCeiling); each kernel's registers, K
// step, MMAs, loads and their bytes, instruction counts and static stall clocks (kernel_facts, the
// build architecture's snapshot).
//
// The price (ns):
//   rmma      launch + rounds of the CTAs the SMs hold (#1291 step 3, the round law). A round =
//             its weight bytes / (x x bus) + the code outside the loop over the CTAs an SM holds.
//             x, the share of the bus the round holds, is the fixed point x = min(the die's read
//             ceiling, the round's demand / bus): each resident warp keeps one K trip's weight
//             bytes b in flight, so the round's SMs ask SMs x CTAs an SM x warps x b / trip a ns;
//             trip = max(the warp's chain: its static stall clocks + its exposed weight waits x
//             the die's loaded DRAM latency L(x) - their load-to-wait gap (kernel facts
//             wglb_waits, wglb_gap), the SM's issue bound, the SM's DRAM rate P); L(x) is the
//             die's latload curve (core/dram_latency_facts.h). Two terms stay from the old law:
//             the rows a round keeps open slow the DRAM by (rows x pitch / L1)^g (Settings::g,
//             FITTED, round 9: the one fitted constant left), and a K step's wait for its bytes of
//             the round's rows at the bus rate (the wave term).
//   r8        launch + pre-pass + the longer of two bounds. The chain bound: rounds of
//             hypot(the warp's chain: dp4a loop stall clocks + a DRAM window per global-wait
//             generation, the quantizer's loop at T 1, the code outside over the CTAs an SM holds;
//             the round's bytes / bus). The load-path bound: hypot(the launch's weight bytes /
//             bus, its activation L1 requests at a wavefront each), the two sharing the load path
//             (ncu: each one's busy share of the call is its hypot share, #1287); the activation's
//             requests counted for the call's T, not the tile's. In a step's price the L1 also
//             holds the codebook's lookups (IQ1 to IQ3), as vec's load unit does: the wavefronts of
//             32 unrelated entries (Settings::queue_law).
//   ggml_mmq  launch + pre-pass + waves of 128-row tiles; a unit = max(its MMA issue, its loop's
//             stall clocks) + bytes / bus; the stream-k fixup where it runs; the epilogue kernel.
//   ggml_vec  two launches (quantizer, product) + L0 + rounds of the persistent grid; a round =
//             hypot(SM side: the loop's chain, the issue bound and the load unit by the
//             narrow-load rule; the round's bytes / (bus x the die's read ceiling)). The ceiling
//             is on vec alone: rmma's G and r8's chain were set against the nominal bus, and
//             moving them to it is the one-law work (#1280).
//   sm_70     every rmma.* route is the Volta substitute the launch takes (HMMA before GEMV),
//             priced from its own counted kernel (sections vhmma / vgemv / vgemvr).
// Fitted: rmma's g alone (above). Not priced: the W4A8, tiled and staged tiles.
//
// This is the law's one copy: the lab's exams price cells through `ninferno-serve route-analyzer`
// (ninferno_route_analyzer_host on a CPU), and ninferno_route_analyzer_host_test checks every
// table shape at T 1-8 has a priced route (tests/test_route_analyzer.py).

#include "core/format_facts.h"
#include "ops/generic/generic_gemm.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {
struct DeviceClass;
struct GpuFactsRow;
} // namespace ninferno

namespace ninferno::ops::route_analyzer {

// How a launch is priced: a graph node whose floor grows with its CTAs (the product's decode
// graph), or the same under a stream launch (route_tune times stream launches: the exam).
enum class LaunchMode : std::uint8_t { Graph, Stream };

// The analyzer's settings: the launch mode, and g, the one fitted term left. The forms the lab once
// switched (the vector kernel's round and SM side, the narrow-load rule, the second kernel's
// launch, Volta's substitutes) are fixed in the law (#1291); a form to try is a branch, not a
// setting.
struct Settings {
    double g = 0.1240; // FITTED (round 9): rmma's DRAM slowdown exponent, rows open on an SM
    LaunchMode launch = LaunchMode::Stream;
    // The min-term decoder's summation variant. Decode permits adds, prefill and invariant
    // calls do not (rmma_add_sums). The selector's existing decode profile stays the default.
    bool allow_rmma_adds = true;
    // Resolved calls use the column width of the actual MMQ launch. Zero keeps the ranker's
    // original width model.
    int mmq_columns = 0;
    // Whether a tile of ggml's matrix kernel loads its weights and then multiplies, instead of the
    // two overlapping in part (price_mmq): what a round measures on Turing. The ranker's input
    // keeps the form its trees were grown on.
    bool mmq_apart = false;
    // Whether the price is a time, a round's. Then a register-MMA call is a closed network of
    // queues (route_analyzer.cpp price_rmma_queue) where that law was scored: Q4, Q5 and Q6 by 64,
    // BF16 and ggml's blocks, sm_75 or later. And r8 and vec count what a codebook's lookups take
    // and run at the clock the queues do (Card::run_clk). The ring tile has a factor of its own
    // (kRingClock), and counts what a warp alone on its partition waits (kRingBesideMma) and what
    // its kernels take to begin (kRingStart). ggml_mmq, a quarter too cheap on Turing already,
    // keeps the boost clock (#2302). What orders routes (rank, the ranker's features) was scored
    // without all that and keeps it so.
    bool queue_law = false;
    // Whether the round has the weight walk's companion beside it (core/weight_walk_shape.h): a
    // ring tile then finds the first unit of each CTA read.
    bool read_ahead = false;
};

// The board numbers and architecture facts a price reads. Built by card_of; nullopt where the
// architecture lacks a fact the price needs (no price is then better than a guess).
struct Card {
    int cc = 0;
    std::string arch; // the kernel-facts snapshot ("86", "120a")
    // The SM clock under load, clocks a ns: the reference clock by what the probe's card of the
    // architecture ran above its own.
    double run_clk = 0;
    double l2      = 0; // bytes; 0: not known
    double sms = 0, clk = 0, bus = 0,
           bpc  = 0; // SMs, SM clocks a ns, DRAM bytes a ns, bytes an SM clock
    int banks   = 0; // the banks of its DRAM (generic_ring_shape.h ring_dram_banks; 0: not known)
    int regs_sm = 0, thr_sm = 0, blk_sm = 0;
    double l1 = 0, smem_sm = 0, smem_res = 0; // bytes
    // isa / rate / launch facts
    double l0 = 0, node = 0, mma_lat = 0, hmma = 0, lat = 0, fill = 0, l1lat = 0, l2lat_ns = 0;
    double int_cyc = 0, fp_cyc = 0, shfl = 0, smem_lat = 0, l1cyc = 0, l2bpc = 0, dramlat = 0;
    double l2trip = 0;
    std::optional<double> stream, imma_n, imma_w;
    bool pdl = false;
    std::vector<std::pair<double, double>> floor; // (CTAs, ns), sorted
    // the narrow-load facts: a warp load's issue cap (clk), a wavefront's clocks, the bank width
    // (B)
    double nr_cap = 0, nr_wf = 0;
    int nr_bank = 0;
    // the die's DRAM read ceiling, a fraction of the nominal bus (rowprobe, kDramCeiling)
    double ceil = 0;
    // The round law's facts (#1291 step 3): the die's loaded DRAM latency, [share, ns]
    // (core/dram_latency_facts.h; a die without a run reads its architecture's measured die with
    // the nearest SM count), and P, the most DRAM bytes one SM moves a ns (sm_rate_facts' P at
    // this board's clock).
    std::vector<std::pair<double, double>> latency;
    double p_sm = 0;
    // The die's visit curve (dram_latency_facts' visit, lineprobe): the share of the full-line rate
    // when a weight row is visited a few bytes at a time; empty: every visit at the full rate.
    std::vector<std::pair<double, double>> visit;

    // The loaded latency at `share` of the bus: linear between the curve's rows, clamped at both
    // ends.
    [[nodiscard]] double latency_ns(double share) const {
        if (share <= latency.front().first) return latency.front().second;
        for (std::size_t i = 1; i < latency.size(); ++i) {
            if (share <= latency[i].first) {
                const auto &a = latency[i - 1], &b = latency[i];
                return a.second + (b.second - a.second) * (share - a.first) / (b.first - a.first);
            }
        }
        return latency.back().second;
    }

    // The cluster facts by cluster size (sm_90+, isa_facts' cluster entry, #1228): one
    // cluster.sync() and rank 0's read of one other rank's partial of 1 / 2 weight sets (ns),
    // and the CTAs a launch of C-CTA clusters holds an SM (the probe card's slots over its SMs).
    // A size the entry lacks a fact of is not here: its cN schedules are not priced.
    struct ClusterSize {
        double sync = 0, rank1 = 0, rank2 = 0, slots_sm = 0;
    };

    std::optional<ClusterSize> cluster2, cluster8;

    [[nodiscard]] const ClusterSize* cluster(int C) const {
        const auto& o = C == 2 ? cluster2 : cluster8;
        return (C == 2 || C == 8) && o ? &*o : nullptr;
    }
};

[[nodiscard]] std::optional<Card> card_of(const GpuFactsRow& row);
// The device's board: its machine facts' row where the PCI id is known, else the driver values on
// the facts grid (machine_facts).
[[nodiscard]] std::optional<Card> card_of(const DeviceClass& device);

// Only the board and architecture limits. The diagnostic importer fills and validates
// the timing fields before exposing the card to price_ns.
void set_board_limits(Card& card, int cc, int sms, double clock_mhz, double dram_gb_s);
// A board known by its numbers alone (compute capability, SMs, the reference clock in MHz, the
// DRAM bus in GB/s: spec::GpuKey's), its chip by the SM count as gpu_chip names an unread id.
[[nodiscard]] std::optional<Card> card_of(int compute_capability, int sms, double clock_mhz,
                                          double dram_gb_s);

// ScheduleEvidence uses the implementations behind the measured
// schedule order and fitted features. Execution prices the instance
// launched after a schedule is chosen, including new compact variants.
enum class KernelView : std::uint8_t { Execution, ScheduleEvidence };

// One call: the weight's format, the epilogue, the output rows (SwiGLU: the gate rows), K and
// the tokens.
struct Call {
    QType qtype                        = QType::BF16;
    detail::generic::Epilogue epilogue = detail::generic::Epilogue::Store;
    std::int32_t n = 0, k = 0, tokens = 1;
    KernelView kernels = KernelView::Execution;
};

// A route as the analyzer names it: "rmma.m1.n2.w1x4", "rmma.m1.n1.w1x8.c8", "r8.w4r1",
// "ggml_mmq", "ggml_vec" (and the lab's instances "ggml_vec.ks", "ggml_vec.loop", "ggml_vec.mma").
// ns of one call, or nullopt: no facts for the card, the format or the route's kernel, or a
// route the launch would not take as named. Only the execution diagnostic requests the
// finite-launch alternative. Rank, explain and device selection use the original law.
[[nodiscard]] std::optional<double> price_ns(const Card& card, const Call& call,
                                             std::string_view route, const Settings& s = {},
                                             bool finite_launch = false);

// The two matrices of Qwen4's hyper-connection mix, which the engine never runs as calls of their
// own: down [low rank + streams, streams x H] and up [streams x H, low rank].
enum class MixSide { Down, Up };

// The ns of the kernel that runs one side of the mix over `tokens` columns on a board without a
// BF16 MMA (qwen4_hc/qwen4_hc.cu down_kernel, up_kernel). nullopt on the other boards, whose tiles
// it does not count, for a shape those kernels do not take, and where the snapshot has no row.
[[nodiscard]] std::optional<double> mix_ns(const Card& card, MixSide side, QType qtype,
                                           std::int32_t n, std::int32_t k, std::int32_t tokens,
                                           const Settings& s = {});

// The CTAs of a register-MMA route's launch an SM holds at once: what its registers and its shared
// memory leave room for. nullopt for another family, or where the kernel has no facts row.
[[nodiscard]] std::optional<double> resident_ctas(const Card& card, const Call& call,
                                                  std::string_view route);

// One named part of a price (ns, or a count where the name says so: "ctas", "rounds", "waves").
struct Term {
    std::string name;
    double ns = 0;
};

// price_ns and the parts it was made of, in the order the price function names them: the
// launches, the code outside the loop, each kind of round (its SM side, its memory side and the
// round they compose to, with how many such rounds the launch runs), the bounds that compete
// (#1291: the dossier a misrank is read from, as a command). The price is price_ns's, to the bit.
[[nodiscard]] std::optional<double> explain_ns(const Card& card, const Call& call,
                                               std::string_view route, std::vector<Term>& terms,
                                               const Settings& s = {});

// The routes the product can launch for the call that this law prices, sorted by name: ggml_vec
// (T <= 8), ggml_mmq (T >= 5, whole tiles), every rmma and r8 (T <= 8) schedule with a kernel
// facts row.
[[nodiscard]] std::vector<std::string> candidates(const Card& card, const Call& call,
                                                  const Settings& s = {});

struct Priced {
    std::string route;
    double ns = 0;
};

// Every priced candidate, cheapest first (ties: the earlier name): the list the engine walks,
// taking the first route its policy admits.
[[nodiscard]] std::vector<Priced> rank(const Card& card, const Call& call, const Settings& s = {});

// The chips whose decode calls the analyzer does not answer yet (the switch's gate: no card below
// -1 % end to end against the rules it replaces). AD102: rmma priced 12-16 % below its time at
// T 2-4 (#1211). TU102 / TU104 / TU106: under the round law the RTX 2080 Ti, Qwen3.5-9B q4km, ABBA
// on one binary: C 1 -1.05 % (94.5 / 94.5 against 95.5 / 95.5), C 4 -0.55, C 8 -0.1 %; the C 1 loss
// is the r8 schedule picks at T 1 (w4r1 / w8r1 / w4r2 within 0-4 % of the best on the cvk2080
// grid). GA106 left the list with the round law (#1303): the analyzer against the rules on the RTX
// 3060, Qwen3.5-9B q4km, ABBA on one binary: C 1 -0.3 %, C 4 +0.1 %, C 8 +0.1 % (the cells that
// held it). AD106 left the list on 01.12 (#1224, #1286): the analyzer against the rules on the RTX
// 4060 Ti, Qwen3.5-9B, ABBA on one binary with the die ceiling (#1284): q4km C 1 -0.2 %, C 4 -0.3
// %, MTP3 C 8 +0.05 %; NVFP4 C 4 +0.1 %, C 8 +0.1 %; and the plain decode that had held it (q4km C
// 6 / C 8, -0.7 to -1.1 % before #1284), on this change's binary: C 6 -0.04 %, C 8 -0.57 % (ABAB):
// all within the gate's -1 %. A held chip is held at the decode widths (T 1-8) only: one listed in
// kVerifyChips is answered at its verify widths (device_routes). AD102 and GA102 under the round
// law: a launch of one to two rounds of rmma (256-320 CTAs) is priced 1.15-1.3x below its time, so
// the round law's rmma picks there cost Qwen3.5-9B q4km C 1 / C 4 / C 8 on the RTX 3090 -1.05 /
// -1.48 / -1.33 % and C 4 on the RTX 4090 -1.15 % against the rules (#1308).
inline constexpr std::string_view kHeldChips[] = {"ad102", "ga102", "tu102", "tu104", "tu106"};

// The codebook formats (IQ1-IQ3: a lattice codebook per group, read through a table in shared
// memory) are held at the decode widths on every chip: their decode is priced as the plain
// k-quants' bytes, and the table's reads are not in the law yet (#1182, #1304). The analyzer
// against the rules at C 4, ABBA on one binary, lost on every card measured: Qwen3.8-27B IQ2_XXS
// RTX 5090 -1.8 %, RTX 4060 Ti -1.3 %, RTX 4070 Ti -0.5 %; Qwen3.5-9B IQ2_M RTX 4070 Ti -1.28 %,
// RTX 5070 Ti -0.5 %; Qwen3.8-27B IQ3_XXS RTX 5070 Ti -0.9 %. IQ4_NL / IQ4_XS (one 16-entry
// table in registers) are not held.
inline constexpr QType kHeldFormats[] = {QType::GGML_IQ1_S,  QType::GGML_IQ1_M, QType::GGML_IQ2_XXS,
                                         QType::GGML_IQ2_XS, QType::GGML_IQ2_S, QType::GGML_IQ3_XXS,
                                         QType::GGML_IQ3_S};

// The decode widths: one call a stream of the target's one to eight streams on one card.
inline constexpr std::int32_t kDecodeMaxTokens = 8;

// The widest call the analyzer is built to price: the speculative verify of those streams, rows x
// (depth + 1) tokens of the profile's depth under its load bounds (speculation_load.h), up to 32
// (eight rows of three drafts). The shipped profiles' verify steps at one to eight rows fall 18 %
// at T 1-8, 20 % at 9-16, 35 % at 17-32 and 27 % past 32 (owner 02.12: the analyzer covers them up
// to 32). It answers up to kVerifyMaxTokens today; past that the tables, the tuner and the ranker
// answer (#1229).
inline constexpr std::int32_t kMaxTokens = 32;

// The widest verify call the analyzer answers today: its exam at T 9-16 (the t32 grids, each
// width weighted by the shipped profiles' verify steps, the decode protocol) beats the tables on
// the four dies listed (02.12: AD102 6.9 / 8.7 %, GA102 4.9 / 7.2, GB202 4.2 / 7.5, GB203 2.2 /
// 5.9 mean regret), and end to end on the RTX 3090 Qwen3.5-9B Q4_K_M MTP3 C 4 (verify at T 16)
// +4.9 % against the tables; at T 17-32 it does not yet (the same card's MTP3 C 8, verify at T 32:
// -1.5 %), so those widths keep the tables until its law passes there (#1304, #1305).
inline constexpr std::int32_t kVerifyMaxTokens = 16;

// The chips whose verify widths (kDecodeMaxTokens + 1 to kVerifyMaxTokens) the analyzer answers:
// the exam at those widths at or below the tables', and the end-to-end MTP bar (Qwen3.5-9B Q4_K_M
// MTP3 C 4 against the tables: RTX 3090 +4.9 %, RTX 5070 Ti +1.6 %, RTX 4070 Ti -0.2 %, RTX 4090
// +0.45 %, the last held at T 1-8 still: kHeldChips). The others
// keep the tables past T 8: RTX 5090 -1.3 %, RTX 4070 Ti SUPER -1.0 %, RTX 4060 Ti -3.8 % (the
// MMQ-against-rmma law on large-K K-quant calls), RTX 3060 (its exam above the tables').
inline constexpr std::string_view kVerifyChips[] = {"ad102", "ad104", "ga102", "gb203"};

// The widths the analyzer answers on a board of `chip` (device_routes' width gate; a held chip's
// and a held format's decode widths are refused before it): up to kDecodeMaxTokens on every chip,
// and on to kVerifyMaxTokens on kVerifyChips.
[[nodiscard]] constexpr bool answers_width(std::string_view chip, std::int32_t tokens) noexcept {
    if (tokens <= kDecodeMaxTokens) return true;
    if (tokens > kVerifyMaxTokens) return false;
    for (const std::string_view c : kVerifyChips)
        if (c == chip) return true;
    return false;
}

// The engine's question (route_authorities.cpp analyzer_entry): the analyzer's routes of a decode
// or verify call on this thread's device (device_class()), cheapest first, cut after the first
// register-MMA schedule (an A16 route every policy admits, so no route past it is ever taken), as
// engine routes (a name this build does not compile is left out). Memoized per board, kernel
// snapshot and call: the facts are compiled in, so a build prices a call once. Empty past
// kDecodeMaxTokens off kVerifyChips, past kVerifyMaxTokens, for a held chip or a held format
// (kHeldFormats) at T 1-8, the legacy route policy, a board or format without facts, or a device
// whose kernels are not the snapshot the price reads.
[[nodiscard]] std::vector<detail::generic::Route>
device_routes(const detail::generic::Problem& problem, std::int32_t tokens);

// The format's route-table name ("q4k"), as the analyzer's lists and the exam grids spell it.
[[nodiscard]] std::string_view format_name(QType qtype);
// The format of that name; nullopt for a name the law does not price.
[[nodiscard]] std::optional<QType> format_of_name(std::string_view name);

} // namespace ninferno::ops::route_analyzer
