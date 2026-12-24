#pragma once

// What a speculation round costs, from facts: the weight bytes each pass reads (the model's) and
// the card's memory and tensor rates (the chip's). Measured are only the tokens a round yields
// (E(k), the pair's acceptance: the lab's registry). The speed of a configuration is then
//
//     decode tok/s x E(k) / R(k)
//
// with R(k) a round's price in plain decode steps:
//
//     R(k) = [ C_t(k+1) + n(k) C_d(r_d) + C_h(k) ] / C_t(1),     C(r) = B(r) + kappa F(r)
//
//   B(r)   the weight bytes a pass over r rows reads: the dense weights (layers and output head)
//          once, an MoE's routed experts as the rows route them (moe_read_fraction);
//   F(r)   its operations, 2 x r x the active parameters;
//   C_t    the target's pass: plain decode is C_t(1), the verify of k drafts C_t(k + 1);
//   C_d    the drafter's pass of r_d rows (1 for MTP, its block for DFlash), n(k) of them a round
//          (k for MTP, which drafts token by token; 1 for DFlash, which drafts a block at once),
//          plus, for DFlash, the target's output head over the k drafted rows once a round;
//   kappa  the card's bytes per operation at the small batches a round verifies:
//          DRAM bytes/s / (eta x the generation's int8 tensor peak), eta the share of that peak
//          small-T kernels reach (kSmallTEta: the only fitted constants, one per generation).
//
// Measured against it (docs/maintainer/decisions.md 53, tools/fits/round_cost):
// Qwen dense within 2 % on average (2-5 % rms), Qwen MoE +1 % (Ada) / +12 % (Blackwell), gpt-oss
// +7..16 %, at k <= 7 on seven cards of five generations. Where the model does not fit, the
// estimate is made conservative and says so (round_cost_estimate): the lab card's own measurement
// of the pair, where it found rounds dearer than their bytes (Gemma 4's verify, Nemotron's MTP,
// Q8_0 targets, gpt-oss: +10-25 %), scales the estimate up, never down, unless those rounds are a
// stale engine's (spec::stale_rounds, DECISIONS 118: their kernels a round fall with the depth;
// they are the facts' exam then, on the lab card itself too); rounds of more than
// kPortableDepth drafts (from 12 rows verify kernels change tiles: up to +60 %) are not estimated
// away from the lab card at all.

#include "core/cost_constants.h"
#include "core/format_facts.h"
#include "ninferno/types.h"
#include "spec/moe_routed_share.h"
#include "spec/config.h"
#include "spec/proposal_rows.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::spec {

struct GpuKey; // spec/profile.h

// Linears a pass computes alike: `count` matrices of n output rows over k input columns in one
// published format (tools/spec/round_facts.py: "gguf:Q4_K", "bf16", "nvfp4", "mxfp4", "int4",
// "fp8", "conv:q8" where the converter re-encodes a drafter's projections), the output head's
// apart, a routed expert bank's with its experts counted. Facts of the weights' headers: the shapes
// a verify's routes are asked for (ops/generic/route_query.h); not yet priced (the round's cost is
// its bytes).
struct LinearGroup {
    std::string format;
    std::int64_t n     = 0;
    std::int64_t k     = 0;
    std::int32_t count = 0;
    bool head          = false;
    bool expert        = false;
    // Its use records BF16 activations (artifact::ActivationPolicy::A16Only). Facts that do not say
    // hold it of the output head alone, whose logits the converter keeps so (keep_published).
    bool a16 = false;

    friend bool operator==(const LinearGroup&, const LinearGroup&) = default;
};

// The format a linear group names: a GGUF type ("gguf:Q4_K") is ggml's, its Q8_0 ours of 32-value
// groups, a 16- or 32-bit float one BF16 (the selector reads them alike), any other by its own
// name; nullopt for a name this build does not know.
[[nodiscard]] std::optional<QType> format_of_facts(std::string_view format);

// One pass's weights: its dense part (read once whatever the rows) and its routed experts.
struct PassFacts {
    double bytes              = 0; // dense weights' bytes (layers, output head), as stored
    double params             = 0; // their parameters
    double expert_bytes       = 0; // routed experts' bytes (0: dense)
    double expert_params      = 0;
    std::int32_t experts      = 0;    // routed experts per layer (0: dense)
    std::int32_t experts_used = 0;    // experts a token routes to
    std::vector<LinearGroup> linears; // its linears (empty: facts written before they were listed)

    friend bool operator==(const PassFacts&, const PassFacts&) = default;
};

// A drafter's pass: rows a pass runs over, and whether a round runs one per draft (MTP) or one;
// and the target's output head as the drafter runs it, apart: per draft over the pass's rows (the
// target's own MTP layers), or once a round over the k drafted rows only (DFlash: the target's
// output head scores the drafted positions, not the block's, models/speculation/dflash.cpp). A
// proposal head reads its rows' share of it (ProposalRows; the head's rows are its head linear's
// n).
struct DraftFacts {
    PassFacts pass;
    std::int32_t rows = 1;
    bool per_draft    = true;
    std::optional<PassFacts> head;

    friend bool operator==(const DraftFacts&, const DraftFacts&) = default;
};

// A target's facts and its drafters' (by mode name: "mtp", "dflash", "dflash2"), as the registry's
// pairs carry them ("round_facts", tools/spec/round_facts.py from the weights' tensor tables).
struct RoundFacts {
    PassFacts target;
    std::map<std::string, DraftFacts> drafters;

    friend bool operator==(const RoundFacts&, const RoundFacts&) = default;
};

[[nodiscard]] nlohmann::json round_facts_json(const RoundFacts& facts);
// Throws std::runtime_error naming what is malformed. A drafter of a mode this build does not know
// is left out (a later registry's facts read by an earlier build).
[[nodiscard]] RoundFacts parse_round_facts(const nlohmann::json& doc);

// The share of a pass's routed-expert bytes `rows` rows read: k/E for one row, towards the experts
// any of them routes to (1 - (1 - k/E)^rows) at kMoeRoutedShare (spec/moe_routed_share.h) of
// independent routing.
[[nodiscard]] double moe_read_fraction(const PassFacts& pass, std::int32_t rows) noexcept;
// The same over `streams` requests of `rows` rows each, decoded together (#303): the rows of one
// request route alike (kMoeRoutedShare, fitted on one request's rows), different requests'
// independently, so together they read 1 - (1 - f)^streams of the experts, f one request's share.
// RTX 4090, Qwen3.6-35B-A3B UD-Q4_K_M, plain decode, one server, graph durations (a graph-level
// trace): a step of two requests 4.805 ms against one request's 3.964, 1.212 one-request steps;
// this rule gives 1.210, the one-request rule over two rows 1.083. (spec-tune --load's cells,
// 1.356, also hold the requests' turnover: the next request's prefill between steps.)
[[nodiscard]] double moe_read_fraction(const PassFacts& pass, std::int32_t rows,
                                       std::int32_t streams) noexcept;

// The share of its int8 tensor peak (the generation row's s8 rate, core/generation.h; dp4a's where
// it has none) a verify of up to 8 rows reaches, by generation. Fitted per generation on the
// registry's spec-tune rounds of Qwen targets that verify 5-8 rows (k 4..7, the depths profiles
// choose; tools/fits/round_cost/fit_eta.py), as kappa = BW / (eta peak). A generation
// constant rests on two lab cards of the generation or more (AGENTS.md); each card's rounds are
// predicted from the generation's other cards' fit before a row is added (fit_eta.py, item 3):
//   ada    0.160  RTX 4060 Ti, RTX 4070 Ti and RTX 4090 (each card's rounds predicted from the
//                 other two's fit, R measured / R facts on average: -3.9 %, +2.0 %, +1.2 %; the
//                 plan's pick on another card's pairs is the held-out card's measured best or
//                 within 2.2 % of it)
//   gb20x  0.157  RTX 5070 Ti and RTX 5090 (each card's rounds predicted from the other's fit:
//                 +3.4 % and +3.5 % on average; the plan's pick on the other card's pairs is the
//                 held-out card's measured best or within 2.7 % of it)
//   ga10x  0.258  RTX 3060 and RTX 3090 (#794: the 3090's rounds predicted from the 3060's fit,
//                 0.269, before they were read: +4.4 % on average, rms 6.1 %; the 3060's from the
//                 3090's: +1.7 %; the plan's pick on the other card's pairs is the held-out card's
//                 measured best or within 2.7 % of it)
//   turing 0.162  RTX 2080 Ti and RTX 2070 SUPER (#1331: the 2070 SUPER's rounds predicted from
//                 the 2080 Ti's fit, 0.157: +0.8 % on average, rms 4.8 %; the 2080 Ti's from the
//                 2070 SUPER's, 0.170: +2.8 %, rms 7.2 %; the plan's pick on the other card's
//                 pairs is the held-out card's measured best or within 1.9 % of it). Both cards'
//                 Qwen3.5-9B and 4B MTP pairs are beta.2 spec-tunes of 2026-12-05 (the 2080 Ti's
//                 9B one replaced its 30.10 pair); the 2080 Ti's Qwen3.5-9B DFlash pair is the
//                 26.10 one, without which the fit is 0.180 (0.148 without the 4B pairs).
// The ada and gb20x rows follow the registry's pairs as of #244 (fresh Qwen3.5 9B and Gemma 4 12B
// pairs and the RTX 4060 Ti's): they were 0.148 (RTX 4070 Ti and RTX 4090) and 0.165 before.
// DECISIONS 53 and 56 hold the older hold-out figures of those rows. fit_eta.py prints the rows,
// and tests/test_round_cost_eta_fit.py fails when they differ from this table. Each other
// generation needs a second lab card's registry pairs before it gets a row; until then it has no
// estimate, and its cards keep the lab-measured profiles (as before the facts). Its one-card fit,
// for when the second card comes (DECISIONS 53 had volta 0.179; on the registry as of #244,
// fit_eta.py prints): volta 0.534 (Quadro GV100; every Volta board is GV100 at 80 SMs, one card,
// #1331). Turing's one-card fit was 0.135 (RTX 2080 Ti, DECISIONS 53 0.099) before the RTX 2070
// SUPER came. The RTX 2080 Ti's and RTX 3060's two boards of one chip are one card each. The
// rounds are the registry's after #156 (Gemma 4 assistants and DFlash drafters attached q8): their
// q8 drafters' block passes are compute-bound enough that eta fell from 0.54 (Ada, BF16 drafters)
// to 0.15.
struct SmallTEta {
    std::string_view generation;
    double eta;
    std::int32_t cards; // lab cards the row rests on (two or more)
};

inline constexpr SmallTEta kSmallTEta[] = {
    {"ada", 0.160, 3},
    {"gb20x", 0.157, 2},
    {"ga10x", 0.258, 2},
    {"turing", 0.162, 2},
};

// A kernel's launch time inside a graph replay (t0: ninferno::launch_node_seconds, the one launch
// constant) and the DRAM rate a decode kernel's bytes reach
// (eta_dram), by generation: a kernel of B bytes takes B / (eta_dram x BW) + t0 (the Ada census,
// Qwen3.5-9B Q4_K_M plain decode on the RTX 4090, 4070 Ti and 4060 Ti, every kernel within 2 %:
// t0 as launch_node_seconds("ada") without PDL, eta_dram 0.946). A round pays
// t0 for each kernel its graphs launch (Measurement::graph_kernels, counted from the captured
// graphs), a plain step for each of its own: R(k) adds them, in bytes at eta_dram x BW (the
// bytes term's convention; kappa converts operations at the full BW, ~5 % apart, immaterial here).
// Kernel nodes only (a memset or copy node is not counted), and kernels launched outside the graphs
// (a plain multi-step's token feed between replays) are not counted. Ampere and Turing have no row:
// their graph gaps were measured (RTX 2080 Ti 0.38 us a kernel, RTX 3060 ~0) but no intercept was
// fitted (when they were measured each had one lab card; a generation constant rests on two).
// gb20x has none either: PDL chains its launches (t0 about 0.5 us), but no intercept was fitted
// there, and its two lab cards' counted spec-tunes (RTX 5070 Ti, 5090) cannot tell 0.5 us from
// the Ada node (R within +-1.5 % either way, the verify routes dominating the residuals).
struct LaunchTime {
    std::string_view generation;
    double eta_dram;
};

inline constexpr LaunchTime kLaunchTime[] = {
    {"ada", 0.946},
};

// The kernels a round's graphs launch and a plain step's (0: not counted, no launch term).
struct RoundLaunches {
    double round = 0;
    double step  = 0;

    [[nodiscard]] bool known() const noexcept { return round > 0 && step > 0; }
};

struct VerifyLinears; // below: the analyzer's price of a verify's linears by its rows

// A card's rates as the round cost reads them.
struct CardRates {
    double dram_bytes_per_s = 0;
    double int8_ops_per_s   = 0; // the generation's int8 tensor rate x SMs x reference clock
    std::string generation;      // core/generation.h's row name
    double eta             = 0;  // kSmallTEta's, 0 when the generation has none
    std::int32_t eta_cards = 0;
    double launch_seconds  = 0; // launch_node_seconds's, 0 when the generation has none
    double eta_dram        = 0;
    // Whether its verify GEMMs run the tensor cores' mma.sync tiles (sm_75 on, not a board whose
    // mma.sync has no tensor cores: core/device_class.h mma_tensor), the tiles verify_tile_rows
    // counts. Volta's verify of 17-32 tokens takes the HMMA kernel and of 33 or more the tiled
    // route's 128-token blocks (volta_tiled_route), Pascal has no MMA: there a joint verify past
    // kPricedVerifyRows is not priced.
    bool mma_tiles = false;
    // The board the rates are of (the route analyzer's card: route_analyzer card_of): compute
    // capability, SMs and reference SM clock; 0 where unknown.
    int compute_capability = 0;
    std::int32_t sms       = 0;
    double clock_hz        = 0;
    double l2_bytes        = 0; // its L2 cache, which a dispatch rule may read; 0 where unknown
    // The activations of the run priced (GpuKey::activations), which decide a wide verify's routes.
    ActivationMode activations = kDefaultActivationMode;
    // The target's linears priced by the route analyzer at each verify width on this card, for
    // the model priced (VerifyLinears); null: the tiles' price (verify_tile_rows).
    std::shared_ptr<const VerifyLinears> verify;

    // A kernel launch's time as the bytes it would read in it (round cost's unit); 0 when unknown.
    [[nodiscard]] double launch_bytes() const noexcept {
        return launch_seconds * eta_dram * dram_bytes_per_s;
    }

    // DRAM bytes per operation at small T; 0 when unknown.
    [[nodiscard]] double kappa() const noexcept {
        return eta > 0 && int8_ops_per_s > 0 ? dram_bytes_per_s / (eta * int8_ops_per_s) : 0;
    }

    [[nodiscard]] bool known() const noexcept { return kappa() > 0; }
};

// From a compute capability (89: Ada), SMs, reference SM clock and nominal DRAM rate; not known()
// when any is 0 or the generation has no kSmallTEta row. `mma_slow`: a board whose mma.sync has no
// tensor cores (no mma_tiles, and not known(): its generation's eta was fitted on tensor cores).
[[nodiscard]] CardRates card_rates(int compute_capability, int sms, int sm_clock_khz,
                                   double dram_gbps, bool mma_slow = false);
// The rates a GpuKey carries (product::choice_card_of's facts).
[[nodiscard]] CardRates card_rates(const GpuKey& gpu);
// A board by its PCI product id (a pair's lab_board): the PCI-ID table's row
// (core/machine_facts.h). Not known() when the table has no row for it.
[[nodiscard]] CardRates card_rates_of_board(std::uint32_t pci_device_id);

// R(k) above for configuration `config` on a card of `kappa`, the draft head read over the rows
// `head_rows` names for its mode (the full head where none, or where the head's facts list no head
// linear to scale); nullopt when the facts have no drafter of its mode, or the configuration
// drafts nothing.
// With `launches` known and `launch_bytes` > 0 (CardRates::launch_bytes), the round's kernel
// launches and the plain step's are added (each launch_bytes).
// `streams` requests decode together (#303): their round verifies streams x (k + 1) rows in one
// pass and drafts streams x the drafter's rows at once, against a plain step of streams rows; the
// launches are one round's either way.
[[nodiscard]] std::optional<double> round_cost(const RoundFacts& facts, const SpecConfig& config,
                                               double kappa, const ProposalRows& head_rows = {},
                                               double launch_bytes           = 0,
                                               const RoundLaunches& launches = {},
                                               std::int32_t streams          = 1);

// The plain decode step of `streams` requests decoded together, in bytes-equivalent (the
// denominator of a joint round at `streams`); its ratio to one request's is the step's price at
// load. With the card's `generation` (CardRates::generation), from two streams on, the weights'
// bytes at the share of the DRAM rate that many rows reach on the plain decode law's routes
// (product/choice kRowsEta, the law choice::speed_of prices plain decode by) where that is dearer
// than the facts' pass of those rows (DECISIONS 118, #1471: one share at every row count put a
// step of two requests 1.03-1.05 one-request steps where the stands measure 1.05-1.12, the
// joint verify's R_1 / R_C at two streams 3-11 % low on every card); without one, the facts'
// pass of those rows (one share at any rows, as round_cost).
[[nodiscard]] double plain_step_cost(const RoundFacts& facts, double kappa, std::int32_t streams,
                                     std::string_view generation = {});

// The verify rows within which the round cost was measured against the cards (DECISIONS 53, and
// kSmallTEta's fit): one MMA token tile (kVerifyTokenTile). Within them a pass's operations are
// counted by its rows; a joint verify of more rows is priced at its tiles' rows
// (verify_tile_rows, joint_round_cost).
inline constexpr std::int32_t kPricedVerifyRows = 8;

// The stream counts a joint verify is priced at, C = 2..kPricedStreams (Profile::joint_scale,
// plain_step_scale, facts_load): those whose plain step (one row a stream) lies within the
// measured rows, kPricedVerifyRows itself.
inline constexpr std::int32_t kPricedStreams = kPricedVerifyRows;

// The token width of one tensor-core tile of the verify kernels: mma.sync's n of 8 (m16n8k16 for
// the register MMA's BF16, m16n8k32 for the int8 tiles; ops/common/mma.cuh). A call's token tiles
// compute all their columns, a padded token's included.
inline constexpr std::int32_t kVerifyTokenTile = 8;

// The widest token column of the verify kernels' tiles that the price counts: the register MMA's
// eight 8-token tiles (generic_schedules.h, n_tiles 1, 2, 4, 8). A joint verify of more rows is
// not priced.
inline constexpr std::int32_t kVerifyColumnRows = 64;

// The part of the rest of the small-T row price, what the linears' own slope does not hold, that a
// row past kPricedVerifyRows takes: the attention, the recurrent layers, the norms and the sampling
// of a row. The whole rest is the fit's, of rounds of one stream before the attention of a round's
// streams became one launch (#1642). The kernels of a row by nsys take 0.2 to 0.3 of it in Gemma 4
// 12B (five cards) and 0.3 to 0.6 in Qwen3.8 27B, whose recurrent layers are among them. Over 420
// rounds a start times itself (two to eight streams at depths 2 to 5, Gemma on eight cards and Qwen
// on the RTX 3090, 4090 and 5090, int8 and BF16 activations, 2026-12-23) the price is 7.9 % off
// with none of it, 8.1 with a fifth, 8.3 with a quarter and 10.0 with half, and the depth it ranks
// first is slower than the fastest by 0.27, 0.23, 0.23 and 0.34 % on the mean: of the shares that
// rank best, the one the kernels' times allow.
inline constexpr double kRowRestShare = 0.2;

// The target's linears of one verify of T rows as the route analyzer prices them on a card (#1526):
// seconds[T - 1] for T = 1..kVerifyColumnRows, the cheapest priced route of each dense linear (the
// head among them) times its count. The product builds it from the model's linear shapes and the
// board (product::verify_linears_of); the spec reads it where a joint verify passes
// kPricedVerifyRows (verify_dense_cost). The card steps where its routes change (the one 8-token
// tile and R8 / MMQ up to 8 rows, two tiles or MMQ at 9-16, MMQ and the register MMA's columns
// from 17) and is nearly flat between: the RTX 5090, gemma-4-12B Q4_K_M, the analyzer +1.62 ms at
// T 9 and +0.98 at 17, the served rounds +1.2..1.5 and +1.1..1.3, flat and +0.1 ms a row inside.
struct VerifyLinears {
    std::vector<double> seconds;
    // The same on the routes the dispatch takes at every T, launched from a round's graph: up to
    // kPricedVerifyRows `seconds` are those of the rounds the facts were fitted on, which ran
    // before the ring tile. What a verify's further columns cost is read here
    // (verify_columns_cost), so a launch more past some width (a quantizer's) costs a graph's node.
    std::vector<double> dispatched;
    double dram_bytes_per_s = 0; // the card's: the seconds in the price's bytes
    double rest_share       = kRowRestShare;

    // Whether it prices a verify of `rows` rows and the 1 and kPricedVerifyRows rows the price
    // is anchored on.
    [[nodiscard]] bool covers(std::int32_t rows) const noexcept {
        return dram_bytes_per_s > 0 && rows >= 1 && rows <= std::int32_t(seconds.size()) &&
               std::int32_t(seconds.size()) >= kPricedVerifyRows && seconds[0] > 0 &&
               seconds[kPricedVerifyRows - 1] > 0 && seconds[rows - 1] > 0;
    }
};

// The dense operations of a joint verify of `rows` rows past kPricedVerifyRows on `verify`'s card,
// in the price's bytes (#1526): the small-T price of kPricedVerifyRows rows (what the facts' fit
// counts there), the analyzer's step of the linears from kPricedVerifyRows rows to `rows` (their
// seconds at the card's DRAM rate), and each row past kPricedVerifyRows at
// VerifyLinears::rest_share of what the small-T row price has beside the linears' own slope
// over 1..kPricedVerifyRows. `verify` covers `rows` (VerifyLinears::covers).
[[nodiscard]] double verify_dense_cost(const PassFacts& p, std::int32_t rows, double kappa,
                                       const VerifyLinears& verify) noexcept;

// What a verify of `from` columns takes more with `to`, its dense operations on `verify`'s card in
// the price's bytes: the linears' step between the two widths on the dispatch's routes, and each
// further column at VerifyLinears::rest_share of the small-T row price's rest, as a row past
// kPricedVerifyRows. Side drafts are priced so (joint_round_cost): the rows of a chain within
// kPricedVerifyRows cost what the facts' rounds did before the ring tile, and on the tile two more
// columns beside six are free (RTX 5070 Ti, Gemma 4 12B Q4_K_M at five drafts: 12.010 and 12.015
// ms a round, where the rows' price says +7 %). `verify` covers both widths.
[[nodiscard]] double verify_columns_cost(const PassFacts& p, std::int32_t from, std::int32_t to,
                                         double kappa, const VerifyLinears& verify) noexcept;

// The time (ns) of one call of a dense linear on `card`'s board and at its activations: a matrix of
// `group` at `tokens` columns; 0 where its board or the call has no price. The engine registers the
// price of the route its dispatch takes, by the route analyzer (spec/analyzer_price.h
// register_analyzer_linear_price); unset, no curve is built.
// `rest_share`: the curves' VerifyLinears::rest_share. `dispatched`: the same call as a round of
// today runs it (VerifyLinears::dispatched), `price` itself where unset.
using LinearPriceNs =
    std::function<double(const CardRates& card, const LinearGroup& group, std::int32_t tokens)>;
void set_linear_price(LinearPriceNs price, double rest_share = kRowRestShare,
                      LinearPriceNs dispatched = {});
// The target pass's verify curve on `card` (#1526): every dense linear of the facts (the head
// with them, the routed experts apart) at the registered price times its count, for T = 1..
// kVerifyColumnRows, the same facts the round's price reads. Null where no price is registered,
// the board or the linears are unknown, or a linear has no price at 1 or kPricedVerifyRows
// columns; a wider T one has none at is left 0 (not covered: the tiles' price there). Cached by
// board and linears until another price is registered.
[[nodiscard]] std::shared_ptr<const VerifyLinears> verify_linears(const PassFacts& target,
                                                                  const CardRates& card);

// The rows a joint verify of `rows` rows computes, by its tiles (DECISIONS 81), on a card whose
// verify GEMMs run mma.sync's tiles (CardRates::mma_tiles). Within kPricedVerifyRows the rows
// themselves (the measured range, where kSmallTEta counts them). Past them every route the
// selector takes computes whole 8-token tiles (kVerifyTokenTile): at 9..16 tokens the route tables
// or the register MMA's rules (heuristic_rmma: two 8-token tiles in one column, the DFlash
// drafter's 16-row block's tile, inside the fit; mmq_verify_rule for the codebook formats); from
// 17 tokens the route tables and the cost model (cost_route), whose picks in the selector goldens
// are the register MMA's columns of 8 to 32 tokens and ggml's MMQ (a column of a multiple of 8
// tokens); Q4_K's 128x32 tile only from kRmmaMidMinTokens (33). The price takes the whole 8-token
// tiles that cover the rows (ceil(rows / 8) x kVerifyTokenTile: 16, 24, 32, ... 64), the rows every
// route computes. Past kVerifyColumnRows: 0 (not priced).
// #1315 (03.12): the power of two of tiles it took before (20 rows priced as 32) put a joint
// verify's price 27 % over the measured one: RTX 5090, Gemma 4 31B UD-Q4_K_XL with its assistant
// at mtp:4, R_1 / R_4 0.579 priced against 0.791 measured (one server, C1 and C4, short chats; its
// one-stream round / plain step 1.204 priced, 1.21 measured); RTX 5070 Ti, Qwen3.5-9B Q4_K_M MTP,
// 0.604 against 0.713. Whole 8-token tiles price them 0.676 and 0.699.
// Its limits, from the goldens (RTX 4090, Q4_K 6144x5120): the price reads each weight once, but a
// call of several token columns reads it once a column. Small linears (n up to about 2048 rows:
// K/V, gates) take the register MMA's one 8-token tile at 17..96 tokens, ceil(T / 8) columns;
// under A16 the large linears take 16-token columns from 24 tokens (rmma.m1.n2: two columns at
// T = 32, three at 48). There the bytes are priced low (one read for several): from 17 rows
// (C x (k + 1) >= 17: mtp:3 from 5 streams, mtp:4 from 4) that side is not counted; the measured
// joint verifies above still cost less than the whole tiles price them.
[[nodiscard]] std::int32_t verify_tile_rows(std::int32_t rows) noexcept;

// round_cost with the target's verify pass of streams x (k + 1) rows priced at verify_tile_rows
// (its operations at the tiles' rows, its bytes once); the drafter's passes and the plain step as
// round_cost prices them. Equal to round_cost where the verify is within kPricedVerifyRows rows;
// nullopt past them on a card without mma.sync tiles (`mma_tiles` false: CardRates::mma_tiles), or
// past kVerifyColumnRows. load_gain and the joint verify's price (Profile::joint_scale) take both
// R_1 and R_C from it, so their ratio is over one pricing. With `generation`, its plain step of
// two streams or more is plain_step_cost's at that generation. `sides`: every stream verifies that
// many more columns beside its chain (side drafts, SpeculativeOptions::side_draft_tokens), at
// verify_columns_cost where `verify` covers them; its drafter's passes are the chain's. nullopt
// with `sides` for a MoE: a further column decodes experts of its own, and the facts price their
// bytes and not that decode nor the kernels a wider call takes. Gemma 4 26B-A4B's fifth column took
// 19 % of a round on an RTX 3090 and its seventh 7 on an RTX 5090, where its bytes say 4.7 and 3.4.
[[nodiscard]] std::optional<double>
joint_round_cost(const RoundFacts& facts, const SpecConfig& config, double kappa,
                 const ProposalRows& head_rows = {}, double launch_bytes = 0,
                 const RoundLaunches& launches = {}, std::int32_t streams = 1,
                 bool mma_tiles = false, std::string_view generation = {},
                 const VerifyLinears* verify = nullptr, std::int32_t sides = 0);

// A drafter's gain over plain decode at `streams` streams, from its one-request gain (#303): the
// tokens a round yields are the pair's at any load, so the gain scales by the one-stream round's
// price over the joint one's, speedup x R_1(k) / R_C(k) (joint_round_cost); one stream's is
// `speedup` itself. At two or more streams, nullopt where a joint verify exceeds kPricedVerifyRows
// on a card without mma.sync tiles (`mma_tiles` false) or kVerifyColumnRows on one with them, or
// either round is not priced. A DFlash drafter is priced at C >= 2 on a card with mma.sync tiles
// (without them a pass past its own block stays refused, as the verify's), at the width the
// engine drafts there: k + 1 columns a stream, its whole block only for one (round_price,
// dflash_draft_width), bytes once and operations by rows (DECISIONS 107, #1337: until then it was
// refused for DECISIONS 54's k-independent excess, and the class table or plain decode stood).
// An MoE's experts are read as different streams route them, apart (moe_read_fraction),
// and their operations counted by rows (the expert kernels' tiles are not the verify's). The KV
// and attention bytes and each stream's recurrent state, which grow with C in both, are left out
// as in R_1 (the GDN state is ~3 % of an MoE step; at long context the gain is priced low); so are
// the requests' turnover between steps, which a load cell's tok/s holds.
// `generation`: the plain step's rows share (plain_step_cost).
[[nodiscard]] std::optional<double>
load_gain(const RoundFacts& facts, const SpecConfig& config, double kappa, double speedup,
          std::int32_t streams, const ProposalRows& head_rows = {}, double launch_bytes = 0,
          const RoundLaunches& launches = {}, bool mma_tiles = false,
          std::string_view generation = {}, const VerifyLinears* verify = nullptr);

} // namespace ninferno::spec
