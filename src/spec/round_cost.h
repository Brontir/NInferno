#pragma once

// What a decode step takes on a card, from facts: the weights each of its passes reads (the
// model's) and the board's rates (the chip's). Measured is only what no fact tells, the tokens a
// round yields (E(k), the pair's acceptance: the lab's registry): a configuration decodes
// E(k) / t(round) tokens a second where plain decode does 1 / t(plain step).
//
//     t = sum over the step's passes [ L + X ] + M + b N
//         + (a S + e Q + r Z) / (SMs x reference clock)
//
//   L   the pass's dense matrices (layers and output head) over its rows, each at the route
//       analyzer's price of the kernel the dispatch launches for it (spec/analyzer_price.h);
//   X   the routed experts its rows read (moe_read_fraction), priced as the matrix of them all over
//       the rows of the tiles they run (moe_expert_tiles). A model's shared expert runs beside
//       them: L + X counts the two at the time of the longer (joint_seconds);
//   N   the passes' matrices, each an empty node of a captured graph long (the architecture's,
//       core/launch_facts.h): about one small kernel runs beside each (a norm, a gate, a state's
//       step, a merge), and it waits for its launch and the memory rather than for its work;
//   S   every pass's weights times its rows: the work beside the matrices (attention, norms,
//       sampling);
//   Q   the routed experts' part of it: a grouped kernel reads an expert's weights once, which is
//       X, and multiplies them by each row that routes to it, eight at most to a tile;
//   M   the requests' recurrent states over the DRAM rate, 128 elements a column: read once by a
//       plain step, three times moved by a round, whose fold reads and writes them again with the
//       drafts accepted. It goes by the requests and not by the rows: at eight requests of
//       Qwen3.8 27B under `exact` 5.4 ms of a round, one draft or three (#2338);
//   Z   the recurrent layers' columns times the rows: their states step row by row.
//
// Plain decode of C requests is the target over C rows. A round of k drafts is the target over
// C (k + 1) rows (up to ops::kPrunedHeadColumns of them with the narrower copy of a BF16 output
// head in the head's place, where the start has memory for one: ninferno/ops/pruned_head_rule.h)
// (and the columns beside the chains, side drafts), the drafter, k passes of C rows (MTP drafts
// token by token) or one (DFlash drafts a block at once: the whole block for one request, k + 1
// columns each from two on, dflash_draft_width), and the output head it reads, over C rows a pass
// or the C k drafted rows once.
//
// Four constants for every card, model and drafter: no table by generation, format or model. b is
// read off profiles of plain steps (tests/fixtures/round_cost/beside.json), a, e and r are fitted
// on steps. A term for the host's part of a step gained nothing. The law before (DECISIONS 53, 118)
// counted a pass's bytes and its operations at one efficiency a generation, and corrected it by the
// kernels a round launched, by what the lab card had measured over its own facts and by the tiles
// of widths past eight rows; the drafters in Q4 and the ring tile left each of those behind
// (DECISIONS 193).

#include "core/format_facts.h"
#include "ninferno/ops/pruned_head_rule.h"
#include "ninferno/types.h"
#include "spec/config.h"
#include "spec/moe_spread.h"
#include "spec/proposal_rows.h"

#include <algorithm>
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

// A matrix's part in a layer of routed experts: the router that names them, or the expert every row
// takes beside them (Qwen3.5 MoE, Qwen4, Nemotron 3), which runs at the same time as they do on a
// stream of its own (ops/moe/moe.cpp). None: any other matrix, the routed experts included
// (LinearGroup::expert).
enum class MoePart { None, Router, Shared };

// The two matrices of a hyper-connection mix (Qwen4), which the engine multiplies in kernels of the
// mix (ops/qwen4_hc) and not as calls of their own.
enum class MixPart { None, Down, Up };

// Linears a pass computes alike: `count` matrices of n output rows over k input columns in one
// published format (tools/spec/round_facts.py: "gguf:Q4_K", "bf16", "nvfp4", "mxfp4", "fp8",
// "u4_g32_zp_fp16", a four-bit integer weight as the converter keeps it, "conv:q8" or "conv:q4_g64"
// where it re-encodes a drafter's projections), the output head's apart, a routed expert bank's
// with its experts counted.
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
    MoePart moe = MoePart::None;
    MixPart mix = MixPart::None;
    // The gates and ups of its layers, which one kernel multiplies together.
    bool halves = false;

    friend bool operator==(const LinearGroup&, const LinearGroup&) = default;
};

// The format a linear group names: a GGUF type ("gguf:Q4_K") is ggml's, its Q8_0 ours of 32-value
// groups, a 16- or 32-bit float one BF16 (the selector reads them alike), the converter's own
// ("conv:q4_g64", "conv:q8") the engine's of those groups, any other by its own name; nullopt for a
// name this build does not know.
[[nodiscard]] std::optional<QType> format_of_facts(std::string_view format);

// The layers a looped model's pass runs more than once (Inkling 2's core).
struct LayerLoop {
    std::int64_t first = 0, end = 0;
    std::int32_t passes = 1;

    [[nodiscard]] std::int32_t runs(std::int64_t layer) const noexcept {
        return layer >= first && layer < end ? std::max(1, passes) : 1;
    }
};

// One pass's weights: its dense part (read once whatever the rows) and its routed experts. A looped
// layer's dense weights and matrices count once a run of it.
struct PassFacts {
    double bytes              = 0; // dense weights' bytes (layers, output head), as stored
    double params             = 0; // their parameters
    double expert_bytes       = 0; // routed experts' bytes (0: dense)
    double expert_params      = 0;
    std::int32_t experts      = 0;    // routed experts per layer (0: dense)
    std::int32_t experts_used = 0;    // experts a token routes to
    // The columns of its recurrent layers (gated delta net, Mamba2), summed over them: the input
    // columns of each one's output projection.
    double recurrent = 0;
    std::vector<LinearGroup> linears; // its linears (empty: facts written before they were listed)
    // The runs of the layers with experts over those layers, 1 without a loop. The experts' bytes
    // and parameters here are the stored ones, by which a cache holds its share of them.
    double expert_runs = 1;

    friend bool operator==(const PassFacts&, const PassFacts&) = default;
};

// A drafter's pass, one per draft over the draft's row (MTP) or one a round over the anchor and the
// k drafts (DFlash); and the target's output head as the drafter runs it, apart: per draft over the
// pass's rows (the target's own MTP layers), or once a round over the k drafted rows only (DFlash:
// the target's output head scores the drafted positions, not the block's,
// models/speculation/dflash.cpp). A proposal head reads its rows' share of it (ProposalRows; the
// head's rows are its head linear's n).
struct DraftFacts {
    PassFacts pass;
    // The rows a request's pass runs over where they are not the round's k + 1: one a draft for
    // MTP; a block drafter's whole block for a request alone, in the families that draft it whole
    // then (EngineSupport::dflash_block_width); 0: none, k + 1 always.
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
    // The target's output head alone (its pass holds it too), which a drafter without one reads
    // (facts_beside). Known of facts read off a file; the registry's records do not write it.
    std::optional<PassFacts> head;
    // EngineSupport::head_keeps of the target's family: known as `head` is. Nought for greedy
    // chats.
    double head_keeps = 0;

    friend bool operator==(const RoundFacts&, const RoundFacts&) = default;
};

// The round facts of a target of `own` weights with the drafters `other` holds and it does not (a
// drafter kept beside the target, or one a planned file is yet to be given): theirs as `other` has
// them, the output head they read `own`'s.
[[nodiscard]] RoundFacts facts_beside(RoundFacts own, const RoundFacts& other);

[[nodiscard]] nlohmann::json round_facts_json(const RoundFacts& facts);
// Throws std::runtime_error naming what is malformed. A drafter of a mode this build does not know
// is left out (a later registry's facts read by an earlier build).
[[nodiscard]] RoundFacts parse_round_facts(const nlohmann::json& doc);

// The share of a pass's routed-expert bytes `rows` rows of one request read: k/E for one row, more
// for several as they route apart (moe_call_spread, spec/moe_spread.h).
[[nodiscard]] double moe_read_fraction(const PassFacts& pass, std::int32_t rows) noexcept;
// The same over `streams` requests of `rows` rows each, decoded together (#303): the rows of one
// request route alike, different requests' less so.
[[nodiscard]] double moe_read_fraction(const PassFacts& pass, double rows,
                                       std::int32_t streams) noexcept;

// Two chains of kernels that begin together on two streams and are waited for together, seconds:
// `one` and `other` alone, `one_work` and `other_work` of them what their kernels take past their
// launches, at the rates of the whole card. Launches overlap, and so does what fills a part of the
// card; the work of both does not. So the two take the longer chain, or the work of both where that
// is more.
[[nodiscard]] double joint_seconds(double one, double one_work, double other,
                                   double other_work) noexcept;

// The law's constants. b is the profiles' (the median of their boards and models). The others are
// fitted on the steps of tests/fixtures/round_cost/ and of the registry's tunes since 2026-12-24,
// on what tells the configurations of one model on one board apart (how far the price of a board's
// matrices is off as a whole is the analyzer's to mend, not theirs): tests/test_spec_step_exam.cpp
// --fit prints the fit, its errors and each board's at the fit without it, and holds these to it.
inline constexpr double kLaunches     = 3.8;    // b: empty graph nodes a matrix
inline constexpr double kRowWork      = 4.1e-4; // a: SM clocks a weight and row
inline constexpr double kExpertRow    = 0.0137; // e: SM clocks a routed weight and row
inline constexpr double kRecurrentRow = 32;     // r: SM clocks a recurrent column and row

// The share of a head's rows that its bound keeps of a step of `streams` requests with `rows` rows
// together: 1 - exp(-keeps C sqrt(T / C)). Requests read other tokens, the rows of one much the
// same. Counted in sampled chats of Gemma 4 12B and 26B (DECISIONS 506).
[[nodiscard]] double head_kept_share(double keeps, std::int32_t streams,
                                     std::int32_t rows) noexcept;

// The elements of a recurrent layer's state a column: a head's 128 x 128 over its 128 columns.
inline constexpr double kStateRow = 128;

// The bytes of NVFP4 experts an SM takes in a reference clock on Gemma 4 26B's kernel for 2 to 16
// rows, which widens them to FP32 and multiplies without tensor cores (ops/gemma4_moe,
// kSmallTMax). It is 1.35 TB/s on an RTX 5090, three quarters of what its memory gives, and no less
// than the memory on an RTX 4090 (DECISIONS 525).
inline constexpr double kGemma4SmallBytes = 3.3;

// A recurrent layer's control is two matrices of a row a head. Up to this many rows, and not in the
// exact mode, one kernel takes both with the norm before them and the gates behind
// (ops::kSegmentedFusedControlMaxTokens): one of the small kernels beside the matrices, whose time
// the 2 b of the two hold (4.0 us on an RTX 4090, 4.1 priced). Wider they are matrices of their
// own.
inline constexpr std::int32_t kControlRows = 32;

// The widest step priced, in rows: the widest token column the matrices' price covers (the
// register MMA's eight 8-token tiles, the ring tile's 64 columns).
inline constexpr std::int32_t kMostPricedRows = 64;

// The stream counts a joint round is priced at, C = 2..kPricedStreams (Profile::joint_scale,
// plain_step_scale, facts_load).
inline constexpr std::int32_t kPricedStreams = 8;

// A card's rates as the price reads them.
struct CardRates {
    std::uint32_t pci_device_id = 0; // its board's row of the PCI-ID table, 0: none
    int compute_capability      = 0; // 89: Ada
    std::int32_t sms            = 0;
    double clock_hz             = 0; // its reference SM clock
    double dram_bytes_per_s     = 0; // its nominal DRAM rate
    double l2_bytes             = 0; // its L2 cache, which a dispatch rule may read; 0: unknown
    // The activations of the run priced (GpuKey::activations), which decide a wide verify's routes.
    ActivationMode activations = kDefaultActivationMode;
    // The modes whose steps multiply the whole output head, for want of memory for its bound
    // (GpuKey::whole_heads).
    ModeSet whole_heads{};

    [[nodiscard]] bool known() const noexcept {
        return compute_capability > 0 && sms > 0 && clock_hz > 0 && dram_bytes_per_s > 0;
    }
};

// From a compute capability (89: Ada), SMs, reference SM clock and nominal DRAM rate; not known()
// when any is 0, nor for a board whose mma.sync has no tensor cores (`mma_slow`, the GTX 16 boards
// beside Turing's: no kernel's price there is its own).
[[nodiscard]] CardRates card_rates(int compute_capability, int sms, int sm_clock_khz,
                                   double dram_gbps, bool mma_slow = false);
// The rates a GpuKey carries (product::choice_card_of's facts).
[[nodiscard]] CardRates card_rates(const GpuKey& gpu);
// A board by its PCI product id (a pair's lab_board): the PCI-ID table's row
// (core/machine_facts.h). Not known() when the table has no row for it.
[[nodiscard]] CardRates card_rates_of_board(std::uint32_t pci_device_id);

// The time (ns) of one call of a dense matrix on `card`'s board at its activations: a matrix of
// `group` over `rows` rows, as a round's graph launches it; 0 where its board or the call has no
// price. The engine registers the route analyzer's (spec/analyzer_price.h); without one no step is
// priced.
using LinearPriceNs =
    std::function<double(const CardRates& card, const LinearGroup& group, std::int32_t rows)>;
void set_linear_price(LinearPriceNs price);

// What a step takes before the law's constants: its matrices and routed experts in seconds, the
// rest as the counts they multiply.
struct StepTerms {
    double matrices      = 0; // L + X
    double experts       = 0; // X alone
    double beside        = 0; // what running the shared expert beside them saved, off L + X
    double launches      = 0; // N x an empty graph node
    double row_work      = 0; // S / (SMs x clock)
    double expert_row    = 0; // Q / (SMs x clock)
    double recurrent_row = 0; // Z / (SMs x clock)
    double states        = 0; // M

    [[nodiscard]] double seconds() const noexcept {
        return matrices + states + kLaunches * launches + kRowWork * row_work +
               kExpertRow * expert_row + kRecurrentRow * recurrent_row;
    }
};

// The price of one model's steps on one card: `facts` as they stand, the matrices of each pass
// asked once a width (and once a process: the prices of a board's matrices are kept).
class StepPrices {
public:
    StepPrices(const RoundFacts& facts, const CardRates& card);
    ~StepPrices();
    StepPrices(StepPrices&&) noexcept;
    StepPrices& operator=(StepPrices&&) noexcept;

    // Whether it prices a plain step: the card's rates are known and its price covers the target's
    // matrices.
    [[nodiscard]] bool known() const;
    // The activation mode its steps are priced in (the card's).
    [[nodiscard]] ActivationMode activations() const;
    // The target's matrices over `rows` rows, seconds; nullopt where one has no price.
    [[nodiscard]] std::optional<double> matrices(std::int32_t rows) const;
    // A step of `streams` requests decoded together: a plain one for a configuration that drafts
    // nothing, else a round, the drafter's output head read over the rows `head_rows` names for its
    // mode (the full head where none, or where its facts list no head matrix to scale); `sides`
    // columns more beside every chain (side drafts, SpeculativeOptions::side_draft_tokens). nullopt
    // where the facts have no drafter of its mode, or its verify takes more than kMostPricedRows
    // rows.
    [[nodiscard]] std::optional<StepTerms> terms(const SpecConfig& config,
                                                 const ProposalRows& head_rows = {},
                                                 std::int32_t streams          = 1,
                                                 std::int32_t sides            = 0) const;
    // A plain step, seconds.
    [[nodiscard]] std::optional<double> plain(std::int32_t streams = 1) const;
    // A round, seconds; nullopt for a configuration that drafts nothing.
    [[nodiscard]] std::optional<double> round(const SpecConfig& config,
                                              const ProposalRows& head_rows = {},
                                              std::int32_t streams          = 1,
                                              std::int32_t sides            = 0) const;
    // A round over a plain step at `streams` requests: R_C(k).
    [[nodiscard]] std::optional<double> round_cost(const SpecConfig& config,
                                                   const ProposalRows& head_rows = {},
                                                   std::int32_t streams          = 1,
                                                   std::int32_t sides            = 0) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninferno::spec
