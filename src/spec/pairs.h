#pragma once

// Speculation measured per pair: a target's weights and the drafter that drafts for them, as the
// lab's spec-tune measured them on one card. A profile (spec/profile.h) is built from a pair's
// measurements for the card a model runs on; nothing is estimated from the card's rates and no
// other model's profile stands in.
//
// What carries from the lab card to another (measured on four cards, four families):
//   - tokens per round (E): the pair's own, on any card (within 2.6 %);
//   - a round's price in plain decode steps (R): computed for the card from the pair's facts
//     (spec/round_cost.h: the bytes each pass reads, the card's memory and tensor rates) while a
//     round verifies at most kPortableDepth drafts of one request, on every card whose rates are
//     known, the lab card itself included, never below what the lab card measured over its own
//     facts unless those rounds are a stale engine's (round_cost_estimate, DECISIONS 118: then they
//     are the law's exam, not its price); deeper drafts are measured only, on the lab card itself,
//     and rounds of several requests are priced by the joint verify (price_load). A pair
//     without facts, or a card whose rates are unknown, takes its own measurement, or the median
//     R of the lab cards of its generation that measured the target, else of every lab card that
//     did, said as a transfer (profile_for_target).
//
// A target nobody measured takes its group's choice (profile_for_group): the pairs of the same
// engine and drafter kind, of the same bit class (below 4 bits drafts pay less), measured on two
// lab cards or more, the depth that is best on average over them, no deeper than kPortableDepth,
// one request at a time.

#include "spec/profile.h"
#include "spec/round_cost.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::spec {

// The deepest draft whose round price carries between GPU generations (one request).
inline constexpr std::int32_t kPortableDepth = 7;

struct MeasuredPair {
    // The target's weights: the SHA-256 of its weight files, sorted and comma-joined (the
    // checkpoint's or GGUF's own files, as the hub lists them), so a new commit that changes no
    // weight keeps the pair.
    std::string target;
    std::string target_repo; // org/name@commit: for people and for the download
    std::string engine;      // qwen3_5 | gemma4 | dense | nemotron_h
    double target_bits = 0;  // bits per weight of the target's weights (its quantization)
    // The lab card's architecture generation (DeviceClass's arch key: "sm89", "sm120").
    std::string generation;
    // The lab's spec-tune of the pair, as it wrote it: its key (engine version), drafters (kind,
    // mode, name, repo@commit of a separate one), measurements (one request at a time) and, from
    // spec-tune --load on that card, its load bounds.
    Profile tune;
    // The drafters measured, by kind: a separate drafter's repo@revision ("" or absent: one built
    // into the target, or not recorded). A target carrying another drafter of a kind is not
    // measured for it (pair_choice).
    std::map<std::string, std::string> drafters;
    // The weights' facts a round's cost is computed from (spec/round_cost.h; absent: none recorded,
    // the measured ratios stand) and the lab board's PCI product id ("lab_board": "0x2782"; 0:
    // not recorded), whose rates price the lab's own rounds by those facts.
    std::optional<RoundFacts> round_facts;
    std::uint32_t lab_board = 0;
};

[[nodiscard]] nlohmann::json pair_json(const MeasuredPair& pair);
// Throws std::runtime_error naming what is missing or malformed.
[[nodiscard]] MeasuredPair parse_pair(const nlohmann::json& doc);

// The identity of a set of weight files: their SHA-256 digests (lowercase hex), sorted and
// comma-joined, as MeasuredPair::target holds it; "" (unknown) for no files, or when a digest is
// missing (a file kept in git, not LFS).
[[nodiscard]] std::string weights_identity(std::vector<std::string> sha256s);
// A converted target's weights: its provenance's "base" input files (artifact/source_identity.h).
// nullopt for an artifact converted before the converter recorded its inputs.
[[nodiscard]] std::optional<std::string> artifact_weights(const std::filesystem::path& artifact);
// The same from an artifact's provenance already read.
[[nodiscard]] std::optional<std::string> provenance_weights(const nlohmann::json& provenance);

// Whether the pair was measured by this build's speculation engine (its tune's key names
// kSpecEngineVersion): a bump of the version invalidates every earlier measurement.
[[nodiscard]] bool pair_current(const MeasuredPair& pair);

// The generation key of a device (its chain's architecture, "sm89"); "" when the chain names none.
[[nodiscard]] std::string gpu_generation(const GpuKey& gpu);

// The portable profile of one measurement: select() over its configurations of at most
// kPortableDepth drafts (and the serving Engine's support, when given), one request speculating
// and two or more decoding plainly. A pair another engine version measured gives plain decode,
// disabled with the reason.
[[nodiscard]] Profile profile_for_pair(const MeasuredPair& pair, const SelectOptions& options = {});

// Whether a tune's rounds are a stale engine's (DECISIONS 118, #1471): the kernels a round's graphs
// launched (Measurement::graph_kernels over its rounds, pooled over the sections) fall somewhere as
// the depth grows within one drafter mode and head. The engine's rounds grow with the depth (each
// draft adds its pass's kernels: the 05.12 tunes 377 / 403 / 428 / 452 at mtp:2..5+head on the
// RTX 2080 Ti); the engine of 30.10 verified up to 4 rows by another route, ~100 more kernels a
// round (mtp:3+head 518 against 413 at mtp:4+head), and its measured rounds carry that route. A
// tune that counted no kernels is not known to be stale. Its rounds are the facts' exam, never
// their price (round_cost_estimate).
[[nodiscard]] bool stale_rounds(const Profile& tune);

// How far a lab card's measured round may sit above its facts before the estimate is raised to it
// (round_cost_estimate; the two Ada cards agree within 1.5 % on the 9B MTP pair).
inline constexpr double kRoundCostAgreement = 0.05;
// What scales a pair's rounds, by configuration label (a configuration without one is left out).
struct RoundCostRatios {
    std::map<std::string, double> ratio; // by configuration label
    bool known = false;
};

// A round's cost on a card from the pair's facts (round_cost on card_rates), by configuration
// label, for the measured configurations of at most kPortableDepth drafts: R(k) in plain decode
// steps, raised to the lab card's measured R(k) x R_facts(card) / R_facts(lab card) where the lab
// card measured rounds more than kRoundCostAgreement dearer than their facts (a cost the bytes do
// not show: Gemma 4's verify, Q8_0's; conservative, said in `note`), but never by a stale engine's
// rounds (their graph kernels falling with the depth, DECISIONS 118: the facts alone there, on the
// lab card itself too); with `own` (the card is the pair's lab board), the configurations past
// kPortableDepth at the lab card's own measurement. `known` false when the pair has no facts, the
// card's rates are unknown, or no configuration of at most kPortableDepth drafts is priced.
struct RoundCostEstimate {
    std::map<std::string, double> cost; // by configuration label, plain decode steps a round
    bool known = false;
    std::string note; // how it was priced, for the choice's source
};

// `head_rows`: the draft head rows the card's artifact reads (nullptr: the lab artifact's,
// pair.tune.proposal_rows for a "+head" configuration, the full head for any other: spec-tune
// drafts those with the full head).
[[nodiscard]] RoundCostEstimate round_cost_estimate(const MeasuredPair& pair, const GpuKey& gpu,
                                                    const ProposalRows* head_rows = nullptr,
                                                    bool own                      = false);

// What a round costs in a profile's measurements, by configuration label: per corpus section the
// seconds a round over plain decode's seconds a token, the mean over the sections both measured
// (plain decode steps a round). Of a profile priced by the facts (price_by_facts) it is their R(k);
// of a measured one, the measuring card's. The plan reports it (its speculation's "round_cost") so
// that a user's spec-tune can be held to it (tools/kit/validate.py).
[[nodiscard]] std::map<std::string, double> profile_round_costs(const Profile& profile);

// A load table from the depth in force at 2, 3, ... streams, as the Engine reads one (the last
// bound at or below a step's rows): a bound wherever the depth changes, up to the first 0 (a row
// turned plain does not resume). Depths 3, 3, 2, 0 give 2:3,4:2,5:0; 2, 2, 3, 2 give 2:2,4:3,5:2
// (a deeper depth may serve a higher count: a verify that fills its tiles there, DECISIONS 117).
[[nodiscard]] std::vector<LoadBound> banded_load(const std::vector<std::int32_t>& depths);

// The load table of a profile priced for another card, from its joint verify's price
// (Profile::joint_scale) and the gains of the choices the Engine runs (the served ones where the
// profile has them; not the fit fallback, whose own profile derives its own table): at each count
// C = 2, 3, ... streams on its own, the depth under which every such choice (running min(depth,
// its own)) gains, its one-request gain times R_1 / R_C above 1; among those the one whose sorted
// gains are greatest least first (leximin, the shallower on a full tie), plain decode where none
// serves them all, and from there on (banded_load writes it). Each count ranks every priced depth
// (DECISIONS 117), not only those at or below the count before's. An unpriced count runs plain
// decode, so the table ends at plain decode by kPricedStreams + 1 streams at the latest.
[[nodiscard]] std::vector<LoadBound> facts_load(const Profile& profile);

// The expert offload (EngineOptions::expert_offload, #1570): a round's routed experts that the
// Device cache does not hold are copied over PCIe first, at the link's rate, not read at DRAM's.
// A start prices that copy into every measured configuration of the profile and selects again,
// so the depth it drafts at is the one that pays where misses do.
struct OffloadPrice {
    double cache_fraction   = 0; // the Device cache's slots over the routed experts (0..1)
    double link_bytes_per_s = 0; // core::pcie_copy_bytes_per_s of the board's link
};

// The distinct routed experts one call of `pass` reads, over its experts_used: `rows` rows of each
// of `streams` requests. One request's rows share experts (consecutive tokens), requests nearly
// do not, and C requests decode fewer than C rows at a time on average: g(C^0.8 (1 + 0.6 (rows -
// 1))), g(n) = (1 - (1 - u)^n) / u, u = experts_used / experts. Qwen4-35B-A3B under the offload,
// RTX 5090, decode counters (#1584), 16.12: plain 1 / 1.84 / 3.16 / 4.33 at C = 1, 2, 4, 8; MTP
// d1 1.61 / 2.90 / 4.54 / 5.63; d3 2.41 / 4.12 / 6.13 / 6.92.
[[nodiscard]] double offload_call_spread(const PassFacts& pass, double rows,
                                         std::int32_t streams) noexcept;
// The share of a decode call's distinct routed experts the cache misses, at a cache holding
// `cache_fraction` of them and a call reading `spread` times experts_used:
// 0.36 (1 - c)^2.89 spread^0.52, at most 1. Fitted to the decode counters (#1584) of Qwen4-35B-A3B,
// UD-Q4_K_M and UD-IQ3_XXS, CLOCK admission, on RTX 5090, 4090, 5070 Ti, 4070 Ti SUPER, 3090,
// 3060 and Quadro GV100 (c 0.21 to 0.60; plain, MTP d1 and d3 at C = 1 to 8; 36 cells, rms 6.7 %,
// worst 13 %), 16.12.
[[nodiscard]] double offload_miss_share(double cache_fraction, double spread = 1) noexcept;
// The plain-step equivalents a round of `config` adds under `price` on `card` (0 for no offload):
// the target's verify of 1 + `drafted` rows (config.k where negative: the rows a round drafts on
// average, which an adaptive drafter keeps under k) and each drafter pass read
// offload_call_bytes of their experts over PCIe at the link's rate; over the plain step on `card`:
// its weights at the DRAM rate it reaches (eta_dram), its operations (kappa) and its
// `plain_kernels` launches (a plain measurement's graph kernels a step; RTX 5090, Qwen4: the bytes
// alone 1.3 ms of a 3.7 ms step). Plain decode's share is config {} (one row, no drafter).
[[nodiscard]] double offload_round_steps(const RoundFacts& facts, const SpecConfig& config,
                                         const CardRates& card, const OffloadPrice& price,
                                         double plain_kernels, double drafted = -1);
// Adds each measurement's misses (its rounds, or a plain decode's tokens, times
// offload_round_steps in its own plain-step seconds), prices them into the joint verify's scale
// at every stream count it holds (joint_scale, round_price_one: the load table facts_load derives)
// and selects again with `options`. A profile
// without a plain decode measurement, facts without routed experts or a price with no link are
// left as they are (false).
bool price_expert_offload(Profile& profile, const RoundFacts& facts, const CardRates& card,
                          const OffloadPrice& price, const SelectOptions& options = {});

// facts_load where the Engine runs `runs` for every request (no per-request choice: product
// served_load): every request decodes its answer (math, code and prose) at that one
// configuration, and its thinking section too where the server thinks (`thinking`, the server's
// flag). So the bound is judged on its gain over each of those groups the profile measured it on
// (measured_gain), not over the sections select picked it for, by the same leximin; a depth
// where any group's gain times R_1 / R_C is at most 1 is not run (that group's requests would
// decode slower than plainly). Measured (RTX 5090, Qwen3.6-35B-A3B UD-Q4_K_M 32K, forced depth,
// 04.12): dflash:7+head, picked for the thinking section (x2.38 against x1.96 at depth 3), gains
// no more than depth 3 at one request over the bench (655 against 663 tok/s), so a table judged
// on the thinking section alone ran depth 7 where depth 3 was 7-11 % faster (C2-C4).
// nullopt where the profile measured `runs` on none of those groups (the caller keeps
// facts_load's table).
[[nodiscard]] std::optional<std::vector<LoadBound>>
facts_load_one(const Profile& profile, const Choice& runs, bool thinking);

// The choices facts_load bounds: those the Engine runs (the served ones where the profile has
// them, else its own).
[[nodiscard]] ServedChoices engine_runs(const Profile& profile);

// Whether Profile::joint_scale prices two streams for every choice the Engine runs (engine_runs),
// each at some depth up to its own: false where one is not (a DFlash block at C >= 2, DECISIONS 54:
// facts_load's one bound would then serve none of them), the case a GPU class's measured table
// bounds instead (product price_or_measured, #1315, #1321).
[[nodiscard]] bool prices_two_streams(const Profile& profile);

// `profile` with the choices whose drafter `facts` do not hold switched off (an unreadable
// sidecar: not served, product served_of), as price_load prices it.
[[nodiscard]] Profile runnable_of(const Profile& profile, const RoundFacts& facts);

// The one load table every speculation profile runs under (#1315): the joint verify of `facts` (the
// artifact's own, spec/artifact_round_facts.h, or a measured pair's) priced on `card`'s rates at
// C = 2..kPricedStreams streams (Profile::joint_scale, plain_step_scale; the launch counts where
// `profile`'s measurements hold them), and facts_load over it. load_basis "facts". `rows`: the
// artifact's proposal head rows on this card (an empty set: it has none, the full head; nullptr:
// no artifact, the tune's own rows for a "+head" configuration). Without `card`'s rates nothing is
// priced and the table is plain decode from two streams (facts_load of no price).
void price_load(Profile& profile, const RoundFacts& facts, const CardRates& card,
                const ProposalRows* rows);

// The exam of price_load against the lab's measured tables (#1315): every published profile with a
// load table (spec-tune --load on its GPU class), the table priced for that class's lab board from
// the round facts of a registry pair of its weights and drafter, beside it. `skipped` says why a
// table was not priced (no lab board of its class, no pair with facts).
struct LoadExamRow {
    std::string target_repo, gpu, config, skipped;
    double target_bits = 0;
    double gain        = 0; // the default's one-request gain
    std::vector<LoadBound> measured, priced;
};
class Registry;
[[nodiscard]] std::vector<LoadExamRow> load_exam(const Registry& registry);

// The profile of a target from its pairs measured on the lab's cards (the same target and
// drafters), the same whatever the order of `measured` (records ordered by GPU class id, then
// content):
//   1. With `gpu`, the card prices its rounds by the facts (round_cost_estimate) where they are
//      known, a lab card its own record's too (its tokens a round, its rounds by the facts as that
//      estimate raises them, past kPortableDepth its own measured ones: DECISIONS 118); `note`
//      says so.
//   2. Two or more lab cards of the card's generation (the card itself among them or not): their
//      median round cost per configuration, on the record that measured the most configurations
//      (the card's own among equals, else the first by GPU class id; tokens a round are the pair's
//      on any card); where they chose alike (each default's configuration) and the median keeps
//      that choice, every measured depth and their load bounds when equal (else one request at a
//      time), else the portable depths. `note`: "rounds: the median of N lab cards of
//      <generation>".
//   3. One lab card of the generation: its measurement, the portable depths.
//   4. None, and no facts: the median round cost per configuration of every lab card that
//      measured the target (on the record that measured the most configurations), the portable
//      depths; `note`: "transferred: median of N lab cards of other generations (no facts for
//      <generation>)" (or "no round facts for this target", "no card rates").
// Pairs another engine version measured are left out; none left: plain decode, disabled with the
// reason.
[[nodiscard]] Profile profile_for_target(const std::vector<const MeasuredPair*>& measured,
                                         std::string_view generation,
                                         const SelectOptions& options = {},
                                         const GpuKey* gpu = nullptr, std::string* note = nullptr);

// The group of a target nobody measured: the current pairs (pair_current) of `engine` drafting with
// `kind` (a drafter of that kind, not only of its mode), each target once per card, of the target's
// bit class (below 4 bits, or 4 and above) when any is, else of the other. Its choice is a lab
// constant: empty unless the group's pairs were measured on two cards or more.
[[nodiscard]] std::vector<const MeasuredPair*> pair_group(const std::vector<MeasuredPair>& pairs,
                                                          std::string_view engine,
                                                          std::string_view kind,
                                                          double target_bits);

// The choice for a target nobody measured, from its group: per default (overall, thinking,
// non-thinking) the configuration of that kind up to kPortableDepth, measured on two cards or
// more, whose gain at a fine-tune's acceptance (each pair's drafted tokens accepted at
// kFineTuneAcceptance of its measured rate) is highest on average over the pairs that measured it;
// that gain its tok_s, its floor the highest any of them measured. Plain decode only where no
// configuration gains kPreliminaryGain so (DECISIONS 49). One request speculates (load:
// plain from two rows).
// nullopt for an empty group. With `support`, only the depths the serving Engine runs.
[[nodiscard]] std::optional<Profile> profile_for_group(const std::vector<const MeasuredPair*>& group,
                                                       std::string_view kind,
                                                       const EngineSupport* support = nullptr);

// A target's bits per weight by its quantization label (quant_label_bits): enough to tell the bit
// classes apart. 16 for "" (a checkpoint's own weights) and a label that names none.
[[nodiscard]] double label_bits(std::string_view label);
// A drafter kind's speculation mode ("mtp", "gemma4_assistant", "nemotron_h_mtp" MTP; "dflash",
// "dflash2"); nullopt for a kind no pair drafts with.
[[nodiscard]] std::optional<Mode> drafter_kind_mode(std::string_view kind);
// A converted target's quantization label (its provenance's "quant"; "" for a checkpoint).
[[nodiscard]] std::string artifact_quant(const std::filesystem::path& artifact);

// What the lab's pairs give a target carrying drafters of `kinds` (the kinds attached or built in):
// its own measurements over those drafters (profile_for_target) with basis "measured"; else, for a
// target of `repo` (org/name@commit, the repository revision its quantization was listed at), the
// measurements of the sibling quantization of that revision nearest in bits per weight within its
// bit class (DECISIONS 48) with basis "preliminary", else of the same repository's quantizations
// measured at another commit (its last measured one: the repository is the model, a commit its
// files, DECISIONS 118; no sibling without a commit); else the best of its groups' choices (one
// per kind, the fastest overall, at a fine-tune's acceptance: another model) with basis
// "preliminary"; else nullopt. `source` names where it came from (and,
// with `gpu`, how its rounds were priced on that card: profile_for_target). `step` says which of
// the three answered: the target's own weights, a sibling quantization of its revision (the same
// weights quantized otherwise), or a group of other models.
enum class PairStep { Own, Sibling, Group };
struct PairChoice {
    Profile profile;
    std::string basis;
    std::string source;
    PairStep step = PairStep::Own;
    // The round facts of the record the profile came from (its own pair's; the nearest sibling's or
    // group member's by bits): what a plan prices the load table with before the artifact exists
    // (spec::price_load; a start reads the artifact's own, spec/artifact_round_facts.h).
    std::optional<RoundFacts> facts;
};

[[nodiscard]] std::optional<PairChoice> pair_choice(const std::vector<MeasuredPair>& pairs,
                                                    std::string_view target,
                                                    std::string_view engine,
                                                    const std::vector<std::string>& kinds,
                                                    double target_bits, std::string_view generation,
                                                    const SelectOptions& options = {},
                                                    const std::map<std::string, std::string>&
                                                        attached          = {},
                                                    std::string_view repo = {},
                                                    const GpuKey* gpu     = nullptr);

// A fine-tune's drafts may be accepted less than its base model's: WaveCut's uncensored Qwen3.8-27B
// fine-tune took 2.90 tokens a round with the base's DFlash2 drafter against the base's 4.5-4.6,
// 0.535 of the drafts past the first. A group's choice must still pay at that acceptance.
// A group's choice is a lab constant for targets nobody measured once it rests on this many
// physical cards (card_of: chip, SM count, reference clock, memory bus and rate, memory size; two
// board names of one chip are one card). Chosen, not fitted: two is the least that tells a card's
// own trait from the group's. A group resting on fewer cards gives no choice.
inline constexpr std::size_t kGroupCards = 2;
inline constexpr double kFineTuneAcceptance = 0.535;
inline constexpr double kPreliminaryGain    = 1.05;

} // namespace ninferno::spec
