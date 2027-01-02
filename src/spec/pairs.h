#pragma once

// Speculation measured per pair: a target's weights and the drafter that drafts for them, as the
// lab's spec-tune measured them on one card. A profile (spec/profile.h) is built from a pair's
// measurements for the card a model runs on; nothing is estimated from the card's rates and no
// other model's profile stands in.
//
// What carries from the lab card to another (measured on four cards, four families):
//   - tokens per round (E): the pair's own, on any card (within 2.6 %), so every card's records of
//     a target are one measurement of them;
//   - the seconds of a round, of one request or of several: priced for the card and the weights
//     that run (spec/round_cost.h StepPrices), the lab card itself included: what its rounds took
//     is the law's exam, not its price. A pair without facts, or a card whose rates or matrices
//     have no price, takes the median round of the lab cards that measured the target, in plain
//     steps, said as such (profile_for_target).
//
// A target nobody measured takes its group's choice (profile_for_group): the pairs of the same
// engine and drafter kind, of the same bit class (below 4 bits drafts pay less), measured on two
// lab cards or more, the depth that is best on average over them.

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

// The deepest draft whose measured round carries from one card to another (one request), where
// nothing prices it.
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
    // By kind, a drafter this record answers for though it was measured with the one above: the
    // measured one trained further, of the same shape, whose own measurement the registry does not
    // hold yet (repo@revision, DECISIONS 305). Its rounds cost the same; how much of it is accepted
    // is the measured one's.
    std::map<std::string, std::string> answers_for;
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
// kSpecEngineVersion). A record of any other version answers nothing.
[[nodiscard]] bool pair_current(const MeasuredPair& pair);

// The model a repository holds, by its name: lower case, without the owner, a quantizer's prefix
// ("Qwen_Qwen3.8-27B") and the words that say how the weights are stored ("GGUF", "NVFP4", "MTP",
// "Q4_K_M"). Two quantizers' repositories of one model name the same; a fine-tune names its own.
[[nodiscard]] std::string repo_model(std::string_view repo);

// The generation key of a device (its chain's architecture, "sm89"); "" when the chain names none.
[[nodiscard]] std::string gpu_generation(const GpuKey& gpu);

// The portable profile of one measurement: select() over its configurations of at most
// kPortableDepth drafts (and the serving Engine's support, when given), one request speculating
// and two or more decoding plainly. A pair another engine version measured gives plain decode,
// disabled with the reason.
[[nodiscard]] Profile profile_for_pair(const MeasuredPair& pair, const SelectOptions& options = {});

// What a round costs in a profile's measurements, by configuration label: per corpus section the
// seconds a round over plain decode's seconds a token, the mean over the sections both measured
// (plain decode steps a round). Of a priced profile it is the price's R(k); of a measured one, the
// measuring card's. Of the chain's round alone, without the columns a server fills beside it
// (Profile::draft_columns), as spec-tune times it: the plan reports it (its speculation's
// "round_cost") so that a user's spec-tune can be held to it (tools/kit/validate.py).
[[nodiscard]] std::map<std::string, double> profile_round_costs(const Profile& profile);

// A load table from the depth in force at 2, 3, ... streams, as the Engine reads one (the last
// bound at or below a step's rows): a bound wherever the depth changes, up to the first 0 (a row
// turned plain does not resume). Depths 3, 3, 2, 0 give 2:3,4:2,5:0; 2, 2, 3, 2 give 2:2,4:3,5:2
// (a deeper depth may serve a higher count: a verify that fills its tiles there, DECISIONS 117).
[[nodiscard]] std::vector<LoadBound> banded_load(const std::vector<std::int32_t>& depths);

// By how much a depth's gain must lead before a load table leaves the depth of the count before.
// Two depths' prices at one count err by 5 to 7 points against each other where the deeper one
// opens another tile (RTX 3090, Qwen3.8-27B UD-IQ3_XXS behind DFlash2, 15 columns against 20: 17 %
// by the price, 11 % measured), so a lead of half a percent says nothing, and every further depth
// costs a start its graphs. Of 1, 2 and 3 % the least regret on the stands' sweeps (DECISIONS 188).
inline constexpr double kDepthTie = 1.01;

// The load table of a profile priced for another card, from its joint verify's price
// (Profile::joint_scale) and the gains of the choices the Engine runs (the served ones where the
// profile has them; not the fit fallback, whose own profile derives its own table): at each count
// C = 2, 3, ... streams on its own, the depth under which every such choice (running min(depth,
// its own)) gains, its one-request gain times R_1 / R_C above 1; among those the one whose sorted
// gains are greatest least first (leximin, the shallower on a full tie; the depth of the count
// before within kDepthTie of it), plain decode where none serves them all, and from there on
// (banded_load writes it). Where the profile says the requests asked for (Profile::load_asked) the
// drafts go on past counts that lose, to the end that serves the server's loads best, by the
// weights and the limit of spec/server_loads.h. Each count ranks every priced depth
// (DECISIONS 117), not only those at or below the count before's. An unpriced count runs plain
// decode, so the table ends at plain decode by kPricedStreams + 1 streams at the latest.
[[nodiscard]] std::vector<LoadBound> facts_load(const Profile& profile);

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

// What each configuration's one-request gain is multiplied by where a depth is chosen for all the
// loads of the server (SelectOptions::load_mean; load_asked: at the load asked for alone): its gain
// over them by load_weight (DECISIONS 352), each load at the depth the load table of a start with
// it runs there, over its one-request gain. A deeper verify's misses grow slower with the requests
// than a plain step's (they overlap), so a depth that is behind at one request can lead at eight. A
// depth that is slower at the load asked for by over kAskedLoadLoss than another of its drafter's
// is out: kOut. One factor common to the others raises them until the first is at its one-request
// gain at least: a depth that wins at one request and loses from two on is the table's to drop
// there (2:0), not a reason to run one request plain (RTX 4090 and 5070 Ti, Qwen4: -11 and -12 %).
// Raised each by itself they all came out at their one-request gains, and eight requests ran the
// depth of one (DECISIONS 355).
void weigh_loads(SelectOptions& options, const Profile& profile, std::int32_t streams,
                 bool thinking);

// select() for a server of `streams` requests: one depth serves every load of the start, so each is
// weighed over all of them (weigh_loads), once the profile holds the price of several requests'
// rounds (joint_scale). Up to one: select() as it is.
void select_over_loads(Profile& profile, SelectOptions options, std::int32_t streams);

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

// The one load table every speculation profile runs under (#1315): the joint rounds of `facts` (the
// artifact's own, spec/artifact_round_facts.h, or a measured pair's) priced on `card` at
// C = 2..kPricedStreams streams (Profile::joint_scale, plain_step_scale), and facts_load over it.
// load_basis "facts". `rows`: the artifact's proposal head rows on this card (an empty set: it has
// none, the full head; nullptr: no artifact, the tune's own rows for a "+head" configuration).
// Where no step is priced the table is plain decode from two streams (facts_load of no price).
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
// drafters), the same whatever the order of `measured`: the tokens a round of every record pooled,
//   1. at the steps this card takes (`gpu`), priced from the facts of the weights that run
//      (SelectOptions::facts, else the pairs' own), every measured depth and the load table of the
//      joint rounds with them;
//   2. where nothing prices a step here, at the median round of the lab's cards in plain steps, of
//      at most kPortableDepth drafts, two requests or more decoding plainly.
// `note` says which. Pairs another engine version measured are left out; none left: plain decode,
// disabled with the reason.
[[nodiscard]] Profile profile_for_target(const std::vector<const MeasuredPair*>& measured,
                                         const SelectOptions& options = {},
                                         const GpuKey* gpu = nullptr, std::string* note = nullptr);

// A choice for targets nobody measured rests on this many physical cards (card_of: chip, SM count,
// reference clock, memory bus and rate, memory size; two board names of one chip are one card)
// where its rounds took what those cards measured. Chosen, not fitted: two is the least that tells
// a card's own trait from the group's. Where the rounds are priced for the card asked, a record
// holds what its drafter yields alone, which is no card's, and one is enough (DECISIONS 220).
inline constexpr std::size_t kGroupCards = 2;

// The group of a target nobody measured: the pairs of `engine` drafting with `kind` (a drafter of
// that kind, not only of its mode), each target once per card: those that drafted with the very
// `drafter` attached (its repository; "": none named), of the target's bit class (below 4 bits, or
// 4 and above), measured today, before others. Empty unless `least_cards` cards measured them.
[[nodiscard]] std::vector<const MeasuredPair*> pair_group(const std::vector<MeasuredPair>& pairs,
                                                          std::string_view engine,
                                                          std::string_view kind, double target_bits,
                                                          std::string_view drafter = {},
                                                          std::size_t least_cards  = kGroupCards);

// The choice for a target nobody measured, from its group: per default (overall, thinking,
// non-thinking) the configuration of that kind, measured on kGroupCards cards (one with `prices`),
// whose gain at a
// fine-tune's acceptance (each pair's drafted tokens accepted at kFineTuneAcceptance of its
// measured rate) is highest on average over the pairs that measured it; that gain its tok_s, its
// floor the highest any of them measured. Plain decode only where no configuration gains
// kPreliminaryGain so (DECISIONS 49). One request speculates (load: plain from two rows). nullopt
// for an empty group. With `support`, only the depths the serving Engine runs. `prices`: the steps
// of the target asked on the card asked, which every member's rounds are taken at, its proposal
// head read as `head_rows` says; without them each member's rounds are its own card's, of at most
// kPortableDepth drafts. `thinking`: the part of the start's chats that is thinking.
[[nodiscard]] std::optional<Profile>
profile_for_group(const std::vector<const MeasuredPair*>& group, std::string_view kind,
                  const EngineSupport* support = nullptr, const StepPrices* prices = nullptr,
                  const ProposalRows* head_rows = nullptr, double thinking = kCorpusThinking);

// A target's bits per weight by its quantization label (quant_label_bits): enough to tell the bit
// classes apart. 16 for "" (a checkpoint's own weights) and a label that names none.
[[nodiscard]] double label_bits(std::string_view label);
// A drafter kind's speculation mode ("mtp", "gemma4_assistant", "nemotron_h_mtp" MTP; "dflash",
// "dflash2"); nullopt for a kind no pair drafts with.
[[nodiscard]] std::optional<Mode> drafter_kind_mode(std::string_view kind);
// A converted target's quantization label (its provenance's "quant"; "" for a checkpoint).
[[nodiscard]] std::string artifact_quant(const std::filesystem::path& artifact);

// What the lab's pairs give a target carrying drafters of `kinds` (the kinds attached or built in):
//   1. its own measurements over those drafters (profile_for_target), basis "measured";
//   2. those of the quantization of the same model nearest in bits per weight, whoever stored it
//      (repo_model of `repo`, org/name@commit), basis "preliminary";
//   3. the best of its groups' choices (one per kind, the fastest overall, at a fine-tune's
//      acceptance: another model), basis "preliminary";
// else nullopt. `source` names where it came from (and, with `gpu`, how its rounds were priced on
// that card: profile_for_target). `step` says which of the three answered.
enum class PairStep { Own, Sibling, Group };
struct PairChoice {
    Profile profile;
    std::string basis;
    std::string source;
    PairStep step = PairStep::Own;
    // The round facts its rounds are priced by: the asking file's own (SelectOptions::facts) with
    // the drafters of the record the profile came from beside them, else that record's (its own
    // pair's; the nearest sibling's or group member's by bits). A plan prices the load table with
    // them before the artifact exists (spec::price_load; a start reads the artifact's own,
    // spec/artifact_round_facts.h).
    std::optional<RoundFacts> facts;
};

[[nodiscard]] std::optional<PairChoice>
pair_choice(const std::vector<MeasuredPair>& pairs, std::string_view target,
            std::string_view engine, const std::vector<std::string>& kinds, double target_bits,
            const SelectOptions& options                       = {},
            const std::map<std::string, std::string>& attached = {}, std::string_view repo = {},
            const GpuKey* gpu = nullptr);

// A fine-tune's drafts may be accepted less than its base model's, and a group's choice must still
// pay at that acceptance. Against the base model's record (DECISIONS 220): five fine-tunes 0.95 to
// 1.03, Google's Gemma 4 12B QAT 0.81 to 0.90, a distillation into Qwen3.5 9B 0.67 to 0.76.
inline constexpr double kFineTuneAcceptance = 0.65;
inline constexpr double kPreliminaryGain    = 1.05;

} // namespace ninferno::spec
