#pragma once

// Speculation profiles: what spec-tune measured for one (target artifact, drafters, GPU, engine
// version) and which configuration it chose, written as <artifact>.spec_profile.json next to the
// artifact and read by the engines at start. The tune measures the corpus (spec/corpus.h) in its
// sections (math, code, prose, thinking): the sections only make up the mix every choice is
// judged on; no section gets a configuration of its own, since a server does not know what a
// request holds.
//
// Selection rules (select()):
//   overall        the configuration with the lowest total seconds-per-token summed over every
//                  section (each weighted by its share of the mix: section_weight), measured on
//                  all of them and no slower
//                  than plain decode on any of them; plain decode unless it beats plain by at
//                  least min_gain
//   non_thinking   the same over the math, code and prose sections
//   thinking       the same over the thinking section (thinking is the request's own flag)
//   a drafter      accepted when one of its configurations beats plain decode by min_gain over
//                  the whole mix; otherwise rejected (a wrong or useless drafter), and none of its
//                  configurations is chosen
// Every choice carries its watchdog floor: the tokens per round at which its rounds cost as
// much as plain decode of what they emit (seconds per round / plain seconds per token).

#include "ninferno/types.h"
#include "spec/chain_cuts.h"
#include "spec/config.h"
#include "spec/engine_support.h"
#include "spec/proposal_rows.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::spec {

struct RoundFacts; // spec/round_cost.h

// Bumped whenever a change of the engine or of the corpus moves speculation speed or acceptance
// enough to invalidate earlier profiles (verify routes, drafter kernels, round structure, what is
// asked). 2: a tune's rounds hold the drafter's drafts alone, no copies from the context
// (DECISIONS 173), and drafters are stored in Q4. 3: the corpus asks what people ask; its code
// had been eight textbook functions, where a round of eleven DFlash drafts yielded nine tokens
// and yields four on a request for a class with its tests (DECISIONS 220). A record of another
// version answers nothing: the registry's are all of this one (tests/test_spec.cpp).
inline constexpr const char* kSpecEngineVersion = "ninferno-spec-3";

// A corpus section's share of the mix every choice is judged on: the lab's benchmark tasks
// (examples/cli/messages, the text ones that decode an answer, each one request of its section,
// their answers of a few hundred tokens alike). Code (Python, CUDA, TypeScript, a code review,
// CSV/JSONL/SQL output) 7, math (three long derivations, a Jacobian counterexample) 4, prose
// (stories, translations, chat) 8, thinking (a logic grid) 1; the needle-in-a-haystack tasks
// answer in one line and are left out. Equal weights overstated a mixed workload's speed 1.2-1.5
// times: prose gains least and our tasks are mostly prose (DECISIONS 50). 0 for another name. The
// thinking section's weight is that of its task there only where nothing says how much of a chat is
// thinking (kCorpusThinking, a tune's own choices); a start weighs it at `thinking`, the part of
// its chats' tokens (Profile::thinking_share), and the others keep their proportions. Never quite
// 0: a choice for thinking requests alone weighs that section alone.
inline constexpr double kCorpusThinking = 0.05;
[[nodiscard]] double section_weight(std::string_view family, double thinking = kCorpusThinking);

struct Measurement {
    SpecConfig config;
    std::string family; // the corpus section measured (part of the mix, never a choice of its own)
    std::int64_t prompts  = 0;
    std::int64_t tokens   = 0; // decoded tokens (the timed part)
    double seconds        = 0; // decode wall time
    std::int64_t rounds   = 0;
    std::int64_t drafted  = 0;
    std::int64_t accepted = 0;
    // Greedy parity with plain decode over the same prompts: tokens compared and the identical
    // prefix before the first difference (summed over prompts).
    std::int64_t compared = 0, identical = 0;
    // The kernels its decode launched through the captured graphs (core/decode_graph.h
    // graph_kernels_launched; 0: not recorded) and the launches they belong to (graph_rounds: its
    // rounds and the fallback steps that replay the round's graph; a plain decode's steps): a
    // round's (or a plain step's) kernels, each paying the generation's launch time
    // (spec/round_cost.h). Requests whose watchdog tripped, that decoded plain steps or ran rounds
    // without their graph are left out of both.
    std::int64_t graph_kernels = 0;
    std::int64_t graph_rounds  = 0;

    [[nodiscard]] double tok_s() const noexcept { return seconds > 0 ? tokens / seconds : 0.0; }
    [[nodiscard]] double tokens_per_round() const noexcept {
        return rounds > 0 ? double(accepted + rounds) / double(rounds) : 1.0;
    }
    [[nodiscard]] double acceptance() const noexcept {
        return drafted > 0 ? double(accepted) / double(drafted) : 0.0;
    }
};

struct Choice {
    SpecConfig config;
    std::string drafter; // the drafter (by its declared name) the configuration runs
    double tok_s            = 0;
    double plain_tok_s      = 0;
    double tokens_per_round = 1;
    double acceptance       = 0;
    double floor_tokens_per_round = 0; // watchdog floor (0: plain decode)

    [[nodiscard]] double speedup() const noexcept {
        return plain_tok_s > 0 ? tok_s / plain_tok_s : 1.0;
    }
};

// How many columns of its block a DFlash drafter computes in a round (the Engine's
// DFlashDraftWidth): Default leaves it to the Engine (the whole block for a launch of one row,
// the anchor and the drafts from two rows on), Block every column the drafter was trained on,
// Drafts the anchor and the round's drafts only. Only a DFlash round has a width.
enum class DraftWidth : std::uint8_t { Default, Block, Drafts };
// "block" and "drafts" ("" for Default).
[[nodiscard]] std::string_view draft_width_name(DraftWidth width) noexcept;
// The inverse for "block" and "drafts"; nullopt otherwise.
[[nodiscard]] std::optional<DraftWidth> draft_width_from(std::string_view name) noexcept;

// A bound on speculation under decode load, measured by spec-tune --load: a decode step of at
// least `lanes` rows verifies at most `depth` drafts per row, and at depth 0 its rows decode
// plainly (the Engine's SpeculativeOptions::load). A DFlash round whose launch has at least
// `lanes` rows (the rows its graphs were captured for, not the rows a step happens to run) drafts
// at `width`; a bound of depth 0 has none. A profile lists them by ascending lanes; a step of
// fewer rows than the first entry is not bounded, so one request runs as the profile's choices
// say.
struct LoadBound {
    std::int32_t lanes = 0;
    std::int32_t depth = 0;
    DraftWidth width   = DraftWidth::Default;

    friend bool operator==(const LoadBound&, const LoadBound&) = default;
};

// "2:7,3:3,5:0" (lanes:depth, lanes ascending from 2: one request is never bounded), a DFlash
// bound's width after a second colon ("2:3:drafts,4:3:block"); "" or "none": no bound. No nonzero
// depth may follow a bound of 0 (a row turned plain cannot resume), and a bound of 0 has no width.
// Throws on malformed text.
[[nodiscard]] std::vector<LoadBound> parse_load(std::string_view text);
// The inverse of parse_load ("none" when empty).
[[nodiscard]] std::string load_label(const std::vector<LoadBound>& load);

// One concurrency spec-tune --load measured: the bound it chose (0: plain decode) and, for a
// DFlash drafter measured at both, the draft width.
struct LoadChoice {
    std::int32_t concurrency = 0;
    std::int32_t depth       = 0;
    DraftWidth width         = DraftWidth::Default;
};
// The table for choices measured at ascending concurrencies: the bound chosen at C applies from
// the lanes after the previous measured concurrency (the first from 2), so a step never runs
// deeper than measured for its load. An entry equal to the one before (depth and width) is
// dropped, and so are leading entries at `window` with no width (the engine's deepest depth: no
// bound); once a concurrency decodes plainly every higher one does too (a later nonzero choice is
// dropped).
[[nodiscard]] std::vector<LoadBound> load_table(const std::vector<LoadChoice>& choices,
                                                std::int32_t window);

struct DrafterRecord {
    std::string name;        // the declared name (registry / bundle), e.g. assistant, dflash
    std::string kind;        // gemma4_assistant, dflash, dflash2, mtp, ngram
    std::string mode;        // the SpecConfig mode its configurations use
    std::string artifact;    // path (separate drafters)
    std::string artifact_id; // hex
    std::string repo;
    std::string status;      // accepted | rejected | untested
    std::string reason;
    double best_speedup = 0;
    double acceptance   = 0; // pooled over its measured configurations
};

struct ProfileKey {
    std::string artifact_id;
    std::string drafters; // sorted drafter artifact ids joined by ',' ("" when none)
    std::string gpu;      // the device's full class id (core/device_class.h: "gb202:170sm")
    std::string engine = kSpecEngineVersion;

    friend bool operator==(const ProfileKey&, const ProfileKey&) = default;
};

struct RuntimeDisable {
    std::string reason;
    std::string when;
};

// The choices a server makes: the same selection over the configurations the serving Engine runs
// (spec/engine_support.h), from the same measurements.
struct ServedChoices {
    Choice overall, thinking, non_thinking;
};

struct Profile {
    ProfileKey key;
    std::string artifact;
    // The draft head rows the tuned artifact's drafters read ("proposal_rows": {"mtp": 57344}, and
    // "proposal_q4" where they are ProposalRows::q4; spec::artifact_proposal_rows): what the
    // measured rounds paid for the head. Empty: the full
    // head (no proposal head; a tune before it was recorded, all of them before #170's default
    // proposal head).
    ProposalRows proposal_rows;
    std::string created;
    std::string settings; // engine settings the tune ran with (context, chunk, KV codec)
    // What its MTP drafter's chains give where they stop themselves, by section of the corpus: its
    // text at each floor ("chains"). Empty: no MTP drafter, or a tune before it was recorded.
    std::map<std::string, std::vector<ChainCut>> chains;
    double tune_seconds = 0;
    Choice overall, thinking, non_thinking;
    // Absent when the tune did not know the serving Engine, or it runs every chosen configuration.
    std::optional<ServedChoices> served;
    // The choices for GPUs nobody measured (the registry's "*" profile, tools/spec/registry_add.py
    // --fallback): per default, the shallowest configuration within
    // SelectOptions::portable_within of the best, over what the serving Engine runs when the tune
    // knew it. A deep draft's margin depends most on the GPU's cost of verifying it (a 16 GB card
    // with a 3-bit target lost 17% to MTP k3 with the RTX 5090's mtp:10); a shallow one nearly as
    // fast here is the safer guess there. Absent when select() was asked for none.
    std::optional<ServedChoices> portable;
    // The configuration to run instead when the chosen one's drafter does not fit the requested
    // context beside the model on the device (the Engine refuses the options with CapacityError):
    // a smaller drafter measured on the same profile (the MTP head beside a DFlash2 drafter on a
    // 16 GB card). Taken only for choices from a profile, never for an explicit --spec, and always
    // logged. Absent: the refusal stands.
    std::optional<Choice> fit_fallback;
    // The bounds on its choices' depths under decode load (spec-tune --load), for every choice.
    // Empty: unbounded.
    std::vector<LoadBound> load;
    // Its measurements' seconds count plain decode steps, not seconds: nothing priced a step on
    // this card, and the lab's cards measured the rounds (spec/pairs.h). Not written to a profile
    // file.
    bool in_plain_steps = false;
    // Where `load` comes from: "measured" (spec-tune --load at home: a named local tune's own
    // table), "facts" (spec::price_load: the joint verify priced on this card from round facts,
    // every other source) or "none" (set_unpriced_load: nothing to price it from); "" where unsaid.
    // Not written to a profile file.
    std::string load_basis;
    // The part of its chats' tokens that is thinking (SelectOptions::thinking_share), by which all
    // of the mix is weighed. Not written to a profile file.
    double thinking_share = kCorpusThinking;
    // Whether its rounds give their columns to the likeliest places of the draft tree
    // (EngineSupport::draft_columns, in a mode that has them): what a round takes and yields is
    // then that of the round a server runs (columns_served), in the measurements, the scales below
    // and all that is chosen by them. Not written to a profile file.
    bool draft_columns = false;
    // Whether the chains of a launch of one row stop themselves (EngineSupport::stops_chains): one
    // request's round, its tokens and its time, is then that of the chains at the floor this card
    // gives them, where the tune kept them (`chains`; columns_served). Not written to a profile
    // file.
    bool stops_chains = false;
    // What the requests decoded together do to a round's price (#303), by configuration label and
    // number of streams: R_1(k) / R_C(k), a round over a plain step at one request over the same at
    // C (spec::StepPrices::round_cost), for the depths 1..k of each choice, served, portable and
    // fit-fallback choice and of every measured configuration (a reselection picks among those),
    // where they are priced (C = 2..spec::kPricedStreams streams, a verify of up to
    // spec::kMostPricedRows rows). Not written to a profile file, so an empty table says only that
    // nobody priced it: the one-request gain then stands as a ceiling.
    std::map<std::string, std::map<std::int32_t, double>> joint_scale;
    // One request's round price at each configuration and depth joint_scale prices (R_1), by
    // label, in plain steps; with columns (draft_columns) the served round's over what they add to
    // the chain's tokens, so that it is a price of those. A depth the profile did not measure is
    // priced from a deeper one it did by the ratio of the two (priced_gain, #1486), and the
    // expert offload adds its misses (price_expert_offload). Not written to a profile file; empty
    // where nobody priced it.
    std::map<std::string, double> round_price_one;
    // What side drafts do to a round's price (SpeculativeOptions::side_draft_tokens), by
    // configuration label (MTP's) and number of streams, 1..kPricedStreams: entry m - 1 is the
    // round whose every row verifies m more columns over the round of the chains alone, for m from
    // 1 on as far as 15 drafts a row and the price go. Priced with joint_scale. Not
    // written to a profile file; empty where nobody priced it (no side drafts).
    std::map<std::string, std::map<std::int32_t, std::vector<double>>> side_price;
    // Under the expert offload, the round that verifies kCopyRoundDrafts copied drafts a row over
    // that of the chains alone, by configuration label and number of streams: a copied row's
    // experts are held less often than a side draft's (price_expert_offload). Empty elsewhere:
    // side_price has the round of as many columns. Not written to a profile file.
    std::map<std::string, std::map<std::int32_t, double>> copy_price;
    // The price of one draft more a row (Profile::side_price's peer for a longer chain): the round
    // of k + 1 drafts over the round of k, less one, by the label at k (MTP's) and number of
    // streams. Priced with joint_scale. Not written to a profile file; empty where nobody priced
    // it.
    std::map<std::string, std::map<std::int32_t, double>> next_draft;
    // What a round takes whose chain stopped itself (SpeculativeOptions::sure_chains), one request,
    // over the round of the whole chain, by its label (MTP's): entry [k - 1][m] is the round of k
    // drafts and m side drafts beside them, for k to kMostStoppedDrafts and k + m to 15. Priced
    // with joint_scale. Not written to a profile file; empty where nobody priced it.
    std::map<std::string, std::vector<std::vector<double>>> stopped_price;
    // Under the expert offload: what a start with the drafter serves over one without it, whose
    // cache holds more of the experts (price_expert_offload), over the loads the server runs and at
    // the one asked for alone; 0: not weighed. Where the first is below 1 or the second loses more
    // than kAskedLoadLoss the profile is plain (DECISIONS 352). Not written to a profile file.
    double drafter_start       = 0;
    double drafter_start_asked = 0;
    // The deepest a load bound may run at each count (empty: any): where the expert offload priced
    // the profile, the bounds it had without the offload (price_expert_offload). The misses add to
    // a deeper verify's round more than to a shallower one's, so no count drafts deeper with them;
    // without the cap a section's choice alone (the others turned plain) picked its own depth
    // (RTX 3090, Qwen4 Q4_K_M 4 GiB: 2:3 against 2:2 without offload, 5-7 % under it at C2-C8).
    // Not written to a profile file.
    std::vector<LoadBound> load_cap;
    // The requests the server is started for, where the load table is to weigh them (facts_load;
    // price_expert_offload sets it); 0: it ends at the first count that loses.
    std::int32_t load_asked = 0;
    // The requests over whose loads its depths were chosen (select_over_loads), for who chooses
    // among them again (product::subject_of_mode); 0: at one request. Not written to a profile
    // file.
    std::int32_t depth_loads = 0;
    // What the requests decoded together do to a plain decode step's price (#777), by number of
    // streams: the step of C streams over one stream's (spec::StepPrices::plain), at
    // C = 2..kPricedStreams, priced with joint_scale. The pool rule (product::pool_rule) weighs a
    // pool of fewer streams by it. Not written to a profile file; empty where nobody priced it.
    std::map<std::int32_t, double> plain_step_scale;
    // The longest prompt its choices speculate on (SpeculativeOptions::context_limit), measured
    // where rounds stop paying at long context. 0: every length.
    std::uint32_t context_limit = 0;
    std::vector<DrafterRecord> drafters;
    std::vector<Measurement> measurements;
    // Configurations left out: by the time budget, or refused by the Engine (with its message).
    std::vector<std::string> skipped;
    std::optional<RuntimeDisable> disabled;
};

// The modes a profile drafts with: its measurements', else (a published profile) its choices' and
// its fit fallback's.
[[nodiscard]] std::set<Mode> drafting_modes(const Profile& profile);

struct SelectOptions {
    double min_gain = 0.03;
    // What a kind of text (the thinking default, the answers') must gain where the overall default
    // drafts; unset: min_gain. That is the toll for holding a drafter, and a start that weighed it
    // whole has paid it: 0 under the expert offload (DECISIONS 355).
    std::optional<double> kind_gain;
    // The part of the start's tokens that is thinking (thinking_share.h; 0: its chats do not
    // think); unset: the profile's own (Profile::thinking_share).
    std::optional<double> thinking_share;
    // The model_type of the target's text component ("": not read), by which pair_choice knows how
    // much of its chats is thinking.
    std::string model_type;
    // Profile::portable: the shallowest configuration within this fraction of the best (0: none).
    double portable_within = 0.02;
    // The serving Engine's support for this model: when given and some choice needs a
    // configuration it cannot run, select() also fills Profile::served.
    std::optional<EngineSupport> served;
    // The draft head rows the target's artifact reads by mode (spec/proposal_rows.h), which its
    // rounds are priced at; absent: the lab artifact's (the pair's own).
    std::optional<ProposalRows> proposal_rows;
    // The round facts of the file that runs (artifact_round_facts, or a planned file's own
    // weights), which price its rounds with every pair's tokens a round (spec/pairs.h);
    // null: the pair's own, another file's or the lab's conversion.
    std::shared_ptr<const RoundFacts> facts;
    // By configuration label: what its speed is multiplied by where the candidates are weighed
    // (price_expert_offload, #1570): its gain over the loads of the server against the one at one
    // request. Under the offload a depth's gain can rise with the requests (the misses of C
    // requests overlap): judged at one request alone, a profile turned plain whose depth wins at
    // every C past 1, and plain at one request kept every C plain. A choice's speed stays its
    // one-request one. Empty: one request.
    std::map<std::string, double> load_mean;
    // The same at the load asked for alone. Of a drafter's depths whose costs over the loads are
    // within load_tie of the best, the one faster there is taken: what the price cannot tell apart
    // goes by the requests the server is started for (DECISIONS 355).
    std::map<std::string, double> load_asked;
    double load_tie = 1;
    // A default runs every section it covers, and one that loses to plain decode on any of them
    // is no candidate: here, a section may run at this fraction of plain decode's speed. 1 from
    // measurements; under the expert offload's price (an estimate of every round's misses) 0.90,
    // the price's own margin: on the RTX 3090 at a 6 GiB cache the
    // priced prose section (gain 1.21 measured without misses) vetoed mtp:2 for every answer,
    // which runs one request 22 % slower than master's mtp:2 (#1570).
    double section_floor = 1.0;
};

// Fills overall, non_thinking and thinking, and every drafter's status (drafters are
// matched to measurements by `mode`); with options.served, also Profile::served.
void select(Profile& profile, const SelectOptions& options = {});

[[nodiscard]] nlohmann::json to_json(const Profile& profile);
[[nodiscard]] Profile profile_from_json(const nlohmann::json& doc);

[[nodiscard]] std::filesystem::path default_profile_path(const std::filesystem::path& artifact);
// nullopt when absent or unreadable (the reason in *error).
[[nodiscard]] std::optional<Profile> read_profile(const std::filesystem::path& path,
                                                  std::string* error = nullptr);
// Atomic (temporary file and rename).
void write_profile(const std::filesystem::path& path, const Profile& profile);
// `doc` as write_profile writes a profile: a temporary file renamed over `path` (removed when the
// write or the rename fails); throws when either fails.
void write_json_file(const std::filesystem::path& path, const nlohmann::json& doc);
// Empty when the keys agree, else which field differs.
[[nodiscard]] std::string key_mismatch(const ProfileKey& recorded, const ProfileKey& expected);
[[nodiscard]] std::string drafter_key(std::vector<std::string> artifact_ids);

// The configuration for a request: the thinking or non-thinking default when the request says,
// else the overall default; plain decode when the profile was disabled at run time.
[[nodiscard]] const Choice& pick(const Profile& profile, std::optional<bool> thinking);

// What running each request at its own thinking flag's choice gains over running every request at
// the server's default (`thinking_default`'s choice), for the requests of the other flag: their
// cost at the default's configuration over their cost at their own, on the profile's measurements
// of their sections (the thinking section, or math, code and prose: as select groups them). 1
// when the two choices are one configuration, or the measurements do not price the default's on
// the other flag's sections. Measured (lab pairs, 25.10): with thinking on by default the requests
// without it lose at most 2 % (9B Q4 DFlash on Ada: dflash:15 for dflash:7); with it off, those
// with it lose 16 % there.
[[nodiscard]] double per_request_gain(const Profile& profile, bool thinking_default);

// The gain of `config` over plain decode on the profile's measurements of the sections a request
// of `thinking` runs (the thinking section, or math, code and prose; every section for nullopt, the
// overall default's: as select groups them), each weighted by its share of the mix: plain decode's
// cost over the configuration's, one request at a time, over the sections plain decode measured.
// nullopt when the configuration is not measured on one of them, or none is.
[[nodiscard]] std::optional<double> measured_gain(const Profile& profile, const SpecConfig& config,
                                                  std::optional<bool> thinking);

// `config` as the overall default over every section it was measured on, as select fills a choice
// (speed, plain speed, tokens a round, acceptance, watchdog floor) at one request; nullopt when a
// section plain decode measured lacks it. The drafter is left empty.
[[nodiscard]] std::optional<Choice> measured_choice(const Profile& profile,
                                                    const SpecConfig& config);

// measured_gain where the profile measured `config`, else, for a depth it did not measure (the
// tune skips depth 1 on most pairs: 3 of 61 MTP pairs measured mtp:1, #1486), the gain derived
// from the shallowest deeper depth k of the same configuration it measured on those sections:
// per section, the drafts accepted as a geometric run (each with probability a while the ones
// before it were, a fitted to k's measured acceptance: a round of k drafts yields
// 1 + k x acceptance = (1 - a^(k+1)) / (1 - a) tokens), so a
// round at depth d yields (1 - a^(d+1)) / (1 - a) tokens, at the round price of d over k's
// (Profile::round_price_one): a section's seconds per token at d = k's x tokens(k) / tokens(d)
// x price(d) / price(k). nullopt where neither is known (no deeper measured depth, or either
// depth unpriced). A geometric run is the acceptance's least-structured shape; a shorter chain is
// accepted more often, so the derived gain errs low at the shallower depth, by 1 to 2 % at one and
// two drafts. Mending that alone made served choices slower: at light files the price of a round
// errs the other way, a deeper one too dear (DECISIONS 246). A published profile keeps no
// measurements but the choices it made: k is then the depth of the one those requests run, its
// tokens a round and gain that choice's (DECISIONS 188).
[[nodiscard]] std::optional<double> priced_gain(const Profile& profile, const SpecConfig& config,
                                                std::optional<bool> thinking);

// What a round of `depth` drafts brings with `sides` more columns when its columns go to the
// likeliest places of the chain and beside it (detail::choose_draft_columns), over the whole chain
// alone, as a share of the chain's breaks:
//
//     1 - (1 + 0.047 (depth - 1)^1.5 + (0.11 + 0.89 / depth) sides)^-0.69,
//
// also with no more columns: the chain's last places are often less likely than a side draft at
// its first ones. Fitted on 92,000 rounds of greedy chats, 200 each, whose drafters' choices were
// recorded: Qwen3.5 9B at mtp:4, Qwen3.8 27B at mtp:5 (two quantizations) and with DFlash2 at 7
// and 15 drafts, Gemma 4 12B at mtp:5 and 26B-A4B at mtp:3, at depths to 10 and 15 columns. It
// gives the tokens of a round within 0.7 % (rms), where one drafter differs from the mean of the
// others by 0.8; the easy and the hard half of the chats lie within 0.04 of one curve.
[[nodiscard]] double mended_share(std::int32_t sides, std::int32_t depth) noexcept;

// The columns a server gives a round of `config` at `streams` requests (priced_side_drafts' count
// of them beside the chain's, chosen over the draft tree), against the round of the chain alone:
// over the mix of the measured sections, or for the tokens of one of them (`section`, a
// measurement of a depth of `config`). 1 and 1 where its rounds verify their chains
// (Profile::draft_columns, drafts_beside_chains).
//
// One request of an MTP drafter whose chains stop themselves (Profile::stops_chains) has no round
// of the whole chain: its rounds are as long as the drafter was sure, at the floor priced here
// (priced_chain_floor). `yield` is then what they bring over the chain of `config`, by section
// (Profile::chains), and `over` the price of each length (Profile::stopped_price, with the side
// drafts of that length) over the share of the rounds that have it.
struct ColumnsServed {
    double over  = 1.0; // the round's time
    double yield = 1.0; // its tokens
    // The drafts of its chains on the mean, where they stop themselves; 0: as many as the chain's.
    double drafts = 0;
};

[[nodiscard]] ColumnsServed columns_served(const Profile& profile, const SpecConfig& config,
                                           std::int32_t streams,
                                           const Measurement* section = nullptr);

// The side drafts of a row beside a chain of `config` in a launch of `streams` rows, its verify
// columns past the chain's length: the count m, from 0, whose rounds take the least time over the
// mix of the measured sections (section_weight w, as measured_choice weighs them),
//
//     sum of w / (E + B x mended_share(m, k)) x (1, or Profile::side_price's of m),
//
// with E the tokens a round of the chain alone yields on a section and B its chance to break there.
// Both are the profile's measurements of its mode (`config`'s own depth or else the nearest
// measured one, the drafts accepted as a geometric run), or, where a published profile keeps none,
// the tokens a round of the choices the Engine runs. By section, for most of the time and of the
// breaks are the hard one's: Gemma 4 12B at mtp:5, prose 2.4 tokens a round and 0.92 breaks, code
// 5.1 and 0.29; two side drafts save the mix 8.3 % where the four sections' pooled round says 5.3,
// and chats took 8.6 to 9.3. 0 where they are not priced, or nothing is known of the chain's
// rounds. A configuration not priced with its proposal head is read as with the other.
[[nodiscard]] std::int32_t priced_side_drafts(const Profile& profile, const SpecConfig& config,
                                              std::int32_t streams);

// The tokens that copies from the context must promise past a round of `config` at `streams`
// requests before the round verifies kCopyRoundDrafts drafts a row instead. Both take the time of
// their price (Profile::side_price, the round's own side drafts counted), and a round of C requests
// brings C x E tokens, E as priced_side_drafts has it:
//
//     C x E x (the wide round's price / the round's own - 1).
//
// nullopt where the wide round is not priced, or nothing is known of the chain's rounds.
inline constexpr std::int32_t kCopyRoundDrafts = 15;
[[nodiscard]] std::optional<double>
priced_copy_tokens(const Profile& profile, const SpecConfig& config, std::int32_t streams);

// The tokens that `sides` side drafts add to a round whose chain stopped itself:
//
//     0.63 sides / (sides + 2.5).
//
// One curve for a chain of any length: it stopped at the place where its drafter was in doubt, and
// how many drafts stand before that place says nothing of it. Fitted on 16,822 rounds of forty
// questions whose drafters' choices were recorded, chains to nine drafts replayed at the floors
// 0.4, 0.6 and 0.78: Gemma 4 26B and 12B and Qwen4 35B, each on an RTX 4090 and an RTX 5090. It
// says each length's gain within 0.04 of a token (rms) on the rounds it was fitted on and on those
// of a model or a board left out alike. mended_share is the law of chains as deep as their launch,
// which break anywhere.
[[nodiscard]] double stopped_side_tokens(std::int32_t sides) noexcept;

// The side drafts beside a chain of `config` that stopped itself after `drafts` drafts, one
// request: the count m whose tokens (stopped_side_tokens) are worth most more than the time they
// take, at the rate of the whole chain's rounds, E tokens in the time of one
// (Profile::stopped_price; E as priced_chain_floor has it). 0 where they are not priced, or nothing
// is known of the chain's rounds.
[[nodiscard]] std::int32_t stopped_side_drafts(const Profile& profile, const SpecConfig& config,
                                               std::int32_t drafts);

// The least chance a chain of `config` should hold at for its drafter to go on by a draft, in a
// launch of `streams` rows whose chains stop themselves (SpeculativeOptions::sure_chains). A round
// of k drafts yields E tokens in the time t, and a draft more takes c x t (Profile::next_draft),
// the time of c x E tokens. It is worth that where the chain holds to its end and the draft too.
// The drafter knows the first at that point and not the second: over the rounds recorded of Qwen4
// on an RTX 3090 and an RTX 5090 and of Gemma 4 12B on an RTX 4070 Ti SUPER the floor of the least
// time is
//
//     (c x E / 0.7)^0.4,
//
// flat around it: a floor 0.15 off costs at most 1 % of the time. E is the mix's, as
// priced_side_drafts has it. That was found where a draft costs a twentieth of a round. Where it
// costs a quarter the law reaches its end: RTX 2080 Ti, Qwen3.8 27B UD-IQ2_XXS, forty questions, a
// floor of 0.95 2.9 % slower than chains that never stop. So a tune that kept its chains
// (Profile::chains) says it itself: of the floors they were cut at, the one of the least time by
// this card's prices. nullopt where the draft is not priced, or nothing is known of the
// chain's rounds.
inline constexpr double kLeastChainFloor = 0.05, kMostChainFloor = 0.95; // the law's ends
[[nodiscard]] std::optional<double>
priced_chain_floor(const Profile& profile, const SpecConfig& config, std::int32_t streams);

// ---------------------------------------------------------------------------------------------
// Published profiles: the "profiles" list of a registry model entry or a bundle declaration, one
// object per (GPU class, applicable repositories), as the maintainer's spec-tune produced them:
//
//   {"gpu_class": "gb202", "gpu": "NVIDIA GeForce RTX 5090",
//    "applies_to": ["RedHatAI/gemma-4-26B-A4B-it-NVFP4"],     // empty or absent: any variant
//    "measured_repo": "org/X-GGUF",  // optional: the repository it was measured on
//    "quant": "UD-Q4_K_XL",          // optional: the quantization it was measured on (ranks first)
//    "measured_on": "...", "source": "...",
//    "default": CHOICE, "non_thinking": CHOICE, "thinking": CHOICE,
//    "fit_fallback": CHOICE,                           // optional: Profile::fit_fallback
//    "load": [{"lanes": 2, "depth": 7}, {"lanes": 3, "depth": 3}, {"lanes": 5, "depth": 0}],
//    "load_measured_on": "...",                        // optional: Profile::load
//    "load_partial": true}  // optional: spec-tune --load left a concurrency undecided (not read)
//   CHOICE = {"config": "dflash:7", "drafter": "dflash", "floor_tokens_per_round": 1.9, ...}
//
// gpu_class is a key of core/device_class.h's class chain: a chip ("gb202", measured on one of its
// boards), a chip with its SM variant ("gb202:170sm", only where boards of the chip tune apart), an
// architecture ("sm120"), or "*", the fallback for GPUs nobody measured. A profile that truly
// differs by memory tier adds "mem": a range such as ">=24gib" or "<16gib", never an exact size.

// The device a published profile is chosen for.
struct GpuKey {
    // DeviceClass::similarity_chain(): id, chip, arch, the architecture's similar chips, "*", the
    // other architectures' chips (a plain class_chain() also works: id, chip, arch, "*").
    std::vector<std::string> chain;
    std::uint64_t memory_bytes = 0; // total device memory (0: unknown, no "mem" profile applies)
    bool nvfp4                 = true; // runs NVFP4 weights (.kind::mxf4nvf4); false on Ada, Ampere
    // How many leading keys of `chain` are the device's own (id, chip, arch); a profile found
    // past them is another card's standing in (0: every key counts as the device's own).
    std::size_t own_keys = 0;
    int sms              = 0; // multiprocessors (0: unknown, no stand-in load cap)
    // The card's rates, as the configuration choice reads them (product::choice_card_of; 0:
    // unknown).
    int compute_capability = 0;   // 89: Ada
    int sm_clock_khz       = 0;   // reference SM clock (DeviceClass::facts, not the driver's)
    double dram_gbps       = 0;   // nominal memory bandwidth (DeviceClass::facts)
    double l2_bytes        = 0;   // the L2 cache (MachineFacts: the board table's; 0: unknown)
    // mma.sync without tensor cores (DeviceFeatures::mma_slow, board_mma_slow: the GTX 16 boards
    // of TU116, TU117 and TU106): the board's, from the facts table, never the host's.
    bool mma_slow = false;
    // The streams the start serves at once (--max-concurrency; 0: not given, one). A profile of
    // this class measured with a drafter a preliminary pair never measured replaces that pair at
    // one stream only (#1508): a load table bounds one drafter's depth and never switches
    // drafters, and under load the pair's load-bounded drafter measured faster (RTX 3090, Qwen3.8
    // 27B UD-Q4_K_XL: DFlash2 +5 % at one stream, -7 % at two, -13 % at eight).
    std::uint32_t streams = 0;
    // The activations the start's linears keep (--activations): the price of its joint verify is of
    // the routes they take (spec/analyzer_price.h).
    ActivationMode activations = kDefaultActivationMode;
    // Whether its chains may stop themselves (--stop-chains, SpeculativeOptions::stop_chains).
    bool stop_chains = true;
    // Its PCI product id (DeviceClass::pci_device_id; 0: unknown), by which the dispatch's rules
    // know a board: a joint verify is priced at the routes they give it.
    std::uint32_t pci_device_id = 0;
    // Whether the start's chats think where a request does not say: its model's template, or the
    // server's own switch (product::chats_think).
    bool thinks = true;
    // Whether the start can run a DFlash drafter the model carries. False where the model's host
    // table stays on the disk (runtime::host_table_on_disk): the host reads the rows of a call's
    // tokens before it launches the call, and a DFlash round drafts its tokens inside the call.
    bool block_drafters = true;
    // The modes in which the start has no memory for the output head's bound
    // (product::subject_by_memory): their steps multiply the whole head.
    ModeSet whole_heads{};

    friend bool operator==(const GpuKey&, const GpuKey&) = default;
};

// Whether the published profile's class is one of the device's own keys, and if not, the note
// saying whose measurement stands in ("" when it is its own or the "*" fallback).
[[nodiscard]] std::string similarity_note(const GpuKey& gpu, const nlohmann::json& published);
// Whether `published` was measured on another GPU than this one: the "*" profile, or a class past
// the device's own keys. False when every key counts as the device's own (own_keys 0).
[[nodiscard]] bool measured_elsewhere(const GpuKey& gpu, const nlohmann::json& published);
// The one load table of a profile nothing prices on this card (#1315): no round facts to price its
// joint verify from, or no rates for the card. One request speculates, two or more decode plainly
// ("2:0"), load_basis "none". Every path that cannot price calls this, so the rule has one home.
void set_unpriced_load(Profile& profile);

// Whether `memory_bytes` satisfies a "mem" range ("", ">=24gib", ">16gib", "<=12gib", "<16gib").
[[nodiscard]] bool memory_in_range(std::string_view range, std::uint64_t memory_bytes);

// Whether `published` was measured on `repo`'s quantization `quant` (a hub repository,
// "org/name", its "@commit" aside; a label as "UD-Q4_K_XL", case aside): its "quant" is `quant`
// and its "measured_repo" is `repo`, else (a profile that names none) its applies_to is `repo`
// alone.
// False when either is not given or the profile names no quantization: another variant's
// measurement (a fine-tune's base model, another publisher's file of the label) is not this one.
[[nodiscard]] bool published_measured_here(const nlohmann::json& published, std::string_view repo,
                                           std::string_view quant);

// The published profile for a device and a repository: the classes of its chain, closest first;
// within a class, a profile naming the repository before one for any variant. A profile whose
// "requires" names a drafter not in `available` (when given), or an NVFP4 drafter variant on a
// device without NVFP4 (a profile published for "*" from a Blackwell tune), or whose "mem" range
// excludes the device, is skipped. nullptr when none applies.
// Among the profiles that apply at the first matching level, the one requiring the most drafters.
// `quant`, when given (the quantization label served, "UD-Q4_K_XL"): within a class, a profile
// measured on that quantization of `repo` (published_measured_here) comes before the
// repository's own and any variant's.
[[nodiscard]] const nlohmann::json*
select_published(const nlohmann::json& profiles, const GpuKey& gpu, std::string_view repo,
                 const std::vector<std::string>* available = nullptr, std::string_view quant = {});

// The choices of a published profile as a Profile (its defaults; no measurements).
[[nodiscard]] Profile profile_from_published(const nlohmann::json& published);

// A tuned profile as a published one, for the registry (tools/spec/registry_add.py merges it).
[[nodiscard]] nlohmann::json published_from_profile(const Profile& profile,
                                                    const std::string& gpu_class,
                                                    const std::string& gpu_name,
                                                    const std::vector<std::string>& applies_to,
                                                    const std::string& measured_on);

// ninferno spec-reselect: a saved tune selected again with this build's select() and published as
// spec-tune --publish would have. `served` is the serving Engine's support (--engine); a saved
// profile with served choices needs it (without it select() would publish, and the "*" fallback
// take, choices the Engine does not run). Throws std::invalid_argument for that, a profile without
// measurements, or an empty GPU class.
struct ReselectOptions {
    std::string gpu_class;
    std::string gpu_name;
    std::vector<std::string> applies_to;
    std::string measured_on;
    std::optional<EngineSupport> served;
};
[[nodiscard]] nlohmann::json reselect(Profile& profile, const ReselectOptions& options);

} // namespace ninferno::spec
