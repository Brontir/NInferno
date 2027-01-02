#pragma once

// The speculation an artifact came with, as the products run it: the CLI (one request, one
// engine: the profile's default for the request's thinking flag) and the server (one
// engine for every request: spec/menu.h lays the profile onto it, and each request picks its
// entry). The profile comes from spec/manifest.h's resolve_speculation() for this GPU; each entry
// point's `local_profile` is a maintainer's own tune named by --spec-profile (none: not read). Both run
// only what the Engine's family implements (spec/engine_support.h, by the artifact's model_type):
// a profile tuned where more runs (Gemma 4's Session: DFlash, MTP windows past 5) carries its
// served choices, the best the tune measured among those, and they are taken; a
// choice the family cannot run is never handed to the Engine.

#include "artifact/schema.h"
#include "ninferno/types.h"
#include "spec/config.h"
#include "spec/engine_support.h"
#include "spec/manifest.h"
#include "spec/menu.h"
#include "spec/offload_price.h"
#include "spec/profile.h"
#include "spec/registry.h"
#include "spec/server_loads.h"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno::product {

[[nodiscard]] SpeculativeBackend backend_of(spec::Mode mode) noexcept;

// The backend a manifest drafter of `kind` drafts with: mtp, gemma4_assistant and nemotron_h_mtp
// (a separate drafter artifact drafting through the Mtp backend) MTP; dflash; dflash2; None for
// another kind.
[[nodiscard]] SpeculativeBackend backend_of_drafter_kind(std::string_view kind) noexcept;

// Whether the artifact carries a proposal head that some drafter's "+head" configuration drafts
// with.
[[nodiscard]] bool has_proposal_head(const std::filesystem::path& artifact);
// The drafter components (mtp, dflash, dflash2) the artifact's proposal head serves (a Use of
// proposal/head on <component>/final_hidden): a "+head" choice of one of them binds it.
[[nodiscard]] std::set<std::string> proposal_head_drafters(const artifact::Directory& dir);
[[nodiscard]] std::set<std::string> proposal_head_drafters(const std::filesystem::path& artifact);

// The watchdog floor a speculative choice runs with: its measured break-even point, or 1.2 tokens
// per round when the profile recorded none.
[[nodiscard]] double watchdog_floor(double measured) noexcept;

// A choice a product took from the profile (or one of its fallbacks) with the settings the
// operator gives every configuration: the watchdog's window, minimum rounds and shared trip floor,
// the side drafts and the copies (--ngram-*) where its rounds verify them. The profile picks what
// drafts and how deep; these stay as given, in the CLI as in the server.
[[nodiscard]] SpeculativeOptions with_given_settings(SpeculativeOptions picked,
                                                     const SpeculativeOptions& given);

// A server's speculation: one engine for every request, each request at its own entry, the
// engine bounded under load by the profile's table (spec::Profile::load).
struct ServedSpeculation {
    spec::SpeculationMenu menu;
    SpeculativeOptions engine; // backend, default depth, every depth of the menu, head, floor
    std::string source;        // where the profile came from
    std::string basis; // the same as data: own | similar | generic | builtin (ResolvedSpeculation)
    std::vector<std::string> notes;
    // Set when the profile's choice did not fit the requested context on this device and its fit
    // fallback runs instead: why (the Engine's refusal). Logged as a warning.
    std::string fit_fallback;
    // Where engine.load comes from: the served profile's spec::Profile::load_basis (measured,
    // facts, none; "" where unsaid), whichever step serves it (the profile's choice, its fit
    // fallback, a shallower draft, the model's MTP head). A server's --spec-load or captured-depth
    // table replaces engine.load and leaves this as it was: the basis is the served table's own
    // (DECISIONS 80, #804).
    std::string load_basis;
    // Whether engine.load is served_load's one-configuration table (spec::facts_load_one: the
    // primary judged on each group of sections), not the profile's own (spec::facts_load).
    bool load_one_configuration = false;
    // Whether it drafts: false for a profile whose choice is plain decode (kept for its source,
    // basis and notes; every start and plan decodes it plainly, with no fallback to try).
    [[nodiscard]] bool drafts() const noexcept { return menu.mode != spec::Mode::None; }
};

// What the served functions read of a target, resolved once: an artifact on disk and the device's
// profile key (speculation_subject), or what a dry run without the artifact (ninferno-serve --plan
// --no-load, ninferno-ui /api/plan) builds from the drafter plan the converter would write
// (product/plan/plan_speculation.h). The functions below that take a subject are the ones the
// artifact-and-device ones call: one code path for a start and a dry run.
struct SpeculationSubject {
    std::filesystem::path artifact; // empty: none yet (a dry run)
    // The resolved profile (spec::resolve_speculation), with the built-in drafter's default when
    // none was found; nullopt: the artifact's id is unreadable.
    std::optional<spec::ResolvedSpeculation> resolved;
    std::set<std::string> components; // the artifact's (text, mtp, dflash, dflash2, ...)
    std::set<std::string> proposal_drafters; // the drafters its Qwen proposal head serves
    spec::EngineSupport support;      // what the Engine's family runs
    // A dry run's drafters the converter's drafter plan takes from a repository of their own
    // (uploaded beside the target, or embedded in the artifact as a component: either way their
    // weights are not the target's and are counted); empty for an artifact.
    std::vector<spec::DrafterDecl> attached_drafters;
    // A dry run's: whether its conversion finds the token ranking the drafters' short output head
    // is made by. Without it they read, and are priced at, the target's full head. nullopt: an
    // artifact, or no drafter that would have a short head.
    std::optional<bool> ranking_found;
    // The same subject resolved for a key that `change` alters (subject_at, subject_of_heads): set
    // by what made it (at_key_once).
    using KeyChange = std::function<void(spec::GpuKey&)>;
    using AtKey     = std::function<SpeculationSubject(const KeyChange& change)>;
    AtKey at_key;

    // What it serves in one mode, as subject_by_memory asked before (nullopt: it does not draft in
    // it). A plan asks a hundred times, and each answer weighs thousands of measurements. Copies
    // share it; what changes `resolved` (subject_of_mode, price_offload) begins its own.
    struct ServedMode {
        spec::Mode mode;
        bool thinking;
        std::optional<bool> per_request; // nullopt: as its profile says
        std::optional<SpeculativeOptions> engine;
    };

    using ServedModes                         = std::vector<ServedMode>;
    std::shared_ptr<ServedModes> served_modes = std::make_shared<ServedModes>();
};

// An `at_key` over the subjects that `make` resolves, `gpu` the key of the one it belongs to. It
// makes a key's subject once and keeps it: a resolution reads the artifact and prices every load
// table, 56 ms of a Qwen3.5 9B, and one plan asks for the same few keys a hundred times.
[[nodiscard]] SpeculationSubject::AtKey
at_key_once(spec::GpuKey gpu, std::function<SpeculationSubject(const spec::GpuKey&)> make);

// The subject for the activation mode its matrices will run in. A round is priced in one mode
// (spec::GpuKey::activations), and the drafter and its depth follow the price: a start that takes
// another mode than was asked for resolves its subject in that one, and so does the plan of it. The
// subject as it is where nothing made it anew (a test's own).
[[nodiscard]] SpeculationSubject subject_at(const SpeculationSubject& subject, ActivationMode mode);
// The subject for a start that has no memory for the output head's bound in `modes`
// (spec::GpuKey::whole_heads).
[[nodiscard]] SpeculationSubject subject_of_heads(const SpeculationSubject& subject,
                                                  spec::ModeSet modes);

[[nodiscard]] SpeculationSubject
speculation_subject(const std::filesystem::path& artifact, int device,
                    const std::filesystem::path& local_profile = {});
[[nodiscard]] SpeculationSubject
speculation_subject(const std::filesystem::path& artifact, const spec::GpuKey& gpu,
                    const std::filesystem::path& local_profile = {});
// A subject whose profile was not found takes its built-in drafter's default (MTP 3, else
// DFlash2 or DFlash 7), as speculation_subject does for an artifact.
void apply_builtin_default(SpeculationSubject& subject, const spec::GpuKey& gpu);

// The subject with its profile chosen again for one speculation mode (the configuration choice's
// drafter axis, product/choice/choice.h): a mode the profile does not draft with takes its own
// resolution (ResolvedSpeculation::other_kinds); then over the profile's measurements of that mode
// alone (a lab pair's, a local tune's), the Engine's served choices again, portable ones dropped. A
// profile without measurements offers its fit fallback when that drafts with the mode, else is kept
// as it is. A load table measured with another drafter kind gives way to one request at a time. A
// mode taken from another kind's resolution keeps the rest as its other kinds (the profile it came
// from among them): the pool rule prices the model's MTP head from them (head_priced_profile).
[[nodiscard]] SpeculationSubject subject_of_mode(SpeculationSubject subject, spec::Mode mode);

[[nodiscard]] std::optional<ServedSpeculation> served_speculation(const SpeculationSubject& subject,
                                                                  bool thinking, bool per_request);

// The expert offload (EngineOptions::expert_offload) as a start's speculation is priced with it.
struct OffloadStart {
    // What a start of a subject speculates with.
    std::function<SpeculativeOptions(const SpeculationSubject&)> speculation;
    // The expert cache of a start that speculates so, MiB; throws where there is no such start.
    std::function<std::uint32_t(const SpeculativeOptions&)> cache_mib;
    bool other_drafters = false; // the drafter is not asked for: the others and none are sized too
    std::string model_type;      // whose misses (spec::offload_misses)
    double link_bytes_per_s = 0; // core::pcie_copy_bytes_per_s of the board's link
    std::int32_t streams    = 1;
};

// The price of the misses for every drafter the subject may start with, each with the cache its own
// start has: an MTP block's experts take slots, a DFlash drafter has none, and each drafter's
// weights leave the cache different room (DECISIONS 341). nullopt: no routed experts, no round
// facts, no link, or no start with the served speculation.
[[nodiscard]] std::optional<spec::OffloadPrice> offload_price(const SpeculationSubject& subject,
                                                              const OffloadStart& start);
// The subject's profile with the misses in it, chosen again (spec::price_expert_offload); false:
// left as it was.
bool price_offload(SpeculationSubject& subject, const spec::OffloadPrice& price,
                   const spec::GpuKey& gpu);

// The load table a server runs `profile` under with `primary` as the Engine's default (#1350): with
// a per-request choice (`per_request`) each choice runs its own depth under the profile's table
// (spec::facts_load). Without one the Engine runs `primary` for every request, so a table priced
// from the facts (load_basis "facts") is spec::facts_load_one's over the groups of sections the
// server's requests decode (`thinking`, its flag: the thinking section too where it thinks); where
// the profile measured `primary` on none of them, or `thinking` is nullopt (a profile that runs
// one configuration as every choice already: a shallower draft, a fit fallback, the model's MTP
// head, whose table load_for priced for it), the profile's table. served_of and the configuration
// choice's drafter axis (plan_choice) read this one table.
struct ServedLoad {
    std::vector<spec::LoadBound> load;
    bool one_configuration = false; // facts_load_one's
};

[[nodiscard]] ServedLoad served_load(const spec::Profile& profile, const spec::SpecConfig& primary,
                                     bool per_request, std::optional<bool> thinking);

// The depth an explicit --spec of `backend` takes from the model's profile when --draft-tokens is
// not given: the profile's served choice for `thinking` (engine_choices, what the Engine runs)
// where it drafts with that backend. nullopt: the backend's default (no profile, or its choice
// drafts otherwise). `source` names the profile and its choice. One code for the server's start
// and the plan of one.
[[nodiscard]] std::optional<std::uint32_t> profile_depth(const SpeculationSubject& subject,
                                                         SpeculativeBackend backend, bool thinking,
                                                         std::string* source = nullptr);

// The choices a product of the Engine runs: the profile's served choices when its tune recorded
// them (it chose configurations the Engine cannot run), else its own.
[[nodiscard]] spec::Profile served_choices(const spec::Profile& profile);

// Whether each request should run at its own thinking flag's choice (--spec-select thinking) rather
// than every request at the server's default (`thinking`'s): where the profile's measurements say
// the requests of the other flag gain more than kPerRequestMargin (spec::per_request_gain over the
// configurations the Engine runs); for a published profile, which keeps no measurements, where
// its two flags' choices draft with one drafter at different depths. A start without
// --spec-select, and the plan of one, take it.
// The margin is above the measurement's spread: tokens per round of one pair agree within 1.8 %
// across cards and 2.3 % across quantizations of 4 bits or more.
inline constexpr double kPerRequestMargin = 0.03;
[[nodiscard]] bool per_request_pays(const SpeculationSubject& subject, bool thinking);
// The served configuration one draft shallower (`config` with k - 1, its watchdog at `floor`),
// for every default: what a start runs when neither the profile's choice nor its fit fallback fits
// (a narrower round takes less workspace and graph memory). nullopt at depth 1, for plain decode,
// or when the subject has no profile with a drafter for the configuration's mode.
[[nodiscard]] std::optional<ServedSpeculation> served_shallower(const SpeculationSubject& subject,
                                                                bool per_request,
                                                                const spec::SpecConfig& config,
                                                                double floor);
// The profile's fit fallback (spec::Profile::fit_fallback): what a start runs when the Engine
// refuses the profile's choice with CapacityError (its drafter does not fit the requested context
// on this device), as a menu whose every entry is the fallback, under a load table of its own
// (#713): derived from the facts for the fallback where the profile's is, else the profile's
// table where the fallback's drafter (its mode and head) ran the same depth under it, and, where
// the profile has a table, plain decode from two streams for another drafter or head (a profile
// with none leaves the fallback unbounded, as subject_of_mode). nullopt when the profile has none,
// or the Engine cannot run it. Never for an explicit --spec.
[[nodiscard]] std::optional<ServedSpeculation>
served_fit_fallback(const SpeculationSubject& subject, bool per_request);
// The model's own MTP head in place of a separate drafter (a start's last step before plain
// decode, and the pool rule's): the built-in MTP default (as for a model with no profile), with the
// registry's watchdog floors (spec::raise_foreign_floors). Its load table is derived from the
// facts where the profile's table is (load_basis "facts") and the profile measured and priced
// the head's configuration, else unpriced (spec::set_unpriced_load). nullopt when the drafter
// the server built (`running`: the served choice's mode; unknown: the profile's own choice)
// already is MTP, the model carries no MTP head, or the Engine cannot run it. A profile with MTP
// by default and a separate drafter for thinking serves that drafter to a thinking start, and the
// head stands in for it there (#1321: RTX 5070 Ti, Qwen3.8 27B, plain at C4).
[[nodiscard]] std::optional<ServedSpeculation>
served_head_fallback(const SpeculationSubject& subject, bool per_request,
                     std::optional<spec::Mode> running = std::nullopt);

// nullopt when the artifact came with no speculation profile for this GPU. `thinking` is the
// server's thinking default: the profile's default for it is the engine's default (primary)
// configuration. With `per_request` false every request runs the primary (a fixed configuration),
// and the engine captures its depth and the shallower menu depths it steps down to; with it true a
// request runs the default for its own thinking flag.
[[nodiscard]] std::optional<ServedSpeculation>
served_speculation(const std::filesystem::path& artifact, int device, bool thinking,
                   bool per_request, const std::filesystem::path& local_profile = {});

// The deepest configuration shallower than `tried` that `fits` accepts, with the same drafter: a
// server whose profile's choice does not fit the requested context speculates at the deepest depth
// that does before it decodes plainly. `shallower` is the server's served_shallower (asked for the
// depth below a configuration); `fits` builds the Engine for a candidate, replacing any Engine an
// earlier call built. Fit is monotone in depth (a depth that fits means every shallower one does),
// so it tries one draft shallower first (a near miss), then depth 1 (when that does not fit,
// nothing does), then bisects between them: a handful of builds from any depth, not one per
// depth. The candidate returned is the one `fits` built last; nullopt when none fits.
[[nodiscard]] std::optional<ServedSpeculation> deepest_fitting_shallower(
    spec::MenuChoice tried,
    const std::function<std::optional<ServedSpeculation>(const spec::SpecConfig&, double)>&
        shallower,
    const std::function<bool(const ServedSpeculation&)>& fits);

// The start's order for --spec auto, one code for every place a start is judged: the server
// (GenerationService builds the Engine), the CLI (ninferno builds it) and the plan without the
// weights (product/plan/plan_speculation.h plans it). Each passes only its own `fits`.
//
// After the profile's choice `refused` does not fit: the profile's fit fallback, then the deepest
// shallower draft (deepest_fitting_shallower) from the last choice tried (the fit fallback when
// the profile has one, else `refused`), then the model's own MTP head. `fits` builds or plans a
// candidate at its step and says whether it fits, replacing whatever an earlier call built; the
// candidate returned is the one `fits` accepted last. nullopt: none fits, and the caller decodes
// plainly.
enum class FallbackStep { FitFallback, Shallower, Head };
[[nodiscard]] const char* fallback_step_name(FallbackStep step) noexcept; // fit_fallback, ...
[[nodiscard]] std::optional<ServedSpeculation>
fit_fallbacks(const SpeculationSubject& subject, const ServedSpeculation& refused, bool per_request,
              const std::function<bool(const ServedSpeculation&, FallbackStep)>& fits);

// The pool rule's mix (#777) is DECISIONS 73's, the request mix the configuration choice's worth
// prices (choice::request_seconds): choice::kMixShortRequests short requests, DECISIONS 73's short
// request as the user's chat (choice::kRequestPrompt + choice::kRequestAnswer tokens), and, where
// the asked context is longer than one (choice::Task::long_prompt), choice::kMixLongRequests long
// ones at the asked context; each part sent as the benchmark sends its requests
// (tools/bench/perf_matrix.py), from as many clients as the server has streams, client k sending
// requests k, k + C, ... one after another, and a pool admitting them as it has room.
//
// The active streams of each turn of a pool of `streams` slots over `requests` requests: `streams`
// while requests are left for every slot, then the rest (20 requests on 8 slots: 8, 8, 4). Empty
// for no slot.
[[nodiscard]] std::vector<std::uint32_t> mix_turns(std::uint32_t streams, std::uint32_t requests);

// A price at a number of active streams; nullopt where it is not known.
using StreamPrice = std::function<std::optional<double>(std::uint32_t streams)>;

// A part's time on a pool of `streams` slots (mix_turns), in one-stream plain decode steps an
// answer token: a turn of s streams decodes each answer at `gain(s)` over plain decode, whose step
// of s streams costs `step(s)` one-stream steps. nullopt where a turn's gain or step is not known
// (or not positive).
[[nodiscard]] std::optional<double> mix_steps(std::uint32_t streams, std::uint32_t requests,
                                              const StreamPrice& gain, const StreamPrice& step);

// An automatic KV pool as the pool rule reads it: the whole contexts of the asked context it
// holds, its KV tokens and the asked context.
struct PoolSize {
    std::uint32_t contexts = 0;
    std::uint64_t tokens   = 0;
    std::uint32_t context  = 0;
    // The plan holds it only on a survival rung (plan_ladder.h: below the floor quality, served
    // with a warning). Reported, never a verdict (#1389, #1459): the rule prices the rung by the
    // requests its tokens hold and the chunk it prefills in, as any other.
    bool survival = false;
    // The prefill chunk the rung runs (#1531): a survival rung's narrower chunk prefills every
    // prompt dearer, which the rule prices (pool_head_price's `prefill`). 0: not known (no prefill
    // term).
    std::uint32_t chunk = 0;
    // An automatic context the plan cut below its floor (plan_ladder.h, kPlanContextFloor): longer
    // prompts are refused with HTTP 400 there, which no speed prices.
    bool below_floor = false;
};

// The loads the pool rule prices a pool at (#1389): choice::server_loads.
[[nodiscard]] std::vector<std::uint32_t> pool_loads(std::uint32_t concurrency);

// The requests of `request` tokens a pool holds at once (#777): its KV tokens over the request's (a
// request holds its pages, not a whole context), and never fewer than its whole contexts (a context
// shorter than the request holds one, cut to it). Without `request`: DECISIONS 73's short request
// as the user's chat, 2048 + 512 tokens.
[[nodiscard]] std::uint32_t pool_slots(const PoolSize& pool) noexcept;
[[nodiscard]] std::uint32_t pool_slots(const PoolSize& pool, std::uint64_t request) noexcept;

// A part of the mix on the two pools: its requests, its weight in the mix (its requests over the
// mix's), and the streams each pool serves it, at most `concurrency`, both by KV tokens
// (pool_slots): the short requests at 2048 + 512 tokens, the long ones at DECISIONS 73's long
// prompt at the asked context plus the answer (choice::Task::long_prompt() + kRequestAnswer:
// 25,088 tokens at 32K, a whole context at 8K and below). The long part only where the asked
// context holds a long request.
struct MixPart {
    std::uint32_t requests = 0;
    double weight          = 0;
    std::uint32_t head = 0, plain = 0;
    // Each request's prompt and answer tokens (#1531): the short part's 2048 + 512, the long one's
    // long prompt + answer.
    std::uint32_t prompt = 0, answer = 0;
};

[[nodiscard]] std::vector<MixPart> mix_parts(std::uint32_t concurrency, const PoolSize& head,
                                             const PoolSize& plain);

// The MTP head's pool against plain decode's at the mix (pool_rule, #777). Priced: the head pays
// where the mix's time on its pool is no longer than on plain decode's, ln T weighted over the
// parts as DECISIONS 73 weighs them (each part's mix_steps, plain decode at a gain of 1, both
// under the same step prices) and averaged over the loads the server runs (pool_loads, #1389: the
// mix sent by that many clients, weighed by choice::load_weight); `over_plain` is the head pool's
// speed over plain decode's, exp of minus that mean log ratio, and `asked` the same at the load
// asked for alone, where the head may lose no more than spec::kAskedLoadLoss (DECISIONS 390). Not
// priced (any part at any load: a gain or a step price the facts do not give, such as on a card
// whose generation has no round-cost row, Ampere today): the rule before #777, a literal kept until
// the facts exist (basis Unknown, DECISIONS 80): the head pays where it holds at least four fifths
// of the whole contexts plain decode does (or of every one served); `over_plain` is then nullopt.
struct HeadPrice {
    bool pays = false;
    std::optional<double> over_plain;
    std::optional<double> asked;

    // Both in ln, where priced.
    [[nodiscard]] spec::OverLoads loads() const {
        return {std::log(*over_plain), std::log(*asked)};
    }
};

//
// With `prefill` (a prompt token's price at a chunk, in one-request plain steps:
// prefill_token_price) and both pools' chunks known, each part's time is its answers' (mix_steps
// times the answer's tokens) plus its prompts' prefill at that pool's chunk (#1531, the term
// DECISIONS 116 left out of the rule: on a 4070 Ti a 35B MoE's DFlash on a survival rung, chunk
// 128, prefilled 55-66 % slower than plain decode's rung of chunk 1024 and decoded long prompts at
// x0.38-0.70). A chunk the function does not price leaves the answers alone, as before.
[[nodiscard]] HeadPrice pool_head_price(std::uint32_t concurrency, const PoolSize& head,
                                        const PoolSize& plain, const StreamPrice& head_gain,
                                        const StreamPrice& step, const StreamPrice& prefill = {});

// The profile that prices the model's own MTP head for `subject`: the subject's own where it
// measured an MTP configuration, else its own resolution of MTP (ResolvedSpeculation::
// other_kinds: this model's lab measurement, its rounds priced by this card's facts) where that
// measured one, else the subject's own.
[[nodiscard]] const spec::Profile& head_priced_profile(const SpeculationSubject& subject);
// The same for any drafter mode (#1337): the profile that measured `mode` (in its measurements or
// as a choice it made), the subject's own first, else the subject's own.
[[nodiscard]] const spec::Profile& drafter_priced_profile(const SpeculationSubject& subject,
                                                          spec::Mode mode);

// The served MTP head's gain over plain decode at `streams` active streams, from `priced`
// (head_priced_profile): the depth its load table runs there (the table's last bound at or below
// the streams, min(bound, its own depth); its own depth below the first bound), 1 where that depth
// is 0 (plain decode); else that depth's one-request gain (spec::measured_gain over every section)
// times the joint verify's price there (Profile::joint_scale, R_1 / R_C; 1 at one stream). nullopt
// where either is not known, and where the head's table is not one the facts derived or the lab
// measured (ServedSpeculation::load_basis "facts" or "measured"): an unpriced table's
// depths are no price, so the rule before #777 decides there.
[[nodiscard]] std::optional<double>
pool_head_gain(const spec::Profile& priced, const ServedSpeculation& head, std::uint32_t streams);
// A plain decode step's price at `streams` streams in one-stream steps (Profile::plain_step_scale;
// 1 at one stream); nullopt where nobody priced it.
[[nodiscard]] std::optional<double> plain_step_price(const spec::Profile& priced,
                                                     std::uint32_t streams);

// A served drafter's price over the loads a server of `concurrency` streams runs (#1412,
// DECISIONS 117): the pool rule's price (pool_head_price over pool_loads, DECISIONS 73's mix) with
// both pools holding every request, so only the drafter's gain decides: at each load the depth
// its served table runs there and that depth's one-request gain over every section times the
// joint verify's R_1 / R_C (pool_head_gain from `priced`, the profile that measured its mode:
// drafter_priced_profile), against plain decode's under the same plain step prices. Its speed
// over plain decode's (HeadPrice::over_plain, and ::asked at `concurrency` alone); neither where a
// load is not priced (an unpriced or literal table, a gain nobody measured) or it does not draft.
[[nodiscard]] HeadPrice load_price(const spec::Profile& priced, const ServedSpeculation& served,
                                   std::uint32_t concurrency);

// The pool rule (--spec auto with an automatic KV pool): when the served drafter leaves the pool
// `with_drafter` whole contexts, fewer than `concurrency`, and plain decode holds more
// (`plain_pool`'s contexts, 0 when plain decode does not fit), requests waiting for pages cost more
// than drafting saves and the drafter gives way. The model's own MTP head runs then where its pool
// (`head_pool`, nullopt when it does not fit) prices at least plain decode's over DECISIONS 73's
// mix (pool_head_price: the head's load table's gain at each number of active streams,
// pool_head_gain, against plain decode's, under the plain step's price, plain_step_price; both
// from head_priced_profile; unpriced, the four fifths of plain decode's contexts that ruled before
// #777), else plain decode. The served drafter itself (`drafted`, any mode: the model's MTP or a
// separate DFlash) is priced the same way over its own pool (`drafted_pool`), from the profile that
// measured its mode (drafter_priced_profile), and stays where that pays (#1337: RTX 3060,
// Qwen3.5-9B at 32K x 8: dflash K=7 leaves 4.7 of 8 contexts, which hold every short chat; forced,
// 308.7 tok/s at C8 and 255.4 at C4 against plain decode's 278.6 and 192.6, which the rule served
// when it weighed only an MTP). Where both the head and the drafter pay, the one of the greater
// price stays (DECISIONS 322). One context always fits a drafter, so a server of one request never
// loses it, but for one case, which speed does not decide: a drafter that cut an automatic context
// below the plan's floor (PoolSize::below_floor) gives way at any number of requests to the head or
// to plain decode, whichever holds the floor (DECISIONS 353). Above the floor a pool on a survival
// rung is priced as any other: no literal gives it way (#1389: the
// RTX 3060's Qwen3.8-27B dflash2:3 in 1 context, priced x1.237 and measured 20-29 % faster at C
// 2-8, went plain on the rung alone). `plain_pool` is called only inside the rule's range,
// `head_pool` only when plain decode holds more; each builds or plans its configuration as `fits`
// above does. `head_pool` sets the head's `engine.load` to the table its build runs (a --spec-load
// table, bounds moved to captured depths): the head is priced at the depths it runs (Codex on
// #791).
enum class PoolKeep { Drafter, Head, Plain };
struct PoolDecision {
    PoolKeep keep = PoolKeep::Drafter;
    std::optional<ServedSpeculation> head; // PoolKeep::Head: the head served
    std::uint32_t plain = 0;               // the contexts plain decode holds (0: not asked)
    // The head pool's tokens/s over plain decode's at the mix (HeadPrice::over_plain), where the
    // head fits and both are priced.
    std::optional<double> head_price;
    // Whose pool head_price is ("the MTP head", or the running drafter's label: "dflash:7").
    std::string priced;
    // What the rule weighed beside plain decode (the head, the running drafter), for the start's
    // log.
    std::string weighed;
};

// The drafter mode pool_rule weighs a head against: the served choice's, nullopt where the
// served one already is the built-in head a fit fallback built (basis "builtin": its pool is priced
// again as the head, as before #1327).
[[nodiscard]] std::optional<spec::Mode> pool_running_mode(const ServedSpeculation& served);

// `prefill`: a prompt token's price at a prefill chunk in one-request plain steps (#1531,
// prefill_token_price_of), passed to pool_head_price for the head and the running drafter alike.
[[nodiscard]] PoolDecision
pool_rule(const SpeculationSubject& subject, bool per_request, std::uint32_t with_drafter,
          std::uint32_t concurrency, const std::function<PoolSize()>& plain_pool,
          const std::function<std::optional<PoolSize>(ServedSpeculation&)>& head_pool,
          std::optional<spec::Mode> running    = std::nullopt,
          const ServedSpeculation* drafted     = nullptr,
          std::optional<PoolSize> drafted_pool = std::nullopt, const StreamPrice& prefill = {});

// The profile served_shallower serves: every choice `config` one draft shallower, with the drafter
// the profile runs `config`'s mode with and the floor shallower_floor finds from `floor` (measured
// at `config`) and the profile's own floors for that mode; no fit fallback or served choices.
// Its load table is checked for the shallower depth (#713): derived again from the facts at its
// own measured gain where the profile's table is, else the profile's table (the fit fallback's
// own, for the fallback's drafter) up to the first bound under which the table's choices of its
// mode and head ran a deeper depth, plain decode from there (none of its mode and head:
// spec::set_unpriced_load). None for plain decode,
// depth 1, or a mode the profile does not run.
[[nodiscard]] std::optional<spec::Profile>
shallower_profile(const spec::Profile& profile, const spec::SpecConfig& config, double floor);

// The watchdog floor (a round's cost in plain-decode tokens, spec::Choice) at `depth` from floors
// measured at other depths of the same configuration ({depth, floor}): the measured one at
// `depth`, else linear between the nearest depths around it, else scaled from the nearest as
// 1 + (floor - 1) * depth / its depth (a round of no drafts costs one token), so always above 1.
// A floor of 1 or less is no measurement (every round emits a token; watchdog_floor serves such a
// floor as its default) and is ignored. 0 when none is measured, which watchdog_floor also serves
// as its default.
[[nodiscard]] double shallower_floor(const std::vector<std::pair<int, double>>& floors, int depth);

// A tune named by --spec-profile (`local_profile`) that does not serve this artifact on this GPU
// (unreadable, tuned for another artifact, GPU or drafters, or a drafter replaced since) refuses to
// start: throws std::runtime_error naming it and why (spec::require_named_tune), whatever --spec
// says. Every function here that takes `local_profile` throws the same. Nothing when none is named.
void require_named_tune(const std::filesystem::path& artifact, int device,
                        const std::filesystem::path& local_profile);

// Why the tune at `tune` would not serve `artifact` on `device` (spec::tune_refusal with the
// device's class); empty when it would. For a tune found beside the artifact rather than named.
[[nodiscard]] std::string tune_refusal(const std::filesystem::path& artifact, int device,
                                       const std::filesystem::path& tune);

// Why the artifact came with no speculation profile for this GPU (each source passed over, such
// as no manifest beside it); empty when served_speculation finds one.
[[nodiscard]] std::vector<std::string> speculation_notes(const std::filesystem::path& artifact,
                                                         int device, const std::filesystem::path& local_profile = {});

// What the Engine runs of the artifact's speculation (none when its model_type is unreadable).
[[nodiscard]] spec::EngineSupport engine_support(const std::filesystem::path& artifact);

// The drafter artifact that came with the model for `backend` when it ships separately from the
// target (Gemma 4's MTP assistant, the NemotronH MTP head; named in <artifact>.speculation.json);
// empty when the model came with none or carries its drafter inside the artifact (Qwen). Nothing
// is searched for elsewhere.
[[nodiscard]] std::filesystem::path model_drafter(const std::filesystem::path& artifact,
                                                  SpeculativeBackend backend);

// Whether the artifact's proposal head takes `component`'s final hidden states ("mtp", "dflash",
// "dflash2"): a head the converter added for DFlash alone serves no other drafter.
[[nodiscard]] bool proposal_head_serves(const std::filesystem::path& artifact,
                                        std::string_view component);

// The head a backend drafts with: the proposal head (Optimized) when asked for (--lm-head-draft,
// a "+head" choice), or with the artifact's own drafter whenever its head serves that drafter: the
// converter gives a Qwen target the head only where its rows pay (convert::default_proposal,
// spec/draft_head.h), and the target's verify decides every token, so the output is the target's.
// A separate drafter keeps what it was asked for. A full-head choice of a profile drafts with the
// head too (the rule decides it, not the tune); a conversion with --no-proposal keeps the full
// head.
[[nodiscard]] ProposalHead model_draft_head(bool head_serves_backend, SpeculativeBackend backend,
                                            ProposalHead given) noexcept;
[[nodiscard]] ProposalHead model_draft_head(const std::filesystem::path& artifact,
                                            SpeculativeBackend backend,
                                            const std::filesystem::path& separate_drafter,
                                            ProposalHead given);

// What a request runs for an entry of `menu`: its depth (0: plain decode), watchdog floor and the
// shallower depths a trip steps it down to (SpeculationMenu::step_down).
[[nodiscard]] RequestSpeculation request_speculation(const spec::SpeculationMenu& menu,
                                                     const spec::MenuChoice& choice);
// The speculation of a request that names its own draft depth (ninferno.draft_tokens) in an
// engine serving `menu`: 0 decodes it plainly; a depth drafts that many tokens with the watchdog
// floor of that depth (the highest the menu measured at it, else shallower_floor over the
// menu's entries) and the menu's shallower depths as its step-down. A plain menu gives the
// engine's default floor (`engine_floor`) and no step-down.
[[nodiscard]] RequestSpeculation request_speculation_at(const spec::SpeculationMenu& menu,
                                                        std::uint32_t depth, double engine_floor);
// The speculation of a request that names its own draft depth (ninferno.draft_tokens, at most the
// engine's window): request_speculation_at over `menu` under --spec auto; else (no menu: an
// explicit
// --spec) the engine's floor and its own step-down depths below the request's. 0 decodes plainly.
// The depth caps its drafts (RequestSpeculation::caps_drafts): the K it reports is the K that ran
// (#1503).
[[nodiscard]] RequestSpeculation named_request_speculation(const spec::SpeculationMenu* menu,
                                                           const SpeculativeOptions& engine,
                                                           std::uint32_t depth);

// The Engine's load bounds (SpeculativeOptions::load) for a profile's table on an engine whose
// deepest captured depth is `window` (SpeculativeOptions: the largest of draft_tokens and
// request_draft_tokens): each depth at most the window. Empty for a plain engine (window 0).
[[nodiscard]] std::vector<SpeculationLoad> engine_load(const std::vector<spec::LoadBound>& load,
                                                       std::uint32_t window);
// The DFlash draft widths `options` names (SpeculativeOptions::draft_width and its load bounds')
// that its speculation runs: none unless it drafts with DFlash or DFlash2 (a profile's table read
// by an MTP fit fallback, an MTP pick), and no Block where the family drafts only the anchor and
// the drafts (spec::EngineSupport::dflash_block_width). What it drops falls back to the Engine's
// own choice (DFlashDraftWidth::Default) and a note says so: --spec auto never fails to start over
// a width. Returns the notes.
[[nodiscard]] std::vector<std::string> fit_draft_widths(SpeculativeOptions& options,
                                                        const spec::EngineSupport& support);
// That window of `options` (0: a plain engine).
[[nodiscard]] std::uint32_t speculative_window(const SpeculativeOptions& options) noexcept;
// A bound depth the menu does not capture costs the Engine a set of speculative graphs of its own
// (about 130 MiB for DFlash at C=8). When that does not fit, a product moves each such bound to the
// deepest captured depth within it (the shallowest captured depth when none is) and retries, and
// gives up the chains that stop themselves, whose depths are windows of their own. A
// bound whose lanes exceed `max_concurrency` plans nothing (no step is that wide) and stays. True
// when a bound moved, so a retry can plan differently.
[[nodiscard]] bool snap_load_to_captured(SpeculativeOptions& options,
                                         std::uint32_t max_concurrency);
// The side drafts of a speculation as an automatic count takes them (SpeculativeOptions::
// side_drafts): at every depth up to its window and every number of rows, what the round's price
// pays for on `priced`'s measurements (spec::priced_side_drafts). Empty for a backend without them
// (drafts_beside_chains), or where `priced` does not price its rounds.
[[nodiscard]] std::vector<SideDrafts> priced_side_drafts(const SpeculativeOptions& options,
                                                         const spec::Profile& priced);
// The same on the profile of `subject` that measured the backend's drafter
// (drafter_priced_profile): what a named --spec mtp or dflash2 takes.
[[nodiscard]] std::vector<SideDrafts> priced_side_drafts(const SpeculativeOptions& options,
                                                         const SpeculationSubject& subject);

// What copies must promise before a round verifies them in the copy window (SpeculativeOptions::
// copy_costs): at every depth up to the speculation's window and every number of rows,
// spec::priced_copy_tokens. No entry where `priced` does not price the round.
[[nodiscard]] std::vector<CopyCosts> priced_copy_costs(const SpeculativeOptions& options,
                                                       const spec::Profile& priced);
[[nodiscard]] std::vector<CopyCosts> priced_copy_costs(const SpeculativeOptions& options,
                                                       const SpeculationSubject& subject);

// The chains that stop themselves of a speculation whose depth the products chose
// (SpeculativeOptions::sure_chains; a --draft-tokens is the depth its rounds draft at): a launch of
// one row goes on while the chain's chance is at least spec::priced_chain_floor's, to
// kDeepestSureChain drafts or the model's deepest (`deepest`), and verifies beside it the side
// drafts spec::stopped_side_drafts pays for. A launch of more rows verifies every
// row at the width of its longest chain, and drafts on for the sake of some of its rows: chains
// that stopped themselves were as fast as fixed ones at two requests and 4 to 5 % slower at four
// (Qwen4 35B, RTX 3090), so those keep the depth the load bounds give them. Empty for a backend but
// MTP, or where `priced` does not price another draft.
[[nodiscard]] std::vector<SureChains> priced_sure_chains(const SpeculativeOptions& options,
                                                         const spec::Profile& priced,
                                                         std::int32_t deepest);
[[nodiscard]] std::vector<SureChains> priced_sure_chains(const SpeculativeOptions& options,
                                                         const SpeculationSubject& subject);
inline constexpr std::uint32_t kDeepestSureChain = spec::kMostStoppedDrafts;

} // namespace ninferno::product
