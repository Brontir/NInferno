#pragma once

// The configuration choice (product/choice/choice.h) at a model's weights, from the facts the plan
// without the weights reads (plan_facts.h) and its own memory: each candidate's own context per
// stream is the dry run's (own_context_of) at that KV codec, activation mode and state. One code
// path for ninferno-serve's start (the axes the user left automatic), --plan --no-load, and
// ninferno-ui's /api/plan.

#include "product/choice/choice.h"
#include "product/plan/plan_quants.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::product {

// The quantization as the choice prices it, from the facts: its label (`label`, else the facts'
// quant_label: an artifact's recorded source), the bits per weight over the target's elements (its
// own DFlash drafter left out), the bytes one decode step reads (the trunk: neither the MTP layers
// nor the own drafter), its activation routes. One rule for a hub row, the CLI's plan and a start.
[[nodiscard]] choice::QuantOption quant_option_of(const PlanSourceFacts& facts,
                                                  const std::string& label = "");
// The choice's facts of a model (its shape, the bytes a step reads per storage) and of a card.
[[nodiscard]] choice::ModelFacts choice_model_of(const PlanSourceFacts& facts);
[[nodiscard]] choice::CardFacts choice_card_of(const spec::GpuKey& gpu);
// The model's MoE step routes on `device` (choice::ModelFacts::moe_routes, #616 step 7): the
// registered MoE route query (runtime::set_plan_moe_route_query: the op's own) over the facts'
// routed layers, each kind's routed bytes at the kernels the op answers for it (Unknown where it
// does not), the answers kept per rows and activations. Left unset where no query is registered
// (a program that does not link the Ops: ninferno-ui), the model is dense, or the facts list no
// routed layers. Where the model is an MoE and either no query is registered or the facts list no
// routed layers (a hub row priced from another quantization's header, #799), it marks the model
// (ModelFacts::moe_route_unqueried): its decode estimates are Transferred past one row.
void with_moe_routes(choice::ModelFacts& model, const PlanSourceFacts& facts,
                     const runtime::PlanDeviceFacts& device);
// The kernels the model's trunk linears prefill on, on `device` (choice::ModelFacts::
// prefill_routes, #613 PR-9): the registered prefill route query (runtime::
// set_plan_prefill_route_query: the generic selector's route_query), the answers kept per linear
// shape and format, tokens and activations. Left unset where no query is registered (a program
// that does not link the Ops: ninferno-ui) or the device has no compute capability: the prefill
// then prices the kernels its tile laws assume.
void with_prefill_routes(choice::ModelFacts& model, const runtime::PlanDeviceFacts& device);
// A prompt token prefilled in chunks of a given size, in one request's plain decode steps, as the
// configuration choice prices both on `device` (#1531): its prefill rate at DECISIONS 73's short
// prompt and that chunk, against its plain decode rate at one stream. The pool rule weighs each
// pool's prefill chunk by it (a survival rung's 128 against plain decode's 1024). nullopt where
// the choice prices neither (no rate). `storages`: the candidate the pool runs at (its KV, ring,
// recurrent state and activations: candidate_storages_of); its chunk is each asked one.
[[nodiscard]] std::function<std::optional<double>(std::uint32_t chunk)>
prefill_token_price_of(const PlanSourceFacts& facts, const runtime::PlanDeviceFacts& device,
                       const spec::GpuKey& gpu, const choice::Candidate& storages);

// The configuration choice's candidate of an Engine built with `options` (Codex on #1533): its
// activations and sliding rings, its KV and recurrent state as asked or, where automatic, the
// family's on a GPU of `compute_capability` (runtime::plan_family_storage; the state FP32 under
// --activations exact). Plain decode, the default chunk.
[[nodiscard]] choice::Candidate candidate_storages_of(const PlanSourceFacts& facts,
                                                      const ninferno::EngineOptions& options,
                                                      int compute_capability);

// EngineOptions::prompt_rate for an Engine built with `options`: the rate of the same price, at its
// chunk and with all weights in Device memory; 0 where the choice has none.
[[nodiscard]] double prompt_rate_of(const PlanSourceFacts& facts,
                                    const runtime::PlanDeviceFacts& device, const spec::GpuKey& gpu,
                                    const ninferno::EngineOptions& options);

// What a start planned as `planned` takes for the request mix (DECISIONS 73) with every request
// asked for at once: the prompts at the chunk of its rung, the answers at its drafter's rate there
// (spec::start_rate) and, under the expert offload, the copies of the experts its cache lacks.
// Estimates on this board: two starts of one model on it compare by them. nullopt where it does not
// fit, or no price holds its speculation or its prompts. `label`: the quantization's, as
// choose_at_weights takes it: the prompts' kernels are priced by it where the facts name no format.
[[nodiscard]] std::optional<double> start_seconds(const PlanSourceFacts& facts,
                                                  const DryRunInputs& inputs,
                                                  const PlannedSpeculation& planned,
                                                  const std::string& label);

// What a start planned as `planned` holds, for the comparison of two (offload_for_room,
// offload_for_price).
struct StartPlan {
    bool fits = false;
    runtime::PlanRung rung;
    std::uint32_t concurrency = 1;
    bool holds_requests       = false; // kWholeModelLaneTokens each (request_need)
    bool holds_one            = false; // one request's context, asked for or of the mix
    std::uint64_t need_pages  = 0;     // of KV, for all of them
    // Under the expert offload: the routed experts it pins in system RAM, 0 where the host cannot
    // pin every one of them, and whether its cache holds them all (the whole model on the card).
    std::uint64_t pinned_expert_bytes = 0;
    bool every_expert_held            = false;
    std::function<std::optional<double>()> seconds; // start_seconds, priced when asked
};

// Whether `rung` holds one request: the context asked for, and of an automatic one the longest
// request of the mix, since that start promises no request more (DECISIONS 531).
[[nodiscard]] bool holds_one_request(const runtime::PlanRung& rung,
                                     const runtime::RequestNeed& need,
                                     bool automatic_context) noexcept;

[[nodiscard]] StartPlan start_plan(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                                   PlannedSpeculation planned, const std::string& label);
// The start of `inputs` with every axis that `pins` leaves to the choice at its least memory: the
// narrowest KV codec and state, plain decode. Where that holds too little, so does any choice.
[[nodiscard]] StartPlan start_at_least_memory(const PlanSourceFacts& facts,
                                              const DryRunInputs& inputs, const ChoicePins& pins);

// Why a start without --expert-offload keeps the experts in system RAM by itself (DECISIONS 469);
// "" where the whole model stays on the card. Only where the host can pin every expert
// (pinned_host_limit, which leaves the rest of the host its share).
//
// For room: the whole model at its least memory (`least`) does not fit, or does not hold what the
// requests need and the offload holds more. A whole start that holds less than that by its own
// choice has given the room to a drafter (the pool rule): no reason. Where the whole model holds
// one request's context, the requests it has no room for wait and are served all the same: the
// offload may then be priced slower than `whole`, its own start, by as many times as it holds more
// of the need, and no more (DECISIONS 509). Without a price, room decides.
[[nodiscard]] std::string offload_for_room(const StartPlan& least, const StartPlan& offloaded,
                                           const std::function<StartPlan()>& whole);
// For price: the offload is priced faster for the requests than the whole model's own start, by
// more than the two prices err against each other.
[[nodiscard]] std::string offload_for_price(const StartPlan& whole, const StartPlan& offloaded);

// The drafter axis: beside plain decode, one option per speculation
// mode the subject's profile chose or measured and its Engine runs. A profile with measurements
// (a lab pair's, a local tune's) chooses each mode again over that mode's measurements alone; one
// without offers its own choice. Each option carries the served speculation a start of it runs
// (served_speculation over the profile of that mode); its gain, load gains and joint price are
// those of the choice that start runs for the server's thinking flag (the profile's served choice
// where the Engine cannot run its own: served_choices), and the streams from which its load
// table decodes plainly.
//
// The default (the drafter the choice keeps where the worth does not decide the axis) is the one a
// server of `concurrency` streams gains most with over the loads it runs (#1412, DECISIONS 117,
// 334): each option's load_price, its served table's depth and gain at each load, 1, 2, 4, ... and
// `concurrency`, over the whole mix, where every option is priced at every load (`by_load`: the
// worth then weighs plain decode against that default only). The subject's own served choice
// (`profile_drafter`) stays the default otherwise, and where no option is strictly faster.
struct DrafterAxis {
    std::vector<choice::DrafterOption> options;
    std::vector<ServedSpeculation> served;
    std::size_t default_drafter = 0; // the default above (0: plain)
    std::size_t profile_drafter = 0; // the subject's own served choice (0: plain)
    // The default was ranked by the load price (every option priced at every load): where
    // the worth decides, it decides plain decode against drafting, and the load price among the
    // drafters that beat plain decode (choice::ModelFacts::drafter_load_price).
    bool by_load = false;
    // Each option's load_price at `concurrency` (nullopt: not priced), beside `options`.
    std::vector<std::optional<double>> load_price;
    // The same at `concurrency` alone: a drafter that loses more than spec::kAskedLoadLoss there
    // to another one is not the default, whatever it wins below (DECISIONS 390).
    std::vector<std::optional<double>> asked_price;
};

//
// `offload`: under the expert offload each option is priced with its misses at the cache its own
// start has, against the plain step of a start without a drafter (offload_price, DECISIONS 341): a
// drafter's round is ranked by what it takes on this machine, not by the DRAM's rate alone.
[[nodiscard]] DrafterAxis
drafter_axis(const SpeculationSubject& subject, const SpeculationAsk& ask,
             std::uint32_t concurrency                                                 = 1,
             const std::optional<std::pair<spec::OffloadPrice, spec::GpuKey>>& offload = {});

// One KV codec as a start of this model would take it (--kv-dtype): allowed or why not, from the
// engine's own rules: the family's codecs (choice::allowed_axes; the ring decoders, Gemma 4 and
// Nemotron-H keep BF16 or FP8: validate_state_storage) and, for the Qwen paged pool, the head
// width its layout takes (core/paged_kv_storage.h paged_kv_storage_layout). `slow_on_card`: the
// codec runs, but this card widens FP8 codes in software (no E4M3 instructions below sm_89). The
// Gemma 4 / dense one-byte rows on sm_75..88 hold int8 codes (gemma4_rows_int8_on) and are not
// widened in software, so they are not slow_on_card; their measured trade (slower prefill, and
// on Turing a slower decode) is the plan's estimate, not this flag.
struct KvOption {
    KvCacheStorage codec = KvCacheStorage::BFloat16;
    bool allowed         = true;
    std::string why_code; // "" | family_codec | head_width | shape_unknown
    std::string why;      // English, "" when allowed
    bool slow_on_card = false;
};

struct ServedChoice {
    // The drafter axis's options (their gains, measured or not), beside `drafters`.
    std::vector<choice::DrafterOption> drafter_options;
    // Each option's price over the server's loads (DrafterAxis::load_price), the profile's own
    // option and the axis's default (1-based; 0: plain).
    std::vector<std::optional<double>> drafter_load_price;
    std::vector<std::optional<double>> drafter_asked_price; // DrafterAxis::asked_price
    std::size_t profile_drafter = 0;
    std::size_t default_drafter = 0;
    choice::QuantOption quant; // the quantization planned
    choice::Task task;
    choice::Choice choice;
    // Where that drafts under --spec auto, the same choice without a drafter: what plain decode
    // runs where a start puts it in the drafter's place.
    std::optional<choice::Choice> plain;
    // The depth the quant table's estimates take (a quarter of the asked context or of Auto's
    // first step), and the chosen candidate's decode there.
    std::uint32_t depth         = 0;
    double decode_at_depth      = 0;
    // The prefill's tail calls the estimate priced (choice::ModelFacts::prompt_tail_calls).
    std::uint32_t prompt_tail_calls = 0;
    // The drafter axis's speculations (choice::ModelFacts::drafters, in its order): what a start of
    // each would run. Empty without a speculation subject.
    std::vector<ServedSpeculation> drafters;
    // The activation modes the model's family runs (choice::allowed_axes), pinned or not.
    std::vector<ActivationMode> allowed_activations;
    // Every KV codec a start of this model takes or refuses, and why (kv_options on this card).
    std::vector<KvOption> kv_options;
    // The model's family (choice::ModelFacts::family: the answer scale's key) and whether the
    // quantization's accuracy term may decide between quantizations (choice::quant_authority).
    std::string family;
    choice::QualityAuthority quant_authority = choice::QualityAuthority::Unknown;
};

// How a choice plans each candidate's memory: its exact own context per stream (the longest it
// holds: what a caller shows), only whether it holds each of Auto's steps (one plan a step: enough
// to pick), or not at all (every candidate fits: the best worth the weights could reach, a bound).
enum class OwnContext : std::uint8_t { Exact, Steps, Unbounded };

// The choice at `facts`' own weights with `inputs`' options, the pinned axes kept. nullopt: the
// model's shape is unknown (nothing to plan). `row_tier`: the quantization rule's view of a row
// (plan_quants): a drafter of no own context is admitted only on an automatic pool above the
// floor quality, as before DECISIONS 116, so the rule's tiers do not move for a drafter only the
// start admits; a start's choice (the default) admits it on any rung that serves it at the asked
// context (below the floor quality, one stream's plan; DECISIONS 116), or at a shorter one of
// Auto's steps than plain decode holds (choice::Task::first_step, DECISIONS 188), and plan_quants
// plans the row it chose at that choice.
[[nodiscard]] std::optional<ServedChoice>
choose_at_weights(const PlanSourceFacts& facts, const DryRunInputs& inputs, const ChoicePins& pins,
                  const std::string& label = "", OwnContext memory = OwnContext::Exact,
                  bool row_tier = false);

// What a start takes from a choice: the axes the user left automatic, each where the model has it
// (a recurrent state, sliding rings). One mapping for ninferno-serve and the CLI.
struct StartAxes {
    std::optional<KvCacheStorage> kv;
    std::optional<KvCacheStorage> ring;
    std::optional<RecurrentStateStorage> state;
    std::optional<ActivationMode> activations;
    std::optional<std::uint32_t> chunk; // the widest prefill chunk
    // The choice decided `chunk` (choice::Choice::chunk_by_speed: an MoE's chunk on a generation
    // whose shares it was measured on, Ada and GB20x): no wider automatic rung takes its place
    // (EngineOptions::prefill_chunk_widens, #1483). Else `chunk` is the default that stood, and
    // the ladder's widest automatic chunk still applies.
    bool chunk_by_speed = false;
    // The usual chunk where the choice narrowed `chunk` (for the drafter, or for a longer request
    // on its last step): the start may widen it up to that
    // (EngineOptions::prefill_chunk_narrowed_from, DECISIONS 197).
    std::uint32_t chunk_narrowed_from = 0;
    // The speculation mode the choice took (None: plain decode), where it chose a drafter: a
    // --spec auto start serves its profile chosen again for that mode (subject_of_mode).
    std::optional<spec::Mode> drafter;
    // What plain decode runs where the start puts it in that drafter's place (ServedChoice::plain):
    // the start of --spec none, but for the activations, which stay: the weights may be loading for
    // them.
    std::optional<PlainAxes> plain;
    // Why the start keeps the experts in system RAM by itself, as --expert-offload auto
    // (offload_for_room, offload_for_price); "": as the options say.
    std::string offload_why;
};
[[nodiscard]] StartAxes start_axes(const ServedChoice& served, const ChoicePins& pins);

// Why a start refuses `mode` for this model ("" when its family runs it): --activations int8 is
// the Qwen 3.5/3.6 families' only (choice::allowed_axes, the engine's refuse_qwen_only_options).
// One check for ninferno-serve's start, its plan without the weights and ninferno-ui's plan and
// launch.
[[nodiscard]] std::string activation_refusal(const PlanSourceFacts& facts, ActivationMode mode);
// A start of `artifact` with --activations `mode` given: throws std::invalid_argument with
// activation_refusal's words when the model's family does not run it (before any weight loads).
void refuse_unrun_activations_at_start(const std::filesystem::path& artifact, ActivationMode mode);

// Every --kv-dtype codec in kKvCacheStorageNames' order, on a card of `compute_capability` (0:
// no card: no slow flag).
[[nodiscard]] std::vector<KvOption> kv_options(const PlanSourceFacts& facts, int compute_capability);
// Why a start refuses KV codec `kv` for this model ("" when it runs).
[[nodiscard]] std::string kv_refusal(const PlanSourceFacts& facts, KvCacheStorage kv);
// A start of `artifact` with --kv-dtype `kv` given: throws std::invalid_argument with
// kv_refusal's words when the model does not run it (before any weight loads).
void refuse_unrun_kv_at_start(const std::filesystem::path& artifact, KvCacheStorage kv);

// Why a start refuses an explicit --spec for this model ("" when it runs it, or under --spec auto,
// or the model type is unread): a backend or depth its Engine family does not run
// (spec::engine_support, which every family's validate_options is held to).
[[nodiscard]] std::string spec_refusal(const PlanSourceFacts& facts, const SpeculationAsk& ask);
// A start of `artifact` with an explicit --spec (`given`, as the user gave it): throws
// std::invalid_argument with spec_refusal's words when the model does not run it, before any
// weight loads (#1473: --spec dflash2 --lm-head-draft on a head that serves MTP only died at load
// on an internal tensor name).
void refuse_unrun_spec_at_start(const std::filesystem::path& artifact,
                                const SpeculativeOptions& given);

// What a start refuses of the pins (inputs.pins: --activations, --kv-dtype), of an explicit --spec
// and of --expert-offload for this model: {code, words}, code "" when it runs them. Codes:
// spec_not_run, activations_not_run, kv_not_run, expert_offload_not_run.
struct PinRefusal {
    std::string code;
    std::string why;
};
[[nodiscard]] PinRefusal pin_refusal(const PlanSourceFacts& facts, const DryRunInputs& inputs);
// A plan whose pins the model does not run (pin_refusal): refused (fits false, refused_code the
// refusal's code, the reason in words). Unchanged otherwise.
void refuse_unrun_pins(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                       PlannedSpeculation& planned);

// The free memory a start would find now from what NVML reports free outside any process: less
// the CUDA context the start itself creates first (runtime::plan_idle_context_bytes, the idle
// plan's rule), as ninferno-serve's free_now is read after its context exists (cudaMemGetInfo).
[[nodiscard]] std::uint64_t plan_free_now_of_nvml(std::uint64_t nvml_free_bytes,
                                                  const runtime::PlanDeviceFacts& device) noexcept;
// The plan a start right now would get: `inputs` (an idle card's plan inputs) with the device's
// free memory now, at the storages and drafter the choice (`served`, nullptr: none) takes, the pins
// a start refuses refused. The configuration choice itself stays the idle card's (choose_at_weights:
// the KV codec, activations and drafter do not move with another process's share); the ladder's
// rung and the context do. One code for ninferno-serve's plan without the weights and ninferno-ui.
[[nodiscard]] PlannedSpeculation plan_now(const PlanSourceFacts& facts, const DryRunInputs& inputs,
                                          const ServedChoice* served, const ChoicePins& pins,
                                          std::uint64_t free_now_bytes);
// plan_now as JSON: free_now_bytes, fits_now, context_now (each stream's, 0 when it does not
// fit), rung_now and rungs, private_contexts_now, reason_now and reason_code_now.
[[nodiscard]] nlohmann::json plan_now_json(const PlannedSpeculation& now, std::uint64_t free_now_bytes);

// The plan without the weights of an artifact on disk, as its start plans it: the artifact's facts
// and speculation subject (`spec_profile`: a tune named, else none), `inputs`' device, GPU key,
// options, ask and pins; the pins a start refuses refused; the configuration choice for the axes
// left automatic and the plan at its storages and drafter. One code for the CLI's --plan
// --no-load and ninferno-ui's /api/plan?artifact= ("My models": a start again, planned first).
struct ArtifactPlan {
    PlanSourceFacts facts;
    std::unique_ptr<SpeculationSubject> subject; // what inputs.subject points to
    DryRunInputs inputs;
    PlannedSpeculation planned;
    std::optional<ServedChoice> served;
};
[[nodiscard]] ArtifactPlan plan_artifact(const std::filesystem::path& artifact, DryRunInputs inputs,
                                         const std::filesystem::path& spec_profile = {});
// Its ninferno-dry-plan/1 document (source the artifact's path) with the choice.
[[nodiscard]] nlohmann::json artifact_plan_document(const ArtifactPlan& plan, const std::string& source);

// The inputs with the storages a start of the choice runs (StartAxes' KV codec, state, rings,
// activations and widest chunk, the axes the user left automatic; not the drafter).
[[nodiscard]] DryRunInputs inputs_at_choice(const DryRunInputs& inputs, const ServedChoice& served,
                                            const ChoicePins& pins);
// The plan a start serves at the configuration choice: `planned` planned again at the storages the
// choice took for the axes left automatic (the KV codec, state, rings and activations a start sets:
// apply_start_axes) where they differ from the ones it was planned at, and, under --spec auto, with
// the choice's drafter (StartAxes::drafter) where that differs, plain decode said so. One code for
// ninferno-serve's plan without the weights, the CLI's and ninferno-ui's.
[[nodiscard]] PlannedSpeculation plan_at_choice(const PlanSourceFacts& facts,
                                                const DryRunInputs& inputs,
                                                const ServedChoice& served, const ChoicePins& pins,
                                                PlannedSpeculation planned);
// The axes set on a start's Engine options (the KV codec then no longer automatic, the state
// likewise).
void apply_start_axes(EngineOptions& options, const StartAxes& axes);

// The choice for an artifact on disk a process starts on CUDA device `device` with `options` (its
// Engine options as built, the speculation `ask` as given): the artifact's facts, the device's
// own. nullopt with `why` when the device or the artifact cannot be read.
[[nodiscard]] std::optional<ServedChoice>
choose_for_artifact(const std::filesystem::path& artifact, int device, const EngineOptions& options,
                    const SpeculationAsk& ask, const std::string& spec_profile,
                    const ChoicePins& pins, std::string* why);

// The inputs with a candidate's KV codec, ring, state and activation mode pinned.
[[nodiscard]] DryRunInputs inputs_with(const DryRunInputs& inputs, const choice::Candidate& c);

// "choice | KV int8, activations fast, state f16: <why>" (one line, English), and the same as JSON
// (docs/reference/serving.md, "choice"): the chosen candidate, its estimates, and every
// alternative of each axis with what it would change.
[[nodiscard]] std::string choice_line(const ServedChoice& served);
[[nodiscard]] nlohmann::json choice_json(const ServedChoice& served);

} // namespace ninferno::product
