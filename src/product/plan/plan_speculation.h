#pragma once

// The speculation a start would serve with, without the weights: the same resolution and the same
// fallback order as ninferno-serve's --spec auto (serve/generation_service.cpp), each step judged
// by the plan without the weights (runtime/engine/plan_dry_run.h) instead of an Engine build.
//
//   the subject     an artifact on disk (product::speculation_subject, as a start reads it), or a
//                   model not converted yet: the drafter manifest the converter would write
//                   (convert::plan_drafters; a GGUF hub model only with --with-drafters, else the
//                   registry entry of its shape over the drafters it carries, its MTP layers);
//   the choice      the profile's default for the server's thinking flag (product::
//                   served_speculation): drafter, depth, every depth the engine captures, the load
//                   table (lanes -> depth) and the depth it bounds a step of C lanes at, the
//                   watchdog floor, where the profile came from (this GPU's, a similar one's, the
//                   "*" fallback, the built-in drafter's default);
//   the fallbacks   what a start tries when the choice does not fit, in its order: the profile's
//                   fit fallback, the deepest shallower depth that fits, the model's own MTP head,
//                   plain decode; and, with an automatic pool, the pool rule (the drafter leaves
//                   fewer whole contexts than C while plain decode holds more: the MTP head where
//                   its pool prices at least plain decode's over DECISIONS 73's mix, or,
//                   where the facts do not price it, where it holds four fifths of plain
//                   decode's contexts, else plain; product::pool_rule). Each step names
//                   whether it fits; the first that does is what the start serves.

#include "convert/drafters.h"
#include "product/plan/plan_facts.h"
#include "product/speculation/speculation.h"
#include "runtime/engine/plan_dry_run.h"
#include "spec/profile.h"

#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::product {

struct QuantListing; // plan_quants.h

// A model not converted yet, as the dry run sees it.
struct PlannedTarget {
    std::string repo;                 // hub id ("" for a local GGUF or checkpoint)
    PlanSourceFacts facts;
    bool gguf          = true;  // converted from a GGUF
    bool with_drafters = false; // --with-drafters (a GGUF's separate drafters are attached)
    // False (ninferno-serve --drafter-download off): no drafter from a repository of its own is
    // downloaded, so none is planned (a checkpoint's companion and separate drafters included); a
    // conversion kept here with drafters still carries its own.
    bool drafter_downloads = true;
    // The weights planned (spec::weights_identity of the listing's digests, "" unknown) and their
    // quantization label: the key of the lab's speculation pairs and the target's bit class.
    std::string weights;
    std::string quant;
    // The commit the listing was read at ("" unknown): a sibling quantization's measurement of the
    // same commit first, then of the repository's other commits (spec::pair_choice).
    std::string commit;
    // The drafter the user named (--drafter REPO), checked against the model once
    // (convert::check_named_drafter): planned in place of the registry's of its kind
    // (convert::add_named_drafter); one that does not fit is not planned.
    std::optional<convert::PlannedDrafter> named_drafter;
    // The vocabulary fingerprint its conversion will carry (convert::hub_vocab_fingerprint; ""
    // unread): a drafter's tokenizer is compared with it, not only its vocabulary size.
    std::string vocab_fingerprint;
    std::vector<std::uint64_t> pruned_tokens; // convert::DrafterTarget::pruned_tokens
};

// The target as the converter's drafter plan sees it (convert::describe_checkpoint and
// describe_gguf_artifact): repository, lineage (the base models its facts name), engine, shape,
// built-in MTP and components.
[[nodiscard]] convert::DrafterTarget drafter_target_of(const PlannedTarget& target);

// A hub quantization's subject: with `cached`, the conversion kept here that carries drafters
// (convert::cached_conversion_with_drafters), resolved as the start resolves it (its manifest, its
// components, speculation_subject), the drafters the target declares with --with-drafters beside it
// for their memory; without, planned_subject.
[[nodiscard]] SpeculationSubject
hub_quant_subject(const PlannedTarget& target, const spec::GpuKey& gpu,
                  const std::optional<std::filesystem::path>& cached,
                  const std::filesystem::path& spec_profile = {});

// The subject of a planned target: the manifest convert::plan_drafters would give it (each
// drafter a start would attach counted as attached, a component one as embedded), resolved for
// `gpu` with spec::resolve_planned_speculation, its built-in drafter's default when nothing is
// found.
[[nodiscard]] SpeculationSubject planned_subject(const PlannedTarget& target,
                                                 const spec::GpuKey& gpu);

// The speculation subjects of a model not converted yet, one per quantization, as a start resolves
// each (the lab's pairs are of weights, so every row resolves its own). A hub model's separate
// drafters are planned as attached, an axis of the choice: a start attaches them when the choice
// drafts with one (DECISIONS 45) or when without them it would serve another speculation
// (start_attaches_drafters); a local GGUF's start attaches none, so none is planned.
// A quantization converted here with its drafters is planned from that conversion, which the start
// serves (hub_quant_subject). The server's plan without weights and ninferno-ui's plan both plan
// through it.
class PlannedSubjects {
public:
    // The conversion kept here with its drafters of a quantization (convert::
    // cached_conversion_with_drafters), nullopt when none; empty for a model not converted from
    // GGUF files.
    using ConversionOf =
        std::function<std::optional<std::filesystem::path>(const std::string& quant)>;
    // Whether a quantization's own file carries MTP layers (convert::gguf_carries_mtp), nullopt
    // when not read: then the model's facts say. A repository's quantizations differ (unsloth's
    // smallest drop them), and the facts are one file's.
    using MtpOf = std::function<std::optional<bool>(const std::string& quant)>;
    // What a decode round of a quantization's own file reads (GgufTensorTable::round_facts); null
    // while its tensor table is not read: its rounds are then priced as a registry pair's, or not.
    using FileFacts = std::shared_ptr<const spec::RoundFacts>;

    PlannedSubjects(PlannedTarget model, spec::GpuKey gpu, ConversionOf conversion_of,
                    std::filesystem::path spec_profile = {}, MtpOf mtp_of = {});

    // The subject of quantization `quant` ("" for the model read without one) whose files are
    // `weights` (spec::weights_identity of the listing's digests) and hold `read`. A table read
    // after the subject was made makes it again, in its place: a plan reads the tables as it needs
    // them (plan_quants_read).
    [[nodiscard]] const SpeculationSubject& of(const std::string& quant, const std::string& weights,
                                               const FileFacts& read = nullptr);
    // The same quantization's subject as a start without the separate drafters resolves it (no
    // manifest: the registry entry of its shape over its own components, the server's third
    // source); nullptr where a start has no other: a model planned without drafters (a local
    // GGUF), one that has no separate drafter, or a quantization converted here with them (the
    // start serves that conversion).
    [[nodiscard]] const SpeculationSubject* alone(const std::string& quant,
                                                  const std::string& weights);

    // DryRunInputs::subject_of over these subjects, each by the table its row carries (none for a
    // drafter's row); valid while this object lives.
    [[nodiscard]] std::function<const SpeculationSubject*(const QuantListing&)> lookup();

private:
    // A subject and the file facts it was made with.
    struct Kept {
        FileFacts read;
        SpeculationSubject subject;
    };

    [[nodiscard]] PlannedTarget target_of(const std::string& quant, const std::string& weights,
                                          const FileFacts& read) const;

    PlannedTarget model_;
    spec::GpuKey gpu_;
    ConversionOf conversion_of_;
    std::filesystem::path spec_profile_;
    MtpOf mtp_of_;
    std::map<std::string, Kept> made_;
    std::map<std::string, Kept> alone_;
};

// What the memory of a start is laid out by besides its drafter: the KV codec, the sliding rings'
// one, the recurrent state and the prompt chunk. The choice takes them for a drafter; plain decode
// that serves in its place takes its own (#2376). Unset: the options' stand.
struct PlainAxes {
    std::optional<KvCacheStorage> kv;
    std::optional<KvCacheStorage> ring;
    std::optional<RecurrentStateStorage> state;
    std::optional<std::uint32_t> chunk; // with the two below, as StartAxes has them
    bool chunk_by_speed               = false;
    std::uint32_t chunk_narrowed_from = 0;

    [[nodiscard]] bool operator==(const PlainAxes&) const = default;
};

// The options with those axes; the axes `options` have now, to go back to; and whether `axes` would
// change any of them.
void apply_plain_axes(EngineOptions& options, const PlainAxes& axes);
[[nodiscard]] PlainAxes plain_axes_of(const EngineOptions& options);
[[nodiscard]] bool plain_axes_differ(const EngineOptions& options,
                                     const std::optional<PlainAxes>& axes);

// What was asked for: --spec auto (`automatic`), else the explicit settings (backend None: --spec
// none). `thinking` the server's thinking default, `per_request` --spec-select per request.
struct SpeculationAsk {
    bool automatic = true;
    SpeculativeOptions given;
    bool thinking    = true;
    bool per_request = false;
    // --spec-select not given: per request where the subject's measurements say it pays
    // (per_request_pays); per_request_of reads it.
    bool per_request_from_profile = false;
    // An explicit --spec without --draft-tokens: the depth the model's profile runs that backend
    // with on this GPU, else product::default_draft_tokens (ServeOptions::draft_tokens_from_model).
    bool depth_from_profile = false;
    // --spec auto at a choice that drafts: what plain decode runs where it serves in the drafter's
    // place (StartAxes::plain).
    std::optional<PlainAxes> plain;
};

// Whether the converter would add its default proposal head to the target (convert::
// default_proposal): a target whose Engine runs the head (spec::engine_support, Qwen 3.5 and Qwen4)
// with the default ranking found, and its MTP layers under a
// speculation that may draft with MTP (auto, or MTP asked), or a DFlash or DFlash2 companion the
// registry declares under one that may draft with it.
// Local facts only: the plan reads the quantizations' heads only when one is planned.
[[nodiscard]] bool default_proposal_possible(const PlannedTarget& target, const SpeculationAsk& ask);

// Whether the plan runs each request at its own thinking flag's choice: --spec-select's, or,
// left to the profile, per_request_pays for `subject` (as GenerationService decides it).
[[nodiscard]] bool per_request_of(const SpeculationAsk& ask, const SpeculationSubject* subject);

struct SpeculationFallbackStep {
    std::string step;  // profile | fit_fallback | shallower | head | plain | pool_head | pool_plain
    std::string label; // "dflash2:7", "plain"
    bool tried  = false; // the start would reach this step
    bool fits   = false; // the plan without the weights fits with it
    bool served = false; // the step a start ends on
    std::string note;
};

struct SpeculationReport {
    std::string ask; // "auto" | "none" | the explicit label
    // What the start would serve with: plain when nothing speculates.
    SpeculativeOptions engine;
    std::string label = "plain";
    std::string drafter, drafter_kind;
    std::string source; // where the profile came from (the resolution's words)
    // own (this GPU's profile) | similar (another GPU's standing in) | generic (the "*" profile) |
    // builtin (the built-in drafter's untuned default) | explicit (--spec) | none
    std::string basis = "none";
    std::vector<std::int32_t> depths;  // the depths the engine captures
    std::vector<spec::LoadBound> load; // the profile's load table (after the stand-in cap)
    std::string load_basis;            // measured | facts | literal | none
    // The depth a step of C lanes runs at under the load table (0: plain), C the asked concurrency.
    std::int32_t depth_at_concurrency = 0;
    // The side drafts its launches give a row, by depth and rows (DryRunPlan::side_drafts).
    std::vector<SideDrafts> side_drafts;
    // Its launches whose chains stop themselves (DryRunPlan::sure_chains).
    std::vector<SureChains> sure_chains;
    std::vector<SpeculationFallbackStep> fallbacks;
    std::vector<std::string> notes;
    // SpeculationSubject::ranking_found, and why the drafters read the target's full output head
    // ("": they do not, or their family has no short one). A start says the same in its log.
    std::optional<bool> ranking_found;
    std::string full_head;
    // The profile's choice for requests with thinking and for those without (its configuration
    // and gain, 0 when not measured), and whether each request runs its own (per_request_of): what
    // a thinking default changes, shown beside the served speculation. Empty with no profile.
    struct ThinkingVariant {
        std::string label;  // "dflash:15", "plain"
        double speedup = 0; // decode against plain decode's, as measured (0: not measured)
    };
    std::optional<ThinkingVariant> with_thinking, without_thinking;
    bool per_request = false;
    // Under --spec auto, what a round of each measured configuration costs in the resolved
    // profile (spec::profile_round_costs, plain decode steps a round): the facts' R(k) where the
    // source says the rounds were priced from the weights' bytes, else the measuring card's.
    // Empty with no profile.
    std::map<std::string, double> round_cost;
    // Under --spec auto, what facts_load multiplies into the load bounds: per configuration label,
    // R_1 / R_C at each stream count it prices (spec::Profile::joint_scale) and the one-request
    // gain over the mix (spec::measured_gain, every section; absent where not measured). Empty
    // with no profile or no price.
    std::map<std::string, std::map<std::int32_t, double>> joint_scale;
    std::map<std::string, double> gains;
    // Under --spec auto, what its side drafts weigh: spec::Profile::side_price.
    std::map<std::string, std::map<std::int32_t, std::vector<double>>> side_price;
    // Which table the load bounds are (#1350): "per_choice" (facts_load: each choice the Engine
    // runs at its own depth and sections, `gains` the overall default's) or "one_configuration"
    // (served_load without a per-request choice: the served configuration on each group of
    // sections its requests decode, spec::facts_load_one). For the latter, `section_gains` holds
    // the gains that table takes: per group ("thinking" where the server thinks, "answer": math,
    // code and prose), per configuration label, spec::measured_gain over that group. Empty under
    // a given --spec or with no price.
    std::string load_rule;
    std::map<std::string, std::map<std::string, double>> section_gains;
};

// Whether the speculation `report` serves drafts with one of `subject`'s separate drafters
// (attached_drafters): its backend, or, each request its own, either thinking flag's; never with
// a drafter file given (--drafter: it drafts in their place). What decides
// whether a start attaches a GGUF hub model's separate drafter when --with-drafters does not.
[[nodiscard]] bool uses_attached_drafter(const SpeculationSubject& subject,
                                         const SpeculationReport& report);

// Whether a start of a GGUF hub model attaches its separate drafters when --with-drafters does
// not ask: the speculation `with` (planned with them attached, as PlannedSubjects plans a hub
// model and the server resolves once they are) drafts with one (uses_attached_drafter); or it
// speculates and `alone` (the same plan over PlannedSubjects::alone, what a start without them
// serves) is another speculation: the profile resolved with them (a row measured on the artifact
// that carries them, a lab pair measured with them) is reached only when they are there (#1462).
// At one stream (`streams`, spec::GpuKey::streams: 0 is one), never where the resolved profile
// drafts with an attached drafter, the speculation served does not run it (it does not fit at the
// planned context, #1508) and `alone` serves the same configurations (the profile's measured fit
// fallback): a start downloads no drafter it would not run. Several streams keep the comparison.
// `alone` nullptr: a start has no other.
[[nodiscard]] bool start_attaches_drafters(const SpeculationSubject& subject,
                                           const SpeculationReport& with,
                                           const SpeculationReport* alone,
                                           std::uint32_t streams = 1);

// The plan of a model with the speculation a start ends on, and the report of how it got there.
struct PlannedSpeculation {
    runtime::DryRunPlan plan; // the plan with the served speculation (plain when none)
    SpeculationReport speculation;
};

// Whole contexts of the asked (explicit) context `plan`'s automatic KV pool holds, as the pool
// rule reads them; 0 when the pool or the context is automatic.
[[nodiscard]] std::uint32_t pool_whole_contexts(const runtime::DryRunPlan& plan,
                                                const EngineOptions& options);

// The draft head a run of `speculative` drafts with on a target of `model`: the proposal head it
// holds (an artifact's, or the one its conversion adds: PlanModelFacts::proposal_bytes) under a
// drafter it serves and no separate drafter, as the start's model_draft_head sets it; else as
// given. The family planner sizes the restricted head's logits.
[[nodiscard]] ProposalHead planned_proposal_head(const runtime::PlanModelFacts& model,
                                                 const SpeculativeOptions& speculative) noexcept;

// The separate drafter of a start that serves `speculative`, in the model's facts: its weights and
// state are uploaded beside the target (an artifact of its own: Gemma 4's assistant, gpt-oss's
// DFlash). One named by the options, or, before a conversion names its path (an explicit --spec
// with --with-drafters), one the drafter plan takes from its own repository for this backend
// (attached, or embedded as a component). None: `m` stays as it is.
void attach_drafter(runtime::PlanModelFacts& m, const SpeculationSubject* subject,
                    const SpeculativeOptions& speculative, std::uint64_t drafter_bytes,
                    const std::optional<models::DrafterStateShape>& drafter_state);

// The subject with its rounds priced at the output heads that a start of `options` reads
// (spec::GpuKey::whole_heads): in each mode, plain decode among them, the plan gives the head's
// bound its memory (runtime::plan_gives) or refuses it. A drafter takes memory of its own, so one
// may have room for the bound where another has none; then no drafter is priced with it. nullopt
// where no mode is refused: `subject` stands.
[[nodiscard]] std::optional<SpeculationSubject>
subject_by_memory(const SpeculationSubject& subject, const runtime::PlanModelFacts& model,
                  const runtime::PlanDeviceFacts& device, const EngineOptions& options,
                  const SpeculationAsk& ask, std::uint64_t drafter_bytes = 0,
                  const std::optional<models::DrafterStateShape>& drafter_state = std::nullopt);

// The same for the start of a converted artifact on the device of `options`.
[[nodiscard]] SpeculationSubject subject_by_memory(SpeculationSubject subject,
                                                   const EngineOptions& options,
                                                   const SpeculationAsk& ask);

// Runs the start's order over the dry run: `options` the Engine options the server builds with no
// speculation chosen yet (its --spec settings in options.speculative for an explicit --spec),
// `facts` the target's (the drafter's weights are added for a separate drafter when known:
// `drafter_bytes`, and a DFlash drafter's state, `drafter_state`, read from its config before it is
// downloaded), `subject` from speculation_subject or planned_subject (nullptr: no profile at all,
// as for an explicit --spec).
[[nodiscard]] PlannedSpeculation
plan_with_speculation(const PlanSourceFacts& facts, const runtime::PlanDeviceFacts& device,
                      const EngineOptions& options, const SpeculationSubject* subject,
                      const SpeculationAsk& ask, std::uint64_t drafter_bytes = 0,
                      const std::optional<models::DrafterStateShape>& drafter_state = std::nullopt);

// The profile key of a device from its facts (a named board's what-if: core/device_class.h
// synthetic_device_class from its PCI id, architecture and SMs, the facts table's rates), as
// spec::gpu_identity builds it for a CUDA device.
[[nodiscard]] spec::GpuKey gpu_key_of(const runtime::PlanDeviceFacts& device);

[[nodiscard]] nlohmann::json to_json(const SpeculationReport& report);

} // namespace ninferno::product
