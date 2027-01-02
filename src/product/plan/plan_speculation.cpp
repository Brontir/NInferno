#include "product/plan/plan_speculation.h"

#include "convert/cache.h"
#include "convert/checks.h"
#include "convert/drafters.h"
#include "core/hub_revision.h"
#include "core/device_class.h"
#include "product/choice/choice.h"
#include "product/plan/plan_choice.h"
#include "product/plan/plan_quants.h"
#include "product/speculative_options.h"
#include "runtime/engine/kv_capacity.h"
#include "spec/engine_support.h"
#include "spec/manifest.h"
#include "spec/pairs.h"
#include "spec/registry.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <set>
#include <string>
#include <utility>

namespace ninferno::product {

namespace {

using Json = nlohmann::json;

// The registry's engine of a family (the drafter plan's DrafterTarget::engine,
// the choice's family): the start's (Qwen4 included, #1386).
std::string engine_of(std::string_view model_type) {
    return std::string(spec::engine_family_of(model_type));
}

// The registry's drafter kind a mode drafts with in a family.
std::string drafter_kind_of(spec::Mode mode, std::string_view engine) {
    switch (mode) {
    case spec::Mode::Mtp:
        return engine == "gemma4"       ? "gemma4_assistant"
               : engine == "nemotron_h" ? "nemotron_h_mtp"
                                        : "mtp";
    case spec::Mode::DFlash:
        return "dflash";
    case spec::Mode::DFlash2:
        return "dflash2";
    default:
        return {};
    }
}

// The bounds of a profile's table the Engine took (SpeculativeOptions::load), as the registry's.
std::vector<spec::LoadBound> bounds_of(const std::vector<SpeculationLoad>& load) {
    std::vector<spec::LoadBound> out;
    for (const SpeculationLoad& bound : load) {
        out.push_back(
            {.lanes = static_cast<std::int32_t>(bound.lanes),
             .depth = static_cast<std::int32_t>(bound.draft_tokens),
             .width = bound.draft_width == DFlashDraftWidth::Block    ? spec::DraftWidth::Block
                      : bound.draft_width == DFlashDraftWidth::Drafts ? spec::DraftWidth::Drafts
                                                                      : spec::DraftWidth::Default});
    }
    return out;
}

// A step of `lanes` rows under the load bounds (Engine: the last bound at or below the lanes).
std::int32_t depth_at(const SpeculativeOptions& engine, std::uint32_t lanes) {
    if (engine.backend == SpeculativeBackend::None) { return 0; }
    const auto own     = static_cast<std::int32_t>(engine.draft_tokens);
    std::int32_t depth = own;
    for (const SpeculationLoad& bound : engine.load) {
        if (bound.lanes > lanes) { break; }
        depth = std::min(own, static_cast<std::int32_t>(bound.draft_tokens));
    }
    return depth;
}

// The whole contexts of an automatic pool (GenerationService's whole_contexts; 0: it is explicit).
std::uint32_t whole_contexts_of(const runtime::DryRunPlan& plan, const EngineOptions& options) {
    const runtime::DryRunRung* chosen = plan.chosen();
    if (chosen == nullptr || options.kv_capacity.mode != KvCapacityMode::Automatic ||
        chosen->rung.max_context == 0) {
        return 0;
    }
    return static_cast<std::uint32_t>(static_cast<std::uint64_t>(chosen->rung.kv_pages) *
                                      runtime::kAutomaticContextGrain / chosen->rung.max_context);
}

// Those the pool rule weighs a drafter's pool by (GenerationService's pool_contexts): 0 where an
// automatic context was sized with the pool, but for one on a survival rung.
std::uint32_t pool_contexts_of(const runtime::DryRunPlan& plan, const EngineOptions& options) {
    const runtime::DryRunRung* chosen = plan.chosen();
    if (options.max_context_automatic && chosen != nullptr && !chosen->rung.survival) { return 0; }
    return whole_contexts_of(plan, options);
}

// The pool as the pool rule reads it: its whole contexts, its KV tokens, pages of one grain each,
// the asked context, whether the rung is a survival one, its prefill chunk and whether an automatic
// context is below the plan's floor, as the server's pool_size reads it.
PoolSize pool_size_of(const runtime::DryRunPlan& plan, const EngineOptions& options) {
    const std::uint32_t contexts = whole_contexts_of(plan, options);
    if (contexts == 0) { return {}; }
    return {.contexts = contexts,
            .tokens   = static_cast<std::uint64_t>(plan.chosen()->rung.kv_pages) *
                      runtime::kAutomaticContextGrain,
            .context     = static_cast<std::uint32_t>(plan.chosen()->rung.max_context),
            .survival    = plan.chosen()->rung.survival,
            .chunk       = plan.chosen()->rung.prefill_chunk,
            .below_floor = options.max_context_automatic && plan.chosen()->rung.survival &&
                           plan.chosen()->rung.max_context < runtime::kPlanContextFloor};
}

std::string label_of(const SpeculativeOptions& speculative) {
    if (speculative.backend == SpeculativeBackend::None) { return "plain"; }
    return std::string(speculative_backend_name(speculative.backend)) + ":" +
           std::to_string(speculative.draft_tokens);
}

// Where the served profile came from (ServedSpeculation::basis, set where it was resolved).
std::string basis_of(const ServedSpeculation& served) {
    return served.basis.empty() ? std::string("own") : served.basis;
}

// The components a planned target's artifact carries before its drafters: the text, and its own MTP
// layers where it has them.
std::set<std::string> own_components(const PlanSourceFacts& facts) {
    std::set<std::string> out{"text"};
    if (facts.shape.builtin_mtp) { out.insert("mtp"); }
    return out;
}

// The shape the registry matches a target by.
spec::Geometry geometry_of(const PlanSourceFacts& facts) {
    return {facts.shape.hidden_size, facts.shape.num_hidden_layers, facts.shape.vocab_size};
}

} // namespace

convert::DrafterTarget drafter_target_of(const PlannedTarget& target) {
    const PlanSourceFacts& facts = target.facts;
    convert::DrafterTarget t;
    t.repo    = target.repo;
    t.lineage = facts.shape.base_models; // a GGUF's general.base_model, a model card's entries
    t.engine       = engine_of(facts.model.model_type);
    t.architecture = facts.model.architecture;
    t.geometry     = geometry_of(facts);
    if (facts.shape.revisit_share > 0) {
        t.layer_visits = static_cast<std::uint64_t>(
            std::llround(static_cast<double>(facts.shape.num_hidden_layers) *
                         (1.0 + facts.shape.revisit_share)));
    }
    t.builtin_mtp  = facts.shape.builtin_mtp;
    const auto components = own_components(facts);
    t.components.assign(components.begin(), components.end());
    t.gguf_source = target.gguf;
    // A conversion by this build records its mapping's version (never a stale target).
    t.gguf_mapper = target.gguf ? "planned" : "";
    t.fingerprint   = target.vocab_fingerprint;
    t.pruned_tokens = target.pruned_tokens;
    return t;
}

namespace {

// The drafters the converter declares for a target (convert/acquire.cpp: a checkpoint's by default,
// a GGUF's with --with-drafters): the manifest it writes, each drafter the target's engine runs
// attached, a component one embedded in the artifact.
struct DeclaredDrafters {
    spec::SpeculationManifest manifest;
    std::set<std::string> components; // embedded beside the text (a DFlash component)
    // The drafters whose weights are not the target's listing: attached ones, and embedded ones
    // from a repository of their own (a DFlash drafter of Qwen 3.5), counted as attached ones are.
    std::vector<spec::DrafterDecl> attached;
};

DeclaredDrafters declared_drafters(const PlannedTarget& target) {
    convert::DrafterPlan plan = convert::plan_drafters(drafter_target_of(target));
    if (target.named_drafter) { convert::add_named_drafter(plan, *target.named_drafter); }
    Json doc                        = plan.to_json();
    DeclaredDrafters out;
    for (std::size_t i = 0; i < plan.drafters.size() && i < doc["drafters"].size(); ++i) {
        const convert::PlannedDrafter& d = plan.drafters[i];
        Json& item                       = doc["drafters"][i];
        if (!d.supported || !d.reason.empty()) { continue; }
        // A drafter of a repository of its own is a download (--drafter-download off: none), but
        // the one named with --drafter (or the registry's own it is), which is asked for by name.
        if (!target.drafter_downloads && d.decl.kind != "mtp" && !d.decl.repo.empty() && !d.named &&
            !d.required) {
            continue;
        }
        if (d.decl.kind == "mtp") {
            if (target.facts.shape.builtin_mtp) { item["status"] = "embedded"; }
        } else if (!d.decl.component.empty()) {
            item["status"] = "embedded";
            out.components.insert(d.decl.component);
            if (!d.decl.repo.empty()) { out.attached.push_back(d.decl); }
        } else {
            item["status"] = "attached";
            out.attached.push_back(d.decl);
        }
    }
    out.manifest = spec::manifest_from_json(doc);
    return out;
}

} // namespace

std::uint32_t pool_whole_contexts(const runtime::DryRunPlan& plan, const EngineOptions& options) {
    return pool_contexts_of(plan, options);
}

bool default_proposal_possible(const PlannedTarget& target, const SpeculationAsk& ask) {
    // The families whose Engine drafts through the ranked proposal head (Qwen 3.5 and Qwen4).
    if (!spec::engine_support(target.facts.model.model_type).proposal_head) { return false; }
    const bool mtp = ask.automatic || ask.given.backend == SpeculativeBackend::Mtp;
    // A drafter file given (--drafter) drafts in the companion's place.
    const auto companion = [&](std::string_view kind) {
        return ask.given.drafter.empty() &&
               ((ask.automatic && (kind == "dflash" || kind == "dflash2")) ||
                (ask.given.backend == SpeculativeBackend::DFlash && kind == "dflash") ||
                (ask.given.backend == SpeculativeBackend::DFlash2 && kind == "dflash2"));
    };
    if (!mtp && !companion("dflash") && !companion("dflash2")) { return false; }
    if (!convert::resolve_ranking(convert::kDefaultProposalRanking, std::filesystem::current_path())) {
        return false;
    }
    // The model's own MTP layers draft with the head too.
    if (mtp && target.facts.shape.builtin_mtp) { return true; }
    try {
        for (const spec::DrafterDecl& d : declared_drafters(target).attached) {
            if (!d.component.empty() && companion(d.kind)) { return true; }
        }
    } catch (const std::exception&) {}
    return false;
}

namespace {

// The draft head rows the conversion will keep for the drafters `subject` carries
// (convert::default_proposal), which its rounds are then priced at: a lab artifact without a
// restricted head prices a draft pass at the whole one, and a first start fetched a DFlash drafter
// that the converted file's MTP beat (Qwen3.5-9B UD-Q5_K_XL on an RTX 4070 Ti, four and eight
// streams). nullopt where the Engine runs no such head or the facts do not say its size.
std::optional<spec::ProposalRows> planned_rows(const PlanSourceFacts& facts,
                                               const SpeculationSubject& subject) {
    const auto& m = facts.model;
    if (!subject.support.proposal_head || m.vocab == 0 || m.hidden == 0 || m.weight_bytes == 0) {
        return std::nullopt;
    }
    DryRunInputs at;
    at.subject          = &subject;
    at.proposal_planned = true;
    // A companion's bytes are read after its subject is planned (attached_drafter_memory). Left
    // out of the round they ask for 8,192 rows less, 3 % of the head.
    for (const char* drafter : {"dflash", "dflash2"}) {
        if (subject.components.contains(drafter)) { at.proposal_drafter = {1.0, drafter}; }
    }
    return proposal_at(facts, at).rows;
}

} // namespace

SpeculationSubject planned_subject(const PlannedTarget& target, const spec::GpuKey& start) {
    const PlanSourceFacts& facts = target.facts;
    spec::GpuKey gpu             = start;
    gpu.thinks                   = start.thinks && facts.shape.thinks;
    SpeculationSubject out;
    out.components = own_components(facts);
    out.support    = spec::engine_support(facts.model.model_type);

    const std::string engine = engine_of(facts.model.model_type);
    std::optional<spec::SpeculationManifest> manifest;
    const spec::ModelEntry* entry = nullptr;
    const std::string label       = target.repo.empty() ? facts.model.architecture : target.repo;
    try {
        if (!target.gguf || target.with_drafters) {
            DeclaredDrafters declared = declared_drafters(target);
            out.components.insert(declared.components.begin(), declared.components.end());
            out.attached_drafters = std::move(declared.attached);
            manifest              = std::move(declared.manifest);
        } else {
            // No manifest (a GGUF hub model without --with-drafters): the registry entry that
            // lists its repository, else the one of its shape (spec::resolve_speculation's third
            // source), its vocabulary unread. Two entries of one shape (Muse Glimmer 1.0 and 1.5,
            // #1617) are told apart only by the repository.
            if (!target.repo.empty()) { entry = spec::Registry::builtin().by_repo(target.repo); }
            if (entry == nullptr) {
                const spec::Geometry geometry = geometry_of(facts);
                entry = spec::Registry::builtin().nearest(engine, geometry, "",
                                                          facts.shape.builtin_mtp);
                if (entry != nullptr &&
                    (geometry.hidden_size == 0 || geometry.num_hidden_layers == 0 ||
                     spec::shape_distance(entry->geometry, geometry) != 0.0)) {
                    entry = nullptr;
                }
                if (entry != nullptr) {
                    const auto* trained = spec::Registry::builtin().qat_entry(*entry, target.repo);
                    if (trained != nullptr) { entry = trained; }
                }
            }
        }
        if (!gpu.block_drafters) {
            out.components.erase("dflash");
            out.components.erase("dflash2");
        }
        out.resolved = spec::resolve_planned_speculation(
            manifest, entry, out.components, gpu, label, target.weights, target.quant, engine,
            target.repo.empty() || target.commit.empty()
                ? std::string()
                : HubRevision{target.repo, target.commit}.id(),
            planned_rows(facts, out), facts.round_facts, facts.model.model_type);
        // The drafters the conversion will give the short head, as proposal_head_drafters reads
        // them from an artifact; none without the ranking, which leaves no rows planned.
        if (out.resolved->planned_rows) {
            for (const auto& [drafter, rows] : out.resolved->planned_rows->rows) {
                if (rows > 0) { out.proposal_drafters.insert(drafter); }
            }
        }
    } catch (const std::exception& error) {
        out.resolved = spec::ResolvedSpeculation{};
        out.resolved->notes.push_back(std::string("drafters not planned: ") + error.what());
    }
    // The drafters it carries, or the one its profile serves: a GGUF's DFlash drafter is a file of
    // its own, no component of the target.
    const bool serves_drafter = out.resolved && out.resolved->profile.overall.config.enabled();
    if (out.support.proposal_head &&
        (serves_drafter ||
         std::any_of(out.components.begin(), out.components.end(), [](const std::string& name) {
             return name == "mtp" || name == "dflash" || name == "dflash2";
         }))) {
        out.ranking_found = convert::resolve_ranking(convert::kDefaultProposalRanking,
                                                     std::filesystem::current_path())
                                .has_value();
    }
    apply_builtin_default(out, gpu);
    out.at_key = at_key_once(
        gpu, [target = std::make_shared<const PlannedTarget>(target)](const spec::GpuKey& other) {
            return planned_subject(*target, other);
        });
    return out;
}

SpeculationSubject hub_quant_subject(const PlannedTarget& target, const spec::GpuKey& gpu,
                                     const std::optional<std::filesystem::path>& cached,
                                     const std::filesystem::path& spec_profile) {
    if (!cached) { return planned_subject(target, gpu); }
    SpeculationSubject out = speculation_subject(*cached, gpu, spec_profile);
    try {
        // The conversion carries its drafters already: nothing is downloaded for them.
        PlannedTarget present     = target;
        present.drafter_downloads = true;
        out.attached_drafters     = declared_drafters(present).attached;
    } catch (const std::exception&) {} // the drafters not planned: none counted
    out.at_key = at_key_once(gpu, [target = std::make_shared<const PlannedTarget>(target), cached,
                                   spec_profile](const spec::GpuKey& other) {
        return hub_quant_subject(*target, other, cached, spec_profile);
    });
    return out;
}

PlannedSubjects::PlannedSubjects(PlannedTarget model, spec::GpuKey gpu, ConversionOf conversion_of,
                                 std::filesystem::path spec_profile, MtpOf mtp_of)
    : model_(std::move(model)), gpu_(std::move(gpu)), conversion_of_(std::move(conversion_of)),
      spec_profile_(std::move(spec_profile)), mtp_of_(std::move(mtp_of)) {
    // A hub model's start attaches them, a local one's not, nor one that downloads none (a
    // drafter named with --drafter is downloaded all the same: declared_drafters keeps it alone).
    model_.with_drafters =
        !model_.repo.empty() && (model_.drafter_downloads || model_.named_drafter.has_value());
}

PlannedTarget PlannedSubjects::target_of(const std::string& quant, const std::string& weights,
                                         const FileFacts& read) const {
    PlannedTarget target     = model_;
    target.weights           = weights;
    target.quant             = quant;
    target.facts.round_facts = read;
    if (mtp_of_ && !quant.empty()) {
        if (const auto mtp = mtp_of_(quant)) { target.facts.shape.builtin_mtp = *mtp; }
    }
    return target;
}

const SpeculationSubject& PlannedSubjects::of(const std::string& quant, const std::string& weights,
                                              const FileFacts& read) {
    const auto it = made_.find(quant);
    if (it != made_.end() && (read == nullptr || it->second.read != nullptr)) {
        return it->second.subject;
    }
    const std::optional<std::filesystem::path> converted =
        conversion_of_ && !quant.empty() ? conversion_of_(quant) : std::nullopt;
    Kept made{read,
              hub_quant_subject(target_of(quant, weights, read), gpu_, converted, spec_profile_)};
    // In its place: a plan's inputs point at the subject.
    return (made_[quant] = std::move(made)).subject;
}

const SpeculationSubject* PlannedSubjects::alone(const std::string& quant,
                                                 const std::string& weights) {
    if (!model_.with_drafters || !model_.gguf || of(quant, weights).attached_drafters.empty()) {
        return nullptr;
    }
    if (conversion_of_ && !quant.empty() && conversion_of_(quant)) { return nullptr; }
    const FileFacts& read = made_.at(quant).read; // `of` above made it
    if (const auto it = alone_.find(quant); it != alone_.end() && it->second.read == read) {
        return &it->second.subject;
    }
    PlannedTarget target = target_of(quant, weights, read);
    target.with_drafters = false;
    Kept made{read, planned_subject(target, gpu_)};
    return &(alone_[quant] = std::move(made)).subject;
}

std::function<const SpeculationSubject*(const QuantListing&)> PlannedSubjects::lookup() {
    return [this](const QuantListing& q) -> const SpeculationSubject* {
        return q.drafter ? nullptr
                         : &of(q.quant, q.weights, q.table ? q.table->round_facts : nullptr);
    };
}

spec::GpuKey gpu_key_of(const runtime::PlanDeviceFacts& device) {
    const DeviceClass d = runtime::plan_device_class(device);
    // The rates the configuration choice prices (choice::card_facts_of, which a host test of every
    // gpu_facts.json board calls on the same class; choice_card_of reads them back from the key).
    const choice::CardFacts card = choice::card_facts_of(d);
    spec::GpuKey key{d.similarity_chain(),
                     d.global_bytes,
                     card.fp4,
                     d.class_chain().size() - 1,
                     card.sms,
                     d.compute_capability(),
                     d.facts.reference_clock_khz,
                     card.dram_bytes_per_s / 1e9,
                     card.l2_bytes,
                     d.features.mma_slow};
    key.pci_device_id = d.pci_device_id;
    return key;
}

bool per_request_of(const SpeculationAsk& ask, const SpeculationSubject* subject) {
    if (ask.automatic && ask.per_request_from_profile) {
        return subject != nullptr && per_request_pays(*subject, ask.thinking);
    }
    return ask.per_request;
}

namespace {

// The backend of a configuration label ("dflash:7", "mtp:5+head"), None for "plain".
SpeculativeBackend backend_of_label(std::string_view label) {
    const std::string_view mode = label.substr(0, label.find(':'));
    return mode == "plain" ? SpeculativeBackend::None : parse_speculative_backend(mode);
}

} // namespace

bool uses_attached_drafter(const SpeculationSubject& subject, const SpeculationReport& report) {
    // A drafter file given (--drafter) drafts in their place.
    if (!report.engine.drafter.empty()) { return false; }
    std::set<SpeculativeBackend> served = {report.engine.backend};
    if (report.per_request) {
        for (const auto* variant : {&report.with_thinking, &report.without_thinking}) {
            if (*variant) { served.insert(backend_of_label((*variant)->label)); }
        }
    }
    served.erase(SpeculativeBackend::None);
    return std::any_of(subject.attached_drafters.begin(), subject.attached_drafters.end(),
                       [&](const spec::DrafterDecl& d) {
                           return served.contains(backend_of_drafter_kind(d.kind));
                       });
}

bool start_attaches_drafters(const SpeculationSubject& subject, const SpeculationReport& with,
                             const SpeculationReport* alone, std::uint32_t streams) {
    if (uses_attached_drafter(subject, with)) { return true; }
    if (alone == nullptr || !with.engine.drafter.empty() ||
        with.engine.backend == SpeculativeBackend::None) {
        return false;
    }
    const auto label = [](const std::optional<SpeculationReport::ThinkingVariant>& variant) {
        return variant ? variant->label : std::string();
    };
    // Each request its own: either thinking flag's choice is served too (else only shown).
    const bool variants =
        with.per_request && (label(with.with_thinking) != label(alone->with_thinking) ||
                             label(with.without_thinking) != label(alone->without_thinking));
    const bool same_configurations =
        with.label == alone->label && with.per_request == alone->per_request && !variants;
    // At one stream (spec::GpuKey::streams), where the resolved profile drafts with an attached
    // drafter that the speculation served does not run (it does not fit at the planned context,
    // #1508) and a start without it serves the very same configurations (the profile's measured
    // fit fallback, spec::own_class_published), it is neither downloaded nor attached: only the
    // bounds of a profile whose drafter would not run differ. Where a start without it serves
    // another configuration (a row reached only with it, #1462; a flag's choice of the profile
    // drafting with the built-in MTP, as ad103's non-thinking mtp:3+head) it is attached below.
    if (streams <= 1 && same_configurations && subject.resolved) {
        std::set<SpeculativeBackend> profile_kinds;
        for (const spec::Mode mode : spec::drafting_modes(subject.resolved->profile)) {
            profile_kinds.insert(backend_of_drafter_kind(spec::mode_name(mode)));
        }
        const bool drafts_attached =
            std::any_of(subject.attached_drafters.begin(), subject.attached_drafters.end(),
                        [&](const spec::DrafterDecl& d) {
                            return profile_kinds.contains(backend_of_drafter_kind(d.kind));
                        });
        if (drafts_attached) { return false; }
    }
    return !same_configurations || with.depths != alone->depths || with.load != alone->load;
}

ProposalHead planned_proposal_head(const runtime::PlanModelFacts& model,
                                   const SpeculativeOptions& speculative) noexcept {
    if (model.proposal_bytes == 0 || !speculative.drafter.empty()) {
        return speculative.proposal_head;
    }
    return model_draft_head(model.proposal_serves(speculative.backend), speculative.backend,
                            speculative.proposal_head);
}

void apply_plain_axes(EngineOptions& options, const PlainAxes& axes) {
    if (axes.kv) {
        options.kv_cache           = *axes.kv;
        options.kv_cache_automatic = false;
    }
    if (axes.ring) { options.sliding_kv_cache = *axes.ring; }
    if (axes.state) {
        options.recurrent_state           = *axes.state;
        options.recurrent_state_automatic = false;
    }
    if (axes.chunk) {
        options.prefill_chunk               = *axes.chunk;
        options.prefill_chunk_widens        = !axes.chunk_by_speed;
        options.prefill_chunk_narrowed_from = axes.chunk_narrowed_from;
    }
}

PlainAxes plain_axes_of(const EngineOptions& options) {
    return {.kv                  = options.kv_cache,
            .ring                = options.sliding_kv_cache,
            .state               = options.recurrent_state,
            .chunk               = options.prefill_chunk,
            .chunk_by_speed      = !options.prefill_chunk_widens,
            .chunk_narrowed_from = options.prefill_chunk_narrowed_from};
}

bool plain_axes_differ(const EngineOptions& options, const std::optional<PlainAxes>& axes) {
    if (!axes) { return false; }
    EngineOptions plain = options;
    apply_plain_axes(plain, *axes);
    return plain_axes_of(plain) != plain_axes_of(options);
}

void attach_drafter(runtime::PlanModelFacts& m, const SpeculationSubject* subject,
                    const SpeculativeOptions& speculative, std::uint64_t drafter_bytes,
                    const std::optional<models::DrafterStateShape>& drafter_state) {
    const bool attached =
        subject != nullptr &&
        std::any_of(subject->attached_drafters.begin(), subject->attached_drafters.end(),
                    [&](const spec::DrafterDecl& d) {
                        return backend_of_drafter_kind(d.kind) == speculative.backend;
                    });
    if (speculative.backend == SpeculativeBackend::None ||
        (speculative.drafter.empty() && !attached)) {
        return;
    }
    m.drafter_bytes = drafter_bytes;
    // Its state from its config: the family planner sizes its KV and ring.
    if (!m.state.drafter && drafter_state &&
        (speculative.backend == SpeculativeBackend::DFlash ||
         speculative.backend == SpeculativeBackend::DFlash2)) {
        m.state.drafter = drafter_state;
    }
}

namespace {

// What `subject` serves where it drafts in `mode`, without the ask's own settings; nullopt where
// it does not draft in it (SpeculationSubject::served_modes).
std::optional<SpeculativeOptions> served_in_mode(const SpeculationSubject& subject, spec::Mode mode,
                                                 const SpeculationAsk& ask) {
    const std::optional<bool> per_request = ask.automatic && ask.per_request_from_profile
                                                ? std::nullopt
                                                : std::optional(ask.per_request);
    for (const auto& known : *subject.served_modes) {
        if (known.mode == mode && known.thinking == ask.thinking &&
            known.per_request == per_request) {
            return known.engine;
        }
    }
    std::optional<SpeculativeOptions> engine;
    const SpeculationSubject one = subject_of_mode(subject, mode);
    if (one.resolved && spec::drafting_modes(one.resolved->profile).contains(mode)) {
        if (auto served = served_speculation(one, ask.thinking, per_request_of(ask, &one))) {
            engine = std::move(served->engine);
        }
    }
    subject.served_modes->push_back({mode, ask.thinking, per_request, engine});
    return engine;
}

} // namespace

std::optional<SpeculationSubject>
subject_by_memory(const SpeculationSubject& subject, const runtime::PlanModelFacts& model,
                  const runtime::PlanDeviceFacts& device, const EngineOptions& options,
                  const SpeculationAsk& ask, std::uint64_t drafter_bytes,
                  const std::optional<models::DrafterStateShape>& drafter_state) {
    if (model.head_format != "bf16" || !subject.at_key) { return std::nullopt; }
    const runtime::ScopedPlanWorkspaceMemo memo;
    const runtime::ScopedPlanProbe probe;
    // By an idle card of the class, as the configuration choice: a drafter does not move with the
    // memory another process has taken.
    runtime::PlanDeviceFacts idle = device;
    idle.free_bytes.reset();
    spec::ModeSet whole;
    for (const spec::Mode mode :
         {spec::Mode::None, spec::Mode::Mtp, spec::Mode::DFlash, spec::Mode::DFlash2}) {
        SpeculativeOptions speculative;
        if (mode != spec::Mode::None) {
            const auto served = served_in_mode(subject, mode, ask);
            if (!served) { continue; }
            speculative = with_given_settings(*served, ask.given);
        }
        EngineOptions planned             = options;
        planned.speculative               = speculative;
        planned.speculative.proposal_head = planned_proposal_head(model, speculative);
        runtime::PlanModelFacts m         = model;
        attach_drafter(m, &subject, speculative, drafter_bytes, drafter_state);
        if (runtime::dry_run_plan(m, idle, planned).head_bound_refused) { whole.add(mode); }
    }
    // Two drafters are compared at the same head: one without room for the bound takes it from the
    // other's price too. With each at its own, a start of an RTX 4070 Ti for eight requests
    // (Qwen3.5 9B NVFP4) left DFlash for MTP, priced 2 % ahead and served 6 to 10 % behind at one
    // to four (DECISIONS 506).
    constexpr spec::Mode kDrafting[] = {spec::Mode::Mtp, spec::Mode::DFlash, spec::Mode::DFlash2};
    if (std::ranges::any_of(kDrafting, [&](spec::Mode mode) { return whole.has(mode); })) {
        for (const spec::Mode mode : kDrafting) { whole.add(mode); }
    }
    if (whole == spec::ModeSet{}) { return std::nullopt; }
    return subject_of_heads(subject, whole);
}

SpeculationSubject subject_by_memory(SpeculationSubject subject, const EngineOptions& options,
                                     const SpeculationAsk& ask) {
    if (subject.artifact.empty()) { return subject; }
    try {
        const PlanSourceFacts facts = plan_facts_of_artifact(subject.artifact);
        if (facts.model.head_format != "bf16") { return subject; }
        const AttachedDrafterMemory drafter = resolved_drafter_memory(subject, facts.model.hidden);
        if (auto at =
                subject_by_memory(subject, facts.model, plan_device_of_cuda(options.device, false),
                                  options, ask, drafter.bytes, drafter.state)) {
            return std::move(*at);
        }
    } catch (const std::exception&) {} // the loader names what it cannot read
    return subject;
}

PlannedSpeculation plan_with_speculation(const PlanSourceFacts& facts,
                                         const runtime::PlanDeviceFacts& device,
                                         const EngineOptions& options,
                                         const SpeculationSubject* subject,
                                         const SpeculationAsk& ask,
                                         std::uint64_t drafter_bytes,
                                         const std::optional<models::DrafterStateShape>& drafter_state) {
    PlannedSpeculation out;
    SpeculationReport& r            = out.speculation;
    const std::uint32_t concurrency = std::max(1U, options.max_concurrency);
    const bool per_request          = per_request_of(ask, subject);
    if (subject != nullptr) {
        r.ranking_found = subject->ranking_found;
        if (!subject->artifact.empty()) {
            r.full_head = convert::full_head_warning(subject->artifact);
        } else if (!subject->ranking_found.value_or(true)) {
            r.full_head = "warning: the drafters will read the model's full output head, which "
                          "lengthens every round, and are priced so: " +
                          convert::ranking_not_found(convert::kDefaultProposalRanking,
                                                     std::filesystem::current_path());
        }
    }
    // `own`: on the axes plain decode has without a drafter.
    const auto plan_of = [&](const SpeculativeOptions& speculative, bool own = false) {
        EngineOptions planned     = options;
        if (own && ask.plain) { apply_plain_axes(planned, *ask.plain); }
        planned.speculative       = speculative;
        runtime::PlanModelFacts m = facts.model;
        planned.speculative.proposal_head = planned_proposal_head(m, speculative);
        attach_drafter(m, subject, speculative, drafter_bytes, drafter_state);
        return runtime::dry_run_plan(m, device, planned);
    };
    // Plain decode in a drafter's place: on its own axes, as a --spec none start, and only where
    // those do not fit at all on the drafter's (GenerationService's order).
    const auto plan_of_plain = [&] {
        runtime::DryRunPlan own = plan_of(SpeculativeOptions{}, true);
        if (own.fits || !plain_axes_differ(options, ask.plain)) { return own; }
        runtime::DryRunPlan drafters = plan_of(SpeculativeOptions{});
        return drafters.fits ? drafters : own;
    };
    const auto step = [&](std::string name, const SpeculativeOptions& speculative,
                          const runtime::DryRunPlan& plan, std::string note = {}) {
        r.fallbacks.push_back(SpeculationFallbackStep{.step  = std::move(name),
                                                      .label = label_of(speculative),
                                                      .tried = true,
                                                      .fits  = plan.fits,
                                                      .note  = std::move(note)});
    };
    const auto serve = [&](const SpeculativeOptions& speculative, runtime::DryRunPlan plan) {
        r.engine = speculative;
        r.label  = label_of(speculative);
        if (!r.fallbacks.empty()) { r.fallbacks.back().served = true; }
        out.plan = std::move(plan);
    };

    std::optional<ServedSpeculation> served;
    if (!ask.automatic) {
        SpeculationAsk explicit_ask = ask;
        SpeculativeOptions& given   = explicit_ask.given;
        if (ask.depth_from_profile && given.backend != SpeculativeBackend::None) {
            // The profile's depth for this backend, else the default (as GenerationService).
            const auto depth   = subject != nullptr ? profile_depth(*subject, given.backend, ask.thinking)
                                                    : std::nullopt;
            given.draft_tokens = depth.value_or(default_draft_tokens(given.backend));
            if (subject != nullptr) { given.sure_chains = priced_sure_chains(given, *subject); }
        }
        if (subject != nullptr && drafts_beside_chains(given.backend)) {
            given.side_drafts = priced_side_drafts(given, *subject);
            given.copy_costs  = priced_copy_costs(given, *subject);
        }
        const bool drafts        = given.backend != SpeculativeBackend::None;
        r.ask                    = drafts ? label_of(given) : "none";
        r.basis                  = drafts ? "explicit" : "none";
        runtime::DryRunPlan plan = plan_of(given);
        step(drafts ? "explicit" : "plain", given, plan,
             drafts ? "--spec keeps its drafter: a plan that does not fit is refused" : "");
        serve(given, std::move(plan));
        if (drafts) {
            r.depths = {static_cast<std::int32_t>(given.draft_tokens)};
            for (const std::uint32_t k : given.request_draft_tokens) {
                r.depths.push_back(static_cast<std::int32_t>(k));
            }
        }
    } else {
        r.ask = "auto";
        if (subject != nullptr) {
            served = served_speculation(*subject, ask.thinking, per_request);
            if (subject->resolved) {
                for (const std::string& note : subject->resolved->notes) {
                    r.notes.push_back(note);
                }
                if (subject->resolved->found()) {
                    const spec::Profile& profile = subject->resolved->profile;
                    r.round_cost                 = spec::profile_round_costs(profile);
                    r.joint_scale                = profile.joint_scale;
                    r.side_price                 = profile.side_price;
                    // The gain facts_load takes for each label: the overall choice's own at its
                    // depth (Choice::speedup), measured_gain over every section below it.
                    for (const auto& [label, by_streams] : profile.joint_scale) {
                        const spec::SpecConfig config = spec::SpecConfig::parse(label);
                        const std::optional<double> gain =
                            config.label() == profile.overall.config.label()
                                ? std::optional<double>(profile.overall.speedup())
                                : spec::measured_gain(profile, config, std::nullopt);
                        if (gain) { r.gains[label] = *gain; }
                    }
                }
            }
        }
        const auto with_given = [&](const ServedSpeculation& s) {
            return with_given_settings(s.engine, ask.given);
        };
        if (!served || !served->drafts()) {
            const SpeculativeOptions plain;
            runtime::DryRunPlan plan = plan_of(plain);
            // The profile's own choice, when it speculates: its drafter is absent here, or the
            // Engine does not run it (never "measured faster without speculation").
            const spec::Choice* wanted = nullptr;
            if (served && subject != nullptr && subject->resolved) {
                const spec::Choice& c = spec::pick(subject->resolved->profile, ask.thinking);
                if (c.config.enabled()) { wanted = &c; }
            }
            if (wanted != nullptr) {
                const std::string name =
                    wanted->drafter.empty() ? spec::mode_name(wanted->config.mode) : wanted->drafter;
                const bool absent = !subject->resolved->drafters.contains(name);
                r.source = served->source;
                r.basis  = absent ? "drafter_missing" : "engine_refuses";
                step("plain", plain, plan,
                     absent ? "the profile's " + wanted->config.label() + " needs the drafter '" + name +
                                  "', which is not attached (a GGUF model takes its separate "
                                  "drafters with --with-drafters)"
                            : "the profile's " + wanted->config.label() +
                                  " is not one this model's Engine runs");
            } else if (served && served->basis == "preliminary") {
                // A group's choice for a target nobody measured is plain decode: a fine-tune's
                // acceptance may fall short of the group's (spec::profile_for_group), not a
                // measurement of this target.
                r.source = served->source;
                r.basis  = "preliminary";
                step("plain", plain, plan,
                     "the group's choice for an unmeasured target: plain decode (a fine-tune may "
                     "accept less than the measured pairs)");
            } else if (served) {
                // A profile whose choice is plain decode: measured faster without speculation.
                r.source = served->source;
                r.basis  = "measured_plain";
                step("plain", plain, plan, "measured faster without speculation here");
            } else {
                step("plain", plain, plan, "no speculation profile for this model on this GPU");
            }
            serve(plain, std::move(plan));
        } else {
            r.source = served->source;
            r.basis  = basis_of(*served);
            for (const std::string& note : served->notes) {
                if (std::find(r.notes.begin(), r.notes.end(), note) == r.notes.end()) {
                    r.notes.push_back(note);
                }
            }
            SpeculativeOptions picked = with_given(*served);
            runtime::DryRunPlan plan  = plan_of(picked);
            step("profile", picked, plan, served->source);
            bool built = plan.fits;
            if (built) { serve(picked, std::move(plan)); }
            // The start's order when the choice does not fit (fit_fallbacks): the profile's fit
            // fallback, the deepest shallower draft, the model's own MTP head; each step planned
            // and recorded, the one the order accepts last served.
            if (!built) {
                std::optional<runtime::DryRunPlan> accepted;
                auto fallback = fit_fallbacks(
                    *subject, *served, per_request,
                    [&](const ServedSpeculation& candidate, FallbackStep at) {
                        const SpeculativeOptions sp = with_given(candidate);
                        runtime::DryRunPlan p       = plan_of(sp);
                        step(fallback_step_name(at), sp, p,
                             at == FallbackStep::Shallower ? std::string() : candidate.source);
                        const bool fits = p.fits;
                        if (fits) { accepted.emplace(std::move(p)); }
                        return fits;
                    });
                if (fallback && accepted) {
                    served = std::move(fallback);
                    serve(with_given(*served), std::move(*accepted));
                    built = true;
                }
            }
            if (!built) {
                served.reset();
                const SpeculativeOptions plain;
                runtime::DryRunPlan p = plan_of_plain();
                step("plain", plain, p, "nothing speculative fits: --spec auto decodes plainly");
                serve(plain, std::move(p));
            }
            // The pool rule (pool_rule): a drafter that leaves the automatic pool fewer whole
            // contexts than C while plain decode holds more gives way (to the MTP head where its
            // pool prices at least plain decode's over the benchmark's mix).
            if (served && built) {
                const std::uint32_t with_drafter = pool_contexts_of(out.plan, options);
                std::optional<runtime::DryRunPlan> plain_plan, head_plan;
                const PoolDecision pool = pool_rule(
                    *subject, per_request, with_drafter, concurrency,
                    [&] {
                        plain_plan = plan_of_plain();
                        return pool_size_of(*plain_plan, options);
                    },
                    [&](const ServedSpeculation& head) -> std::optional<PoolSize> {
                        const SpeculativeOptions sp = with_given(head);
                        head_plan                   = plan_of(sp);
                        // What the head runs and whether its table is a price (an unpriced
                        // one leaves the four-fifths rule to decide, pool_head_price).
                        step("pool_head", sp, *head_plan,
                             "the drafter leaves " + std::to_string(with_drafter) + " of " +
                                 std::to_string(concurrency) + " whole contexts; the head " +
                                 head.menu.primary.config.label() + ", its table " +
                                 (head.load_basis.empty() ? std::string("none") : head.load_basis) +
                                 (head_plan->fits
                                      ? ", " +
                                            std::to_string(
                                                pool_size_of(*head_plan, options).contexts) +
                                            " whole contexts"
                                      : std::string()));
                        if (!head_plan->fits) { return std::nullopt; }
                        return pool_size_of(*head_plan, options);
                    },
                    pool_running_mode(*served), &*served, pool_size_of(out.plan, options),
                    prefill_token_price_of(facts, device, gpu_key_of(device), [&] {
                        // The pool's own storages: the plan's resolved KV and state.
                        choice::Candidate c = candidate_storages_of(
                            facts, options, gpu_key_of(device).compute_capability);
                        c.kv    = out.plan.kv_cache;
                        c.state = out.plan.recurrent;
                        return c;
                    }()));
                if (pool.keep == PoolKeep::Head) {
                    for (auto& s : r.fallbacks) { s.served = false; }
                    served = pool.head;
                    serve(with_given(*served), std::move(*head_plan));
                } else if (pool.keep == PoolKeep::Plain) {
                    for (auto& s : r.fallbacks) { s.served = false; }
                    const SpeculativeOptions plain;
                    std::string why = "plain decode holds " + std::to_string(pool.plain) +
                                      " whole contexts against " + std::to_string(with_drafter);
                    if (pool.head_price) {
                        char price[32];
                        std::snprintf(price, sizeof price, "%.3f", *pool.head_price);
                        why += "; " + pool.priced + "'s pool decodes the benchmark's mix at x" +
                               std::string(price) + " of plain decode's";
                    }
                    if (!pool.weighed.empty()) { why += "; weighed " + pool.weighed; }
                    step("pool_plain", plain, *plain_plan, why);
                    served.reset();
                    serve(plain, std::move(*plain_plan));
                }
            }
        }
    }

    // The profile's choices by the thinking flag, as this start serves them: only where the plan
    // serves the profile's own choice (no fit fallback, no pool step, not plain for an absent or
    // refused drafter), each flag's entry of the menu that step serves (one drafter loaded: an
    // alternate the drafter cannot run takes the primary, build_menu) and the gain the profile
    // measured for that very configuration (1 for a plain decode it chose).
    const bool serves_profile =
        std::any_of(r.fallbacks.begin(), r.fallbacks.end(), [](const SpeculationFallbackStep& s) {
            return s.served && s.step == "profile";
        });
    if (ask.automatic && serves_profile && served && subject != nullptr && subject->resolved &&
        subject->resolved->found()) {
        const spec::Profile profile = served_choices(subject->resolved->profile);
        const auto variant = [&](bool thinking) {
            const spec::MenuChoice& entry = served->menu.pick(thinking);
            const spec::Choice& c         = spec::pick(profile, thinking);
            SpeculationReport::ThinkingVariant v{
                .label = entry.config.enabled() ? entry.config.label() : std::string("plain")};
            if (c.config == entry.config && c.tok_s > 0 && c.plain_tok_s > 0) { v.speedup = c.speedup(); }
            return v;
        };
        r.with_thinking    = variant(true);
        r.without_thinking = variant(false);
        r.per_request      = per_request;
    }
    // The served choice's facts: drafter, depths, load.
    const std::string engine_name = engine_of(facts.model.model_type);
    if (r.engine.backend != SpeculativeBackend::None) {
        spec::Mode mode = r.engine.backend == SpeculativeBackend::Mtp      ? spec::Mode::Mtp
                          : r.engine.backend == SpeculativeBackend::DFlash ? spec::Mode::DFlash
                                                                           : spec::Mode::DFlash2;
        r.drafter_kind  = drafter_kind_of(mode, engine_name);
        r.drafter =
            r.engine.drafter.empty() ? r.drafter_kind : r.engine.drafter.filename().string();
        if (served) {
            r.depths = served->menu.depths();
            r.source = served->source;
        }
        r.load                 = bounds_of(r.engine.load);
        r.load_basis           = r.load.empty() ? "none" : "measured";
        // The basis of the table in force: the served step's (the profile's choice, its fit
        // fallback, a shallower draft or the MTP head: each serves a profile's table and carries
        // its spec::Profile::load_basis).
        if (!r.load.empty() && served && !served->load_basis.empty()) {
            r.load_basis = served->load_basis;
        }
        // Which table that is (#1350), of the step served last (the profile's choice, a fit
        // fallback, a shallower draft, the MTP head): a one-configuration table comes only from
        // the profile's choice (served_load), so its gains are the resolved profile's.
        if (ask.automatic && served) {
            const bool one = served->load_one_configuration;
            r.load_rule    = one ? "one_configuration" : "per_choice";
            if (one && subject != nullptr && subject->resolved) {
                const spec::Profile& profile = subject->resolved->profile;
                for (const bool group : {true, false}) {
                    if (group && !ask.thinking) { continue; }
                    for (const auto& [label, by_streams] : profile.joint_scale) {
                        const auto gain =
                            spec::measured_gain(profile, spec::SpecConfig::parse(label), group);
                        if (gain) { r.section_gains[group ? "thinking" : "answer"][label] = *gain; }
                    }
                }
            }
        }
        r.depth_at_concurrency = depth_at(r.engine, concurrency);
        r.side_drafts          = out.plan.side_drafts;
        r.sure_chains          = out.plan.sure_chains;
    }
    return out;
}

Json to_json(const SpeculationReport& r) {
    const auto bounds = [](const std::vector<spec::LoadBound>& load) {
        Json out = Json::array();
        for (const spec::LoadBound& b : load) {
            Json item = {{"lanes", b.lanes}, {"depth", b.depth}};
            if (b.width != spec::DraftWidth::Default) {
                item["width"] = std::string(spec::draft_width_name(b.width));
            }
            out.push_back(std::move(item));
        }
        return out;
    };
    Json fallbacks = Json::array();
    for (const SpeculationFallbackStep& s : r.fallbacks) {
        fallbacks.push_back({{"step", s.step},
                             {"label", s.label},
                             {"fits", s.fits},
                             {"served", s.served},
                             {"note", s.note}});
    }
    // By configuration label and stream count (a JSON object's keys are text): R_1 / R_C, and what
    // side drafts do to the round.
    const auto by_label = [](const auto& prices) {
        Json out = Json::object();
        for (const auto& [label, by_streams] : prices) {
            Json streams = Json::object();
            for (const auto& [count, price] : by_streams) {
                streams[std::to_string(count)] = price;
            }
            out[label] = std::move(streams);
        }
        return out;
    };
    const bool drafts = r.engine.backend != SpeculativeBackend::None;
    return {{"ask", r.ask},
            {"served", r.label},
            {"backend", speculative_backend_name(r.engine.backend)},
            {"depth", drafts ? Json(r.engine.draft_tokens) : Json(0)},
            {"drafter", r.drafter},
            {"drafter_kind", r.drafter_kind},
            {"basis", r.basis},
            {"source", r.source},
            {"depths", r.depths},
            {"floor", drafts ? Json(r.engine.acceptance_floor) : Json(nullptr)},
            {"load", bounds(r.load)},
            {"load_label", spec::load_label(r.load)},
            {"load_basis", r.load_basis.empty() ? std::string("none") : r.load_basis},
            {"depth_at_concurrency", r.depth_at_concurrency},
            {"side_drafts", side_drafts_label(r.side_drafts)},
            {"side_price", by_label(r.side_price)},
            {"sure_chains", sure_chains_label(r.sure_chains)},
            {"fallbacks", std::move(fallbacks)},
            {"notes", r.notes},
            {"ranking_found", r.ranking_found ? Json(*r.ranking_found) : Json(nullptr)},
            {"full_head", r.full_head.empty() ? Json(nullptr) : Json(r.full_head)},
            {"round_cost", r.round_cost},
            // Only where the bounds come from this price (load_basis "facts"); else a scale priced
            // on the lab board's rates would sit beside a table it did not produce.
            {"joint_scale", r.load_basis == "facts" ? by_label(r.joint_scale) : Json::object()},
            {"gains", r.load_basis == "facts" ? Json(r.gains) : Json::object()},
            {"load_rule", r.load_basis == "facts" ? Json(r.load_rule) : Json(nullptr)},
            {"section_gains", r.load_basis == "facts" ? Json(r.section_gains) : Json::object()},
            {"by_thinking", r.with_thinking && r.without_thinking
                                ? Json{{"thinking",
                                        {{"config", r.with_thinking->label},
                                         {"speedup", r.with_thinking->speedup}}},
                                       {"non_thinking",
                                        {{"config", r.without_thinking->label},
                                         {"speedup", r.without_thinking->speedup}}},
                                       {"per_request", r.per_request}}
                                : Json(nullptr)}};
}

} // namespace ninferno::product
