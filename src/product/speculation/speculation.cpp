#include "product/speculation/speculation.h"

#include "artifact/reader.h"
#include "product/choice/choice.h"
#include "product/choice/choice_constants.h"
#include "product/speculative_options.h"
#include "spec/artifact_round_facts.h"
#include "spec/fingerprint.h"
#include "spec/gpu_identity.h"
#include "spec/manifest.h"
#include "spec/pairs.h"
#include "spec/registry.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::product {

SpeculativeBackend backend_of(spec::Mode mode) noexcept {
    switch (mode) {
    case spec::Mode::Mtp:
        return SpeculativeBackend::Mtp;
    case spec::Mode::DFlash:
        return SpeculativeBackend::DFlash;
    case spec::Mode::DFlash2:
        return SpeculativeBackend::DFlash2;
    default:
        return SpeculativeBackend::None;
    }
}

bool proposal_head_serves(const std::filesystem::path& artifact, std::string_view component) {
    try {
        const artifact::Reader reader(artifact);
        const auto& dir = reader.directory();
        const auto text = dir.components.find("text");
        return text != dir.components.end() && text->second.proposal.has_value() &&
               dir.uses.contains({"proposal/head", std::string(component) + "/final_hidden"});
    } catch (const std::exception&) {
        return false;
    }
}

std::set<std::string> proposal_head_drafters(const artifact::Directory& dir) {
    std::set<std::string> out;
    const auto& components = dir.components;
    const auto text        = components.find("text");
    if (text == components.end() || !text->second.proposal.has_value()) { return out; }
    // A "+head" choice of a drafter binds the head through its own Use: the converter's default
    // head serves the drafters whose rows it chose.
    for (const char* component : {"mtp", "dflash", "dflash2"}) {
        if (components.contains(component) &&
            dir.uses.contains({"proposal/head", std::string(component) + "/final_hidden"})) {
            out.insert(component);
        }
    }
    return out;
}

std::set<std::string> proposal_head_drafters(const std::filesystem::path& artifact) {
    try {
        const artifact::Reader reader(artifact);
        return proposal_head_drafters(reader.directory());
    } catch (const std::exception&) {
        return {};
    }
}

bool has_proposal_head(const std::filesystem::path& artifact) {
    return !proposal_head_drafters(artifact).empty();
}

double watchdog_floor(double measured) noexcept { return measured > 1.0 ? measured : 1.2; }

namespace {

// What the decision fingerprint names the resolved speculation by (SpeculativeOptions::
// decision_sources): the profile's file and the drafter registry, by content.
std::map<std::string, std::string> decision_sources_of(const spec::ResolvedSpeculation& resolved) {
    std::map<std::string, std::string> out;
    const bool local = resolved.source.starts_with("local tune ");
    out["speculation.profile"] =
        resolved.sha256.empty()
            ? std::string(local               ? "local tune unreadable"
                          : resolved.found() ? "built-in default"
                                             : "none")
            : std::string(local ? "local tune" : "published") + " sha256:" + resolved.sha256;
    // A registry file only when --drafter-registry named one (spec::Registry::use_file), else the
    // compiled-in one.
    try {
        out["drafter_registry"] = std::string(spec::Registry::file().empty() ? "builtin" : "file") +
                                  " sha256:" + spec::Registry::builtin().source_sha256();
    } catch (const std::exception&) { out["drafter_registry"] = "unreadable"; }
    return out;
}

// The floor a configuration runs at under a profile measured elsewhere (spec::foreign_floor).
// Where the artifact has no proposal head a "+head" choice drafts with the full head, a dearer
// round, so the full head's ceiling counts too, under a profile of this GPU as well
// (spec::full_head_floor); `notes` (when given) gets one note for that raise.
double ran_floor(const spec::ResolvedSpeculation& resolved, const spec::SpecConfig& config,
                 bool head_here, double own, std::vector<std::string>* notes) {
    double floor = spec::foreign_floor(resolved, config, own);
    if (config.proposal_head && !head_here) {
        const double headless = spec::full_head_floor(resolved, config, own);
        if (headless > floor && notes) {
            char text[96];
            std::snprintf(text, sizeof(text), "%.2f -> %.2f", floor, headless);
            std::string note = config.label() + ": watchdog floor " + text +
                               " tokens a round (the full head's: the artifact has no proposal "
                               "head)";
            if (std::find(notes->begin(), notes->end(), note) == notes->end()) {
                notes->push_back(std::move(note));
            }
        }
        floor = std::max(floor, headless);
    }
    return floor;
}

bool drafter_present(const spec::Choice& choice, const spec::ResolvedSpeculation& resolved) {
    return backend_of(choice.config.mode) != SpeculativeBackend::None &&
           resolved.drafters.contains(choice.drafter.empty() ? spec::mode_name(choice.config.mode)
                                                             : choice.drafter);
}

// The drafter a choice runs when it ships as an artifact of its own (Gemma 4's assistant, the
// NemotronH MTP head): its path. Empty when the drafter is a component of the target (Qwen's MTP
// head and DFlash drafters).
std::filesystem::path separate_drafter(const spec::Choice& choice,
                                       const spec::ResolvedSpeculation& resolved) {
    const auto it = resolved.drafters.find(
        choice.drafter.empty() ? spec::mode_name(choice.config.mode) : choice.drafter);
    if (it == resolved.drafters.end() || it->second.starts_with("component:")) { return {}; }
    return it->second;
}

// A model whose drafter is built in but which has no profile for this GPU (none tuned here, none
// published along its similarity chain, no manifest at all): its drafter's default rather than
// plain decode, with the watchdog floors raised to the registry's (raise_foreign_floors, as for a
// profile measured on another GPU) so a configuration that does not pay here stops. MTP 3 (with the proposal head when
// the artifact has one), else DFlash2 or DFlash 7. (RTX 5090: Qwen3.8 27B IQ3_S converted
// from the HF GGUF with MTP and DFlash2 decoded 93 tok/s plain under --spec auto, 192 with MTP 3
// and its head.) Nothing when the artifact carries no drafter.
void default_for_builtin_drafter(const std::set<std::string>& components,
                                 const std::set<std::string>& head_drafters,
                                 spec::ResolvedSpeculation& resolved) {
    spec::Choice choice;
    if (components.contains("mtp")) {
        choice.config = {.mode = spec::Mode::Mtp, .k = 3};
    } else if (components.contains("dflash2")) {
        choice.config = {.mode = spec::Mode::DFlash2, .k = 7};
    } else if (components.contains("dflash")) {
        choice.config = {.mode = spec::Mode::DFlash, .k = 7};
    } else {
        return;
    }
    choice.drafter                    = spec::mode_name(choice.config.mode);
    choice.config.proposal_head       = head_drafters.contains(choice.drafter);
    resolved.drafters[choice.drafter] = "component:" + choice.drafter;
    resolved.profile.overall          = choice;
    resolved.profile.thinking         = choice;
    resolved.profile.non_thinking     = choice;
    resolved.foreign_floors           = true;
    resolved.basis                    = "builtin";
    resolved.source                   = "the built-in " + choice.drafter + " drafter's default (" +
                      choice.config.label() + ", untuned on this GPU: spec-tune measures one)";
    spec::set_unpriced_load(resolved.profile); // until the start prices it (price_resolved_load)
    spec::raise_foreign_floors(resolved.profile, resolved, resolved.notes);
}

std::set<std::string> artifact_components(const std::filesystem::path& artifact) {
    std::set<std::string> components;
    try {
        const artifact::Reader reader(artifact);
        for (const auto& [name, component] : reader.directory().components) {
            components.insert(name);
        }
    } catch (const std::exception&) {}
    return components;
}

// Those a start can draft with (GpuKey::block_drafters).
std::set<std::string> startable_components(const std::filesystem::path& artifact,
                                           const spec::GpuKey& gpu) {
    std::set<std::string> components = artifact_components(artifact);
    if (!gpu.block_drafters) {
        components.erase("dflash");
        components.erase("dflash2");
    }
    return components;
}

// No price for `resolved`'s table (`why`): this GPU class's measured table where it has one
// (ResolvedSpeculation::class_load), else spec::set_unpriced_load; a note either way.
// A measured "none" (class_load_measured, class_load empty) keeps the choices unbounded: before,
// it read as "no table" and served plain from two streams (2:0).
void measured_or_unpriced(spec::ResolvedSpeculation& resolved, const std::string& why) {
    if (resolved.class_load_measured) {
        resolved.profile.load       = resolved.class_load;
        resolved.profile.load_basis = "measured";
        resolved.notes.push_back("load bounds " + spec::load_label(resolved.profile.load) +
                                 " measured on this GPU class (no price: " + why + ")");
        return;
    }
    spec::set_unpriced_load(resolved.profile);
    resolved.notes.push_back("load bounds " + spec::load_label(resolved.profile.load) + ": " + why);
}

// price_load over `facts`; where it does not price the joint verify of every choice the Engine
// runs at two streams (spec::prices_two_streams: a choice whose round the facts cannot price, alone
// or beside an MTP choice, #1321; a DFlash drafter's block is priced since DECISIONS 107), this GPU
// class's measured table (ResolvedSpeculation::class_load: spec-tune --load, published for this
// class, never another's) bounds it instead. The price decides wherever it prices (the analyzer the
// one decision source, the published tables its exam): the #1315 A/B found a class table ahead of
// it by 3 % (5070 Ti Gemma 4 26B, #1321) and one 17 % behind (3060 Gemma 4 12B, a table measured on
// an older engine: 2:3,5:1 at C8 249 tok/s against the priced 2:3,5:2,9:0's 301). true when the
// class table stood.
bool price_or_measured(spec::ResolvedSpeculation& resolved, const spec::RoundFacts& facts,
                       const spec::CardRates& card, const spec::ProposalRows* rows) {
    spec::price_load(resolved.profile, facts, card, rows);
    // Over the choices the facts can run (price_load's), not one it dropped (Opus on #1327).
    if (spec::prices_two_streams(spec::runnable_of(resolved.profile, facts)) ||
        !resolved.class_load_measured) {
        return false;
    }
    resolved.profile.load       = resolved.class_load;
    resolved.profile.load_basis = "measured";
    resolved.notes.push_back("load bounds " + spec::load_label(resolved.class_load) +
                             " measured on this GPU class: the facts do not price the joint verify "
                             "of each of its choices at two streams or more");
    return true;
}

// The target's matrices as the price reads them, at 1, 8, 16 and 32 rows (ms); nothing where they
// have no price.
std::string matrices_note(const spec::RoundFacts& facts, const spec::CardRates& card) {
    const spec::StepPrices prices(facts, card);
    std::string out;
    for (const int rows : {1, 8, 16, 32}) {
        const auto seconds = prices.matrices(rows);
        if (!seconds) { return ""; }
        char buf[32];
        std::snprintf(buf, sizeof buf, " %d:%.2f", rows, *seconds * 1e3);
        out += buf;
    }
    return "; its matrices (ms by rows)" + out;
}

// One resolution's load table from `facts` (nullopt: none to price with; `why` says why) on `card`
// (#1315): a named local tune's own measured table stays; else price_or_measured (the price, the
// class's measured table where it prices nothing at two streams); with nothing to price with or no
// known one-request gain, measured_or_unpriced. `whose` names the facts in the note.
void price_one(spec::ResolvedSpeculation& resolved, const std::optional<spec::RoundFacts>& facts,
               const std::string& why, const spec::CardRates& card, const spec::ProposalRows* rows,
               const std::string& whose) {
    // Every choice it runs (overall, thinking, non-thinking): a profile whose default decodes
    // plainly may draft in thinking (Codex on #1319); facts_load prices each.
    const std::set<spec::Mode> modes = spec::drafting_modes(resolved.profile);
    if (modes.empty()) { return; }
    if (resolved.source.starts_with("local tune") && !resolved.profile.load.empty() &&
        resolved.profile.load_basis == "measured") {
        return;
    }
    if (!facts) { return measured_or_unpriced(resolved, why); }
    if (std::none_of(modes.begin(), modes.end(),
                     [&](spec::Mode m) { return facts->drafters.contains(spec::mode_name(m)); })) {
        return measured_or_unpriced(
            resolved, facts->drafters.empty() ? why : "no round facts of its drafter kinds");
    }
    if (!card.known()) {
        return measured_or_unpriced(resolved, "this GPU's rates are not in the facts table");
    }
    // A default whose one-request gain nobody measured (a built-in drafter's untuned default) has
    // no gain to scale: nothing priced (its old 8:2 / 2:3 tables were literals).
    const auto gained = [](const spec::Choice& c) {
        return c.config.enabled() && c.tok_s > 0 && c.plain_tok_s > 0;
    };
    const spec::ServedChoices runs = spec::engine_runs(resolved.profile);
    if (!gained(runs.overall) && !gained(runs.thinking) && !gained(runs.non_thinking)) {
        return measured_or_unpriced(resolved, "no measured one-request gain of its choices");
    }
    try {
        if (price_or_measured(resolved, *facts, card, rows)) { return; }
        if (resolved.profile.load_basis == "none") {
            return measured_or_unpriced(resolved,
                                        "no choice it runs has its drafter's round facts");
        }
    } catch (const std::exception& e) {
        return measured_or_unpriced(resolved, std::string("pricing: ") + e.what());
    }
    // The numbers behind it: the one-request gain and R_1 / R_C at its depth of the first choice
    // the Engine runs that the facts priced (the default, else the thinking or other one).
    const spec::Choice* first = &runs.overall;
    for (const spec::Choice* c : {&runs.overall, &runs.thinking, &runs.non_thinking}) {
        if (c->config.enabled() && facts->drafters.contains(spec::mode_name(c->config.mode))) {
            first = c;
            break;
        }
    }
    const spec::Choice& def = *first;
    std::string scales;
    if (const auto it = resolved.profile.joint_scale.find(def.config.label());
        it != resolved.profile.joint_scale.end()) {
        for (const auto& [streams, scale] : it->second) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%s%d:%.2f", scales.empty() ? "" : " ", streams, scale);
            scales += buf;
        }
    }
    char gain[32];
    std::snprintf(gain, sizeof gain, "%.2f", def.speedup());
    resolved.notes.push_back("load bounds " + spec::load_label(resolved.profile.load) +
                             " from the joint verify's price on this card (" + whose + "; " +
                             def.config.label() + " gains " + gain + " at one request, R1/RC " +
                             (scales.empty() ? "unpriced" : scales) + matrices_note(*facts, card) +
                             ")");
}

// The load table of whatever resolved (#1315), the profile and each drafter kind it does not draft
// with (other_kinds), by one rule (price_one): the joint verify priced on this card from the
// artifact's own round facts (spec::artifact_round_facts: its target, its built-in drafter
// components and the drafter artifacts attached beside it), the class's measured table over it.
void price_resolved_load(const std::filesystem::path& artifact, const spec::GpuKey& gpu,
                         spec::ResolvedSpeculation& resolved) {
    std::optional<spec::RoundFacts> facts;
    std::string why =
        "no round facts of a drafter it speculates with, in the artifact or beside it";
    spec::ProposalRows rows;
    try {
        std::vector<std::filesystem::path> attached;
        std::set<std::string> paths;
        const auto add = [&](const spec::ResolvedSpeculation& r) {
            for (const auto& [name, path] : r.drafters) {
                if (!path.empty() && !path.starts_with("component:") && paths.insert(path).second) {
                    attached.emplace_back(path);
                }
            }
        };
        add(resolved);
        for (const auto& other : resolved.other_kinds) { add(other); }
        facts = spec::artifact_round_facts(artifact, attached);
        rows  = spec::artifact_proposal_rows(artifact::Reader(artifact).directory());
    } catch (const std::exception& e) {
        facts.reset();
        why = std::string("the artifact's round facts: ") + e.what();
    }
    const spec::CardRates card = spec::card_rates(gpu);
    // The artifact's own head rows, an empty set where it has none (the full head).
    price_one(resolved, facts, why, card, &rows, "the artifact's round facts");
    resolved.facts = facts;
    for (auto& other : resolved.other_kinds) {
        price_one(other, facts, why, card, &rows, "the artifact's round facts");
        // A mode's own resolution replaces the primary one (subject_of_mode): it carries the
        // facts the offload's price reads too.
        other.facts = facts;
    }
}

std::optional<spec::ResolvedSpeculation> resolve(const std::filesystem::path& artifact,
                                                 const spec::GpuKey& gpu,
                                                 const std::filesystem::path& local_profile) {
    std::string id;
    try {
        id = spec::artifact_id_hex(artifact);
    } catch (const std::exception&) {
        if (!local_profile.empty()) {
            throw std::runtime_error("refusing the named speculation tune " +
                                     local_profile.string() + ": the artifact's id is unreadable");
        }
        return std::nullopt;
    }
    auto resolved = spec::resolve_speculation(artifact, id, gpu, local_profile);
    spec::require_named_tune(resolved);
    if (!resolved.found()) {
        default_for_builtin_drafter(startable_components(artifact, gpu),
                                    proposal_head_drafters(artifact), resolved);
        // The built-in drafter's default serves: the missing manifest changes nothing to say.
        if (resolved.found() && !resolved.missing_manifest.empty()) {
            std::erase(resolved.notes, resolved.missing_manifest);
        }
    }
    price_resolved_load(artifact, gpu, resolved);
    if (const auto all = artifact_components(artifact);
        !gpu.block_drafters && (all.contains("dflash") || all.contains("dflash2"))) {
        resolved.notes.push_back(
            "the model's host table is read from the disk (too little free RAM, "
            "or --host-table disk), which its DFlash drafter cannot run with: "
            "the drafter is left out");
    }
    return resolved;
}

std::optional<spec::ResolvedSpeculation> resolve(const std::filesystem::path& artifact, int device,
                                                 const std::filesystem::path& local_profile) {
    return resolve(artifact, spec::gpu_identity(device).key, local_profile);
}

// The choices a product of the Engine runs: the profile's served choices when its tune recorded
// them (it chose configurations the Engine cannot run), else its own.
spec::Profile engine_choices(const spec::Profile& profile, std::vector<std::string>* notes) {
    if (!profile.served) { return profile; }
    spec::Profile out              = profile;
    const spec::ServedChoices runs = spec::engine_runs(profile);
    out.overall                    = runs.overall;
    out.non_thinking               = runs.non_thinking;
    out.thinking                   = runs.thinking;
    if (notes) {
        notes->push_back("the profile's served choices: the tune's best configurations the "
                         "Engine runs (it chose " +
                         profile.overall.config.label() + " by default)");
    }
    return out;
}

} // namespace

SpeculativeBackend backend_of_drafter_kind(std::string_view kind) noexcept {
    if (kind == "mtp" || kind == "gemma4_assistant" || kind == "nemotron_h_mtp") {
        return SpeculativeBackend::Mtp;
    }
    if (kind == "dflash") { return SpeculativeBackend::DFlash; }
    if (kind == "dflash2") { return SpeculativeBackend::DFlash2; }
    return SpeculativeBackend::None;
}

spec::EngineSupport engine_support(const std::filesystem::path& artifact) {
    try {
        const artifact::Reader reader(artifact);
        const auto& components = reader.directory().components;
        const auto text        = components.find("text");
        if (text == components.end() || !text->second.config.is_object()) { return {}; }
        return spec::engine_support(text->second.config.value("model_type", std::string()));
    } catch (const std::exception&) {
        return {};
    }
}

SpeculativeOptions with_given_settings(SpeculativeOptions picked, const SpeculativeOptions& given) {
    picked.watchdog_window     = given.watchdog_window;
    picked.watchdog_min_rounds = given.watchdog_min_rounds;
    picked.shared_trip_floor   = given.shared_trip_floor;
    picked.stop_chains         = given.stop_chains;
    if (drafts_beside_chains(picked.backend)) {
        picked.side_draft_tokens = given.side_draft_tokens;
        // DFlash2 verifies copies only where it verifies side drafts, the first DFlash none.
        if (picked.backend == SpeculativeBackend::Mtp ||
            (picked.backend == SpeculativeBackend::DFlash2 && given.side_draft_tokens != 0)) {
            picked.ngram_draft_tokens = given.ngram_draft_tokens;
            picked.ngram_min_match    = given.ngram_min_match;
        }
    }
    return picked;
}

std::optional<std::uint32_t> profile_depth(const SpeculationSubject& subject,
                                           SpeculativeBackend backend, bool thinking,
                                           std::string* source) {
    const auto& resolved = subject.resolved;
    if (!resolved || !resolved->found() || backend == SpeculativeBackend::None) { return std::nullopt; }
    const spec::Profile profile = engine_choices(resolved->profile, nullptr);
    const spec::Choice& choice  = spec::pick(profile, thinking);
    if (!choice.config.enabled() || choice.config.k <= 0 || backend_of(choice.config.mode) != backend ||
        !subject.support.runs(choice.config)) {
        return std::nullopt;
    }
    if (source) { *source = resolved->source + ": " + choice.config.label(); }
    return static_cast<std::uint32_t>(choice.config.k);
}

double shallower_floor(const std::vector<std::pair<int, double>>& floors, int depth) {
    const std::pair<int, double>* below = nullptr;
    const std::pair<int, double>* above = nullptr;
    for (const auto& point : floors) {
        if (point.second <= 1.0 || point.first <= 0) { continue; }
        if (point.first == depth) { return point.second; }
        if (point.first < depth && (below == nullptr || point.first > below->first)) {
            below = &point;
        }
        if (point.first > depth && (above == nullptr || point.first < above->first)) {
            above = &point;
        }
    }
    if (below != nullptr && above != nullptr) {
        const double t = double(depth - below->first) / double(above->first - below->first);
        return below->second + t * (above->second - below->second);
    }
    const auto* nearest = above != nullptr ? above : below;
    if (nearest == nullptr) { return 0.0; }
    return 1.0 + (nearest->second - 1.0) * double(depth) / double(nearest->first);
}

namespace {

// A server's speculation for `profile`'s choices, with `primary` as the engine's default.
ServedSpeculation served_of(const spec::Profile& profile, const spec::Choice& primary,
                            const spec::ResolvedSpeculation& resolved,
                            const SpeculationSubject& subject, bool per_request,
                            std::optional<bool> thinking, ServedSpeculation out) {
    const spec::EngineSupport& can = subject.support;
    out.menu = spec::build_menu(profile, primary, [&](const spec::Choice& choice) {
        return drafter_present(choice, resolved) && can.runs(choice.config);
    });
    if (out.menu.mode == spec::Mode::None) { return out; }
    const bool head = subject.proposal_drafters.contains(std::string(spec::mode_name(out.menu.mode)));
    out.engine.backend      = backend_of(out.menu.mode);
    if (primary.config.mode == out.menu.mode) {
        out.engine.drafter = separate_drafter(primary, resolved);
    }
    out.engine.draft_tokens = static_cast<std::uint32_t>(out.menu.primary.config.k);
    out.engine.proposal_head = model_draft_head(
        subject.artifact, out.engine.backend, out.engine.drafter,
        out.menu.proposal_head && head ? ProposalHead::Optimized : ProposalHead::Full);
    if (out.menu.proposal_head && !head) {
        out.notes.push_back("the artifact has no proposal head; drafting with the full head");
    }
    // A profile measured elsewhere: every entry's and depth's floor at least foreign_floor's there
    // (a shallower-to-fit choice interpolates between raised floors, which can fall below its own;
    // --spec-select thinking serves each entry per request).
    const bool head_here = head;
    for (spec::MenuChoice* entry :
         {&out.menu.primary, &out.menu.thinking, &out.menu.non_thinking, &out.menu.overall}) {
        entry->floor = ran_floor(resolved, entry->config, head_here, entry->floor, &out.notes);
    }
    out.engine.acceptance_floor = watchdog_floor(out.menu.primary.floor);
    // The step-down depths and floors are the menu's shallower entries' (SpeculationMenu::
    // step_down), raised above at their own mode, depth and head (all ran_floor keys on): nothing
    // to raise again.
    out.engine.step_down = request_speculation(out.menu, out.menu.primary).step_down;
    if (per_request) {
        for (const std::int32_t depth : out.menu.depths()) {
            if (depth != out.menu.primary.config.k) {
                out.engine.request_draft_tokens.push_back(static_cast<std::uint32_t>(depth));
            }
        }
    } else {
        // A step runs only as shallow as a captured launch window.
        for (const auto& step : out.engine.step_down) {
            out.engine.request_draft_tokens.push_back(step.draft_tokens);
        }
    }
    ServedLoad load = served_load(profile, out.menu.primary.config, per_request, thinking);
    out.engine.load = engine_load(load.load, speculative_window(out.engine));
    out.load_one_configuration = load.one_configuration;
    if (load.one_configuration) {
        out.notes.push_back("load bounds " + spec::load_label(load.load) + " for " +
                            out.menu.primary.config.label() +
                            " on every request (no per-request choice), judged on " +
                            (*thinking ? "the thinking section and the answers" : "the answers") +
                            "; each choice at its own depth: " + spec::load_label(profile.load));
    }
    out.engine.side_drafts      = priced_side_drafts(out.engine, profile);
    out.engine.copy_costs       = priced_copy_costs(out.engine, profile);
    out.engine.sure_chains      = priced_sure_chains(out.engine, profile, can.mtp_depth);
    out.load_basis              = profile.load_basis;
    out.engine.context_limit = profile.context_limit;
    out.engine.decision_sources = decision_sources_of(resolved);
    for (std::string& note : fit_draft_widths(out.engine, can)) {
        out.notes.push_back(std::move(note));
    }
    return out;
}

// spec::facts_load for `runs` alone at a one-request gain of `gain`, over `priced`'s measurements
// (its gains at shallower depths) and joint verify's price. `gain` is over every section, so the
// table checks the overall choice only: copied into the thinking and non-thinking ones it would
// stand for their own sections' gains at its depth, while their shallower depths took theirs.
std::vector<spec::LoadBound> facts_load_as(const spec::Profile& priced, const spec::Choice& runs,
                                           double gain) {
    spec::Profile p       = priced;
    p.overall             = runs;
    p.overall.tok_s       = gain;
    p.overall.plain_tok_s = 1.0;
    p.thinking = p.non_thinking = spec::Choice{};
    p.served.reset();
    p.fit_fallback.reset();
    return spec::facts_load(p);
}

// The load table of `out`, a profile that runs one configuration (`out.overall`) as every choice
// in place of `shown`'s choices (a shallower depth of one of its drafters, or its fit fallback),
// from `shown`'s table. Under a bound of d at C streams a choice runs min(d, its own depth), so a
// table shows a depth at C only where the choices it bounded ran that depth there.
//   - Where the root profile's table is priced from the facts (`root_basis`, the profile the
//     user's subject resolved: every source but a named local tune's measured table, #1315), the
//     table is priced again for `out` (as subject_of_mode does), with `gain` as its
//     configuration's one-request gain; where that gain is not known, as below.
//   - Otherwise (a local tune's measured table, or facts without the gain) a bound stays while
//     `out` runs under it the depth that the bounded choices of its drafter (mode and head) ran
//     there, min(d, own) == min(d, their deepest); from the first bound where it would run another
//     depth (a shallower depth under a bound of its parent's depth or deeper), nothing showed it
//     to gain there: plain decode from that count on, its bounds before the cut `shown`'s, basis
//     none. A drafter (or head) none of the bounded choices drafts with: spec::set_unpriced_load.
//     Counts below the first bound are left unbounded, as for `shown`: a measured table starts at
//     two streams.
void load_for(const spec::Profile& shown, spec::Profile& out, std::optional<double> gain,
              std::string_view root_basis) {
    out.load_basis = shown.load_basis;
    if (root_basis == "facts" && gain) {
        out.load       = facts_load_as(out, out.overall, *gain);
        out.load_basis = "facts";
        return;
    }
    out.load.clear();
    if (shown.load.empty()) { return; }
    const spec::SpecConfig& runs = out.overall.config;
    const spec::ServedChoices bounded =
        shown.served ? *shown.served
                     : spec::ServedChoices{shown.overall, shown.thinking, shown.non_thinking};
    // Of the bounded choices drafting as runs does: its mode and its head (a proposal head verifies
    // at another cost a round, so a bound measured with the full head shows nothing for it).
    std::int32_t deepest = 0;
    for (const spec::Choice* c : {&bounded.overall, &bounded.thinking, &bounded.non_thinking}) {
        if (c->config.enabled() && c->config.mode == runs.mode &&
            c->config.proposal_head == runs.proposal_head) {
            deepest = std::max(deepest, c->config.k);
        }
    }
    if (deepest == 0 || !runs.enabled()) {
        spec::set_unpriced_load(out);
        return;
    }
    for (const spec::LoadBound& bound : shown.load) {
        if (bound.depth != 0 && std::min(bound.depth, runs.k) != std::min(bound.depth, deepest)) {
            // Cut: its plain tail was never measured or priced, so the table is no price
            // (pool_head_gain reads only a measured or priced one).
            out.load_basis = "none";
            out.load.push_back(spec::LoadBound{.lanes = bound.lanes, .depth = 0});
            return;
        }
        out.load.push_back(bound);
        if (bound.depth == 0) { return; }
    }
}

// A choice's one-request gain from its own measurement where it carries one, else from the
// profile's measurements of its configuration (spec::measured_gain over every section).
std::optional<double> gain_of(const spec::Profile& profile, const spec::Choice& choice) {
    if (choice.tok_s > 0 && choice.plain_tok_s > 0) { return choice.speedup(); }
    return spec::measured_gain(profile, choice.config, std::nullopt);
}

// The profile with every choice replaced by its fit fallback, under a table of its own (load_for).
spec::Profile fallback_profile(const spec::Profile& profile) {
    spec::Profile out = profile;
    out.overall = out.thinking = out.non_thinking = *profile.fit_fallback;
    out.served.reset();
    out.fit_fallback.reset();
    load_for(profile, out, gain_of(profile, *profile.fit_fallback), profile.load_basis);
    return out;
}

} // namespace

SpeculationSubject speculation_subject(const std::filesystem::path& artifact, int device,
                                       const std::filesystem::path& local_profile) {
    return speculation_subject(artifact, spec::gpu_identity(device).key, local_profile);
}

SpeculationSubject speculation_subject(const std::filesystem::path& artifact,
                                       const spec::GpuKey& gpu,
                                       const std::filesystem::path& local_profile) {
    SpeculationSubject out;
    out.artifact      = artifact;
    out.resolved      = resolve(artifact, gpu, local_profile);
    out.components        = startable_components(artifact, gpu);
    out.proposal_drafters = proposal_head_drafters(artifact);
    out.support       = engine_support(artifact);
    out.at_key            = at_key_once(gpu, [artifact, local_profile](const spec::GpuKey& other) {
        return speculation_subject(artifact, other, local_profile);
    });
    return out;
}

SpeculationSubject::AtKey at_key_once(spec::GpuKey gpu,
                                      std::function<SpeculationSubject(const spec::GpuKey&)> make) {
    using Made = std::vector<std::pair<spec::GpuKey, SpeculationSubject>>;
    return [gpu = std::move(gpu), make = std::move(make),
            made = std::make_shared<Made>()](const SpeculationSubject::KeyChange& change) {
        spec::GpuKey other = gpu;
        change(other);
        for (const auto& [key, subject] : *made) {
            if (key == other) { return subject; }
        }
        return made->emplace_back(other, make(other)).second;
    };
}

SpeculationSubject subject_at(const SpeculationSubject& subject, ActivationMode mode) {
    if (!subject.at_key) { return subject; }
    return subject.at_key([mode](spec::GpuKey& key) { key.activations = mode; });
}

SpeculationSubject subject_of_heads(const SpeculationSubject& subject, spec::ModeSet modes) {
    if (!subject.at_key) { return subject; }
    return subject.at_key([modes](spec::GpuKey& key) { key.whole_heads = modes; });
}

void apply_builtin_default(SpeculationSubject& subject, const spec::GpuKey& gpu) {
    if (!subject.resolved) { return; }
    auto& resolved = *subject.resolved;
    if (!resolved.found()) {
        default_for_builtin_drafter(subject.components, subject.proposal_drafters, resolved);
    }
    // The planned target's load tables by the same rule as a start's (price_one), on the registry
    // record's round facts of this model until the artifact exists.
    const spec::CardRates card = spec::card_rates(gpu);
    const std::string why      = "no registry pair of this model prices its joint verify; the "
                                 "start prices it from the artifact's facts";
    const std::string whose = "the registry pair's round facts; the artifact's own once converted";
    const spec::ProposalRows* rows = resolved.planned_rows ? &*resolved.planned_rows : nullptr;
    price_one(resolved, resolved.planned_facts, why, card, rows, whose);
    for (auto& other : resolved.other_kinds) {
        price_one(other, other.planned_facts, why, card, rows, whose);
    }
}

namespace {

// What the misses are priced from: an artifact's own round facts, or those of a target planned
// before its conversion. Null without either.
const spec::RoundFacts* offload_facts(const SpeculationSubject& subject) {
    if (!subject.resolved) { return nullptr; }
    const auto& own     = subject.resolved->facts;
    const auto& planned = subject.resolved->planned_facts;
    return own ? &*own : planned ? &*planned : nullptr;
}

} // namespace

std::optional<spec::OffloadPrice> offload_price(const SpeculationSubject& subject,
                                                const OffloadStart& start) {
    const spec::RoundFacts* const read = offload_facts(subject);
    if (read == nullptr || !subject.resolved->found() || read->target.expert_bytes <= 0 ||
        start.link_bytes_per_s <= 0) {
        return std::nullopt;
    }
    const spec::RoundFacts& facts = *read;
    const spec::OffloadMisses misses = spec::offload_misses(start.model_type);
    // The cache's slots are split over the target's experts and those of the drafter it starts
    // with, not over those of a drafter it does not load or that keeps its own on the board.
    const auto held = [&](std::uint32_t cache_mib, const std::string& drafter) {
        const auto own      = facts.drafters.find(drafter);
        const bool cached   = own != facts.drafters.end() && misses.drafter > 0;
        const double routed =
            facts.target.expert_bytes + (cached ? own->second.pass.expert_bytes : 0.0);
        return std::min(1.0, double(std::uint64_t{cache_mib} << 20) / routed);
    };
    const SpeculativeOptions served = start.speculation(subject);
    const std::string served_with   = speculative_backend_name(served.backend);
    spec::OffloadPrice out;
    std::uint32_t mib = 0;
    try {
        mib = start.cache_mib(served);
        if (start.other_drafters) { out.plain_fraction = held(start.cache_mib({}), ""); }
    } catch (const std::exception&) {
        return std::nullopt; // the start sizes it and says why
    }
    out.cache_fraction = held(mib, served_with);
    for (const spec::Mode mode : {spec::Mode::Mtp, spec::Mode::DFlash, spec::Mode::DFlash2}) {
        const std::string name = spec::mode_name(mode);
        if (!facts.drafters.contains(name)) { continue; }
        std::uint32_t own = mib;
        if (start.other_drafters && name != served_with) {
            const SpeculationSubject one = subject_of_mode(subject, mode);
            if (!one.resolved || !spec::drafting_modes(one.resolved->profile).contains(mode)) {
                continue;
            }
            try {
                own = start.cache_mib(start.speculation(one));
            } catch (const std::exception&) {} // no such start: the served one's cache
        }
        out.drafter_fraction[name] = held(own, name);
    }
    out.link_bytes_per_s = start.link_bytes_per_s;
    out.misses           = misses;
    out.streams          = start.streams;
    return out;
}

bool price_offload(SpeculationSubject& subject, const spec::OffloadPrice& price,
                   const spec::GpuKey& gpu) {
    const spec::RoundFacts* const facts = offload_facts(subject);
    if (facts == nullptr) { return false; }
    subject.served_modes   = std::make_shared<SpeculationSubject::ServedModes>();
    spec::Profile& profile = subject.resolved->profile;
    spec::SelectOptions options;
    options.portable_within = 0;
    options.served          = subject.support;
    if (!spec::price_expert_offload(profile, *facts, spec::card_rates(gpu), price, options)) {
        return false;
    }
    // A table derived from the facts is derived again for the new choices (as subject_of_mode).
    if (profile.load_basis == "facts") { profile.load = spec::facts_load(profile); }
    return true;
}

SpeculationSubject subject_of_mode(SpeculationSubject subject, spec::Mode mode) {
    if (!subject.resolved) { return subject; }
    subject.served_modes = std::make_shared<SpeculationSubject::ServedModes>();
    // Resolved for another key it is still this mode's: a start's plan asks its chosen drafter's
    // subject for the output head that the memory leaves it (subject_by_memory).
    if (subject.at_key) {
        subject.at_key = [at_key = std::move(subject.at_key),
                          mode](const SpeculationSubject::KeyChange& change) {
            return subject_of_mode(at_key(change), mode);
        };
    }
    // A drafter the profile does not draft with: its own resolution (other_kinds).
    if (!spec::drafting_modes(subject.resolved->profile).contains(mode)) {
        auto& others   = subject.resolved->other_kinds;
        const auto own = std::find_if(others.begin(), others.end(), [&](const auto& other) {
            return spec::drafting_modes(other.profile).contains(mode);
        });
        if (own != others.end()) {
            spec::ResolvedSpeculation chosen = std::move(*own);
            // The kinds it does not draft with stay its other kinds (the profile it came from and
            // the rest): the pool rule prices the model's MTP head from them (head_priced_profile).
            const auto taken               = static_cast<std::size_t>(own - others.begin());
            spec::ResolvedSpeculation from = std::move(*subject.resolved);
            for (std::size_t i = 0; i < from.other_kinds.size(); ++i) {
                if (i != taken) { chosen.other_kinds.push_back(std::move(from.other_kinds[i])); }
            }
            from.other_kinds.clear();
            chosen.other_kinds.insert(chosen.other_kinds.begin(), std::move(from));
            subject.resolved = std::move(chosen);
        }
    }
    spec::Profile& p = subject.resolved->profile;
    const spec::Mode tuned = p.overall.config.mode;
    if (p.measurements.empty()) {
        // A published profile drafting with `mode` by default: a choice of another drafter beside
        // it (the 27B on gb203: mtp:3+head by default and for non-thinking requests, dflash2:7 for
        // thinking ones) is that drafter's, not this mode's. This mode's subject runs its default
        // there (#1330: else the MTP option fell out of the drafter axis at the default thinking
        // flag, and the choice weighed DFlash2 alone).
        // A facts table derived with the other drafter's choice in it is derived again below
        // (that drafter's unpriced load would bound this mode's to plain decode).
        if (tuned == mode && mode != spec::Mode::None) {
            bool changed        = false;
            const auto own_mode = [&](auto& choices) {
                for (spec::Choice* c : {&choices.thinking, &choices.non_thinking}) {
                    if (c->config.enabled() && c->config.mode != mode) {
                        *c      = choices.overall;
                        changed = true;
                    }
                }
            };
            own_mode(p);
            if (p.served && p.served->overall.config.mode == mode) { own_mode(*p.served); }
            if (p.portable && p.portable->overall.config.mode == mode) { own_mode(*p.portable); }
            if (!changed) { return subject; }
        } else {
            // Else its fit fallback of that mode (another drafter, measured to fit where the
            // default does not) as every choice.
            if (!p.fit_fallback || p.fit_fallback->config.mode != mode) { return subject; }
            p.overall = p.thinking = p.non_thinking = *p.fit_fallback;
            p.fit_fallback.reset();
            p.served.reset();
            p.portable.reset();
        }
    } else {
        // The other drafters' measurements stay beside it, in the profile as it was: where this
        // mode's drafter does not fit, the model's MTP head is priced from them
        // (head_priced_profile). Without them the head had no gain, and decoded plainly from two
        // requests on.
        spec::ResolvedSpeculation whole = *subject.resolved;
        whole.other_kinds.clear();
        const auto others = std::erase_if(p.measurements, [&](const spec::Measurement& m) {
            return m.config.enabled() && m.config.mode != mode;
        });
        p.served.reset();
        p.portable.reset();
        spec::SelectOptions options;
        options.portable_within = 0;
        options.served          = subject.support; // the choices the Engine runs
        spec::select(p, options);
        if (others > 0) {
            auto& kinds = subject.resolved->other_kinds;
            kinds.insert(kinds.begin(), std::move(whole));
        }
    }
    // A table derived from the facts (a pair priced for this card) is derived again for the
    // choices of this mode: the old one bounded the choices before the reselection, which may run
    // a depth it never checked, and the joint price already covers every measured configuration.
    // A load table was measured with the default's drafter: another kind's is not known, so one
    // request speculates and two or more decode plainly (as for a pair measured elsewhere).
    if (p.load_basis == "facts") {
        p.load = spec::facts_load(p);
    } else if (tuned != mode && !p.load.empty()) {
        spec::set_unpriced_load(p);
    }
    return subject;
}

std::optional<ServedSpeculation> served_speculation(const SpeculationSubject& subject,
                                                    bool thinking, bool per_request) {
    const auto& resolved = subject.resolved;
    if (!resolved || !resolved->found()) { return std::nullopt; }
    ServedSpeculation out;
    out.source                  = resolved->source;
    out.basis                   = resolved->basis;
    out.notes                   = resolved->notes;
    const spec::Profile profile = engine_choices(resolved->profile, &out.notes);
    // Per request, a default that decodes plainly still loads the drafter the other flag's
    // choice drafts with: its requests decode plainly at their own (plain) entry of the menu.
    const spec::Choice& own   = spec::pick(profile, thinking);
    const spec::Choice& other = spec::pick(profile, !thinking);
    const spec::Choice& primary =
        per_request && !own.config.enabled() && other.config.enabled() ? other : own;
    return served_of(profile, primary, *resolved, subject, per_request, thinking, std::move(out));
}

std::optional<ServedSpeculation> served_speculation(const std::filesystem::path& artifact,
                                                    int device, bool thinking, bool per_request,
                                                    const std::filesystem::path& local_profile) {
    return served_speculation(speculation_subject(artifact, device, local_profile), thinking,
                              per_request);
}

std::optional<spec::Profile> shallower_profile(const spec::Profile& profile,
                                               const spec::SpecConfig& config, double floor) {
    if (!config.enabled() || config.k <= 1) { return std::nullopt; }
    // The drafter the profile runs this mode with.
    std::vector<const spec::Choice*> choices{&profile.overall, &profile.thinking,
                                             &profile.non_thinking};
    if (profile.fit_fallback) { choices.push_back(&*profile.fit_fallback); }
    const auto same = std::find_if(choices.begin(), choices.end(), [&](const spec::Choice* c) {
        return c->config.mode == config.mode;
    });
    if (same == choices.end()) { return std::nullopt; }
    spec::Choice shallower = **same;
    shallower.config       = config;
    shallower.config.k     = config.k - 1;
    // Its watchdog floor (a round's cost in plain-decode tokens) at the shallower depth, from the
    // floors the profile measured for this mode and head at other depths and the tried depth's own
    // (a proposal head drafts at another cost per round).
    std::vector<std::pair<int, double>> floors{{config.k, floor}};
    for (const spec::Choice* choice : choices) {
        if (choice->config.mode == config.mode &&
            choice->config.proposal_head == config.proposal_head) {
            floors.emplace_back(choice->config.k, choice->floor_tokens_per_round);
        }
    }
    shallower.floor_tokens_per_round = shallower_floor(floors, shallower.config.k);
    spec::Profile out                = profile;
    out.overall                      = shallower;
    out.thinking                     = shallower;
    out.non_thinking                 = shallower;
    out.served.reset();
    out.fit_fallback.reset();
    // Its load table from the table its drafter ran under (the fit fallback's own where it is the
    // fallback's): the shallower depth was not shown to gain where that table ran a deeper one.
    // Its one-request gain is the profile's measurement of it, not its parent's.
    const bool of_fallback = profile.fit_fallback && *same == &*profile.fit_fallback;
    load_for(of_fallback ? fallback_profile(profile) : profile, out,
             spec::measured_gain(profile, shallower.config, std::nullopt), profile.load_basis);
    return out;
}

std::optional<ServedSpeculation> served_shallower(const SpeculationSubject& subject,
                                                  bool per_request, const spec::SpecConfig& config,
                                                  double floor) {
    if (!config.enabled() || config.k <= 1) { return std::nullopt; }
    const auto& resolved = subject.resolved;
    if (!resolved || !resolved->found()) { return std::nullopt; }
    const auto profile = shallower_profile(resolved->profile, config, floor);
    if (!profile) { return std::nullopt; }
    ServedSpeculation out;
    out.source =
        resolved->source + " (" + profile->overall.config.label() + ", shallower to fit)";
    out.basis = resolved->basis;
    out.notes = resolved->notes;
    out       = served_of(*profile, profile->overall, *resolved, subject, per_request, std::nullopt,
                          std::move(out));
    if (out.menu.mode == spec::Mode::None) { return std::nullopt; }
    return out;
}

std::optional<ServedSpeculation> deepest_fitting_shallower(
    spec::MenuChoice tried,
    const std::function<std::optional<ServedSpeculation>(const spec::SpecConfig&, double)>&
        shallower,
    const std::function<bool(const ServedSpeculation&)>& fits) {
    const std::int32_t deepest = tried.config.k - 1;
    if (!tried.config.enabled() || deepest < 1) { return std::nullopt; }
    std::optional<ServedSpeculation> best; // the deepest candidate known to fit
    bool best_built = false;               // whether the last `fits` call built `best`
    // Whether the candidate at `depth` fits; nullopt when there is none (no drafter for the mode).
    const auto probe = [&](std::int32_t depth) -> std::optional<bool> {
        spec::SpecConfig config = tried.config;
        config.k                = depth + 1;
        // The tried depth's floor is a measurement only there: elsewhere the profile's floors.
        auto candidate = shallower(config, config.k == tried.config.k ? tried.floor : 0.0);
        if (!candidate) { return std::nullopt; }
        best_built = fits(*candidate);
        if (best_built) { best = std::move(candidate); }
        return best_built;
    };
    const auto first = probe(deepest);
    if (!first || *first) { return best; }
    if (deepest == 1) { return std::nullopt; }
    const auto one = probe(1);
    if (!one || !*one) { return std::nullopt; }
    // Depth `fit` fits and `refused` does not: halve the depths between them.
    std::int32_t fit = 1, refused = deepest;
    while (refused - fit > 1) {
        const std::int32_t middle = fit + (refused - fit) / 2;
        const auto fits_there     = probe(middle);
        if (!fits_there) { break; }
        if (*fits_there) {
            fit = middle;
        } else {
            refused = middle;
        }
    }
    // A deeper candidate was refused after `best` was built: build `best` again.
    if (!best_built && !fits(*best)) { return std::nullopt; }
    return best;
}

ServedLoad served_load(const spec::Profile& profile, const spec::SpecConfig& primary,
                       bool per_request, std::optional<bool> thinking) {
    ServedLoad out{.load = profile.load};
    if (per_request || !thinking || profile.load_basis != "facts") { return out; }
    // A profile whose every choice the Engine runs is one configuration already (subject_of_mode's
    // fit fallback of another drafter, as served_fit_fallback's): its table bounds that
    // configuration alone, as the fit fallback's own step keeps it.
    const spec::ServedChoices runs_all = spec::engine_runs(profile);
    bool one_already                   = true;
    for (const spec::Choice* c : {&runs_all.overall, &runs_all.thinking, &runs_all.non_thinking}) {
        if (c->config.enabled() && c->config != primary) { one_already = false; }
    }
    if (one_already) { return out; }
    spec::Choice runs;
    runs.config = primary;
    if (auto one = spec::facts_load_one(profile, runs, *thinking)) {
        out.load              = std::move(*one);
        out.one_configuration = true;
    }
    return out;
}

spec::Profile served_choices(const spec::Profile& profile) { return engine_choices(profile, nullptr); }

bool per_request_pays(const SpeculationSubject& subject, bool thinking) {
    const auto& resolved = subject.resolved;
    if (!resolved || !resolved->found() || resolved->profile.disabled) { return false; }
    const spec::Profile served = engine_choices(resolved->profile, nullptr);
    // A published profile keeps its choices, not the measurements behind them: its tune chose
    // each flag's configuration on that flag's own sections, so where the two draft with one
    // drafter at different depths each request runs its own (#1508: the RTX 4090's Qwen3.8 27B
    // UD-Q4_K_XL profile, DFlash2 11 with thinking and 7 without, served 11 to every request).
    // Choices of two drafters stay one configuration: no measurement says the switch pays. A
    // pair's choice (basis measured, or preliminary: a sibling's, the group's prior) is not a
    // tune's own choice per flag, and keeps the measured rule.
    const bool published =
        resolved->basis == "own" || resolved->basis == "similar" || resolved->basis == "generic";
    if (served.measurements.empty() && published) {
        const spec::SpecConfig& fixed = spec::pick(served, thinking).config;
        const spec::SpecConfig& own   = spec::pick(served, !thinking).config;
        return fixed.enabled() && own.enabled() && fixed.mode == own.mode && fixed.k != own.k;
    }
    return spec::per_request_gain(served, thinking) >= 1.0 + kPerRequestMargin;
}

const char* fallback_step_name(FallbackStep step) noexcept {
    switch (step) {
    case FallbackStep::FitFallback:
        return "fit_fallback";
    case FallbackStep::Shallower:
        return "shallower";
    case FallbackStep::Head:
        return "head";
    }
    return "fit_fallback";
}

std::optional<ServedSpeculation>
fit_fallbacks(const SpeculationSubject& subject, const ServedSpeculation& refused, bool per_request,
              const std::function<bool(const ServedSpeculation&, FallbackStep)>& fits) {
    spec::MenuChoice tried = refused.menu.primary;
    if (auto fallback = served_fit_fallback(subject, per_request)) {
        tried = fallback->menu.primary;
        if (fits(*fallback, FallbackStep::FitFallback)) { return fallback; }
    }
    if (auto deepest = deepest_fitting_shallower(
            tried,
            [&](const spec::SpecConfig& config, double floor) {
                return served_shallower(subject, per_request, config, floor);
            },
            [&](const ServedSpeculation& candidate) {
                return fits(candidate, FallbackStep::Shallower);
            })) {
        return deepest;
    }
    // No head where an MTP was refused already (the profile's choice or its fit fallback).
    if (auto head = refused.menu.mode == spec::Mode::Mtp
                        ? std::nullopt
                        : served_head_fallback(subject, per_request, tried.config.mode);
        head && fits(*head, FallbackStep::Head)) {
        return head;
    }
    return std::nullopt;
}

std::optional<spec::Mode> pool_running_mode(const ServedSpeculation& served) {
    if (served.basis == "builtin") { return std::nullopt; }
    return served.menu.mode;
}

namespace {

// A priced pool in the start's log: " pays (2.10 of plain decode)".
std::string weighed_price(const HeadPrice& price) {
    char of[72];
    std::snprintf(of, sizeof of, " (%.2f of plain decode, %.2f at the load asked for)",
                  *price.over_plain, *price.asked);
    return (price.pays ? " pays" : " does not pay") + std::string(of);
}

} // namespace

PoolDecision pool_rule(const SpeculationSubject& subject, bool per_request,
                       std::uint32_t with_drafter, std::uint32_t concurrency,
                       const std::function<PoolSize()>& plain_pool,
                       const std::function<std::optional<PoolSize>(ServedSpeculation&)>& head_pool,
                       std::optional<spec::Mode> running, const ServedSpeculation* drafted,
                       std::optional<PoolSize> drafted_pool, const StreamPrice& prefill) {
    PoolDecision out;
    const bool below = drafted_pool && drafted_pool->below_floor;
    if (with_drafter == 0 || (with_drafter >= concurrency && !below)) { return out; }
    const PoolSize plain = plain_pool();
    out.plain            = plain.contexts;
    // A drafter that cut an automatic context below the plan's floor, where plain decode holds the
    // floor: prompts are refused with HTTP 400 that the server would answer without it, and no
    // speed pays for that (#1597, decision 353). The MTP head takes its place where it holds the
    // floor and pays, else plain decode. It turns back starts that drafted faster on a short
    // context (RTX 5070 Ti, Qwen3.8-27B UD-IQ4_XS at --max-concurrency 8: mtp:5 on 5,760 tokens
    // 463 tok/s, plain decode on 60,096 279).
    const bool refuses = below && plain.contexts != 0 && !plain.below_floor;
    // No more whole contexts beside plain decode: the drafter stays, unless plain decode's pool
    // serves more of the streams by the requests its tokens hold (pool_slots), as the price below
    // weighs them. Whole contexts alone call every pool of a card near its line one context,
    // whatever its tokens (#1597: RTX 2080 SUPER, gemma-4-12b Q4_K_M at --max-concurrency 8: mtp:5
    // on a 1,024-token survival rung, plain decode 32,768 tokens, both "1 context": 145 tok/s at
    // C1, C4 and C8 alike against plain decode's 300 at C8).
    const bool plain_serves_more =
        drafted_pool &&
        std::min(concurrency, pool_slots(plain)) > std::min(concurrency, pool_slots(*drafted_pool));
    if (out.plain <= with_drafter && !plain_serves_more && !refuses) { return out; }
    out.keep = PoolKeep::Plain;
    if (refuses) {
        out.weighed = "the drafter's " + std::to_string(drafted_pool->context) +
                      " tokens, below the plan's context floor, plain decode's " +
                      std::to_string(plain.context);
    }
    // The head is the model's MTP standing in for a separate drafter (served_head_fallback): its
    // pool priced against plain decode's over the mix (pool_head_price).
    const spec::Profile& priced = head_priced_profile(subject);
    spec::OverLoads head_loads; // the head's, where it pays
    if (auto head = served_head_fallback(subject, per_request, running)) {
        // The build sets the table it runs (head_pool), so the head is priced at those depths.
        auto pool = head_pool(*head);
        if (!out.weighed.empty()) { out.weighed += "; "; }
        out.weighed += "the head " + head->menu.primary.config.label() +
                       (pool ? " in " + std::to_string(pool->contexts) + " contexts" +
                                   (pool->survival ? " (a survival rung)" : "")
                             : std::string(" does not fit"));
        if (refuses && pool && pool->below_floor) {
            out.weighed += ", below the floor too";
            pool.reset();
        }
        // A head on a survival rung is priced as any other (#1389): its pool by the requests its
        // tokens hold, at every load the server runs.
        if (pool) {
            // The profile that measured the model's MTP prices the head (served_head_fallback's).
            const HeadPrice price = pool_head_price(
                concurrency, *pool, plain,
                [&](std::uint32_t streams) { return pool_head_gain(priced, *head, streams); },
                [&](std::uint32_t streams) { return plain_step_price(priced, streams); }, prefill);
            out.head_price = price.over_plain;
            out.priced     = "the MTP head";
            out.weighed += price.over_plain ? weighed_price(price)
                                            : (price.pays ? " (unpriced, holds four fifths)"
                                                          : " (unpriced, below four fifths)");
            if (price.pays) {
                out.keep = PoolKeep::Head;
                out.head = std::move(head);
                // Priced, it is held against the drafter below; a literal's word is the last one.
                if (!price.over_plain) { return out; }
                head_loads = price.loads();
            }
        }
    }
    // The drafter itself, whatever its mode (the model's MTP, the profile's or the built-in
    // default where no profile applies, or a separate DFlash), where no head pays in its place or
    // the head's price is less than its own: its pool is priced against plain decode's the same
    // way, from the profile that measured its mode, and stays where it pays (RTX 4090, Qwen3.8 27B
    // at 32K x 8: the built-in mtp K=5 leaves 4 of 8 contexts, plain 5; the published 366 tok/s at
    // C8 against plain decode's 255. #1337: RTX 3060, Qwen3.5-9B at 32K x 8, dflash K=7 in 4.7 of 8
    // contexts, 308.7 at C8 against 278.6).
    if (drafted != nullptr && drafted->menu.mode != spec::Mode::None && drafted_pool && !refuses) {
        const std::string label = drafted->menu.primary.config.label();
        if (!out.weighed.empty()) { out.weighed += "; "; }
        out.weighed += "the running " + label + " in " + std::to_string(drafted_pool->contexts) +
                       " contexts" + (drafted_pool->survival ? " (a survival rung)" : "");
        const spec::Profile& by_mode = drafter_priced_profile(subject, drafted->menu.mode);
        HeadPrice price              = pool_head_price(
            concurrency, *drafted_pool, plain,
            [&](std::uint32_t streams) { return pool_head_gain(by_mode, *drafted, streams); },
            [&](std::uint32_t streams) { return plain_step_price(by_mode, streams); }, prefill);
        // The four fifths are the MTP head's literal (basis Unknown, DECISIONS 80): an unpriced
        // drafter of another mode gives way, as it did before any drafter was priced (Opus on
        // #1341: a built-in DFlash's table is a literal, never a price).
        const bool literal = !price.over_plain && drafted->menu.mode != spec::Mode::Mtp;
        if (literal) { price.pays = false; }
        out.weighed += price.over_plain ? weighed_price(price)
                       : literal        ? " (unpriced: gives way)"
                                        : (price.pays ? " (unpriced, holds four fifths)"
                                                      : " (unpriced, below four fifths)");
        const bool better =
            out.keep != PoolKeep::Head ||
            (price.over_plain && spec::first_over_loads({head_loads, price.loads()}) == 1);
        if (price.pays && better) {
            out.keep       = PoolKeep::Drafter;
            out.head_price = price.over_plain;
            out.priced     = label;
            out.head.reset();
        } else if (!out.head_price) {
            out.head_price = price.over_plain;
            out.priced     = label;
        }
    }
    return out;
}

std::vector<std::uint32_t> mix_turns(std::uint32_t streams, std::uint32_t requests) {
    std::vector<std::uint32_t> out;
    if (streams == 0) { return out; }
    for (std::uint32_t left = requests; left > 0;) {
        out.push_back(std::min(streams, left));
        left -= out.back();
    }
    return out;
}

std::optional<double> mix_steps(std::uint32_t streams, std::uint32_t requests,
                                const StreamPrice& gain, const StreamPrice& step) {
    if (streams == 0) { return std::nullopt; }
    double total = 0;
    for (const std::uint32_t active : mix_turns(streams, requests)) {
        const auto g = gain(active);
        const auto s = step(active);
        if (!g || !s || !(*g > 0) || !(*s > 0)) { return std::nullopt; }
        // Each answer of the turn at g / s tokens a one-stream plain step.
        total += *s / *g;
    }
    return total;
}

std::uint32_t pool_slots(const PoolSize& pool, std::uint64_t request) noexcept {
    const std::uint64_t held = request == 0 ? 0 : pool.tokens / request;
    return static_cast<std::uint32_t>(
        std::max<std::uint64_t>(pool.contexts, std::min<std::uint64_t>(held, UINT32_MAX)));
}

std::uint32_t pool_slots(const PoolSize& pool) noexcept {
    return pool_slots(pool, std::uint64_t{choice::kRequestPrompt} + choice::kRequestAnswer);
}

std::vector<std::uint32_t> pool_loads(std::uint32_t concurrency) {
    return choice::server_loads(concurrency);
}

std::vector<MixPart> mix_parts(std::uint32_t concurrency, const PoolSize& head,
                               const PoolSize& plain) {
    const auto shorts = static_cast<std::uint32_t>(choice::kMixShortRequests);
    const auto longs  = static_cast<std::uint32_t>(choice::kMixLongRequests);
    choice::Task task;
    task.contexts = {plain.context};
    std::vector<MixPart> out;
    const std::uint32_t long_prompt = plain.context > 0 ? task.long_prompt() : 0;
    const bool has_long             = long_prompt > 0;
    const double all                = has_long ? double(shorts) + double(longs) : double(shorts);
    out.push_back({.requests = shorts,
                   .weight   = double(shorts) / all,
                   .head     = std::min(concurrency, pool_slots(head)),
                   .plain    = std::min(concurrency, pool_slots(plain)),
                   .prompt   = choice::kRequestPrompt,
                   .answer   = choice::kRequestAnswer});
    if (has_long) {
        // DECISIONS 73's long request holds its prompt and answer's pages, as a short one does.
        const std::uint64_t request = std::uint64_t{long_prompt} + task.answer;
        out.push_back({.requests = longs,
                       .weight   = double(longs) / all,
                       .head     = std::min(concurrency, pool_slots(head, request)),
                       .plain    = std::min(concurrency, pool_slots(plain, request)),
                       .prompt   = long_prompt,
                       .answer   = task.answer});
    }
    return out;
}

// The share of plain decode's whole contexts an unpriced head must hold, kUnpricedHeadShare of
// kUnpricedHeadOf (four fifths): the pool rule before #777, a literal with no derivation (basis
// Unknown, DECISIONS 80), kept only where the facts do not price the trade.
constexpr std::uint64_t kUnpricedHeadShare = 4;
constexpr std::uint64_t kUnpricedHeadOf    = 5;

HeadPrice pool_head_price(std::uint32_t concurrency, const PoolSize& head, const PoolSize& plain,
                          const StreamPrice& head_gain, const StreamPrice& step,
                          const StreamPrice& prefill) {
    HeadPrice out;
    // A prompt token's prefill on each pool's chunk (#1531), where both are priced: the parts' time
    // is then their answers' and their prompts' together, else their answers' alone (as before).
    std::optional<double> head_prefill, plain_prefill;
    if (prefill && head.chunk > 0 && plain.chunk > 0) {
        head_prefill  = prefill(head.chunk);
        plain_prefill = prefill(plain.chunk);
        if (!head_prefill || !plain_prefill) {
            head_prefill.reset();
            plain_prefill.reset();
        }
    }
    const auto part_time = [&](const std::optional<double>& answers, const MixPart& part,
                               const std::optional<double>& per_token) -> std::optional<double> {
        if (!answers || !per_token) { return answers; }
        return *answers * double(part.answer) + double(part.requests) * part.prompt * *per_token;
    };
    // The mix's time as DECISIONS 73 weighs its requests (choice::request_seconds): ln T the
    // parts' ln T weighted by their requests, so the head against plain decode is the weighted
    // sum of each part's ln(T_head / T_plain); at each load the server runs (pool_loads, #1389),
    // the mix sent by that many clients, by choice::load_weight.
    const std::vector<std::uint32_t> loads = pool_loads(concurrency);
    double log_ratio                       = 0;
    double asked                           = 0; // at the last load, the streams asked for
    bool priced                            = !loads.empty();
    for (std::size_t i = 0; i < loads.size(); ++i) {
        asked = 0;
        for (const MixPart& part : mix_parts(loads[i], head, plain)) {
            if (part.head == 0) { return out; }
            const auto with_head =
                part_time(mix_steps(part.head, part.requests, head_gain, step), part, head_prefill);
            const auto plainly =
                part_time(mix_steps(
                              part.plain, part.requests, [](std::uint32_t) { return 1.0; }, step),
                          part, plain_prefill);
            if (!with_head || !plainly) {
                priced = false;
                break;
            }
            asked += part.weight * std::log(*with_head / *plainly);
        }
        if (!priced) { break; }
        log_ratio += choice::load_weight(loads, i) * asked;
    }
    if (priced) {
        out.over_plain = std::exp(-log_ratio);
        out.asked      = std::exp(-asked);
        out.pays       = log_ratio <= 0 && asked <= spec::kAskedLoadLoss;
        return out;
    }
    // Not priced (a gain or a step price the facts do not give: a card whose generation has no
    // round-cost row, such as Ampere, or a profile without measurements): the rule before #777,
    // a literal kept until the facts exist (basis Unknown). The head runs where it holds at least
    // four fifths of the whole contexts plain decode does (or of every one served).
    out.pays =
        kUnpricedHeadOf * static_cast<std::uint64_t>(head.contexts) >=
        kUnpricedHeadShare * static_cast<std::uint64_t>(std::min(plain.contexts, concurrency));
    return out;
}

namespace {

// The head's one-request gain on `p`: measured over its sections, else the gain `p` keeps for that
// very choice (a registry profile keeps its choices' speedups, not the measurements behind them:
// #1321's 5070 Ti mtp:3+head, x2.50).
std::optional<double> head_gain(const spec::Profile& p, const spec::SpecConfig& config) {
    if (const auto measured = spec::priced_gain(p, config, std::nullopt)) { return measured; }
    for (const spec::Choice* c : {&p.overall, &p.non_thinking, &p.thinking}) {
        if (c->config.enabled() && c->config.label() == config.label() && c->speedup() > 0) {
            return c->speedup();
        }
    }
    return std::nullopt;
}

} // namespace

std::optional<double> pool_head_gain(const spec::Profile& priced, const ServedSpeculation& head,
                                     std::uint32_t streams) {
    spec::SpecConfig at = head.menu.primary.config;
    if (!at.enabled() || streams == 0) { return std::nullopt; }
    // An unpriced table's depths are no price (DECISIONS 80): only a table the facts priced or
    // the lab measured.
    if (head.load_basis != "facts" && head.load_basis != "measured") { return std::nullopt; }
    // The last bound at or below these streams, as the Engine reads its load table.
    for (const SpeculationLoad& bound : head.engine.load) {
        if (bound.lanes > streams) { break; }
        at.k = std::min(static_cast<std::int32_t>(bound.draft_tokens), head.menu.primary.config.k);
    }
    if (at.k <= 0) { return 1.0; }
    const auto gain = head_gain(priced, at);
    if (!gain) { return std::nullopt; }
    if (streams == 1) { return gain; }
    const auto by_streams = priced.joint_scale.find(at.label());
    if (by_streams == priced.joint_scale.end()) { return std::nullopt; }
    const auto scale = by_streams->second.find(static_cast<std::int32_t>(streams));
    if (scale == by_streams->second.end()) { return std::nullopt; }
    return *gain * scale->second;
}

std::optional<double> plain_step_price(const spec::Profile& priced, std::uint32_t streams) {
    if (streams == 1) { return 1.0; }
    const auto found = priced.plain_step_scale.find(static_cast<std::int32_t>(streams));
    if (found == priced.plain_step_scale.end()) { return std::nullopt; }
    return found->second;
}

HeadPrice load_price(const spec::Profile& priced, const ServedSpeculation& served,
                     std::uint32_t concurrency) {
    if (!served.drafts() || concurrency == 0) { return {}; }
    // Both pools hold every request (as many contexts as streams): the price is the mix's at each
    // load the server runs, the served table's depth and gain there against plain decode's.
    const PoolSize full{.contexts = concurrency};
    return pool_head_price(
        concurrency, full, full,
        [&](std::uint32_t streams) { return pool_head_gain(priced, served, streams); },
        [&](std::uint32_t streams) { return plain_step_price(priced, streams); });
}

void require_named_tune(const std::filesystem::path& artifact, int device,
                        const std::filesystem::path& local_profile) {
    if (!local_profile.empty()) { (void)resolve(artifact, device, local_profile); }
}

std::string tune_refusal(const std::filesystem::path& artifact, int device,
                         const std::filesystem::path& tune) {
    std::string id;
    try {
        id = spec::artifact_id_hex(artifact);
    } catch (const std::exception& e) {
        return tune.string() + ": the artifact's id is unreadable (" + e.what() + ")";
    }
    const auto gpu = spec::gpu_identity(device).key;
    return spec::tune_refusal(tune, id, gpu.chain.empty() ? std::string("*") : gpu.chain.front());
}

std::vector<std::string> speculation_notes(const std::filesystem::path& artifact, int device,
                                           const std::filesystem::path& local_profile) {
    const auto resolved = resolve(artifact, device, local_profile);
    if (!resolved) { return {"the artifact's id is unreadable"}; }
    if (resolved->found()) { return {}; }
    auto notes = resolved->notes;
    // A drafter that did not fit or could not be had is why the model decodes plainly.
    if (const auto manifest = spec::read_manifest(spec::manifest_path(artifact))) {
        for (const auto& d : manifest->drafters) {
            const bool variant = d.name.find('.') != std::string::npos;
            if (!variant &&
                (d.status.starts_with("incompatible") || d.status.starts_with("failed"))) {
                notes.push_back("drafter " + (d.repo.empty() ? d.name : d.repo) + " " + d.status);
            }
        }
    }
    return notes;
}

std::optional<ServedSpeculation> served_fit_fallback(const SpeculationSubject& subject,
                                                     bool per_request) {
    const auto& resolved = subject.resolved;
    if (!resolved || !resolved->found() || !resolved->profile.fit_fallback) { return std::nullopt; }
    ServedSpeculation out;
    out.source = resolved->source + " (fit fallback " +
                 resolved->profile.fit_fallback->config.label() + ")";
    out.basis                   = resolved->basis;
    out.notes  = resolved->notes;
    const spec::Profile profile = fallback_profile(resolved->profile);
    out = served_of(profile, profile.overall, *resolved, subject, per_request, std::nullopt,
                    std::move(out));
    if (out.menu.mode == spec::Mode::None) { return std::nullopt; }
    return out;
}

const spec::Profile& drafter_priced_profile(const SpeculationSubject& subject, spec::Mode mode) {
    static const spec::Profile none;
    if (!subject.resolved) { return none; }
    // Measured `mode`: in its measurements, or as a choice it made (a registry profile's).
    const auto measures = [mode](const spec::Profile& p) {
        return std::any_of(p.measurements.begin(), p.measurements.end(),
                           [mode](const spec::Measurement& m) {
                               return m.config.enabled() && m.config.mode == mode;
                           }) ||
               std::ranges::any_of(std::array{&p.overall, &p.non_thinking, &p.thinking},
                                   [mode](const spec::Choice* c) {
                                       return c->config.enabled() && c->config.mode == mode;
                                   });
    };
    const spec::Profile& own = subject.resolved->profile;
    if (measures(own)) { return own; }
    for (const spec::ResolvedSpeculation& other : subject.resolved->other_kinds) {
        if (measures(other.profile)) { return other.profile; }
    }
    return own;
}

const spec::Profile& head_priced_profile(const SpeculationSubject& subject) {
    return drafter_priced_profile(subject, spec::Mode::Mtp);
}

std::optional<ServedSpeculation> served_head_fallback(const SpeculationSubject& subject,
                                                      bool per_request,
                                                      std::optional<spec::Mode> running) {
    const auto& resolved = subject.resolved;
    if (!resolved || !resolved->found()) { return std::nullopt; }
    if (!running) { running = engine_choices(resolved->profile, nullptr).overall.config.mode; }
    if (*running == spec::Mode::Mtp) { return std::nullopt; }
    spec::ResolvedSpeculation head;
    head.floor_sources = resolved->floor_sources; // the model's own MTP floors, where it has them
    default_for_builtin_drafter(subject.components, subject.proposal_drafters, head);
    if (!head.found() || head.profile.overall.config.mode != spec::Mode::Mtp) {
        return std::nullopt;
    }
    // The profile's own MTP choice where the Engine runs one (its depth and proposal head were
    // measured on this GPU class and its joint verify priced): the head runs it, not the built-in
    // default (#1321: the 5070 Ti's Qwen3.8 27B, mtp:3+head beside a dflash2:7 thinking choice).
    {
        const spec::Profile runs_profile = engine_choices(resolved->profile, nullptr);
        for (const spec::Choice* c :
             {&runs_profile.non_thinking, &runs_profile.overall, &runs_profile.thinking}) {
            if (c->config.enabled() && c->config.mode == spec::Mode::Mtp) {
                head.profile.overall = head.profile.thinking = head.profile.non_thinking = *c;
                break;
            }
        }
    }
    // Its load table from the facts where the profile prices the head's configuration (its
    // one-request gain measured, its joint verify priced: Profile::joint_scale) and its own table
    // is priced or measured (the class's measured table where a choice is unpriced at two streams,
    // price_or_measured: the head runs alone, and the facts price it); else it stays unpriced
    // (spec::set_unpriced_load, as default_for_builtin_drafter leaves it). The profile that
    // prices it is the one that measured the model's MTP (head_priced_profile: the subject's
    // own, else its own resolution of MTP).
    const spec::Profile& priced = head_priced_profile(subject);
    // The depth as that profile measured it: its drafts through the draft head or the whole one
    // ("+head"); its rounds are priced at the head this artifact has either way (served_of runs
    // that one, whatever the label).
    spec::SpecConfig other_head = head.profile.overall.config;
    other_head.proposal_head    = !other_head.proposal_head;
    if (!priced.joint_scale.contains(head.profile.overall.config.label()) &&
        priced.joint_scale.contains(other_head.label())) {
        for (spec::Choice* c :
             {&head.profile.overall, &head.profile.thinking, &head.profile.non_thinking}) {
            c->config = other_head;
        }
    }
    const spec::Choice& runs = head.profile.overall;
    if (const auto gain = head_gain(priced, runs.config);
        (priced.load_basis == "facts" || priced.load_basis == "measured") && gain &&
        priced.joint_scale.contains(runs.config.label())) {
        head.profile.load       = facts_load_as(priced, runs, *gain);
        head.profile.load_basis = "facts";
    }
    ServedSpeculation out;
    out.source = resolved->source + " (fit fallback: the built-in " +
                 head.profile.overall.config.label() + ")";
    out.basis  = "builtin";
    out.notes  = resolved->notes;
    out = served_of(head.profile, head.profile.overall, head, subject, per_request, std::nullopt,
                    std::move(out));
    if (out.menu.mode == spec::Mode::None) { return std::nullopt; }
    return out;
}

std::filesystem::path model_drafter(const std::filesystem::path& artifact,
                                    SpeculativeBackend backend) {
    const auto manifest = spec::read_manifest(spec::manifest_path(artifact));
    if (!manifest || backend == SpeculativeBackend::None) { return {}; }
    for (const auto& drafter : manifest->drafters) {
        if (drafter.usable() && !drafter.artifact.empty() && drafter.component.empty() &&
            backend_of_drafter_kind(drafter.kind) == backend) {
            return drafter.artifact;
        }
    }
    return {};
}

ProposalHead model_draft_head(bool head_serves_backend, SpeculativeBackend backend,
                              ProposalHead given) noexcept {
    if (given == ProposalHead::Optimized) { return given; }
    return backend != SpeculativeBackend::None && head_serves_backend ? ProposalHead::Optimized
                                                                      : ProposalHead::Full;
}

ProposalHead model_draft_head(const std::filesystem::path& artifact, SpeculativeBackend backend,
                              const std::filesystem::path& separate_drafter, ProposalHead given) {
    const char* component = backend == SpeculativeBackend::DFlash    ? "dflash"
                            : backend == SpeculativeBackend::DFlash2 ? "dflash2"
                            : backend == SpeculativeBackend::Mtp     ? "mtp"
                                                                     : nullptr;
    if (given == ProposalHead::Optimized || component == nullptr || !separate_drafter.empty() ||
        !engine_support(artifact).proposal_head) {
        return given;
    }
    return model_draft_head(proposal_head_serves(artifact, component), backend, given);
}

RequestSpeculation request_speculation(const spec::SpeculationMenu& menu,
                                       const spec::MenuChoice& choice) {
    if (!choice.config.enabled()) { return RequestSpeculation{}; }
    RequestSpeculation out{.draft_tokens     = static_cast<std::uint32_t>(choice.config.k),
                           .acceptance_floor = watchdog_floor(choice.floor)};
    for (const auto& step : menu.step_down(choice)) {
        out.step_down.push_back(SpeculationStep{.draft_tokens = static_cast<std::uint32_t>(step.depth),
                                                .acceptance_floor = watchdog_floor(step.floor)});
    }
    return out;
}

RequestSpeculation request_speculation_at(const spec::SpeculationMenu& menu, std::uint32_t depth,
                                          double engine_floor) {
    RequestSpeculation out{.draft_tokens = depth};
    if (depth == 0) { return out; }
    const int k = static_cast<int>(depth);
    std::vector<std::pair<int, double>> floors;
    double at_depth = 0.0;
    for (const spec::MenuChoice* c : {&menu.primary, &menu.thinking, &menu.non_thinking, &menu.overall}) {
        if (!c->config.enabled() || c->config.mode != menu.mode) { continue; }
        floors.emplace_back(c->config.k, c->floor);
        if (c->config.k == k) { at_depth = std::max(at_depth, c->floor); }
    }
    if (floors.empty()) {
        out.acceptance_floor = engine_floor;
        return out;
    }
    out.acceptance_floor = watchdog_floor(at_depth > 1.0 ? at_depth : shallower_floor(floors, k));
    spec::MenuChoice probe;
    probe.config      = menu.primary.config.enabled() ? menu.primary.config : menu.overall.config;
    probe.config.mode = menu.mode;
    probe.config.k    = k;
    for (const auto& step : menu.step_down(probe)) {
        out.step_down.push_back(SpeculationStep{.draft_tokens = static_cast<std::uint32_t>(step.depth),
                                                .acceptance_floor = watchdog_floor(step.floor)});
    }
    return out;
}

RequestSpeculation named_request_speculation(const spec::SpeculationMenu* menu,
                                             const SpeculativeOptions& engine,
                                             std::uint32_t depth) {
    RequestSpeculation out = menu != nullptr
                                 ? request_speculation_at(*menu, depth, engine.acceptance_floor)
                                 : RequestSpeculation{.draft_tokens     = depth,
                                                      .acceptance_floor = engine.acceptance_floor};
    if (menu == nullptr) {
        // An explicit --spec: its own step-down depths below the request's, as the default path's
        // (the Engine's SpeculativeOptions::step_down).
        for (const SpeculationStep& step : engine.step_down) {
            if (step.draft_tokens < depth) { out.step_down.push_back(step); }
        }
    }
    if (depth == 0) {
        out.acceptance_floor = 0.0;
        out.step_down.clear();
    }
    out.caps_drafts = true;
    return out;
}

std::uint32_t speculative_window(const SpeculativeOptions& options) noexcept {
    if (options.backend == SpeculativeBackend::None) { return 0; }
    std::uint32_t window = options.draft_tokens;
    for (const std::uint32_t k : options.request_draft_tokens) { window = std::max(window, k); }
    return window;
}

bool snap_load_to_captured(SpeculativeOptions& options, std::uint32_t max_concurrency) {
    std::vector<std::uint32_t> captured = options.request_draft_tokens;
    captured.push_back(options.draft_tokens);
    std::erase(captured, 0U);
    if (captured.empty()) { return false; }
    std::sort(captured.begin(), captured.end());
    bool moved = false;
    for (SpeculationLoad& bound : options.load) {
        if (bound.draft_tokens == 0 || bound.lanes > max_concurrency ||
            std::binary_search(captured.begin(), captured.end(), bound.draft_tokens)) {
            continue;
        }
        const auto above = std::upper_bound(captured.begin(), captured.end(), bound.draft_tokens);
        bound.draft_tokens = above == captured.begin() ? captured.front() : *std::prev(above);
        moved              = true;
    }
    if (!options.sure_chains.empty()) {
        options.sure_chains.clear();
        moved = true;
    }
    return moved;
}

namespace {

// The spec mode of a backend whose rounds have side drafts (drafts_beside_chains).
spec::Mode side_draft_mode(SpeculativeBackend backend) noexcept {
    switch (backend) {
    case SpeculativeBackend::DFlash:
        return spec::Mode::DFlash;
    case SpeculativeBackend::DFlash2:
        return spec::Mode::DFlash2;
    default:
        return spec::Mode::Mtp;
    }
}

} // namespace

std::vector<SideDrafts> priced_side_drafts(const SpeculativeOptions& options,
                                           const spec::Profile& priced) {
    std::vector<SideDrafts> out;
    if (!drafts_beside_chains(options.backend)) { return out; }
    const spec::Mode mode      = side_draft_mode(options.backend);
    const std::uint32_t window = speculative_window(options);
    for (std::uint32_t depth = 1; depth <= window; ++depth) {
        const spec::SpecConfig config{.mode = mode,
                                      .k    = static_cast<std::int32_t>(depth),
                                      .proposal_head =
                                          options.proposal_head == ProposalHead::Optimized};
        for (std::uint32_t rows = 1; rows <= kMaximumConcurrency; ++rows) {
            const std::int32_t columns =
                spec::priced_side_drafts(priced, config, static_cast<std::int32_t>(rows));
            if (columns > 0) {
                out.push_back({.draft_tokens = depth,
                               .rows         = rows,
                               .columns      = static_cast<std::uint32_t>(columns)});
            }
        }
    }
    return out;
}

std::vector<SideDrafts> priced_side_drafts(const SpeculativeOptions& options,
                                           const SpeculationSubject& subject) {
    if (!drafts_beside_chains(options.backend) || !subject.resolved) { return {}; }
    return priced_side_drafts(options,
                              drafter_priced_profile(subject, side_draft_mode(options.backend)));
}

std::vector<CopyCosts> priced_copy_costs(const SpeculativeOptions& options,
                                         const spec::Profile& priced) {
    std::vector<CopyCosts> out;
    if (!drafts_beside_chains(options.backend) || options.backend == SpeculativeBackend::DFlash) {
        return out; // no round of the first DFlash verifies copies
    }
    const spec::Mode mode      = side_draft_mode(options.backend);
    const std::uint32_t window = speculative_window(options);
    for (std::uint32_t depth = 1; depth <= window; ++depth) {
        const spec::SpecConfig config{.mode = mode,
                                      .k    = static_cast<std::int32_t>(depth),
                                      .proposal_head =
                                          options.proposal_head == ProposalHead::Optimized};
        for (std::uint32_t rows = 1; rows <= kMaximumConcurrency; ++rows) {
            const auto tokens =
                spec::priced_copy_tokens(priced, config, static_cast<std::int32_t>(rows));
            if (tokens) {
                out.push_back(
                    {.draft_tokens = depth, .rows = rows, .tokens = static_cast<float>(*tokens)});
            }
        }
    }
    return out;
}

std::vector<CopyCosts> priced_copy_costs(const SpeculativeOptions& options,
                                         const SpeculationSubject& subject) {
    if (!drafts_beside_chains(options.backend) || !subject.resolved) { return {}; }
    return priced_copy_costs(options,
                             drafter_priced_profile(subject, side_draft_mode(options.backend)));
}

std::vector<SureChains> priced_sure_chains(const SpeculativeOptions& options,
                                           const spec::Profile& priced, std::int32_t deepest) {
    if (options.backend != SpeculativeBackend::Mtp || deepest <= 0) { return {}; }
    const spec::SpecConfig config{.mode = spec::Mode::Mtp,
                                  .k    = static_cast<std::int32_t>(options.draft_tokens),
                                  .proposal_head =
                                      options.proposal_head == ProposalHead::Optimized};
    const auto floor         = spec::priced_chain_floor(priced, config, 1);
    const std::uint32_t most = std::min(kDeepestSureChain, static_cast<std::uint32_t>(deepest));
    if (!floor || most < options.draft_tokens) { return {}; }
    SureChains chains{.rows = 1, .most = most, .floor = static_cast<float>(*floor)};
    for (std::uint32_t drafts = 1; drafts <= most; ++drafts) {
        chains.sides.at(drafts - 1U) = static_cast<std::uint8_t>(
            spec::stopped_side_drafts(priced, config, static_cast<std::int32_t>(drafts)));
    }
    return {chains};
}

std::vector<SureChains> priced_sure_chains(const SpeculativeOptions& options,
                                           const SpeculationSubject& subject) {
    if (options.backend != SpeculativeBackend::Mtp || !subject.resolved) { return {}; }
    return priced_sure_chains(options, drafter_priced_profile(subject, spec::Mode::Mtp),
                              subject.support.mtp_depth);
}

std::vector<SpeculationLoad> engine_load(const std::vector<spec::LoadBound>& load,
                                         std::uint32_t window) {
    std::vector<SpeculationLoad> out;
    if (window == 0) { return out; }
    for (const auto& bound : load) {
        out.push_back(SpeculationLoad{
            .lanes        = static_cast<std::uint32_t>(bound.lanes),
            .draft_tokens = std::min(static_cast<std::uint32_t>(bound.depth), window),
            .draft_width  = bound.width == spec::DraftWidth::Block    ? DFlashDraftWidth::Block
                            : bound.width == spec::DraftWidth::Drafts ? DFlashDraftWidth::Drafts
                                                                      : DFlashDraftWidth::Default});
    }
    return out;
}

std::vector<std::string> fit_draft_widths(SpeculativeOptions& options,
                                          const spec::EngineSupport& support) {
    std::vector<std::string> notes;
    const bool dflash = options.backend == SpeculativeBackend::DFlash ||
                        options.backend == SpeculativeBackend::DFlash2;
    // Whether `width` stays: any width of a DFlash round, Block only where the family drafts it.
    const auto runs = [&](DFlashDraftWidth width) {
        return width == DFlashDraftWidth::Default ||
               (dflash && (width == DFlashDraftWidth::Drafts || support.dflash_block_width));
    };
    const std::string why =
        dflash ? "this model's DFlash rounds draft only the anchor and the drafts"
               : "the served speculation is not DFlash";
    if (!runs(options.draft_width)) {
        const bool block = options.draft_width == DFlashDraftWidth::Block;
        notes.push_back(std::string("draft width ") + (block ? "block" : "drafts") +
                        " dropped: " + why);
        options.draft_width = DFlashDraftWidth::Default;
    }
    bool dropped = false;
    for (SpeculationLoad& bound : options.load) {
        if (!runs(bound.draft_width)) {
            bound.draft_width = DFlashDraftWidth::Default;
            dropped           = true;
        }
    }
    if (dropped) { notes.push_back("the load bounds' draft widths dropped: " + why); }
    return notes;
}

} // namespace ninferno::product
