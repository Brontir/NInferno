#include "spec/manifest.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/ascii.h"
#include "core/hub_revision.h"
#include "core/sha256.h"
#include "spec/engine_support.h"
#include "spec/fingerprint.h"
#include "spec/json_fields.h"
#include "spec/pairs.h"
#include "spec/registry.h"

#include <algorithm>
#include <cstdio>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace ninferno::spec {
namespace {

using Json = nlohmann::json;

// Every drafter name a profile's choices reference.
std::vector<std::string> referenced(const Profile& p) {
    std::vector<std::string> out;
    const auto add = [&](const Choice& c) {
        if (c.config.enabled() && !c.drafter.empty() &&
            std::find(out.begin(), out.end(), c.drafter) == out.end()) {
            out.push_back(c.drafter);
        }
    };
    add(p.overall);
    add(p.non_thinking);
    add(p.thinking);
    if (p.served) { // a server's choices may use a drafter the profile's own do not
        add(p.served->overall);
        add(p.served->non_thinking);
        add(p.served->thinking);
    }
    if (p.fit_fallback) { add(*p.fit_fallback); } // runs when the chosen drafter does not fit
    return out;
}

// The drafters a profile's measurements drafted with that its choices do not name: a measured
// pair's other modes, which the configuration choice weighs too (product::subject_of_mode: a 9B
// MTP GGUF measured with DFlash and MTP drafts with MTP where DFlash does not fit the context).
// Attached where present, never noted where absent (no choice asks for them).
std::vector<std::string> measured_only(const Profile& p) {
    const std::vector<std::string> named = referenced(p);
    std::vector<std::string> out;
    for (const auto& d : p.drafters) {
        const bool measured =
            std::any_of(p.measurements.begin(), p.measurements.end(), [&](const Measurement& m) {
                return m.config.enabled() && mode_name(m.config.mode) == d.mode;
            });
        if (measured && !d.name.empty() && std::find(named.begin(), named.end(), d.name) == named.end() &&
            std::find(out.begin(), out.end(), d.name) == out.end()) {
            out.push_back(d.name);
        }
    }
    return out;
}

// `published` (one of `profiles`) as this GPU runs it, into `p`: the watchdog floors of a profile
// measured on another GPU raised to the registry's (raise_foreign_floors). Its load table is the
// one the start prices on this card (product::resolve, spec::price_load). false, with a note, when
// it does not parse.
bool take_published(const Json& profiles, const Json& published, const GpuKey& gpu,
                    ResolvedSpeculation& out, Profile& p) {
    out.foreign_floors = measured_elsewhere(gpu, published);
    out.basis          = published.value("gpu_class", std::string()) == "*" ? "generic"
                         : out.foreign_floors                               ? "similar"
                                                                            : "own";
    if (auto note = similarity_note(gpu, published); !note.empty()) {
        out.notes.push_back(std::move(note));
    }
    try {
        p = profile_from_published(published);
    } catch (const std::exception& e) {
        out.notes.push_back(std::string("the published profile does not parse: ") + e.what());
        return false;
    }
    if (out.foreign_floors) {
        out.floor_sources = profiles;
        raise_foreign_floors(p, out, out.notes);
    }
    return true;
}

// The profiles `manifest` serves from: the registry this binary carries when the manifest came
// from it (profiles are re-measured and republished; a model converted earlier takes them without
// being converted again), else the manifest's own copy. Where they come from into `origin`, and
// into `digest` the SHA-256 of what the profiles were read from (ResolvedSpeculation::sha256).
const Json& manifest_profiles(const SpeculationManifest& manifest,
                              const std::filesystem::path& artifact, std::string& origin,
                              std::string* digest = nullptr) {
    origin = "manifest " + manifest_path(artifact).string();
    if (manifest.source == "registry" && !manifest.entry.empty()) {
        if (const auto* entry = Registry::builtin().by_id(manifest.entry)) {
            origin = "registry " + entry->id + " for " + manifest_path(artifact).string();
            if (digest) { *digest = Registry::builtin().source_sha256(); }
            return entry->profiles;
        }
    }
    if (digest) { *digest = file_sha256_hex(manifest_path(artifact)).value_or(""); }
    return manifest.profiles;
}

std::string published_source(const std::string& origin, const Json& published) {
    // The profile's revision (tools/spec/registry_add.py: a hash of its content) names the table a
    // server runs.
    const auto revision = published.value("revision", std::string());
    return origin + " (" + published.value("gpu_class", std::string()) +
           (revision.empty() ? std::string() : ", revision " + revision) + ")";
}

// The registry entry of the model an artifact is: the one that lists the hub repository it was
// converted from (`repo`, sets *by_repo), as a conversion plans its drafters (plan_drafters: repo,
// then shape), else by what it is (Registry::nearest: its engine, vocabulary and geometry) and only
// at the entry's own shape: a requantization or an undeclared fine-tune of the entry's model, every
// drafter of which applies. Two entries of one shape (Muse Glimmer 1.0 and 1.5, #1617) are told
// apart only by the repository. The artifact's component names into `components`. nullptr:
// nothing to read, or no entry of its repository or shape.
const ModelEntry* entry_by_shape(const std::filesystem::path& artifact,
                                 std::set<std::string>& components, std::string_view repo,
                                 bool& by_repo) {
    by_repo = false;
    try {
        const artifact::Reader reader(artifact);
        for (const auto& [name, component] : reader.directory().components) {
            components.insert(name);
        }
        // The repository without its commit (hub_repo_of_artifact gives org/name@commit).
        if (const auto name = repo.substr(0, repo.find('@')); !name.empty()) {
            if (const auto* listed = Registry::builtin().by_repo(name)) {
                by_repo = true;
                return listed;
            }
        }
        const auto found = reader.directory().components.find("text");
        if (found == reader.directory().components.end() || !found->second.config.is_object()) {
            return nullptr;
        }
        const Json& config = found->second.config;
        std::string architecture;
        if (const auto a = config.find("architectures");
            a != config.end() && a->is_array() && !a->empty() && (*a)[0].is_string()) {
            architecture = (*a)[0].get<std::string>();
        }
        const auto nested = config.find("text_config");
        const Json& scope = nested != config.end() && nested->is_object() ? *nested : config;
        const Geometry shape{json_unsigned(scope, "hidden_size"),
                             json_unsigned(scope, "num_hidden_layers"),
                             json_unsigned(scope, "vocab_size")};
        std::string fingerprint;
        if (const auto fp = artifact_vocab_fingerprint(artifact)) { fingerprint = fp->value; }
        // The engine by the architecture, else by the model type (a NemoChonk artifact's text
        // component records model_type "nemochonk" and no architectures, #1614), as the plan names
        // a family (engine_family_of).
        std::string engine = engine_for_architecture(architecture);
        if (engine.empty()) {
            if (const auto t = scope.find("model_type"); t != scope.end() && t->is_string()) {
                engine = std::string(engine_family_of(t->get<std::string>()));
            }
        }
        const auto* entry =
            Registry::builtin().nearest(engine, shape, fingerprint, components.contains("mtp"));
        if (entry == nullptr || shape_distance(entry->geometry, shape) != 0.0) { return nullptr; }
        return entry;
    } catch (const std::exception&) { return nullptr; }
}

} // namespace

const ManifestDrafter* SpeculationManifest::drafter(std::string_view name) const {
    for (const auto& d : drafters) {
        if (d.name == name) { return &d; }
    }
    return nullptr;
}

bool ManifestDrafter::present() const {
    std::error_code ec;
    return usable() && (artifact.empty() ? !component.empty() : std::filesystem::exists(artifact, ec));
}

std::filesystem::path manifest_path(const std::filesystem::path& artifact) {
    return std::filesystem::path(artifact.string() + ".speculation.json");
}

namespace {

std::string text_of(const std::string& path) {
    std::ifstream stream(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

// The id of a converted file that is the one its conversion report describes, else "".
std::string converted_id(const std::string& path) {
    try {
        const auto id = artifact_id_hex(path);
        return json_text(Json::parse(text_of(path + ".conversion.json")), "artifact_id") == id
                   ? id
                   : std::string();
    } catch (const std::exception&) { return {}; }
}

} // namespace

const DrafterDecl* declared_drafter(const Json& manifest, const Json& drafter) {
    if (json_text(manifest, "matched_by") == "declaration" || drafter.contains("origin") ||
        json_text(drafter, "status") == "attached") {
        return nullptr;
    }
    const auto* model = Registry::builtin().by_id(json_text(manifest, "entry"));
    if (model == nullptr) { return nullptr; }
    const auto name = json_text(drafter, "name");
    const auto it   = std::find_if(model->drafters.begin(), model->drafters.end(),
                                   [&](const DrafterDecl& d) { return d.name == name; });
    return it == model->drafters.end() ? nullptr : &*it;
}

Json served_drafter(const Json& manifest, const Json& drafter) {
    const auto status    = json_text(drafter, "status");
    const auto file      = json_text(drafter, "artifact");
    const auto* declared = declared_drafter(manifest, drafter);
    if (declared == nullptr || file.empty() || (status != "converted" && status != "cached")) {
        return drafter;
    }
    auto out        = drafter;
    const auto last = parse_drafter(drafter);
    if (!same_conversion(last, *declared)) {
        auto own        = last;
        own.quant       = declared->quant;
        const auto tail = drafter_file_tail(last.recipe, last.quant, last.proposal_rows);
        if (!same_conversion(own, *declared) || !file.ends_with(tail)) { return drafter; }
        const auto path = file.substr(0, file.size() - tail.size()) +
                          drafter_file_tail(own.recipe, own.quant, own.proposal_rows);
        const auto id = converted_id(path);
        // The options its name does not carry (convert::drafter_content_identity), as recorded.
        if (id.empty() || text_of(path + ".options") != text_of(file + ".options")) {
            return drafter;
        }
        out["quant"]       = own.quant;
        out["artifact"]    = path;
        out["artifact_id"] = id;
    }
    out.erase("waiting");
    return out;
}

SpeculationManifest manifest_from_json(const Json& doc) {
    if (doc.value("schema", 0) != 1) { throw std::runtime_error("speculation manifest: unknown schema"); }
    SpeculationManifest m;
    const auto target   = doc.value("target", Json::object());
    m.target_artifact_id = json_text(target, "artifact_id");
    m.repo               = json_text(target, "repo");
    m.engine             = json_text(target, "engine");
    m.vocab_fingerprint  = json_text(target, "vocab_fingerprint");
    m.source             = json_text(doc, "source");
    m.entry              = json_text(doc, "entry");
    m.matched_by         = json_text(doc, "matched_by");
    m.fallback           = json_text(doc, "fallback");
    m.base_model         = json_text(doc, "base_model");
    for (const auto& entry : doc.value("drafters", Json::array())) {
        const auto d = served_drafter(doc, entry);
        ManifestDrafter x;
        x.name        = json_text(d, "name");
        x.kind        = json_text(d, "kind");
        x.repo        = json_text(d, "repo");
        x.revision    = json_text(d, "revision");
        x.artifact    = json_text(d, "artifact");
        x.artifact_id = json_text(d, "artifact_id");
        x.component   = json_text(d, "component");
        x.status      = json_text(d, "status");
        x.origin      = json_text(d, "origin");
        m.drafters.push_back(std::move(x));
    }
    m.profiles = doc.value("profiles", Json::array());
    return m;
}

std::optional<SpeculationManifest> read_manifest(const std::filesystem::path& path,
                                                 std::string* error) {
    std::ifstream stream(path);
    if (!stream) {
        if (error) { *error = "no manifest at " + path.string(); }
        return std::nullopt;
    }
    try {
        return manifest_from_json(Json::parse(stream));
    } catch (const std::exception& e) {
        if (error) { *error = path.string() + ": " + e.what(); }
        return std::nullopt;
    }
}

namespace {

// Every choice object under `j` (a "config" label beside a "floor_tokens_per_round") of exactly
// `config`: mode, depth and proposal head.
void collect_floors(const Json& j, const SpecConfig& config, std::vector<double>& floors) {
    if (j.is_object()) {
        // A profile whose floors are another record's copies ("floors_from": registry_add.py
        // --create, #1331) measured none of its own: that record's are counted where they were
        // measured, a pair's never, so the copy moves no ceiling or median.
        if (j.contains("floors_from")) { return; }
        const auto label = j.find("config");
        const auto floor = j.find("floor_tokens_per_round");
        if (label != j.end() && label->is_string() && floor != j.end() && floor->is_number()) {
            try {
                const auto c = SpecConfig::parse(label->get<std::string>());
                if (c.mode == config.mode && c.k == config.k &&
                    c.proposal_head == config.proposal_head && floor->get<double>() > 1.0) {
                    floors.push_back(floor->get<double>());
                }
            } catch (const std::exception&) {
            }
        }
        for (const auto& [key, value] : j.items()) { collect_floors(value, config, floors); }
    } else if (j.is_array()) {
        for (const auto& value : j) { collect_floors(value, config, floors); }
    }
}

void raise_choice(Choice& choice, const char* name, const ResolvedSpeculation& resolved,
                  std::vector<std::string>& notes) {
    if (!choice.config.enabled()) { return; }
    const double raised = foreign_floor(resolved, choice.config, choice.floor_tokens_per_round);
    if (raised <= choice.floor_tokens_per_round) { return; }
    const bool own_model = resolved.floor_sources.is_array() &&
                           floor_ceiling(resolved.floor_sources, choice.config) > 0.0;
    char text[96];
    std::snprintf(text, sizeof(text), "%.2f -> %.2f", choice.floor_tokens_per_round, raised);
    notes.push_back(std::string(name) + " " + choice.config.label() + ": watchdog floor " + text +
                    " tokens a round (" +
                    (own_model ? "the largest this model measured for it on any GPU"
                               : "the registry's median for it: this model measured it nowhere") +
                    "; the profile was not measured on this GPU)");
    choice.floor_tokens_per_round = raised;
}

} // namespace

double floor_ceiling(const Json& profiles, const SpecConfig& config) {
    if (!config.enabled()) { return 0.0; }
    std::vector<double> floors;
    collect_floors(profiles, config, floors);
    return floors.empty() ? 0.0 : *std::max_element(floors.begin(), floors.end());
}

double registry_floor_median(const SpecConfig& config) {
    if (!config.enabled()) { return 0.0; }
    // Every plan of a quantization asks for some ten of them, each a walk over every profile of the
    // registry: kept by what collect_floors reads of a configuration.
    static std::mutex mutex;
    static std::map<std::tuple<Mode, std::int32_t, bool>, double> medians;
    const std::lock_guard lock(mutex);
    const auto [median, first] =
        medians.try_emplace({config.mode, config.k, config.proposal_head}, 0.0);
    if (!first) { return median->second; }
    std::vector<double> floors;
    for (const auto& model : Registry::builtin().models()) {
        collect_floors(model.profiles, config, floors);
    }
    if (floors.empty()) { return 0.0; }
    std::sort(floors.begin(), floors.end());
    const auto n   = floors.size();
    median->second = n % 2 == 1 ? floors[n / 2] : 0.5 * (floors[n / 2 - 1] + floors[n / 2]);
    return median->second;
}

namespace {

// `own` raised to the model's ceiling for `config` (floor_ceiling over resolved.floor_sources), or
// to the registry median for a configuration the model measured nowhere.
double model_floor(const ResolvedSpeculation& resolved, const SpecConfig& config, double own) {
    const double model = resolved.floor_sources.is_array()
                             ? floor_ceiling(resolved.floor_sources, config)
                             : 0.0;
    return std::max(own, model > 0.0 ? model : registry_floor_median(config));
}

} // namespace

double foreign_floor(const ResolvedSpeculation& resolved, const SpecConfig& config, double own) {
    if (!resolved.foreign_floors || !config.enabled()) { return own; }
    return model_floor(resolved, config, own);
}

double full_head_floor(const ResolvedSpeculation& resolved, const SpecConfig& config, double own) {
    const double floor = foreign_floor(resolved, config, own);
    if (!config.enabled() || !config.proposal_head) { return floor; }
    SpecConfig full    = config;
    full.proposal_head = false;
    return std::max(floor, model_floor(resolved, full, own));
}

void raise_foreign_floors(Profile& profile, const ResolvedSpeculation& resolved,
                          std::vector<std::string>& notes) {
    raise_choice(profile.overall, "default", resolved, notes);
    raise_choice(profile.thinking, "thinking", resolved, notes);
    raise_choice(profile.non_thinking, "non-thinking", resolved, notes);
    if (profile.fit_fallback) {
        raise_choice(*profile.fit_fallback, "fit fallback", resolved, notes);
    }
    for (auto* served : {&profile.served, &profile.portable}) {
        if (!served->has_value()) { continue; }
        raise_choice((*served)->overall, "served default", resolved, notes);
        raise_choice((*served)->thinking, "served thinking", resolved, notes);
        raise_choice((*served)->non_thinking, "served non-thinking", resolved, notes);
    }
}

namespace {

// Why `tuned` (read from `path`) does not serve `artifact_id` on `gpu_class`: a drafter replaced
// since the tune (or unreadable), then a key for another artifact, GPU or drafters. Empty: it serves.
std::vector<std::string> tune_refusals(const Profile& tuned, const std::filesystem::path& path,
                                       const std::string& artifact_id,
                                       const std::string& gpu_class) {
    std::vector<std::string> out;
    ProfileKey expected;
    expected.artifact_id = artifact_id;
    expected.gpu         = gpu_class;
    std::vector<std::string> ids;
    for (const auto& d : tuned.drafters) {
        if (d.artifact_id.empty()) { continue; } // built in, a component, or model-free
        ids.push_back(d.artifact_id);
        try {
            if (artifact_id_hex(d.artifact) != d.artifact_id) {
                out.push_back(path.string() + ": drafter " + d.artifact +
                              " was replaced since the tune");
            }
        } catch (const std::exception& e) {
            out.push_back(path.string() + ": drafter " + d.artifact + ": " + e.what());
        }
    }
    expected.drafters   = drafter_key(ids);
    const auto mismatch = key_mismatch(tuned.key, expected);
    if (!mismatch.empty()) { out.push_back(path.string() + " was tuned for another " + mismatch); }
    return out;
}

} // namespace

std::string tune_refusal(const std::filesystem::path& tune, const std::string& artifact_id,
                         const std::string& gpu_class) {
    std::string why;
    const auto tuned = read_profile(tune, &why);
    if (!tuned) { return tune.string() + ": " + why; }
    const auto refusals =
        tune_refusals(*tuned, tune, artifact_id, gpu_class.empty() ? tuned->key.gpu : gpu_class);
    return refusals.empty() ? std::string() : refusals.front();
}

void require_named_tune(const ResolvedSpeculation& resolved) {
    if (resolved.named_tune_refused.empty()) { return; }
    throw std::runtime_error("refusing the named speculation tune: " + resolved.named_tune_refused +
                             " (name none to run the model's published profile)");
}

namespace {

// 2. The published profile for this GPU from a manifest (manifest_profiles: the registry's, or
//    the manifest's own copy for a bundle declaration or a registry entry this binary no longer
//    knows), over its usable drafters.
// The manifest's drafters a profile's choices name, into out.drafters (an artifact path, or
// "component:<name>" inside the target); one not attached, or changed since, is noted.
void attach_drafters(const SpeculationManifest& manifest, const Profile& p,
                     ResolvedSpeculation& out) {
    // `said`: a choice names it, so its absence is noted.
    const auto attach = [&](const std::string& name, bool said) {
        const auto* d = manifest.drafter(name);
        if (d == nullptr || !d->usable()) {
            if (said) {
                out.notes.push_back("profile drafter '" + name + "' is not attached" +
                                    (d ? " (" + d->status + ")" : std::string()));
            }
            return;
        }
        if (!d->artifact.empty()) {
            try {
                if (artifact_id_hex(d->artifact) != d->artifact_id) {
                    out.notes.push_back("drafter " + d->artifact + " changed since attach");
                    return;
                }
            } catch (const std::exception& e) {
                out.notes.push_back("drafter " + d->artifact + ": " + e.what());
                return;
            }
            out.drafters[name] = d->artifact;
        } else {
            out.drafters[name] = "component:" + (d->component.empty() ? name : d->component);
        }
    };
    for (const auto& name : referenced(p)) { attach(name, true); }
    for (const auto& name : measured_only(p)) { attach(name, false); }
}

// The hub repository and commit (org/name@commit) of an artifact converted into the hub cache
// (<cache>/models--org--name/ninferno/<commit>/<file>, or an epoch's ninferno-r<N>/<commit>/),
// "" elsewhere: the repository revision whose sibling quantizations the lab measured
// (pair_choice).
std::string hub_repo_of_artifact(const std::filesystem::path& artifact) {
    const auto commit_dir = artifact.parent_path();
    if (!hub_conversion_epoch(commit_dir.parent_path().filename().string())) { return {}; }
    const std::string repo =
        hub_repo_of_directory(commit_dir.parent_path().parent_path().filename().string());
    if (repo.find('/') == std::string::npos) { return {}; }
    return HubRevision{repo, commit_dir.filename().string()}.id();
}

// The drafters a manifest attaches from a repository of their own, by kind: repo@revision.
std::map<std::string, std::string> attached_identities(const SpeculationManifest& manifest) {
    std::map<std::string, std::string> out;
    for (const auto& d : manifest.drafters) {
        if (d.usable() && !d.repo.empty()) { out[d.kind] = HubRevision{d.repo, d.revision}.id(); }
    }
    return out;
}

// What a choice from the lab's pairs leaves unmeasured of the drafters `manifest` attaches, said in
// `notes` once each: a drafter the user named (--drafter) was measured with no target, and a
// fine-tune's drafters (matched through its base model) on the base, not on it. Nothing for the
// target's own measurement.
void note_unmeasured(const SpeculationManifest& manifest, const PairChoice& choice,
                     std::vector<std::string>& notes) {
    if (choice.step == PairStep::Own) { return; }
    const auto say = [&](std::string note) {
        if (std::find(notes.begin(), notes.end(), note) == notes.end()) {
            notes.push_back(std::move(note));
        }
    };
    for (const auto& d : manifest.drafters) {
        if (!d.usable() || d.origin != "named") { continue; }
        say("drafter " + HubRevision{d.repo, d.revision}.id() + " (" + d.kind +
            ", named with --drafter): its acceptance on this model is not measured; priced at its "
            "kind's group prior (a fine-tune's acceptance) until a calibration measures it "
            "(ninferno-kit)");
    }
    if (!manifest.base_model.empty() && choice.step == PairStep::Group) {
        say("drafter of the base model " + manifest.base_model +
            "; acceptance on this fine-tune not measured (its group's prior at a fine-tune's "
            "acceptance)");
    }
}

// The table spec-tune --load measured for `out`'s profile on this GPU's own class, into
// out.class_load (ResolvedSpeculation::class_load). `chosen`: the profile served, when it was
// not selected here (gives_way).
void attach_class_load(const Json& profiles, const GpuKey& gpu, std::string_view repo,
                       ResolvedSpeculation& out, std::string_view quant = {},
                       const Json* chosen = nullptr) {
    if (!out.profile.overall.config.enabled()) { return; }
    // The profile select_published picks over the drafters this resolution runs (its requires
    // met), as the resolution itself picked one.
    std::vector<std::string> available;
    for (const auto& [name, path] : out.drafters) { available.push_back(name); }
    const auto* published = chosen != nullptr
                                ? chosen
                                : select_published(profiles, gpu, repo,
                                                   available.empty() ? nullptr : &available, quant);
    if (published == nullptr || !published->contains("load") ||
        measured_elsewhere(gpu, *published)) {
        return;
    }
    try {
        const Profile p = profile_from_published(*published);
        if (p.overall.config.mode == out.profile.overall.config.mode &&
            p.overall.config.proposal_head == out.profile.overall.config.proposal_head) {
            out.class_load          = p.load; // empty: measured unbounded
            out.class_load_measured = true;
        }
    } catch (const std::exception&) {}
}

// 3. The published profile for this GPU (below); `chosen`, when given, is the one served (the
//    profile a pair gave way to, gives_way), never selected again.
// `fit_fallback`: as for own_class_published (the root's resolution; not a kind resolved alone).
void resolve_manifest_profile(const SpeculationManifest& manifest,
                              const std::filesystem::path& artifact, const GpuKey& gpu,
                              ResolvedSpeculation& out, std::string_view quant = {},
                              const Json* chosen = nullptr, bool fit_fallback = true);

// The repository served: the hub repository the target's weights come from (`repo`, its
// "@commit" aside), else the one its manifest names.
std::string_view served_repo(std::string_view repo, const SpeculationManifest* manifest) {
    const std::string_view named =
        !repo.empty() || manifest == nullptr ? repo : std::string_view(manifest->repo);
    // Without its "@commit": a profile's applies_to names the repository alone.
    return named.substr(0, named.find('@'));
}

// The profile published for this GPU's own class (one of its own keys: measured on a card of this
// class, not another class standing in, not the "*" fallback) on `repo`'s very quantization
// `quant` (published_measured_here: a profile of another quantization, of a fine-tune's base or of
// another publisher's file measured other weights), over the drafters `available`, every drafter
// its choices name among them. nullptr when there is none.
// `fit_fallback`: where no such profile has its drafters available, one whose measured fit
// fallback (Profile::fit_fallback: what its tune measured running where its own drafter does not
// fit) drafts with an available one: a start that does not attach the drafter (it would not
// run there, #1508) still serves that measurement (fallback_served).
const Json* own_class_published(const Json& profiles, const GpuKey& gpu, std::string_view repo,
                                const std::vector<std::string>& available, std::string_view quant,
                                bool fit_fallback = false) {
    if (!profiles.is_array() || gpu.chain.empty()) { return nullptr; }
    // The repository without its "@commit" (an artifact's hub path names it with one): the
    // selection below compares it with a profile's applies_to, which names it bare.
    repo                  = served_repo(repo, nullptr);
    const std::size_t own = std::min(gpu.chain.size(), std::max<std::size_t>(gpu.own_keys, 1));
    const auto own_end    = gpu.chain.begin() + static_cast<std::ptrdiff_t>(own);
    Json here             = Json::array();
    for (const auto& p : profiles) {
        if (!published_measured_here(p, repo, quant) ||
            std::find(gpu.chain.begin(), own_end, p.value("gpu_class", std::string())) == own_end) {
            continue;
        }
        // A profile that does not read is passed over alone, never the others with it.
        try {
            (void)profile_from_published(p);
        } catch (const std::exception&) { continue; }
        here.push_back(p);
    }
    const auto has = [&](const std::string& name) {
        return std::find(available.begin(), available.end(), name) != available.end();
    };
    const auto* published = select_published(here, gpu, repo, &available, quant);
    Json runnable         = Json::array(); // outlives `published`, which may point into it
    try {
        if (published != nullptr) {
            for (const auto& name : referenced(profile_from_published(*published))) {
                if (!has(name)) { return nullptr; }
            }
        } else if (fit_fallback) {
            for (const auto& p : here) {
                const Profile parsed = profile_from_published(p);
                if (parsed.fit_fallback && parsed.fit_fallback->config.enabled() &&
                    has(parsed.fit_fallback->drafter)) {
                    runnable.push_back(p);
                }
            }
            published = select_published(runnable, gpu, repo, nullptr, quant);
        }
    } catch (const std::exception&) { return nullptr; }
    if (published == nullptr) { return nullptr; }
    const auto it = std::find(profiles.begin(), profiles.end(), *published);
    return it == profiles.end() ? nullptr : &*it;
}

// Whether `published` is served by its measured fit fallback alone: a drafter it requires is
// not among `available` (own_class_published's fit_fallback). Its choices become that fallback.
bool fallback_served(const Json& published, const std::vector<std::string>& available) {
    for (const auto& need : published.value("requires", Json::array())) {
        if (need.is_string() && std::find(available.begin(), available.end(),
                                          need.get<std::string>()) == available.end()) {
            return true;
        }
    }
    return false;
}

void serve_fit_fallback(Profile& p, std::vector<std::string>& notes) {
    if (!p.fit_fallback) { return; }
    const Choice fallback = *p.fit_fallback;
    notes.push_back("the profile's drafter is not attached: its measured fit fallback " +
                    fallback.config.label() + " serves");
    p.overall = p.thinking = p.non_thinking = fallback;
    p.served.reset();
    p.portable.reset();
    p.load.clear();
    p.fit_fallback.reset();
}

// Whether a pair choice gives way to the published profile (#1508). A preliminary choice (a
// sibling quantization's tune, mostly on another card, or the group's prior) is an estimate for
// these weights on this card: the profile published for this GPU's own class on these very weights
// (own_class_published: this repository's quantization, measured on a card of this class) is the
// measurement, and is served; the pair's own kinds stay weighed beside it (resolve_other_kinds).
// It also replaced only a pair that never measured the profile's drafter, and the estimate lost
// to the measurement where both drafted with MTP (#1512: Qwen3.8-27B UD-Q4_K_S on an RTX 3090,
// a sibling's mtp:5 at -7 % against the class's mtp:3 at one request; gemma-4-31B UD-IQ3_XXS on
// an RTX 5070 Ti, a sibling's mtp:5 at -16 % at one request). At one stream only
// (GpuKey::streams, the default --max-concurrency 1): under load the pair's load-bounded drafter
// stands, which the measurement keeps (Qwen3.8-27B UD-Q4_K_XL on an RTX 5090: the class's
// dflash2:7 +7 % at C1, -8 / -14 % at C4 / C8 against the pair's mtp:3). `repo` and `quant`: the
// hub repository and quantization served (a profile of other weights never replaces a pair). The
// target's own pair (PairStep::Own, these very weights) always keeps its place.
// Returns that profile (an element of `profiles`), the one then served: selecting again over the
// whole chain could take another (a level-1 profile of an earlier key before this one), nullptr
// when the pair keeps its place.
// `fit_fallback` as for own_class_published (the root's resolution; never a kind resolved alone).
const Json* gives_way(const PairChoice& choice, const Json& profiles, const GpuKey& gpu,
                      std::string_view repo, const std::vector<std::string>& available,
                      std::string_view quant, bool fit_fallback = false) {
    if (choice.step == PairStep::Own || gpu.streams > 1) { return nullptr; }
    return own_class_published(profiles, gpu, repo, available, quant, fit_fallback);
}

// The kinds `manifest` carries that `out.profile` does not draft with, each resolved alone into
// out.other_kinds (ResolvedSpeculation::other_kinds): its lab measurement (pair_choice over that
// kind: its pair, a sibling's, its group's), else the published profile for this GPU where that
// drafts with it. `label`, `weights`, `quant` and `repo` as for the profile itself.
// The selection options of a target at `artifact`: its rounds priced with the draft head rows it
// reads (artifact_proposal_rows); where it does not read, the lab artifact's (the pair's own,
// SelectOptions::proposal_rows absent). A target not converted yet gives the rows its conversion
// will keep (resolve_planned_speculation).
SelectOptions rows_of(const std::filesystem::path& artifact) {
    SelectOptions out;
    std::error_code ec;
    if (artifact.empty() || !std::filesystem::is_regular_file(artifact, ec)) { return out; }
    try {
        out.proposal_rows = artifact_proposal_rows(artifact::Reader(artifact).directory());
    } catch (const std::exception&) {
    }
    return out;
}

void resolve_other_kinds(const SpeculationManifest& manifest, const std::filesystem::path& label,
                         const GpuKey& gpu, std::string_view weights, std::string_view quant,
                         std::string_view repo, const SelectOptions& options,
                         ResolvedSpeculation& out) {
    const auto& registry = Registry::builtin();
    const auto covered   = [&](Mode mode) {
        if (drafting_modes(out.profile).contains(mode)) { return true; }
        return std::any_of(out.other_kinds.begin(), out.other_kinds.end(), [&](const auto& other) {
            return drafting_modes(other.profile).contains(mode);
        });
    };
    std::optional<ResolvedSpeculation> published; // read once, where a kind needs it
    for (const auto& d : manifest.drafters) {
        const auto mode = drafter_kind_mode(d.kind);
        if (!d.usable() || !mode || covered(*mode)) { continue; }
        ResolvedSpeculation alone;
        alone.fallback = out.fallback;
        if (!registry.pairs().empty() && manifest.source != "bundle") {
            std::string kind_origin;
            auto choice = pair_choice(registry.pairs(), weights, manifest.engine, {d.kind},
                                      label_bits(quant), gpu_generation(gpu), options,
                                      attached_identities(manifest), repo, &gpu);
            const Json* gave_way_to =
                choice ? gives_way(*choice, manifest_profiles(manifest, label, kind_origin), gpu,
                                   served_repo(repo, &manifest), {d.name}, quant)
                       : nullptr;
            if (gave_way_to != nullptr) {
                // This kind's pair gave way: the profile it gave way to, as the root's.
                resolve_manifest_profile(manifest, label, gpu, alone, quant, gave_way_to);
                if (alone.found() && drafting_modes(alone.profile).contains(*mode)) {
                    out.other_kinds.push_back(std::move(alone));
                }
                continue;
            }
            if (choice) {
                attach_drafters(manifest, choice->profile, alone);
                note_unmeasured(manifest, *choice, out.notes);
                std::string origin;
                alone.floor_sources = manifest_profiles(manifest, label, origin);
                alone.source        = std::move(choice->source);
                alone.basis         = std::move(choice->basis);
                alone.sha256        = registry.source_sha256();
                alone.profile       = std::move(choice->profile);
                alone.planned_facts = std::move(choice->facts);
                attach_class_load(alone.floor_sources, gpu, manifest.repo, alone, quant);
                out.other_kinds.push_back(std::move(alone));
                continue;
            }
        }
        if (!published) {
            published.emplace();
            published->fallback = out.fallback;
            resolve_manifest_profile(manifest, label, gpu, *published, quant, nullptr, false);
        }
        if (published->found() && drafting_modes(published->profile).contains(*mode)) {
            out.other_kinds.push_back(*published);
        }
    }
}

// 2. The lab's measurement of this target with the drafters it carries (spec/pairs.h, by the
//    weights it was converted from), else its group's preliminary choice. False when the registry
//    has neither for it, or the checkpoint declares its own (a bundle: it overrides the registry):
//    the published profiles answer.
bool resolve_pair_profile(const SpeculationManifest& manifest,
                          const std::filesystem::path& artifact, const GpuKey& gpu,
                          ResolvedSpeculation& out, const Json*& gave_way_to) {
    const auto& registry = Registry::builtin();
    if (registry.pairs().empty() || manifest.source == "bundle") { return false; }
    std::optional<std::string> weights;
    std::string quant;
    try {
        weights = artifact_weights(artifact);
        quant   = artifact_quant(artifact);
    } catch (const std::exception& e) {
        out.notes.push_back(std::string("the artifact's source inputs do not read: ") + e.what());
        return false;
    }
    if (!weights) {
        out.notes.push_back("the artifact records no source inputs: no lab pair names its weights");
    }
    std::vector<std::string> kinds;
    std::vector<std::string> available;
    for (const auto& d : manifest.drafters) {
        if (d.usable()) {
            kinds.push_back(d.kind);
            available.push_back(d.name);
        }
    }
    auto choice = pair_choice(registry.pairs(), weights.value_or(""), manifest.engine, kinds,
                              label_bits(quant), gpu_generation(gpu), rows_of(artifact),
                              attached_identities(manifest), hub_repo_of_artifact(artifact), &gpu);
    if (!choice) { return false; }
    {
        std::string origin;
        gave_way_to = gives_way(*choice, manifest_profiles(manifest, artifact, origin), gpu,
                                served_repo(hub_repo_of_artifact(artifact), &manifest), available,
                                quant, true);
        if (gave_way_to != nullptr) { return false; }
    }
    attach_drafters(manifest, choice->profile, out);
    note_unmeasured(manifest, *choice, out.notes);
    // The model's own floors bound a fallback the pair does not cover (the head fallback).
    std::string origin;
    out.floor_sources = manifest_profiles(manifest, artifact, origin);
    out.source  = std::move(choice->source);
    out.basis   = std::move(choice->basis);
    out.sha256  = registry.source_sha256();
    out.profile = std::move(choice->profile);
    resolve_other_kinds(manifest, artifact, gpu, weights.value_or(""), quant,
                        hub_repo_of_artifact(artifact), rows_of(artifact), out);
    return true;
}

// 2, without a manifest: the lab's measurement of this target's weights over the drafters it
//    carries as components (its built-in MTP layers, a DFlash drafter built in), else its group's,
//    as a planned target resolves (resolve_planned_speculation). False when the registry has
//    neither.
bool resolve_entry_pair(const ModelEntry& entry, const std::set<std::string>& components,
                        const std::filesystem::path& artifact, const GpuKey& gpu,
                        ResolvedSpeculation& out, const Json*& gave_way_to) {
    const auto& registry = Registry::builtin();
    if (registry.pairs().empty()) { return false; }
    std::optional<std::string> weights;
    std::string quant;
    try {
        weights = artifact_weights(artifact);
        quant   = artifact_quant(artifact);
    } catch (const std::exception&) {
        return false;
    }
    std::vector<std::string> kinds;
    for (const char* kind : {"mtp", "dflash", "dflash2"}) {
        if (components.contains(kind)) { kinds.emplace_back(kind); }
    }
    auto choice = pair_choice(registry.pairs(), weights.value_or(""), entry.engine, kinds,
                              label_bits(quant), gpu_generation(gpu), rows_of(artifact), {},
                              hub_repo_of_artifact(artifact), &gpu);
    if (!choice) { return false; }
    gave_way_to =
        gives_way(*choice, entry.profiles, gpu,
                  served_repo(hub_repo_of_artifact(artifact), nullptr), kinds, quant, true);
    if (gave_way_to != nullptr) { return false; }
    for (const auto& names : {referenced(choice->profile), measured_only(choice->profile)}) {
        for (const auto& name : names) {
            if (components.contains(name)) { out.drafters[name] = "component:" + name; }
        }
    }
    out.floor_sources = entry.profiles;
    out.source        = std::move(choice->source);
    out.basis         = std::move(choice->basis);
    out.sha256        = registry.source_sha256();
    out.profile       = std::move(choice->profile);
    return true;
}

void resolve_manifest_profile(const SpeculationManifest& manifest,
                              const std::filesystem::path& artifact, const GpuKey& gpu,
                              ResolvedSpeculation& out, std::string_view quant, const Json* chosen,
                              bool fit_fallback) {
    const std::string gpu_class = gpu.chain.empty() ? std::string("*") : gpu.chain.front();
    std::vector<std::string> available;
    for (const auto& d : manifest.drafters) {
        if (d.usable()) { available.push_back(d.name); }
    }
    std::string origin;
    std::string digest;
    const Json* profiles  = &manifest_profiles(manifest, artifact, origin, &digest);
    out.floor_sources     = *profiles; // also for a built-in default the caller falls to
    // At one stream (GpuKey::streams), the profile measured on these very weights on one of the
    // card's own classes comes first, whichever own key (a repository-wide profile of a nearer key
    // never before it, #1508), its measured fit fallback where its own drafter is not attached.
    // Several streams keep the chain's selection.
    if (chosen == nullptr && gpu.streams <= 1) {
        chosen = own_class_published(*profiles, gpu, served_repo({}, &manifest), available, quant,
                                     fit_fallback);
    }
    const auto* published =
        chosen != nullptr ? chosen
                          : select_published(*profiles, gpu, manifest.repo, &available, quant);
    if (published == nullptr) {
        out.notes.push_back(origin + " has no profile for " + gpu_class +
                            " along its similarity chain");
        return;
    }
    Profile p;
    if (!take_published(*profiles, *published, gpu, out, p)) { return; }
    if (chosen != nullptr && fallback_served(*chosen, available)) {
        serve_fit_fallback(p, out.notes);
    }
    attach_drafters(manifest, p, out);
    out.source  = published_source(origin, *published);
    out.sha256  = std::move(digest);
    out.profile = std::move(p);
    attach_class_load(*profiles, gpu, manifest.repo, out, quant, chosen);
}

// 3. No manifest: the registry entry of the model the artifact is (by its shape), over the
//    drafters it carries as components.
// `chosen`, when given: the profile a pair gave way to (gives_way), served as it is; else the one
// measured on `repo`'s (the hub repository served) very weights on one of the card's own keys
// first, as resolve_manifest_profile takes it.
void resolve_entry_profile(const ModelEntry& entry, const std::set<std::string>& components,
                           const GpuKey& gpu, ResolvedSpeculation& out, std::string_view quant = {},
                           const Json* chosen = nullptr, std::string_view repo = {},
                           std::string_view how = "by the artifact's shape") {
    const std::string gpu_class = gpu.chain.empty() ? std::string("*") : gpu.chain.front();
    // A GGUF converted with its MTP layers or DFlash drafter built in, never attached: the
    // entry's profile rather than the built-in drafter's untuned default.
    std::vector<std::string> available;
    for (const char* name : {"mtp", "dflash", "dflash2"}) {
        if (components.contains(name)) { available.emplace_back(name); }
    }
    out.floor_sources = entry.profiles;
    // The hub repository the weights come from, without its "@commit": a profile scoped to it
    // (applies_to) is this artifact's as well when no manifest names the repository (#1517: an
    // artifact converted without its manifest lost every repository-scoped profile and fell to
    // another class's, plain at 8 streams on an RTX 5070 Ti).
    const std::string_view served = served_repo(repo, nullptr);
    if (chosen == nullptr && !served.empty() && gpu.streams <= 1) {
        chosen = own_class_published(entry.profiles, gpu, served, available, quant, true);
    }
    const auto* published = chosen != nullptr
                                ? chosen
                                : select_published(entry.profiles, gpu, served, &available, quant);
    // The profile the same chain gives with every drafter of the model: one that needs a
    // separate drafter not attached here is named, never a missing profile (#1459, #1462).
    // The same chain as `published` (own class on these weights first): a profile of another key
    // never named as missing a drafter (an empty list: "gb206 needs the drafter(s) ,", #1508).
    // Every drafter the model's profiles name (Gemma 4's assistant ones too).
    std::vector<std::string> every{"mtp", "dflash", "dflash2"};
    for (const auto& p : entry.profiles) {
        for (const auto& need : p.value("requires", Json::array())) {
            if (need.is_string() &&
                std::find(every.begin(), every.end(), need.get<std::string>()) == every.end()) {
                every.push_back(need.get<std::string>());
            }
        }
    }
    const auto* measured = served.empty() || gpu.streams > 1
                               ? nullptr
                               : own_class_published(entry.profiles, gpu, served, every, quant);
    if (measured == nullptr) {
        measured = select_published(entry.profiles, gpu, served, nullptr, quant);
    }
    // Also where it is the profile served by its fit fallback: the drafter it needs is named.
    std::string missing;
    if (measured != nullptr) {
        for (const auto& need : measured->value("requires", Json::array())) {
            if (need.is_string() && std::find(available.begin(), available.end(),
                                              need.get<std::string>()) == available.end()) {
                missing += (missing.empty() ? "" : ", ") + need.get<std::string>();
            }
        }
    }
    if (!missing.empty()) {
        out.notes.push_back("registry " + entry.id + "'s profile for " +
                            measured->value("gpu_class", std::string()) + " needs the drafter(s) " +
                            missing +
                            ", not in this artifact (a hub model's start attaches a separate "
                            "one with --with-drafters; ninferno-convert --attach-drafters "
                            "attaches it to an artifact)");
    }
    if (published == nullptr) {
        if (measured == nullptr) {
            out.notes.push_back("registry " + entry.id + " (" + std::string(how) + ") has no " +
                                "profile for " + gpu_class +
                                " along its similarity chain over the built-in drafters");
        }
        return;
    }
    Profile p;
    if (!take_published(entry.profiles, *published, gpu, out, p)) { return; }
    if (chosen != nullptr && fallback_served(*chosen, available)) {
        serve_fit_fallback(p, out.notes);
    }
    // Only the drafters the artifact carries: a profile whose drafter ships as an artifact of
    // its own (gpt-oss-20b's DFlash) decodes plainly here rather than failing to load it.
    for (const auto& name : referenced(p)) {
        if (components.contains(name)) {
            out.drafters[name] = "component:" + name;
        } else {
            out.notes.push_back("profile drafter '" + name +
                                "' is neither attached nor built into the artifact");
        }
    }
    out.source  = published_source("registry " + entry.id + " " + std::string(how), *published);
    out.sha256  = Registry::builtin().source_sha256();
    out.profile = std::move(p);
    attach_class_load(entry.profiles, gpu, served, out, quant, chosen);
}

} // namespace

ProposalRows artifact_proposal_rows(const artifact::Directory& dir) {
    ProposalRows out;
    const auto text = dir.components.find("text");
    if (text == dir.components.end() || !text->second.proposal) { return out; }
    const auto& proposal = *text->second.proposal;
    // A drafter's own prefix is read only where the head's layout has row views (core/weight_view
    // weight_row_prefix: none for row- or block-scaled FP8 and NVFP4's swizzled scales); elsewhere
    // it reads all the rows.
    bool prefixes = true;
    if (const auto b = dir.bindings.find("proposal/head"); b != dir.bindings.end()) {
        for (const auto& part : b->second.parts) {
            const auto* tensor = std::get_if<artifact::TensorObject>(&dir.object(part.object));
            if (tensor == nullptr) { continue; }
            out.q4            = tensor->format == artifact::format_name(QType::Q4_G64_FP16);
            const auto layout = artifact::parse_layout(tensor->layout);
            if (layout == QuantLayout::RowScale || layout == QuantLayout::BlockScaleK16M128x4 ||
                layout == QuantLayout::BlockScale128F32) {
                prefixes = false;
            }
        }
    }
    // The drafters the head takes the final hidden states of (product proposal_head_drafters).
    // DFlash2 reads all its rows (qwen3_5 bind_proposal), whatever it asked alone.
    for (const char* component : {"mtp", "dflash", "dflash2"}) {
        if (!dir.components.contains(component) ||
            !dir.uses.contains({"proposal/head", std::string(component) + "/final_hidden"})) {
            continue;
        }
        const auto own    = proposal.drafter_rows.find(component);
        const bool prefix = prefixes && own != proposal.drafter_rows.end() &&
                            std::string_view(component) != "dflash2";
        const std::uint64_t rows = prefix ? own->second : proposal.rows;
        if (rows > 0) { out.rows[component] = rows; }
    }
    return out;
}

ResolvedSpeculation resolve_speculation(const std::filesystem::path& artifact,
                                        const std::string& artifact_id,
                                        const GpuKey& gpu,
                                        const std::filesystem::path& local_profile) {
    const std::string gpu_class = gpu.chain.empty() ? std::string("*") : gpu.chain.front();
    ResolvedSpeculation out;
    std::optional<SpeculationManifest> manifest;
    std::string unread; // why there is no manifest to read, when a local tune does not serve either
    // A missing manifest is only worth a note when nothing else resolves a profile (the registry
    // entry of the artifact's shape usually does): otherwise the start is unchanged by it.
    bool missing                  = false;
    const ModelEntry* shape_entry = nullptr; // the registry entry of the artifact's shape, if any
    bool entry_by_repo            = false;   // ... found by the repository it was converted from
    {
        std::string why;
        manifest = read_manifest(manifest_path(artifact), &why);
        if (manifest && manifest->target_artifact_id != artifact_id) {
            out.notes.push_back(manifest_path(artifact).string() +
                                " belongs to another artifact (id " +
                                manifest->target_artifact_id + ")");
            manifest.reset();
        } else if (!manifest && !std::filesystem::exists(manifest_path(artifact))) {
            // A converted model without its drafters attached (or attached beside another path
            // to the same file, such as a symlink): nothing names its registry entry.
            missing = true;
        } else if (!manifest) {
            unread = why;
        }
        if (manifest) { out.fallback = manifest->fallback.empty() ? "none" : manifest->fallback; }
    }

    // 1. A maintainer's own tune, only when named (--spec-profile): one left beside the artifact is
    //    not read, so a machine's own measurement never steers what it runs by itself.
    const auto& tuned_path = local_profile;
    // Status that cannot be read (a looping symlink, no permission) only drops the note.
    std::error_code beside_error;
    if (tuned_path.empty() && std::filesystem::exists(default_profile_path(artifact), beside_error)) {
        out.notes.push_back(default_profile_path(artifact).string() +
                            " is not read: a local tune applies only when named "
                            "(--spec-profile " +
                            default_profile_path(artifact).string() + ")");
    }
    // A named tune that does not serve: a note, and the first reason the entry point refuses it
    // with (require_named_tune), since it was named.
    const auto refuse = [&](std::string reason) {
        if (out.named_tune_refused.empty()) { out.named_tune_refused = reason; }
        out.notes.push_back(std::move(reason));
    };
    std::string why;
    if (auto tuned = tuned_path.empty() ? std::nullopt : read_profile(tuned_path, &why)) {
        const auto refusals = tune_refusals(*tuned, tuned_path, artifact_id, gpu_class);
        for (const auto& reason : refusals) { refuse(reason); }
        if (refusals.empty()) {
            out.source  = "local tune " + tuned_path.string();
            out.basis   = "own";
            out.sha256  = file_sha256_hex(tuned_path).value_or("");
            out.profile = std::move(*tuned);
            for (const auto& d : out.profile.drafters) {
                const auto name = d.name.empty() ? d.kind : d.name;
                if (d.status != "accepted") { continue; }
                out.drafters[name] = d.artifact_id.empty() ? "component:" + name : d.artifact;
            }
            // A tune's own table (spec-tune --load) is a measurement it keeps; one that measured
            // none is priced at the start (product::resolve, spec::price_load), as every other
            // source, over its class's measured table where there is one.
            if (!out.profile.load.empty()) { out.profile.load_basis = "measured"; }
            // The model's own floors bound a fallback the tune does not cover (the head fallback).
            if (manifest) {
                std::string origin;
                out.floor_sources = manifest_profiles(*manifest, artifact, origin);
                attach_class_load(out.floor_sources, gpu, manifest->repo, out);
            }
            return out;
        }
    } else if (!tuned_path.empty()) {
        refuse("the named tune " + tuned_path.string() + ": " + why);
    }
    if (!unread.empty()) { out.notes.push_back(unread); }

    // 2. The lab's measurement of this pair, else its group's (resolve_pair_profile); then the
    //    published profile for this GPU (manifest_profiles: the registry's, or the manifest's
    //    own copy for a bundle declaration or a registry entry this binary no longer knows).
    // The quantization the artifact was converted from: a published profile measured on it
    // ranks first within its class (select_published).
    std::string quant;
    try {
        quant = artifact_quant(artifact);
    } catch (const std::exception&) {}
    const Json* gave_way_to = nullptr; // the profile a pair choice gave way to (gives_way)
    if (manifest && resolve_pair_profile(*manifest, artifact, gpu, out, gave_way_to)) {
        std::string origin;
        attach_class_load(manifest_profiles(*manifest, artifact, origin), gpu, manifest->repo, out,
                          quant);
        return out;
    }
    if (manifest) {
        resolve_manifest_profile(*manifest, artifact, gpu, out, quant, gave_way_to);
        // The pair gave way to this class's measured profile: the kinds it does not draft with
        // are still weighed, each by its own evidence (as beside a pair's profile).
        if (gave_way_to != nullptr && out.found()) {
            std::optional<std::string> weights;
            try {
                weights = artifact_weights(artifact);
            } catch (const std::exception&) {}
            resolve_other_kinds(*manifest, artifact, gpu, weights.value_or(""), quant,
                                hub_repo_of_artifact(artifact), rows_of(artifact), out);
        }
    } else if (std::set<std::string> components;
               const auto* entry = entry_by_shape(artifact, components,
                                                  hub_repo_of_artifact(artifact), entry_by_repo)) {
        shape_entry = entry;
        if (resolve_entry_pair(*entry, components, artifact, gpu, out, gave_way_to)) {
            const std::string hub = hub_repo_of_artifact(artifact);
            attach_class_load(entry->profiles, gpu, served_repo(hub, nullptr), out, quant);
            return out;
        }
        resolve_entry_profile(
            *entry, components, gpu, out, quant, gave_way_to, hub_repo_of_artifact(artifact),
            entry_by_repo ? "by the artifact's repository" : "by the artifact's shape");
    }
    if (!out.found() && missing) {
        const std::string name = manifest_path(artifact).filename().string();
        // The registry knows the model but measured no profile for this GPU: attaching its
        // drafters would not add one (an untuned default or spec-tune answers that).
        out.missing_manifest =
            shape_entry != nullptr
                ? "no " + name + " beside the artifact, and the registry entry " + shape_entry->id +
                      " has no speculation profile for this GPU"
                : "no " + name +
                      " beside the artifact and no registry entry for its shape, so no "
                      "speculation profile: ninferno-convert --attach-drafters --target-artifact "
                      "<artifact> --model-id <repo> writes one from the registry";
        out.notes.push_back(out.missing_manifest);
    }
    return out;
}

ResolvedSpeculation resolve_planned_speculation(
    const std::optional<SpeculationManifest>& manifest, const ModelEntry* entry,
    const std::set<std::string>& components, const GpuKey& gpu, const std::filesystem::path& label,
    std::string_view weights, std::string_view quant, std::string_view engine,
    std::string_view repo, const std::optional<ProposalRows>& rows) {
    ResolvedSpeculation out;
    out.planned_rows = rows;
    SelectOptions options;
    options.proposal_rows   = rows;
    const auto& registry = Registry::builtin();
    const Json* gave_way_to = nullptr; // the class's measured profile a pair choice gave way to
    // A checkpoint's own declaration (a bundle) overrides the registry, its pairs too.
    if (!registry.pairs().empty() && !(manifest && manifest->source == "bundle")) {
        std::vector<std::string> kinds;
        if (manifest) {
            for (const auto& d : manifest->drafters) {
                if (d.usable()) { kinds.push_back(d.kind); }
            }
        } else {
            for (const char* kind : {"mtp", "dflash", "dflash2"}) {
                if (components.contains(kind)) { kinds.emplace_back(kind); }
            }
        }
        const std::string family = manifest ? manifest->engine : std::string(engine);
        const auto attached = manifest ? attached_identities(*manifest)
                                       : std::map<std::string, std::string>{};
        // The drafters the published profiles may require: the usable ones by name (a
        // component's name is its kind).
        std::vector<std::string> available;
        if (manifest) {
            for (const auto& d : manifest->drafters) {
                if (d.usable()) { available.push_back(d.name); }
            }
        } else {
            available = kinds;
        }
        std::string profiles_origin;
        const Json* profiles = manifest ? &manifest_profiles(*manifest, label, profiles_origin)
                               : entry != nullptr ? &entry->profiles
                                                  : nullptr;
        auto choice = pair_choice(registry.pairs(), weights, family, kinds, label_bits(quant),
                                  gpu_generation(gpu), options, attached, repo, &gpu);
        if (choice && profiles != nullptr) {
            gave_way_to = gives_way(*choice, *profiles, gpu,
                                    served_repo(repo, manifest ? &*manifest : nullptr), available,
                                    quant, true);
            if (gave_way_to != nullptr) { choice.reset(); }
        }
        if (choice) {
            // The model's own floors bound a fallback the pair does not cover (the head
            // fallback), as for a published profile.
            if (manifest) {
                out.fallback = manifest->fallback.empty() ? "none" : manifest->fallback;
                attach_drafters(*manifest, choice->profile, out);
                note_unmeasured(*manifest, *choice, out.notes);
                std::string origin;
                out.floor_sources = manifest_profiles(*manifest, label, origin);
            } else {
                for (const auto& names : {referenced(choice->profile), measured_only(choice->profile)}) {
                    for (const auto& name : names) {
                        if (components.contains(name)) { out.drafters[name] = "component:" + name; }
                    }
                }
                if (entry != nullptr) { out.floor_sources = entry->profiles; }
            }
            out.source        = std::move(choice->source);
            out.basis         = std::move(choice->basis);
            out.sha256        = registry.source_sha256();
            out.profile       = std::move(choice->profile);
            out.planned_facts = std::move(choice->facts);
            if (manifest) {
                std::string origin;
                attach_class_load(manifest_profiles(*manifest, label, origin), gpu, manifest->repo,
                                  out, quant);
            } else if (entry != nullptr) {
                attach_class_load(entry->profiles, gpu, served_repo(repo, nullptr), out, quant);
            }
            if (manifest) {
                resolve_other_kinds(*manifest, label, gpu, weights, quant, repo, options, out);
            }
            return out;
        }
    }
    if (manifest) {
        out.fallback = manifest->fallback.empty() ? "none" : manifest->fallback;
        resolve_manifest_profile(*manifest, label, gpu, out, quant, gave_way_to);
        // As at the start (resolve_speculation): the other kinds still weighed.
        if (gave_way_to != nullptr && out.found()) {
            resolve_other_kinds(*manifest, label, gpu, weights, quant, repo, options, out);
        }
    } else if (entry != nullptr) {
        const std::string_view name = repo.substr(0, repo.find('@'));
        const bool listed           = !name.empty() && Registry::builtin().by_repo(name) == entry;
        resolve_entry_profile(*entry, components, gpu, out, quant, gave_way_to, repo,
                              listed ? "by the model's repository" : "by the artifact's shape");
    } else {
        out.notes.push_back("no drafter manifest would be written and no registry entry has this "
                            "model's shape");
    }
    // No pair chose the profile (a published one does): the round facts of a registry pair of
    // this very model drafting with the profile's mode, the nearest by bits, for the plan's load
    // table; none for another model (its facts would price another size).
    // The modes of the choices the Engine runs (overall, thinking, non-thinking: a plain default
    // beside a drafting thinking choice is priced too; Codex on #1319), and the registry pair of
    // this very model whose facts hold most of them, the nearest by bits among those.
    std::set<Mode> modes;
    if (out.found()) {
        const ServedChoices runs = engine_runs(out.profile);
        for (const Choice* c : {&runs.overall, &runs.thinking, &runs.non_thinking}) {
            if (c->config.enabled()) { modes.insert(c->config.mode); }
        }
    }
    if (!modes.empty()) {
        const auto covered = [&](const RoundFacts& f) {
            return std::count_if(modes.begin(), modes.end(),
                                 [&](Mode m) { return f.drafters.contains(mode_name(m)); });
        };
        // Repositories compared without their commit and case (HubRevision::same_as).
        const auto name_of = [](std::string_view r) {
            return ascii_lower(r.substr(0, r.find('@')));
        };
        const std::string target =
            name_of(manifest ? std::string_view(manifest->repo) : std::string_view(repo));
        const double bits        = label_bits(quant);
        const MeasuredPair* best = nullptr;
        for (const auto& pair : registry.pairs()) {
            if (target.empty() || !pair.round_facts || covered(*pair.round_facts) == 0 ||
                name_of(pair.target_repo) != target) {
                continue;
            }
            const auto have      = covered(*pair.round_facts);
            const auto best_have = best ? covered(*best->round_facts) : 0;
            if (best == nullptr || have > best_have ||
                (have == best_have &&
                 std::abs(pair.target_bits - bits) < std::abs(best->target_bits - bits))) {
                best = &pair;
            }
        }
        if (best != nullptr) { out.planned_facts = best->round_facts; }
    }
    return out;
}

} // namespace ninferno::spec
