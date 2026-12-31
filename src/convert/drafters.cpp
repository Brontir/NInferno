#include "convert/drafters.h"

#include "core/ascii.h"
#include "core/hex.h"
#include "core/hub_revision.h"
#include "convert/files.h"
#include "convert/options_key.h"
#include "core/cache_file.h"
#include "core/clock.h"
#include "core/sha256.h"
#include "core/sys.h"
#include "convert/cache.h"

#include "artifact/reader.h"
#include "convert/acquire.h"
#include "convert/convert.h"
#include "convert/dense.h"
#include "convert/ggml_quants.h"
#include "convert/gguf.h"
#include "convert/gguf_model.h"
#include "convert/gguf_resources.h"
#include "convert/qwen3_5.h"
#include "convert/qwen4.h"
#include "convert/safetensors.h"
#include "spec/dspine.h"
#include "spec/fingerprint.h"
#include "spec/json_fields.h"
#include "spec/manifest.h"
#include "spec/profile.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

#ifndef NINFERNO_SOURCE_DIR
#    define NINFERNO_SOURCE_DIR ""
#endif

namespace ninferno::convert {
namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;

constexpr const char* kDeclarationFile = "ninferno_speculation.json";

void log_line(const std::function<void(const std::string&)>& log, const std::string& line) {
    if (log) { log(line); }
}

// "0.79 GB", or "0.40 GB of 0.79 GB" when part of it is already here (decimal GB, as the hub
// shows sizes).
std::string download_size_text(std::uint64_t missing, std::uint64_t total) {
    const auto gb = [](std::uint64_t bytes) {
        std::ostringstream out;
        out << std::fixed << std::setprecision(2) << static_cast<double>(bytes) / 1e9 << " GB";
        return out.str();
    };
    return total > missing ? gb(missing) + " of " + gb(total) : gb(missing);
}

constexpr const char* kDspineNotRun =
    "a DSpine drafter (code bridge, docs/maintainer/dspine.md) is not run by the engine yet";
constexpr const char* kUnvalidated =
    "the dense engine drafts for the models it was validated on (a registry entry for the dense "
    "engine whose geometry the target has); --drafter-artifact runs a drafter anyway";

// Every dimension the entry records is the target's.
bool fits_geometry(const spec::Geometry& entry, const spec::Geometry& target) {
    const auto fits = [](std::uint64_t mine, std::uint64_t theirs) {
        return mine == 0 || mine == theirs;
    };
    return fits(entry.hidden_size, target.hidden_size) &&
           fits(entry.num_hidden_layers, target.num_hidden_layers) &&
           fits(entry.vocab_size, target.vocab_size);
}

bool complete_geometry(const spec::Geometry& g) {
    return g.hidden_size != 0 && g.num_hidden_layers != 0 && g.vocab_size != 0;
}

std::string geometry_label(const spec::Geometry& g) {
    return "hidden " + std::to_string(g.hidden_size) + ", " + std::to_string(g.num_hidden_layers) +
           " layers, vocab " + std::to_string(g.vocab_size);
}

// The scope holding a model's text geometry: text_config when present.
const Json& text_scope(const Json& config) {
    const auto it = config.find("text_config");
    return it != config.end() && it->is_object() ? *it : config;
}

std::string first_architecture(const Json& config) {
    const auto it = config.find("architectures");
    if (it == config.end() || !it->is_array() || it->empty() || !(*it)[0].is_string()) {
        return {};
    }
    return (*it)[0].get<std::string>();
}

std::string repo_name(const std::string& repo) {
    const auto slash = repo.find('/');
    return slash == std::string::npos ? repo : repo.substr(slash + 1);
}


// The config of a converted drafter artifact's text component (the converter keeps the HF keys
// the checks read).
Json artifact_config(const fs::path& artifact) {
    const artifact::Reader reader(artifact);
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) {
        throw std::runtime_error(artifact.string() + " has no text component");
    }
    return text->second.config;
}

std::set<std::string> artifact_components(const fs::path& artifact) {
    std::set<std::string> names;
    const artifact::Reader reader(artifact);
    for (const auto& [name, component] : reader.directory().components) { names.insert(name); }
    return names;
}

// The frontend resources of the target artifact, written into `dir` (a drafter checkpoint
// without them borrows the target's, as the converter's --resource does).
std::vector<std::pair<std::string, fs::path>> target_resources(const fs::path& target_artifact,
                                                              const fs::path& dir) {
    std::vector<std::pair<std::string, fs::path>> out;
    const artifact::Reader reader(target_artifact);
    const auto& components = reader.directory().components;
    const auto text        = components.find("text");
    if (text == components.end()) { return out; }
    fs::create_directories(dir);
    for (const auto& [role, handle] : text->second.resources) {
        const auto bytes = reader.read_object(handle);
        const auto path  = dir / role;
        std::ofstream stream(path, std::ios::binary);
        stream.write(reinterpret_cast<const char*>(bytes.data()),
                     static_cast<std::streamsize>(bytes.size()));
        out.emplace_back(role, path);
    }
    return out;
}

// Whether the hub may be asked for this drafter: under --drafter-download off only for one named
// with --drafter (or the registry's own it is), which is asked for by name.
bool may_download(const PlannedDrafter& d, const AttachOptions& options) {
    return options.download || d.named || d.required;
}

// The fetch of a drafter's weights: the whole checkpoint, or its one GGUF file.
FetchOptions drafter_fetch(const PlannedDrafter& d, const AttachOptions& options) {
    auto fetch       = options.fetch;
    fetch.cache_only = !may_download(d, options);
    fetch.include.clear();
    fetch.quant    = d.decl.gguf;
    fetch.revision = d.decl.revision;
    // Before any byte of it moves, the log names the drafter, its repository and what it costs.
    fetch.before_download = [inner = options.fetch.before_download, log = options.log,
                             name = d.decl.name](const FetchPlan& plan) {
        if (plan.missing_bytes != 0) {
            log_line(log, "drafter " + name + ": downloading " + plan.repo + " (" +
                              download_size_text(plan.missing_bytes, plan.total_bytes) + ")");
        }
        if (inner) { inner(plan); }
    };
    return fetch;
}

// A drafter not fetched because downloads are off: recorded, and said once. One whose checkpoint
// lies whole in the cache, at the commit it is pinned to, needs no download.
bool skip_download(PlannedDrafter& d, const AttachOptions& options) {
    if (may_download(d, options)) { return false; }
    const auto fetch = drafter_fetch(d, options);
    const auto root  = fetch.cache.empty() ? default_hub_cache() : fetch.cache;
    if (!d.decl.revision.empty() &&
        snapshot_holds_model(root / hub_repo_directory(d.decl.repo) / "snapshots" / d.decl.revision,
                             fetch, d.decl.repo)) {
        return false;
    }
    d.status = std::string(kSkippedDownload);
    log_line(options.log, "drafter " + d.decl.name + " (" + d.decl.repo + "): " + d.status);
    return true;
}

// A GGUF drafter's metadata as the checkpoint config llama.cpp converted it from, and its
// tokenizer's fingerprint, from the file's first bytes: a drafter the target refuses is never
// downloaded whole. False when the mapping needs tensor bytes the head does not hold.
bool gguf_head_config(const PlannedDrafter& d, const AttachOptions& options,
                      const std::vector<std::uint64_t>& pruned, Json& config,
                      std::string& fingerprint, std::string& commit, std::string& file) {
    const GgufHeader header = fetch_gguf_header(d.decl.repo, drafter_fetch(d, options));
    commit                  = header.commit;
    file                    = fs::path(header.path).filename().string();
    try {
        config = gguf_drafter_config(header.file, header.path);
    } catch (const std::exception& error) {
        // A refusal by name (a DSpine file) stands: the whole file would only be fetched to be
        // refused again.
        if (std::string(error.what()).find("DSpine") != std::string::npos) { throw; }
        log_line(options.log, "  " + file + ": the metadata alone does not map (" + error.what() +
                                  "); reading the whole file");
        return false;
    }
    const auto rebuilt = gguf_frontend_resources(header.file);
    if (const auto it = rebuilt.files.find("tokenizer.json"); it != rebuilt.files.end()) {
        fingerprint = spec::vocab_fingerprint_text(it->second, pruned).value;
    }
    return true;
}

// A named drafter given as a local checkpoint directory or GGUF file (NamedDrafter::local): its
// absolute path, which a hub id never is.
std::optional<fs::path> local_drafter(const PlannedDrafter& d) {
    if (!d.named || d.decl.repo.empty()) { return std::nullopt; }
    const fs::path path(d.decl.repo);
    if (!path.is_absolute()) { return std::nullopt; }
    return path;
}

// A drafter's config.json (and tokenizer.json's fingerprint when it has one), never its weights:
// a hub repository's two small files, a GGUF drafter's metadata read as the checkpoint config
// llama.cpp converted it from (the file's first bytes), a local checkpoint's or GGUF's own.
// The fingerprint is the one to compare with a target of these pruned tokens.
void read_drafter_config(PlannedDrafter& d, const AttachOptions& options,
                         const std::vector<std::uint64_t>& pruned, Json& config,
                         std::string& fingerprint) {
    if (const auto local = local_drafter(d)) {
        if (fs::is_directory(*local)) {
            if (!fs::exists(*local / "config.json")) {
                throw std::runtime_error(local->string() + " has no config.json: not a drafter "
                                                           "checkpoint");
            }
            config = Json::parse(read_file(*local / "config.json"));
            if (fs::exists(*local / "tokenizer.json")) {
                fingerprint = spec::vocab_fingerprint_file(*local / "tokenizer.json", pruned).value;
            }
        } else {
            const Checkpoint gguf(*local);
            config = Json::parse(gguf.config().dump());
            if (const auto it = gguf.rebuilt_resources().find("tokenizer.json");
                it != gguf.rebuilt_resources().end()) {
                fingerprint = spec::vocab_fingerprint_text(it->second, pruned).value;
            }
        }
        d.checks.clear();
        d.checks.push_back("note local drafter " + local->string());
        return;
    }
    if (!d.decl.gguf.empty()) {
        std::string file;
        if (!gguf_head_config(d, options, pruned, config, fingerprint, d.commit, file)) {
            const auto fetched = fetch_model(d.decl.repo, drafter_fetch(d, options));
            d.commit           = fetched.commit;
            file               = fetched.model.filename().string();
            const Checkpoint gguf(fetched.model);
            config = Json::parse(gguf.config().dump());
            if (const auto it = gguf.rebuilt_resources().find("tokenizer.json");
                it != gguf.rebuilt_resources().end()) {
                fingerprint = spec::vocab_fingerprint_text(it->second, pruned).value;
            }
        }
        d.checks.clear();
        d.checks.push_back("note GGUF " + file + ": its metadata stands in for config.json");
        return;
    }
    auto fetch       = options.fetch;
    fetch.cache_only = !may_download(d, options);
    fetch.include    = {"config.json", "tokenizer.json"};
    fetch.quant.clear();
    fetch.revision   = d.decl.revision;
    const auto small = fetch_model(d.decl.repo, fetch);
    d.commit         = small.commit;
    if (!fs::exists(small.snapshot / "config.json")) {
        throw std::runtime_error(d.decl.repo +
                                 " has no config.json: a repository that publishes "
                                 "its drafter only as a GGUF file is named with the "
                                 "file, " +
                                 d.decl.repo + ":FILE");
    }
    config = Json::parse(read_file(small.snapshot / "config.json"));
    if (fs::exists(small.snapshot / "tokenizer.json")) {
        fingerprint = spec::vocab_fingerprint_file(small.snapshot / "tokenizer.json", pruned).value;
    }
    d.checks.clear();
}

// Fetches a drafter's config.json (and tokenizer.json when it has one) and checks it. A GGUF-only
// drafter has neither: its metadata stands for the checkpoint config (and the tokenizer rebuilt
// from it) llama.cpp converted it from, read from the file's first bytes.
void check_remote(const DrafterTarget& target, PlannedDrafter& d, const AttachOptions& options) {
    Json config;
    std::string fingerprint;
    read_drafter_config(d, options, target.pruned_tokens, config, fingerprint);
    if (d.named) {
        check_named_drafter_config(target, config, fingerprint, d);
    } else {
        check_drafter(target, config, fingerprint, d);
    }
}

// A drafter's weights: a hub repository's checkpoint or GGUF file, or a local one as it lies.
FetchResult fetch_drafter(const PlannedDrafter& d, const AttachOptions& options) {
    if (const auto local = local_drafter(d)) {
        FetchResult out;
        out.model    = *local;
        out.snapshot = fs::is_directory(*local) ? *local : local->parent_path();
        out.repo     = local->string();
        return out;
    }
    return fetch_model(d.decl.repo, drafter_fetch(d, options));
}

// The drafter the user named (AttachOptions::named), checked and put into the plan once (a plan
// that took it already says so: DrafterPlan::named_drafter). One that does not fit throws: the
// user asked for it, and a start without it would not be what was asked.
void place_named_drafter(DrafterPlan& plan, const AttachOptions& options) {
    if (!options.named) { return; }
    const NamedDrafter& named = *options.named;
    if (plan.named_drafter.empty()) {
        const std::string target =
            plan.target.repo.empty() ? std::string("the model") : plan.target.repo;
        if (!plan.stale_target.empty()) {
            throw NamedDrafterError("--drafter " + named.given + ": " + plan.stale_target);
        }
        PlannedDrafter d = check_named_drafter(plan.target, named, options.fetch);
        if (!d.compatible) {
            throw NamedDrafterError("--drafter " + named.given + " does not fit " + target + ": " +
                                    d.reason);
        }
        d.same_as = registry_equivalent(plan, d, &options.fetch);
        // Taken for the registry's own before the download (no conversion of its own): it must
        // be that drafter of this plan still, or the default conversion would hold another.
        if (!named.registry_drafter.empty() && d.same_as != named.registry_drafter) {
            throw NamedDrafterError("--drafter " + named.given + " was taken for the registry's " +
                                    named.registry_drafter + " drafter of " + target +
                                    " before the download, and the converted model's plan says "
                                    "otherwise; start again");
        }
        log_line(
            options.log,
            "drafter " + named.given + " (--drafter): a " + d.decl.kind + " drafter that fits " +
                target +
                (d.same_as.empty() ? std::string() : ", the registry's " + d.same_as + " drafter"));
        add_named_drafter(plan, std::move(d));
    }
    // Only it: the model's other separate drafters are left as the start's mode leaves them.
    if (options.named_only) {
        std::erase_if(plan.drafters,
                      [](const PlannedDrafter& d) { return !d.required && d.decl.kind != "mtp"; });
    }
}

} // namespace

// Where a local drafter's conversion goes: beside the hub cache (never into the user's folder),
// in a directory of its own per path.
fs::path local_drafter_home(const fs::path& local, const FetchOptions& fetch) {
    const fs::path root = fetch.cache.empty() ? default_hub_cache() : fs::path(fetch.cache);
    // By its path and its content: a drafter rewritten in place is converted again.
    const std::string id =
        sha256_hex(fs::absolute(local).generic_string() + "|" + content_identity(local))
            .substr(0, 12);
    return root / "ninferno-local-drafters" / (local.filename().string() + "-" + id);
}

fs::path companion_source(const PlannedDrafter& d, const FetchResult& fetched) {
    // A GGUF drafter is its file (gguf_model_files skips an auxiliary DFlash GGUF in a folder and
    // may take another model beside it), whether the hub's or a local one.
    std::error_code ec;
    if (!d.decl.gguf.empty() || fs::is_regular_file(fetched.model, ec)) { return fetched.model; }
    return fetched.snapshot;
}

std::vector<std::string> readme_base_models(const fs::path& readme) {
    std::vector<std::string> out;
    std::ifstream stream(readme);
    std::string line;
    if (!std::getline(stream, line) || line.rfind("---", 0) != 0) { return out; }
    const auto trim = [](std::string s) {
        while (!s.empty() && (s.back() == '\r' || s.back() == ' ' || s.back() == '"' ||
                              s.back() == '\'')) {
            s.pop_back();
        }
        while (!s.empty() && (s.front() == ' ' || s.front() == '"' || s.front() == '\'')) {
            s.erase(0, 1);
        }
        return s;
    };
    bool in_list = false;
    while (std::getline(stream, line)) {
        if (line.rfind("---", 0) == 0) { break; }
        if (line.rfind("base_model:", 0) == 0) {
            const auto value = trim(line.substr(11));
            if (!value.empty()) {
                out.push_back(value);
            } else {
                in_list = true;
            }
            continue;
        }
        if (in_list) {
            const auto t = trim(line);
            if (t.rfind("- ", 0) == 0) {
                out.push_back(trim(t.substr(2)));
            } else {
                in_list = false;
            }
        }
    }
    return out;
}

nlohmann::json gguf_drafter_config(const GgufFile& header, const std::string& path) {
    std::map<std::string, TensorInfo> tensors;
    for (const auto& tensor : header.tensors) {
        TensorInfo info;
        info.name       = tensor.name;
        info.shape      = tensor.shape();
        info.bytes      = tensor.bytes;
        info.ggml_type  = tensor.type;
        info.dtype_name = ggml::type_name(tensor.type);
        tensors.emplace(tensor.name, std::move(info));
    }
    const StoredLookup lookup = [&](const std::string& name) -> const TensorInfo* {
        const auto it = tensors.find(name);
        return it == tensors.end() ? nullptr : &it->second;
    };
    const StoredRead read = [](const TensorInfo& tensor, std::uint64_t, std::uint64_t, void*) {
        throw std::runtime_error(tensor.name + ": its bytes are not in the metadata");
    };
    return Json::parse(map_gguf_model(header, lookup, read, path).config.dump());
}

nlohmann::json DrafterPlan::to_json() const {
    Json drafters_json = Json::array();
    for (const auto& d : drafters) {
        auto item          = spec::drafter_json(d.decl);
        item["supported"]  = d.supported;
        item["compatible"] = d.compatible;
        item["checks"]     = d.checks;
        if (!d.reason.empty()) { item["reason"] = d.reason; }
        if (!d.status.empty()) { item["status"] = d.status; }
        if (!d.artifact.empty()) { item["artifact"] = d.artifact; }
        if (!d.artifact_id.empty()) { item["artifact_id"] = d.artifact_id; }
        if (!d.commit.empty()) { item["commit"] = d.commit; }
        if (d.named) { item["origin"] = "named"; }
        if (d.waiting) {
            item["waiting"]           = spec::drafter_json(*d.waiting);
            item["waiting"]["status"] = d.waiting_status;
        }
        drafters_json.push_back(std::move(item));
    }
    return Json{{"schema", 1},
                {"target",
                 {{"repo", target.repo},
                  {"lineage", target.lineage},
                  {"engine", target.engine},
                  {"architecture", target.architecture},
                  {"hidden_size", target.geometry.hidden_size},
                  {"num_hidden_layers", target.geometry.num_hidden_layers},
                  {"vocab_size", target.geometry.vocab_size},
                  {"vocab_fingerprint", target.fingerprint},
                  {"pruned_tokens", target.pruned_tokens},
                  {"builtin_mtp", target.builtin_mtp},
                  {"gguf_source", target.gguf_source},
                  {"gguf_mapper", target.gguf_mapper}}},
                {"source", source},
                {"entry", entry},
                {"matched_by", matched_by},
                {"base_model", base_model},
                {"named_drafter", named_drafter},
                {"drafters", drafters_json},
                {"profiles", profiles},
                {"fallback", target.engine == "gemma4" ? "ngram" : "none"},
                {"notes", notes},
                {"stale_target", stale_target},
                {"created", utc_now()}};
}

namespace {

bool mtp_tensor(const std::string& name) {
    return name.rfind("mtp.", 0) == 0 || name.find(".mtp.") != std::string::npos;
}

} // namespace

bool index_lists_mtp(const Json& index) {
    // Held by name: items() of a temporary outlives it in a range-for.
    const auto weights = index.value("weight_map", Json::object());
    for (const auto& [name, file] : weights.items()) {
        if (mtp_tensor(name)) { return true; }
    }
    return false;
}

bool sharded_checkpoint_mtp(const Json& config, const Json& index) {
    return index_lists_mtp(index) ||
           spec::json_unsigned(text_scope(config), "num_nextn_predict_layers") > 0 ||
           spec::json_unsigned(config, "num_nextn_predict_layers") > 0;
}

bool checkpoint_mtp(const fs::path& dir, const Json& config) {
    const auto& text = text_scope(config);
    // MTP layers are what the weights hold where their listing is here (the index, or the one
    // weight file's header), not what the configuration declares: a fine-tune saved without them
    // (XiaomiMiMo/MiMo-V2.6-Distill-Qwen-9B: mtp_num_hidden_layers 1, no mtp.* tensor) has none.
    // Without a listing, the declaration. (NextN layers are numbered past the decoder's and keep
    // their declaration.)
    bool mtp = spec::json_unsigned(text, "mtp_num_hidden_layers") > 0;
    if (fs::exists(dir / "model.safetensors.index.json")) {
        try {
            mtp = index_lists_mtp(Json::parse(read_file(dir / "model.safetensors.index.json")));
        } catch (const std::exception&) {} // unreadable: the declaration
    } else if (fs::exists(dir / "model.safetensors")) {
        try {
            const Checkpoint weights(dir);
            bool listed = false;
            for (const auto& [name, tensor] : weights.tensors()) {
                if (mtp_tensor(name)) { listed = true; }
            }
            mtp = listed;
        } catch (const std::exception&) {} // unreadable here: the declaration
    }
    return mtp || spec::json_unsigned(text, "num_nextn_predict_layers") > 0 ||
           spec::json_unsigned(config, "num_nextn_predict_layers") > 0 ||
           fs::exists(dir / "model_mtp.safetensors");
}

// DrafterTarget::layer_visits of a text config: a looped model's core runs num_passes times.
std::uint64_t layer_visits(const Json& text) {
    const auto loop  = text.value("loop_config", Json::object());
    const auto first = spec::json_unsigned(loop, "core_start");
    const auto end   = spec::json_unsigned(loop, "core_end");
    const auto runs  = spec::json_unsigned(loop, "num_passes");
    if (runs < 1 || end <= first) { return 0; }
    return spec::json_unsigned(text, "num_hidden_layers") + (runs - 1) * (end - first);
}

DrafterTarget describe_checkpoint(const fs::path& dir, std::string repo) {
    DrafterTarget t;
    t.checkpoint      = dir;
    const auto config            = Json::parse(read_file(dir / "config.json"));
    const auto& text  = text_scope(config);
    t.architecture    = first_architecture(config);
    t.engine                     = spec::engine_for_architecture(t.architecture);
    // A checkpoint the dense converter reads (gpt-oss, Qwen3 MoE, Llama, ...) is served by the
    // dense engine; Nemotron-H keeps its own.
    if (t.engine.empty() && is_dense_architecture(t.architecture) &&
        !t.architecture.starts_with("NemotronH")) {
        t.engine = "dense";
    }
    t.geometry.hidden_size       = spec::json_unsigned(text, "hidden_size");
    t.geometry.num_hidden_layers = spec::json_unsigned(text, "num_hidden_layers");
    t.geometry.vocab_size        = spec::json_unsigned(text, "vocab_size");
    t.layer_visits               = layer_visits(text);
    t.sliding_window             = spec::json_unsigned(text, "sliding_window");
    // Only where the conversion makes them a component of the target (Qwen 3.5, Qwen4).
    // Nemotron-H's blocks are a separate drafter's: asked for as a component, they refused the
    // whole start.
    t.builtin_mtp =
        (is_qwen3_5_architecture(t.architecture) || is_qwen4_architecture(t.architecture)) &&
        checkpoint_mtp(dir, config);
    if (fs::exists(dir / "tokenizer.json")) {
        const auto fp   = spec::vocab_fingerprint_file(dir / "tokenizer.json");
        t.fingerprint   = fp.value;
        t.pruned_tokens = fp.pruned;
    }
    if (fs::exists(dir / kDeclarationFile)) {
        t.declaration = Json::parse(read_file(dir / kDeclarationFile));
    }
    t.repo    = std::move(repo);
    t.lineage = readme_base_models(dir / "README.md");
    return t;
}

DrafterTarget describe_artifact(const fs::path& path, std::string repo) {
    DrafterTarget t;
    t.artifact = path;
    const artifact::Reader reader(path);
    const auto& components = reader.directory().components;
    for (const auto& [name, component] : components) { t.components.push_back(name); }
    const auto text = components.find("text");
    if (text == components.end()) {
        throw std::runtime_error(path.string() + " has no text component");
    }
    const auto& config = text->second.config;
    const auto& scope  = text_scope(config);
    t.architecture     = first_architecture(config);
    t.engine                     = spec::engine_for_architecture(t.architecture);
    t.geometry.hidden_size       = spec::json_unsigned(scope, "hidden_size");
    t.geometry.num_hidden_layers = spec::json_unsigned(scope, "num_hidden_layers");
    t.geometry.vocab_size        = spec::json_unsigned(scope, "vocab_size");
    t.layer_visits               = layer_visits(scope);
    t.sliding_window             = spec::json_unsigned(scope, "sliding_window");
    t.builtin_mtp                = components.contains("mtp");
    if (const auto fp = spec::artifact_vocab_fingerprint(path)) {
        t.fingerprint   = fp->value;
        t.pruned_tokens = fp->pruned;
    }
    // Converted from a GGUF: the mapping records its version, or (before the versions) the source
    // path is a .gguf file (a directory of GGUF shards is not told apart; describe_gguf_artifact
    // and reused_target know it).
    const auto& provenance = reader.directory().provenance;
    if (provenance.is_object()) {
        t.gguf_mapper = provenance.value("gguf_mapper", std::string());
        std::string base;
        if (const auto sources = provenance.find("sources");
            sources != provenance.end() && sources->is_object()) {
            if (const auto it = sources->find("base"); it != sources->end() && it->is_object()) {
                base = it->value("path", std::string());
            }
        }
        const auto extension = ascii_lower(fs::path(base).extension().string());
        t.gguf_source = !t.gguf_mapper.empty() || extension == ".gguf";
    }
    t.repo = std::move(repo);
    return t;
}

DrafterTarget describe_gguf_artifact(const fs::path& artifact, std::string repo,
                                     const fs::path& gguf) {
    DrafterTarget t = describe_artifact(artifact, std::move(repo));
    t.gguf_source   = true;
    if (const auto base = gguf_base_repository(gguf)) { t.lineage.push_back(*base); }
    return t;
}

DrafterPlan plan_drafters(DrafterTarget target, const spec::Registry& registry) {
    DrafterPlan plan;
    plan.target = std::move(target);
    const auto& t = plan.target;
    if (t.engine.empty()) {
        plan.notes.push_back("architecture '" + t.architecture +
                             "' has no NInferno engine family: no drafter can run");
    }
    std::optional<spec::ModelEntry> entry;
    if (t.declaration) {
        entry = spec::parse_model_entry(*t.declaration);
        for (auto& d : entry->drafters) { spec::apply_kind_rule(d, registry.kinds()); }
        plan.source     = "bundle";
        plan.matched_by = "declaration";
    } else {
        const spec::ModelEntry* found = t.repo.empty() ? nullptr : registry.by_repo(t.repo);
        std::string matched_base; // the lineage entry `found` was matched through
        if (found) {
            plan.matched_by = "repo";
        } else {
            for (const auto& base : t.lineage) {
                found = registry.by_repo(base);
                if (!found) { found = registry.by_lineage(base); }
                if (found) {
                    plan.matched_by = "lineage";
                    matched_base    = base;
                    plan.notes.push_back("matched through the declared base model " + base);
                    break;
                }
            }
        }
        if (found && plan.matched_by == "lineage" && !fits_geometry(found->geometry, t.geometry)) {
            // A descendant of another size (a distilled or pruned model) is not the entry's.
            plan.notes.push_back("the entry " + found->id + " is for " +
                                 geometry_label(found->geometry) + ", the target is " +
                                 geometry_label(t.geometry) + ": not taken");
            found = nullptr;
            plan.matched_by.clear();
            matched_base.clear();
        }
        // No repository or lineage names it: the nearest registered model by what it is. Of
        // another shape, only its choices for the MTP layers carry over (Registry::nearest).
        bool mtp_only = false;
        if (!found) {
            found = registry.nearest(t.engine, t.geometry,
                                     t.pruned_tokens.empty() ? t.fingerprint : std::string(),
                                     t.builtin_mtp);
            if (found) {
                plan.matched_by = "similar";
                mtp_only        = !fits_geometry(found->geometry, t.geometry);
                std::ostringstream distance;
                distance << std::fixed << std::setprecision(2)
                         << spec::shape_distance(found->geometry, t.geometry);
                plan.notes.push_back(
                    mtp_only ? "no registry entry names this model: " + found->id + " (" +
                                   geometry_label(found->geometry) + ", shape distance " +
                                   distance.str() + ") is the nearest " + t.engine +
                                   " model registered, and its choices for the MTP layers stand in"
                             : "no registry entry names this model: it has the engine, vocabulary "
                               "and geometry of " +
                                   found->id + ", whose drafters and profiles it takes");
            }
        }
        if (found && plan.matched_by != "repo") {
            const std::string name = t.repo.empty() ? t.artifact.filename().string() : t.repo;
            if (const auto* trained = registry.qat_entry(*found, name)) {
                found = trained;
                plan.notes.push_back("its name says these weights were trained for four bits: " +
                                     found->id);
            }
        }
        // A fine-tune of the entry's model (DrafterPlan::base_model): not a repository it lists,
        // matched through a base model it declares, unless it is a GGUF whose own base model is
        // the one matched (a quantization of that model: its weights, quantized), or by its shape
        // and vocabulary (all of the entry's drafters, not only its MTP layers' choices).
        if (found) {
            const bool listed =
                std::any_of(found->repos.begin(), found->repos.end(), [&](const std::string& r) {
                    return !t.repo.empty() && ascii_lower(r) == ascii_lower(t.repo);
                });
            if (!listed && plan.matched_by == "lineage") {
                const bool quantization =
                    t.gguf_source && !t.lineage.empty() &&
                    ascii_lower(t.lineage.front()) == ascii_lower(matched_base);
                if (!quantization) { plan.base_model = matched_base; }
            } else if (!listed && plan.matched_by == "similar" && !mtp_only) {
                plan.base_model = found->lineage.empty() ? found->id : found->lineage.front();
            }
            if (!plan.base_model.empty()) {
                plan.notes.push_back("a fine-tune of " + plan.base_model +
                                     ": its drafters were "
                                     "measured on that model, their acceptance on this one is not");
            }
        }
        if (found) {
            entry = *found;
            if (mtp_only) {
                std::erase_if(entry->drafters,
                              [](const spec::DrafterDecl& decl) { return decl.kind != "mtp"; });
            }
            plan.source = "registry";
        }
    }
    const auto add_builtin = [&](spec::DrafterDecl decl) {
        PlannedDrafter d;
        d.decl       = std::move(decl);
        d.supported  = registry.supported("mtp", t.engine);
        d.compatible = d.supported && t.builtin_mtp;
        if (!t.builtin_mtp) {
            d.reason = "declared MTP layers are absent from the checkpoint";
        } else if (!d.supported) {
            d.reason = "the " + t.engine + " engine runs no MTP layers";
        }
        d.checks.push_back((d.compatible ? "ok " : "FAIL ") +
                           (d.reason.empty() ? std::string("MTP layers in the checkpoint") : d.reason));
        plan.drafters.push_back(std::move(d));
    };
    bool builtin_added = false;
    if (entry) {
        plan.entry    = entry->id;
        plan.profiles = entry->profiles;
        if (!entry->engine.empty() && !t.engine.empty() && entry->engine != t.engine) {
            plan.notes.push_back("the entry is for the " + entry->engine + " engine, the target is " +
                                 t.engine);
        }
        if (!entry->vocab_fingerprint.empty() && !t.fingerprint.empty() &&
            t.pruned_tokens.empty() && entry->vocab_fingerprint != t.fingerprint) {
            plan.notes.push_back("the target's vocabulary " + t.fingerprint + " is not the entry's " +
                                 entry->vocab_fingerprint +
                                 ": every drafter is checked against the target's own");
        }
        for (const auto& decl : entry->drafters) {
            if (decl.kind == "mtp") {
                add_builtin(decl);
                builtin_added = true;
                continue;
            }
            PlannedDrafter d;
            d.decl      = decl;
            d.taps_only = plan.source == "bundle";
            d.entry_geometry = entry->geometry;
            d.supported      = registry.supported(decl.kind, t.engine);

            const bool validated = plan.source == "registry" && entry->engine == "dense" &&
                                   complete_geometry(entry->geometry) &&
                                   fits_geometry(entry->geometry, t.geometry);
            if (d.supported && t.engine == "dense" && !validated) {
                d.supported   = false;
                d.unvalidated = true;
                d.reason      = kUnvalidated;
                d.checks.push_back("FAIL " + d.reason);
            } else if (!d.supported) {
                d.reason = "the " + t.engine + " engine runs no " + decl.kind + " drafter";
                d.checks.push_back("FAIL " + d.reason);
            } else {
                d.checks.push_back("note checked when fetched");
            }
            // NInferno's own quantizations, built from the same download beside it: each one more
            // drafter "<name>.<variant>" the profiles may name.
            const auto variants = std::exchange(d.decl.variants, {});
            plan.drafters.push_back(d);
            for (const auto& variant : variants) {
                if (variant == d.decl.quant) { continue; } // the drafter itself
                auto v       = d;
                v.decl.name  = decl.name + "." + variant;
                v.decl.quant = variant;
                plan.drafters.push_back(std::move(v));
            }
        }
    }
    if (t.builtin_mtp && !builtin_added) {
        spec::DrafterDecl decl;
        decl.name      = "mtp";
        decl.kind      = "mtp";
        decl.component = "mtp";
        add_builtin(decl);
    }
    // A target converted wrong takes no drafter at all (DrafterPlan::stale_target). A Nemotron-H
    // GGUF converted before nemotron_h_moe/2 counted the GGUF's MTP block as a last trunk layer
    // when the file carried one (unsloth's fold it into block_count; bartowski's do not): whatever
    // repository it is said to be, such a conversion is taken only at a depth a nemotron_h model
    // of the registry has at its hidden size. A repository names the model, not the depth: a
    // target of a listed repository whose layer count is not the entry's was converted by such a
    // mapping, or is another model.
    const auto listed_depth = [&] {
        return std::any_of(registry.models().begin(), registry.models().end(),
                           [&](const spec::ModelEntry& m) {
                               return m.engine == "nemotron_h" &&
                                      m.geometry.hidden_size == t.geometry.hidden_size &&
                                      m.geometry.num_hidden_layers == t.geometry.num_hidden_layers;
                           });
    };
    if (t.engine == "nemotron_h" && t.gguf_source && t.gguf_mapper.empty() && !listed_depth()) {
        plan.stale_target =
            "the target has " + std::to_string(t.geometry.num_hidden_layers) +
            " layers, no nemotron_h model of the registry has that depth at hidden size " +
            std::to_string(t.geometry.hidden_size) +
            ", and it was converted from a GGUF before nemotron_h_moe/2 (it records no "
            "provenance.gguf_mapper), which counted an MTP block as a trunk layer: reconvert "
            "the target (not needed if it was converted from a GGUF without an MTP block)";
    } else if (entry && plan.matched_by == "repo" && entry->geometry.num_hidden_layers != 0 &&
               t.geometry.num_hidden_layers != 0 &&
               entry->geometry.num_hidden_layers != t.geometry.num_hidden_layers) {
        plan.stale_target = "the target has " + std::to_string(t.geometry.num_hidden_layers) +
                            " layers (num_hidden_layers), the model of " + entry->id + " has " +
                            std::to_string(entry->geometry.num_hidden_layers) +
                            ": reconvert the target, or --model-id names another model";
    }
    if (!plan.stale_target.empty()) {
        plan.notes.push_back(plan.stale_target);
        for (auto& d : plan.drafters) {
            d.stale_target = plan.stale_target;
            d.supported    = false;
            d.compatible   = false;
            d.reason       = plan.stale_target;
            d.checks.push_back("FAIL " + plan.stale_target);
        }
    }
    if (plan.source.empty()) { plan.source = t.builtin_mtp ? "builtin" : "none"; }
    return plan;
}

void check_drafter(const DrafterTarget& target, const Json& config,
                   const std::string& drafter_fingerprint, PlannedDrafter& d,
                   const spec::Registry& registry) {
    auto& checks = d.checks;
    bool ok      = true;
    d.reason.clear();
    const auto fail = [&](const std::string& what) {
        checks.push_back("FAIL " + what);
        if (d.reason.empty()) { d.reason = what; }
        ok = false;
    };
    const auto arch = first_architecture(config);
    const auto kind = registry.kind_for_architecture(arch);
    if (!kind) {
        fail("architecture '" + arch + "' is not a known drafter");
    } else if (!d.decl.kind.empty() && d.decl.kind != *kind) {
        fail("architecture " + arch + " is a " + *kind + " drafter, declared " + d.decl.kind);
    } else {
        d.decl.kind = *kind;
        checks.push_back("ok architecture " + arch + " (" + *kind + ")");
    }
    d.supported = kind && registry.supported(*kind, target.engine) && !d.unvalidated &&
                  d.stale_target.empty();
    if (!d.stale_target.empty()) {
        fail(d.stale_target);
    } else if (kind && d.unvalidated) {
        fail(kUnvalidated);
    } else if (kind && !d.supported) {
        fail("the " + (target.engine.empty() ? std::string("target's") : target.engine) +
             " engine runs no " + *kind + " drafter");
    }
    if (kind && *kind == "dflash" && spec::is_dspine_config(config)) {
        // The code bridge makes a DSpine draft no DFlash draft (its layers write a predicted token
        // code into the next row, its last write is redone per candidate): read as one it would
        // draft garbage. The config is checked here; the engine does not run it yet.
        d.supported = false;
        try {
            const auto dspine = spec::parse_dspine_config(config);
            checks.push_back("ok DSpine code bridge (code " + std::to_string(dspine.code_size) +
                             ", rank " + std::to_string(dspine.rank) + ", top-" +
                             std::to_string(dspine.head_topk) + " refinement)");
        } catch (const std::exception& error) { fail(error.what()); }
        fail(kDspineNotRun);
    }
    const auto& scope = text_scope(config);
    const auto vocab  = spec::json_unsigned(config, "vocab_size")
                            ? spec::json_unsigned(config, "vocab_size")
                            : spec::json_unsigned(scope, "vocab_size");
    if (!drafter_fingerprint.empty() && !target.fingerprint.empty()) {
        if (drafter_fingerprint == target.fingerprint) {
            checks.push_back("ok vocabulary fingerprint " + drafter_fingerprint);
        } else {
            fail("vocabulary fingerprint " + drafter_fingerprint + " differs from the target's " +
                 target.fingerprint);
        }
    } else if (vocab != 0) {
        if (vocab == target.geometry.vocab_size) {
            checks.push_back("ok vocab size " + std::to_string(vocab) +
                             " (no tokenizer.json: fingerprint not compared)");
        } else {
            fail("vocab size " + std::to_string(vocab) + " != target " +
                 std::to_string(target.geometry.vocab_size));
        }
    } else if (d.decl.kind != "gemma4_assistant") {
        fail("no vocab_size in config.json");
    }
    const auto expect = [&](const std::string& what, std::uint64_t mine, std::uint64_t theirs) {
        if (mine == theirs) {
            checks.push_back("ok " + what + " " + std::to_string(mine));
        } else {
            fail(what + " " + std::to_string(mine) + " != target " + std::to_string(theirs));
        }
    };
    if (d.decl.kind == "gemma4_assistant") {
        expect("backbone_hidden_size", spec::json_unsigned(config, "backbone_hidden_size"),
               target.geometry.hidden_size);
        const auto window = spec::json_unsigned(scope, "sliding_window");
        if (window != 0 && target.sliding_window != 0) {
            expect("sliding_window", window, target.sliding_window);
        }
    } else if (d.decl.kind == "nemotron_h_mtp") {
        expect("hidden_size", spec::json_unsigned(config, "hidden_size"),
               target.geometry.hidden_size);
        // The head is one attention+MoE block; its depths stay the target's.
        expect("num_hidden_layers", spec::json_unsigned(config, "num_hidden_layers"), 1);
    } else if (d.decl.kind == "dflash" || d.decl.kind == "dflash2") {
        const std::uint64_t layers =
            target.layer_visits != 0 ? target.layer_visits : target.geometry.num_hidden_layers;
        const std::uint64_t places = target.layer_visits != 0 ? layers + 1 : layers;
        expect("hidden_size", spec::json_unsigned(config, "hidden_size"),
               target.geometry.hidden_size);
        // A null num_target_layers (Qwen4's DFlash2 drafter) is unrecorded: the entry's geometry
        // and the taps are checked instead.
        const bool null_layers =
            config.contains("num_target_layers") && config["num_target_layers"].is_null();
        if ((config.contains("num_target_layers") && !null_layers) ||
            (d.decl.gguf.empty() && !d.taps_only && !null_layers)) {
            expect("num_target_layers", spec::json_unsigned(config, "num_target_layers"), layers);
        } else if (d.taps_only) {
            checks.push_back("note num_target_layers unrecorded: the taps alone are checked");
        } else if (d.entry_geometry.num_hidden_layers != 0) {
            // llama.cpp's DFlash GGUF records the taps only: the target has the layers of the
            // model the registry entry publishes the drafter for (the taps are checked below).
            expect("num_target_layers unrecorded (a GGUF drafter, or null): the entry's "
                   "num_hidden_layers",
                   d.entry_geometry.num_hidden_layers, target.geometry.num_hidden_layers);
        } else {
            fail("num_target_layers unrecorded (a GGUF drafter, or null) and no entry geometry to "
                 "check");
        }
        const auto draft = config.value("dflash_config", Json::object());
        const auto taps  = draft.contains("target_layer_ids")
                               ? draft["target_layer_ids"]
                               : config.value("target_layer_ids", Json());
        bool taps_ok = taps.is_array() && !taps.empty();
        for (const auto& tap : taps.is_array() ? taps : Json::array()) {
            taps_ok = taps_ok && tap.is_number_integer() && tap.get<std::int64_t>() >= 0 &&
                      tap.get<std::uint64_t>() < places;
        }
        if (taps_ok) {
            checks.push_back("ok target_layer_ids " + taps.dump());
        } else {
            fail("target_layer_ids " + taps.dump() + " outside the target's " +
                 std::to_string(places) + " layers");
        }
        const auto mask = draft.value("mask_token_id", std::int64_t{-1});
        if (mask < 0 || static_cast<std::uint64_t>(mask) >= target.geometry.vocab_size) {
            fail("mask_token_id " + std::to_string(mask) + " outside the vocabulary");
        }
        const auto block = spec::json_unsigned(config, "block_size")
                               ? spec::json_unsigned(config, "block_size")
                               : spec::json_unsigned(draft, "block_size");
        if (block == 0 || block > 16) {
            fail("block_size " + std::to_string(block) + " outside [1, 16]");
        } else {
            checks.push_back("ok block_size " + std::to_string(block));
        }
        // A scaled rope is resolved at conversion (the block-mask drafters: gpt-oss's YaRN) or
        // refused there (the Gemma 4 drafters).
        if (config.contains("rope_scaling") && !config["rope_scaling"].is_null()) {
            checks.push_back("note rope_scaling " + config["rope_scaling"].value("rope_type",
                                                                                std::string("?")) +
                             ": resolved into the drafter's frequency table at conversion");
        }
    }
    d.compatible = ok && d.supported;
}

std::string NamedDrafter::source() const {
    if (is_local()) { return local.string(); }
    return HubRevision{repo, revision}.id() + (gguf.empty() ? std::string() : ":" + gguf);
}

std::optional<NamedDrafter> parse_named_drafter(const std::string& text) {
    if (text.empty()) { throw std::invalid_argument("--drafter needs a value"); }
    if (ascii_lower(text).ends_with(".ninferno")) { return std::nullopt; }
    NamedDrafter out;
    out.given = text;
    std::error_code ec;
    if (fs::exists(text, ec)) {
        const fs::path path = fs::absolute(text);
        const bool gguf_file =
            fs::is_regular_file(path, ec) && ascii_lower(path.extension().string()) == ".gguf";
        if (!fs::is_directory(path, ec) && !gguf_file) {
            throw std::invalid_argument("--drafter " + text +
                                        ": a drafter checkpoint directory, a "
                                        "GGUF drafter file, a converted DRAFTER.ninferno or a hub "
                                        "id org/name[@revision][:FILE]");
        }
        out.local = path;
        return out;
    }
    return parse_hub_drafter(text);
}

NamedDrafter parse_hub_drafter(const std::string& text) {
    NamedDrafter out;
    out.given        = text;
    std::string spec = text;
    if (const auto colon = spec.rfind(':'); colon != std::string::npos) {
        out.gguf = spec.substr(colon + 1);
        spec.resize(colon);
        if (out.gguf.empty()) {
            throw std::invalid_argument("--drafter " + text + ": an empty GGUF file selector");
        }
    }
    if (!is_repository_spec(spec)) {
        throw std::invalid_argument("--drafter " + text +
                                    " is neither a path nor a hub id "
                                    "org/name[@revision][:FILE]");
    }
    const auto revision = HubRevision::parse(spec);
    out.repo            = revision.repo;
    out.revision        = revision.revision;
    return out;
}

std::string named_drafter_kind(const Json& config, const spec::Registry& registry) {
    return registry.kind_for_architecture(first_architecture(config)).value_or("");
}

std::string named_drafter_refusal(const PlannedDrafter& d, const DrafterTarget& target) {
    if (d.compatible) { return {}; }
    if (!d.stale_target.empty()) { return d.stale_target; }
    std::vector<std::string> failed;
    for (const auto& check : d.checks) {
        if (check.starts_with("FAIL ")) { failed.push_back(check.substr(5)); }
    }
    const auto first = [&](std::initializer_list<const char*> parts) -> std::optional<std::string> {
        for (const auto& f : failed) {
            for (const char* part : parts) {
                if (f.find(part) != std::string::npos) { return f; }
            }
        }
        return std::nullopt;
    };
    if (const auto f = first({"is not a known drafter"})) {
        return "it is not a drafter NInferno knows (" + *f + ")";
    }
    if (first({"vocabulary fingerprint", "vocab size", "no vocab_size", "mask_token_id"})) {
        return "its tokenizer differs from the model's: speculation would never accept";
    }
    if (const auto f = first({"engine runs no", "DSpine", "not validated", "not supported"})) {
        return *f;
    }
    if (const auto f = first({"hidden_size"})) {
        return "it was made for a model of another width (" + *f + ")";
    }
    if (const auto f = first({"num_target_layers", "target_layer_ids", "num_hidden_layers"})) {
        return "it reads layers of another model (" + *f + "; the model has " +
               std::to_string(target.geometry.num_hidden_layers) + ")";
    }
    if (!failed.empty()) { return failed.front(); }
    return d.reason.empty() ? std::string("it does not fit the model") : d.reason;
}

void check_named_drafter_config(const DrafterTarget& target, const Json& config,
                                const std::string& fingerprint, PlannedDrafter& d,
                                const spec::Registry& registry) {
    d.named     = true;
    d.taps_only = true; // no registry entry vouches for its layer count: its taps are checked
    d.decl.kind.clear();
    check_drafter(target, config, fingerprint, d, registry);
    const std::string kind = d.decl.kind;
    if (!kind.empty()) {
        // The name the profiles of its kind draft with (the registry's drafters of that kind).
        d.decl.name = kind == "gemma4_assistant" ? "assistant"
                      : kind == "nemotron_h_mtp" ? "mtp"
                                                 : kind;
        d.decl.component.clear();
        d.decl.recipe.clear();
        const bool qwen = target.engine == "qwen3_5" || target.engine == "qwen4";
        if (qwen && (kind == "dflash" || kind == "dflash2")) {
            // A Qwen target runs its DFlash drafters inside its artifact (a companion, converted
            // in with the target), as the registry's are.
            d.decl.component = kind;
        } else {
            spec::apply_kind_rule(d.decl, registry.kinds());
            // A block-mask DFlash drafter of a model the dense engine runs (gpt-oss's, Muse
            // Glimmer's) is converted as published; a Gemma 4 target's by its kind's recipe.
            if (kind == "dflash" && target.engine == "dense") {
                d.decl.recipe = "dflash_published";
            }
            // A DFlash2 drafter of a dense target (Muse Glimmer 1.5's, #1617) or Inkling 2's: a
            // GGUF file as published (its K-quants kept); a BF16 checkpoint by NInferno's own Q8,
            // its convolution and selector projections BF16.
            if (kind == "dflash2" && (target.engine == "dense" || target.engine == "inkling2")) {
                d.decl.recipe = d.decl.gguf.empty() ? "dflash_q8" : "dflash_published";
            }
        }
        d.checks.push_back(std::string("note named drafter: ") +
                           (d.decl.component.empty()
                                ? "a separate drafter, recipe " +
                                      (d.decl.recipe.empty() ? std::string("?") : d.decl.recipe)
                                : "a component of the target (" + d.decl.component + ")"));
    }
    if (!d.compatible) { d.reason = named_drafter_refusal(d, target); }
}

PlannedDrafter check_named_drafter(const DrafterTarget& target, const NamedDrafter& named,
                                   const FetchOptions& fetch, const spec::Registry& registry) {
    PlannedDrafter d;
    d.named     = true;
    d.decl.repo = named.is_local() ? named.local.string() : named.repo;
    // The commit it was resolved or checked at before (NamedDrafter::commit), else the revision
    // named: a branch or tag that moves is never fetched again under the same key.
    d.decl.revision = !named.commit.empty() ? named.commit : named.revision;
    d.decl.gguf     = named.gguf;
    AttachOptions options;
    options.fetch = fetch;
    Json config;
    std::string fingerprint;
    read_drafter_config(d, options, target.pruned_tokens, config, fingerprint);
    check_named_drafter_config(target, config, fingerprint, d, registry);
    return d;
}

std::string drafter_weights_identity(const std::string& repo, const std::string& revision,
                                     const std::string& gguf, const FetchOptions& fetch) {
    try {
        const auto listing = list_quants(HubRevision{repo, revision}.id(), fetch);
        if (!gguf.empty()) {
            return spec::weights_identity(listed_quant_for(listing.quants, gguf, repo).digests());
        }
        for (const auto& q : listing.quants) {
            if (q.format == "safetensors") { return spec::weights_identity(q.digests()); }
        }
    } catch (const std::exception&) {}
    return {};
}

spec::VocabFingerprint hub_vocab_fingerprint(const std::string& spec, const std::string& quant,
                                             bool gguf, const std::vector<std::string>& base_models,
                                             const FetchOptions& fetch) {
    const auto own_tokenizer = [&](const std::string& at) -> spec::VocabFingerprint {
        auto small    = fetch;
        small.include = {"config.json", "tokenizer.json"};
        small.quant.clear();
        const auto fetched = fetch_model(at, small);
        if (!fs::exists(fetched.snapshot / "tokenizer.json")) { return {}; }
        return spec::vocab_fingerprint_file(fetched.snapshot / "tokenizer.json");
    };
    try {
        if (!gguf) { return own_tokenizer(spec); }
        if (!base_models.empty()) {
            if (auto base = own_tokenizer(base_models.front()); !base.value.empty()) {
                return base;
            }
        }
        auto at  = fetch;
        at.quant = quant;
        const auto rebuilt = gguf_frontend_resources(fetch_gguf_header(spec, at).file);
        if (const auto it = rebuilt.files.find("tokenizer.json"); it != rebuilt.files.end()) {
            return spec::vocab_fingerprint_text(it->second);
        }
    } catch (const std::exception&) {}
    return {};
}

std::string registry_equivalent(const DrafterPlan& plan, const PlannedDrafter& named,
                                const FetchOptions* fetch) {
    if (local_drafter(named) || named.decl.repo.empty()) { return {}; }
    // The commit the named drafter is: the one it was checked at, else the revision named. A
    // declared drafter of the same repository is the same drafter only at its full pinned commit
    // (a short or moving revision is no proof).
    const std::string at = ascii_lower(!named.commit.empty() ? named.commit : named.decl.revision);
    std::string named_weights; // read once, where a declared drafter of its kind needs it
    std::optional<Json> named_config;
    for (const auto& d : plan.drafters) {
        if (d.named || d.decl.repo.empty() || d.decl.kind != named.decl.kind ||
            !spec::split_variant(d.decl.name).second.empty()) {
            continue;
        }
        const std::string pinned = ascii_lower(d.decl.revision);
        if (ascii_lower(d.decl.repo) == ascii_lower(named.decl.repo) && !pinned.empty() &&
            pinned == at && ascii_lower(d.decl.gguf) == ascii_lower(named.decl.gguf)) {
            return d.decl.name;
        }
        if (fetch == nullptr) { continue; }
        const std::string named_at = !named.commit.empty() ? named.commit : named.decl.revision;
        if (named_weights.empty()) {
            named_weights =
                drafter_weights_identity(named.decl.repo, named_at, named.decl.gguf, *fetch);
            if (named_weights.empty()) { return {}; }
        }
        if (drafter_weights_identity(d.decl.repo, d.decl.revision, d.decl.gguf, *fetch) !=
            named_weights) {
            continue;
        }
        // The same weights under another configuration (other taps, block size or mask token)
        // draft otherwise: the same drafter only with the same config.json too. A GGUF file holds
        // its configuration in the bytes compared.
        if (!named.decl.gguf.empty()) { return d.decl.name; }
        try {
            if (!named_config) {
                named_config = fetch_config(HubRevision{named.decl.repo, named_at}.id(), *fetch);
            }
            if (fetch_config(HubRevision{d.decl.repo, d.decl.revision}.id(), *fetch) ==
                *named_config) {
                return d.decl.name;
            }
        } catch (const std::exception&) {}
    }
    return {};
}

void add_named_drafter(DrafterPlan& plan, PlannedDrafter named) {
    named.named        = true;
    const auto source  = HubRevision{named.decl.repo, named.decl.revision}.id();
    plan.named_drafter = source;
    if (!named.compatible) {
        plan.notes.push_back("drafter " + source + " (--drafter) not taken: " + named.reason);
        return;
    }
    // The registry's own drafter (its repository, or byte-identical weights): kept as declared
    // (its pin, its measurements), and required as the named one would be.
    const std::string same =
        !named.same_as.empty() ? named.same_as : registry_equivalent(plan, named);
    if (!same.empty()) {
        for (auto& d : plan.drafters) {
            if (d.decl.name != same) { continue; }
            d.required = true;
            plan.notes.push_back("drafter " + source + " (--drafter) is the registry's " +
                                 d.decl.name + " drafter for this model" +
                                 (ascii_lower(d.decl.repo) == ascii_lower(named.decl.repo)
                                      ? std::string()
                                      : " (byte-identical weights: " + d.decl.repo + ")") +
                                 ": taken as declared, its measurements stand");
            return;
        }
        throw NamedDrafterError("drafter " + source + " (--drafter) was taken for the registry's " +
                                same + " drafter, which this model's plan does not have");
    }
    std::vector<std::string> replaced;
    std::erase_if(plan.drafters, [&](const PlannedDrafter& d) {
        const bool same = d.decl.kind == named.decl.kind ||
                          spec::split_variant(d.decl.name).first == named.decl.name;
        if (same && spec::split_variant(d.decl.name).second.empty()) {
            replaced.push_back(d.decl.name +
                               (d.decl.repo.empty() ? std::string() : " (" + d.decl.repo + ")"));
        }
        return same;
    });
    // Pinned at the commit it was checked at: the weights fetched are the ones checked.
    if (named.decl.revision.empty()) { named.decl.revision = named.commit; }
    named.required   = true;
    std::string said = "drafter " + source + " (--drafter, " + named.decl.kind + ")";
    if (!replaced.empty()) {
        said += " in place of";
        for (std::size_t i = 0; i < replaced.size(); ++i) {
            said += (i == 0 ? " " : ", ") + replaced[i];
        }
    }
    plan.notes.push_back(said + ": its acceptance on this model is not measured");
    plan.drafters.push_back(std::move(named));
}

namespace {

std::optional<std::vector<fs::path>> g_ranking_dirs; // ranking_dirs_for_test

// The directories a ranking is looked for in, in order: the given source tree's (the working
// directory for ninferno-convert), then the one installed beside this binary (<exe
// dir>/../share/ninferno/rankings, as the route tables), then those of the tree it was built from:
// the rankings the registry names ship in tools/spec/rankings.
std::vector<fs::path> ranking_dirs(const fs::path& repository) {
    std::vector<fs::path> out;
    const auto tree = [&](const fs::path& root) {
        if (root.empty()) { return; }
        out.push_back(root / "tools" / "spec" / "rankings");
        out.push_back(root / "tools" / "freq_corpus" / "fixtures" / "ranking");
    };
    tree(repository);
    if (g_ranking_dirs) {
        out.insert(out.end(), g_ranking_dirs->begin(), g_ranking_dirs->end());
        return out;
    }
    if (const auto exe = sys::self_exe(); !exe.empty()) {
        out.push_back(exe.parent_path().parent_path() / "share" / "ninferno" / "rankings");
    }
    tree(fs::path(NINFERNO_SOURCE_DIR));
    return out;
}

} // namespace

std::optional<fs::path> resolve_ranking(const std::string& name, const fs::path& repository) {
    if (name.empty()) { return std::nullopt; }
    // A tree this user cannot read (the build tree of a binary built elsewhere, under /root say, or
    // an unreadable working directory) holds no ranking: exists() with an error code, which is
    // false there, never the throwing form that stopped every start of an ordinary user (#1047).
    for (const auto& dir : ranking_dirs(repository)) {
        std::error_code missing;
        if (fs::exists(dir / name, missing)) { return dir / name; }
    }
    return std::nullopt;
}

std::string ranking_not_found(const std::string& name, const fs::path& repository) {
    std::string dirs;
    for (const auto& dir : ranking_dirs(repository)) {
        dirs += (dirs.empty() ? "" : ", ") + dir.string();
    }
    return "the token ranking " + name + " is not found (looked in " + dirs + ")";
}

void ranking_dirs_for_test(std::optional<std::vector<fs::path>> dirs) {
    g_ranking_dirs = std::move(dirs);
}

std::uint64_t companion_drafter_bytes(std::string_view target_model_type, std::string_view kind,
                                      std::string_view declared_quant,
                                      std::uint64_t published_bytes,
                                      std::uint64_t tables) noexcept {
    const double declared = declared_quant == "q8"      ? 8.5
                            : declared_quant == "q4"    ? 4.25
                            : declared_quant == "nvfp4" ? 4.5
                                                        : 0.0;
    if (declared > 0) {
        const std::uint64_t kept = std::min(tables, published_bytes);
        return kept + static_cast<std::uint64_t>(static_cast<double>(published_bytes - kept) *
                                                 declared / 16.0);
    }
    const bool qwen = target_model_type.starts_with("qwen3_5") || target_model_type.starts_with("qwen3_6");
    if (!qwen || (kind != "dflash" && kind != "dflash2")) { return published_bytes; }
    constexpr double kQ8 = 8.5 / 16.0;            // q8_g32_fp16 against BF16
    const double kept    = kind == "dflash2" ? 0.101 : 0.0; // stays BF16 (see the header)
    const double bytes   = static_cast<double>(published_bytes);
    return static_cast<std::uint64_t>(bytes * kept + bytes * (1.0 - kept) * kQ8);
}

std::uint64_t dflash2_codebook_bytes(const nlohmann::json& config) {
    const auto fields = config.find("dflash_config");
    if (fields == config.end() || !fields->is_object()) { return 0; }
    const auto count = [](const nlohmann::json& object, const char* key) {
        const auto it = object.find(key);
        return it != object.end() && it->is_number_unsigned() ? it->get<std::uint64_t>() : 0;
    };
    return 2 * count(config, "vocab_size") * count(*fields, "selector_rank") * 2;
}

std::string ranking_label(const std::string& name, const fs::path& path) {
    return name + " sha256:" + ninferno::sha256_hex(read_file(path, "ranking"));
}

std::vector<std::pair<std::string, fs::path>> fetch_companions(DrafterPlan& plan,
                                                               const AttachOptions& options) {
    place_named_drafter(plan, options);
    std::vector<std::pair<std::string, fs::path>> out;
    for (auto& d : plan.drafters) {
        if (d.decl.kind == "mtp" || d.decl.component.empty() || !d.supported) { continue; }
        if (skip_download(d, options)) { continue; }
        bool fetching = true;
        try {
            check_remote(plan.target, d, options);
            if (!d.compatible) {
                d.status = "incompatible: " + d.reason;
                log_line(options.log, "drafter " + d.decl.repo + " rejected: " + d.reason);
                continue;
            }
            // The drafter's own fetch: its GGUF file where the registry names one. A dflash GGUF
            // is an auxiliary file to a plain fetch (#100), so without the file named the
            // snapshot held "no model" (#418).
            log_line(options.log, "companion drafter " + d.decl.repo + " -> component " +
                                      d.decl.component);
            const auto fetched = fetch_drafter(d, options);
            fetching           = false;
            d.commit           = fetched.commit;
            d.status           = "fetched";
            // A GGUF drafter is its file: its snapshot directory holds no model to a directory
            // read (gguf_model_files skips the dflash GGUF there, and the config came out
            // empty). A separate drafter converts from fetched.model the same way.
            out.emplace_back(d.decl.component, companion_source(d, fetched));
        } catch (const std::exception& error) {
            d.status       = std::string("failed: ") + error.what();
            d.fetch_failed = fetching;
            d.fetch_transport =
                fetching && dynamic_cast<const HubTransportError*>(&error) != nullptr;
            log_line(options.log, "  " + d.status);
        }
    }
    return out;
}

void carry_failures(DrafterPlan& plan, const std::vector<PlannedDrafter>& failed) {
    for (auto& d : plan.drafters) {
        const auto it = std::find_if(failed.begin(), failed.end(), [&](const PlannedDrafter& f) {
            return f.decl.name == d.decl.name;
        });
        if (it != failed.end() && d.status.empty()) {
            d.status          = it->status;
            d.fetch_failed    = it->fetch_failed;
            d.fetch_transport = it->fetch_transport;
        }
    }
}

namespace {

// The check a drafter converted with its full output head keeps: its ranking was not found.
constexpr const char* kRankingNote = "note ranking ";

// That check of a manifest's drafter; "" for one that has its short head, or never asked for one.
std::string ranking_note(const Json& entry) {
    for (const auto& check : entry.value("checks", Json::array())) {
        if (check.is_string() && check.get_ref<const std::string&>().starts_with(kRankingNote)) {
            return check.get<std::string>();
        }
    }
    return {};
}

// The ranking such a drafter lacks; "" for any other.
std::string missing_ranking(const Json& entry) {
    return ranking_note(entry).empty() ? std::string() : entry.value("ranking", std::string());
}

// Whether a manifest entry's drafter is attached: built into the target, or a file of its own.
bool attached_status(const std::string& status) {
    return status == "embedded" || status == "converted" || status == "cached" ||
           status == "attached";
}

void keep_earlier_drafters(DrafterPlan& plan, const fs::path& target_artifact,
                           const AttachOptions& options);

// The id of the file the refresh refused for drafter `name` of the target's manifest, "" where
// none was refused (or there is no manifest to say).
// The artifact id a drafter's conversion report records, "" without a readable report.
std::string reported_id(const fs::path& artifact) {
    std::ifstream in(artifact.string() + ".conversion.json");
    if (!in) { return {}; }
    try {
        return Json::parse(in).value("artifact_id", std::string());
    } catch (const std::exception&) { return {}; }
}

// The id of the artifact itself, "" where any of its files cannot be read (truncated, replaced by
// another file, a part missing): every part is opened, which checks its header and its length
// against the directory.
std::string readable_id(const fs::path& artifact) {
    try {
        const artifact::Reader reader(artifact);
        // An empty read: Reader opens (and checks) the part before reading nothing from it.
        for (std::size_t part = 1; part < reader.directory().files.size(); ++part) {
            (void)reader.read_direct(part, 0, {});
        }
        const auto& id = reader.artifact_id();
        return hex_encode(id.data(), id.size());
    } catch (const std::exception&) { return {}; }
}

std::string refused_id(const fs::path& target_artifact, const std::string& name) {
    try {
        const auto path = spec::manifest_path(target_artifact);
        if (!fs::exists(path)) { return {}; }
        const auto manifest = Json::parse(read_file(path));
        for (const auto& d : manifest.at("drafters")) {
            if (d.value("name", std::string()) == name) {
                return d.value("refused_artifact_id", std::string());
            }
        }
    } catch (const std::exception&) {}
    return {};
}

} // namespace

HubRevision built_from(const artifact::Json& provenance, const std::string& component) {
    const auto text = [&]() -> std::string {
        const auto sources = provenance.find("sources");
        if (sources == provenance.end() || !sources->is_object()) { return {}; }
        const auto source = sources->find(component);
        if (source == sources->end() || !source->is_object()) { return {}; }
        const auto path = source->find("path");
        return path != source->end() && path->is_string() ? path->get<std::string>()
                                                          : std::string();
    }();
    // <hub>/models--org--name/snapshots/<commit>[/file]
    std::string directory, snapshots;
    for (const fs::path& part : fs::path(text)) {
        const std::string name = part.string();
        if (snapshots == "snapshots" && !hub_repo_of_directory(directory).empty()) {
            return {hub_repo_of_directory(directory), name};
        }
        directory = std::exchange(snapshots, name);
    }
    return {};
}

DrafterPlan attach_drafters(DrafterPlan plan, const fs::path& target_artifact,
                            const AttachOptions& options) {
    place_named_drafter(plan, options);
    const auto components = artifact_components(target_artifact);
    // A given drafter the model declares nowhere (no bundle, no registry entry yet, e.g. the
    // NemotronH MTP sidecar converted by hand): attached under its given name, its kind read from
    // its own architecture and checked against the target like a declared one (check_drafter
    // below decides whether the target's engine runs it). A target converted wrong (stale_target)
    // takes none of them either.
    const auto& stale = plan.stale_target;
    for (const auto& given : options.drafter_artifacts) {
        const auto& name    = given.first;
        const bool declared = std::any_of(
            plan.drafters.begin(), plan.drafters.end(),
            [&](const PlannedDrafter& d) { return d.decl.name == name; });
        if (declared) { continue; }
        PlannedDrafter d;
        d.decl.name    = name;
        d.supported    = stale.empty();
        d.stale_target = stale;
        d.reason       = stale;
        plan.notes.push_back("drafter " + name +
                             " is given (--drafter-artifact), not declared by the model");
        plan.drafters.push_back(std::move(d));
    }
    for (auto& d : plan.drafters) {
        if (d.decl.kind == "mtp") {
            if (d.compatible) {
                d.status = components.contains("mtp")
                               ? "embedded"
                               : "absent from the artifact (convert it with --components text,mtp)";
            } else {
                d.status = "unsupported: " + d.reason;
            }
            continue;
        }
        if (!d.supported && !(d.unvalidated && options.drafter_artifacts.contains(d.decl.name))) {
            d.status = "unsupported: " + d.reason;
            continue;
        }
        if (!d.decl.component.empty()) {
            if (components.contains(d.decl.component)) {
                if (d.status.empty() || d.status == "fetched") {
                    // The converter pinned the component's hidden size, vocabulary and target
                    // layer count to the target's when it built it in (and dropped those keys);
                    // what the stored config still says is checked here.
                    d.checks.clear();
                    const artifact::Reader reader(target_artifact);
                    auto config = reader.directory().components.at(d.decl.component).config;
                    for (const auto& [key, value] :
                         {std::pair{"hidden_size", plan.target.geometry.hidden_size},
                          std::pair{"vocab_size", plan.target.geometry.vocab_size},
                          std::pair{"num_target_layers", plan.target.geometry.num_hidden_layers}}) {
                        if (!config.contains(key)) { config[key] = value; }
                    }
                    if (!config.contains("block_size")) { config["block_size"] = 16; }
                    check_drafter(plan.target, config, "", d);
                    d.checks.push_back("note component " + d.decl.component +
                                       " built into the artifact (geometry pinned at conversion)");
                    d.status = d.compatible ? "embedded" : "incompatible: " + d.reason;
                    // The component is the drafter it was converted from, whatever the registry
                    // names now: its measurements are looked up by that name.
                    const HubRevision built =
                        built_from(reader.directory().provenance, d.decl.component);
                    const HubRevision declared{d.decl.repo, d.decl.revision};
                    if (d.compatible && !built.empty() && !built.same_as(declared)) {
                        const std::string why =
                            "the artifact was converted with " + built.id() + ", " + declared.id() +
                            " is taken when the model is converted again (a start with --drafter " +
                            declared.id() + " does it)";
                        if (d.required) {
                            d.status = "not in the artifact: " + why;
                        } else {
                            d.decl.repo     = built.repo;
                            d.decl.revision = built.revision;
                            log_line(options.log, "drafter " + d.decl.name + ": " + why);
                        }
                    }
                }
            } else if (d.status.empty()) {
                d.status = "not in the artifact: convert the target with --components text,mtp," +
                           d.decl.component + " (ninferno-convert --fetch does)";
            }
            continue;
        }
        bool fetching = false;
        try {
            const auto local = options.drafter_artifacts.find(d.decl.name);
            if (local != options.drafter_artifacts.end()) {
                d.checks.clear();
                d.taps_only = true; // given: no entry vouches for its layer count
                if (d.unvalidated) {
                    d.unvalidated = false; // given: the user runs it
                    d.checks.push_back(
                        "note given for a model the dense engine was not validated on");
                }
                const auto fp =
                    spec::artifact_vocab_fingerprint(local->second, plan.target.pruned_tokens);
                check_drafter(plan.target, artifact_config(local->second), fp ? fp->value : "", d);
                if (!d.compatible) {
                    d.status = "incompatible: " + d.reason;
                    continue;
                }
                d.artifact    = fs::absolute(local->second).string();
                d.artifact_id = spec::artifact_id_hex(local->second);
                d.status      = "attached";
                log_line(options.log, "drafter " + d.decl.name + ": " + d.artifact + " (given)");
                continue;
            }
            // Under --drafter-quant every variant would be that one file: only the drafter itself.
            if (!options.conversion.drafter_quant.empty() && d.decl.name.find('.') != std::string::npos) {
                d.status = "skipped: --drafter-quant " + options.conversion.drafter_quant +
                           " names the drafter's one quantization";
                continue;
            }
            if (d.decl.repo.empty()) {
                d.status = "failed: no repository declared";
                continue;
            }
            if (skip_download(d, options)) { continue; }
            fetching = true;
            check_remote(plan.target, d, options);
            if (!d.compatible) {
                d.status = "incompatible: " + d.reason;
                log_line(options.log, "drafter " + d.decl.repo + " rejected: " + d.reason);
                continue;
            }
            log_line(options.log, "drafter " + d.decl.name + ": " + d.decl.repo +
                                      (d.decl.revision.empty() ? "" : "@" + d.decl.revision.substr(0, 12)));
            const auto fetched    = fetch_drafter(d, options);
            fetching           = false;
            d.commit           = fetched.commit;
            const auto local_path = local_drafter(d);
            const auto dir        = local_path ? local_drafter_home(*local_path, options.fetch)
                                               : conversion_home(fetched);
            fs::create_directories(dir);
            ConvertOptions convert_options;
            convert_options.model         = fetched.model;
            convert_options.recipe        = d.decl.recipe;
            convert_options.drafter_quant       = options.conversion.drafter_quant.empty()
                                                      ? d.decl.quant
                                                      : options.conversion.drafter_quant;
            convert_options.drafter_quant_declared = options.conversion.drafter_quant.empty();
            convert_options.threads             = options.conversion.threads;
            convert_options.max_file_bytes      = options.conversion.max_file_bytes;
            convert_options.round_tiny_scales   = options.conversion.round_tiny_scales;
            convert_options.maintainer_quantize = options.conversion.maintainer_quantize;
            convert_options.log                 = options.log;
            std::uint64_t shortlist{};
            if (d.decl.proposal_rows) {
                if (const auto ranking = resolve_ranking(d.decl.ranking, options.repository)) {
                    convert_options.proposal      = true;
                    convert_options.proposal_rows = d.decl.proposal_rows;
                    convert_options.ranking       = *ranking;
                    // By name and content, not by where it lay: the drafter's bytes are the same
                    // on every machine that converts it.
                    convert_options.ranking_label = ranking_label(d.decl.ranking, *ranking);
                    shortlist                     = d.decl.proposal_rows;
                    d.checks.push_back("ok ranking " + convert_options.ranking_label + " from " +
                                       ranking->string());
                } else {
                    d.checks.push_back(kRankingNote + d.decl.ranking +
                                       " not found (tools/spec/rankings, share/ninferno/rankings): "
                                       "full drafter head");
                    log_line(options.log,
                             "warning: " + ranking_not_found(d.decl.ranking, options.repository) +
                                 ": drafter " + d.decl.name +
                                 " keeps its full output head, which lengthens every round. Put "
                                 "the release's rankings into one of these directories and start "
                                 "again");
                }
            }
            // Frontend files the drafter checkpoint lacks come from the target.
            std::vector<std::string> missing;
            for (const char* role : {"tokenizer.json", "tokenizer_config.json",
                                     "chat_template.jinja", "generation_config.json"}) {
                if (!fs::exists(fetched.snapshot / role)) { missing.emplace_back(role); }
            }
            if (!missing.empty()) {
                for (auto& [role, path] :
                     target_resources(target_artifact, dir / "target-resources")) {
                    if (std::find(missing.begin(), missing.end(), role) != missing.end()) {
                        convert_options.resources.emplace_back(role, path);
                    }
                }
            }
            // A GGUF-only drafter by its file (its repository holds other models too).
            const std::string stem = local_path            ? local_path->stem().string()
                                     : d.decl.gguf.empty() ? repo_name(d.decl.repo)
                                                           : fetched.model.stem().string();
            // Content options the name does not carry give the drafter a directory of its own.
            const auto variant = drafter_options_key(convert_options);
            const auto home    = variant.empty() ? dir : dir / ("options-" + variant);
            fs::create_directories(home);
            // Named by what it holds: --drafter-quant replaces the declared quantization.
            convert_options.out =
                home / (stem + spec::drafter_file_tail(d.decl.recipe, convert_options.drafter_quant,
                                                       shortlist));
            // A file the refresh refused (refresh_changed_drafters: another drafter written at this
            // path) is no cache: converted again from the checkpoint just fetched.
            // A cache is the file its report describes: readable, with the id the report records.
            // One damaged or replaced since (unreadable, or another id) is converted again from
            // the checkpoint, which is still here.
            const std::string file_id =
                fs::exists(convert_options.out) ? readable_id(convert_options.out) : std::string();
            const std::string refused_file = refused_id(target_artifact, d.decl.name);
            const bool refused             = !refused_file.empty() && refused_file == file_id;
            const bool damaged             = fs::exists(convert_options.out) &&
                                 fs::exists(convert_options.out.string() + ".conversion.json") &&
                                 (file_id.empty() || file_id != reported_id(convert_options.out));
            // What it was converted with, as it recorded it: a drafter made with another template
            // or flags is converted again; one with no record (converted before) is kept.
            const std::string identity = drafter_content_identity(convert_options);
            bool recorded_other        = false;
            if (std::ifstream recorded(convert_options.out.string() + ".options"); recorded) {
                const std::string text((std::istreambuf_iterator<char>(recorded)),
                                       std::istreambuf_iterator<char>());
                recorded_other = text != identity;
            }
            if (!refused && !damaged && !recorded_other && !file_id.empty() &&
                fs::exists(convert_options.out.string() + ".conversion.json")) {
                d.status = "cached";
            } else {
                if (recorded_other) {
                    log_line(options.log, "  " + convert_options.out.string() +
                                              " was converted with other options: converted again");
                }
                if (refused) {
                    log_line(options.log, "  " + convert_options.out.string() +
                                              " failed the drafter checks: converted again");
                } else if (damaged) {
                    log_line(options.log, "  " + convert_options.out.string() +
                                              " is not the file its report describes: converted "
                                              "again");
                }
                // A conversion that stopped half way left the output in place without its report
                // (convert() renames it in first): removed, or every start would fail on it.
                if (fs::exists(convert_options.out)) { remove_artifact(convert_options.out); }
                d.conversion_output = fs::absolute(convert_options.out).string();
                const auto result   = convert(convert_options);
                d.conversion_output.clear();
                log_line(options.log, "  wrote " + convert_options.out.string() + " in " +
                                          std::to_string(result.seconds).substr(0, 5) + " s");
                d.status = "converted";
                try {
                    write_file_atomic(convert_options.out.string() + ".options", identity);
                } catch (const std::exception&) {} // a record only; none keeps the drafter
            }
            d.artifact    = fs::absolute(convert_options.out).string(); // as a local drafter's
            d.artifact_id = spec::artifact_id_hex(convert_options.out);
            if (const auto fp = spec::artifact_vocab_fingerprint(convert_options.out,
                                                                 plan.target.pruned_tokens);
                fp && !plan.target.fingerprint.empty()) {
                if (fp->value != plan.target.fingerprint) {
                    d.compatible = false;
                    d.reason     = "the converted drafter's vocabulary " + fp->value +
                               " differs from the target's " + plan.target.fingerprint;
                    d.status = "incompatible: " + d.reason;
                } else {
                    d.checks.push_back("ok converted drafter's vocabulary fingerprint " + fp->value);
                }
            }
        } catch (const std::exception& error) {
            d.status       = std::string("failed: ") + error.what();
            d.fetch_failed = fetching;
            d.fetch_transport =
                fetching && dynamic_cast<const HubTransportError*>(&error) != nullptr;
            log_line(options.log, "  " + d.status);
        }
    }
    keep_earlier_drafters(plan, target_artifact, options);
    // A failed drafter is listed as failed: the profiles that require it are passed over for the
    // others (spec::select_published), and drafters_incomplete() has the next run try again.
    auto manifest = plan.to_json();
    manifest["target"]["artifact"]    = fs::absolute(target_artifact).string();
    manifest["target"]["artifact_id"] = spec::artifact_id_hex(target_artifact);
    // The registry the drafters were planned from: another one (an update that names a new
    // drafter) has drafters_incomplete() plan them again.
    manifest["registry_sha256"] = spec::Registry::builtin().source_sha256();
    const auto path = spec::manifest_path(target_artifact);
    // A drafter the user gave on an earlier start (--drafter-artifact, "attached") is kept unless
    // this start gives that name again: a plan made again (another drafter's retry, a registry
    // update) is made without the flag and would drop it, or put the registry's drafter of that
    // name in its place.
    // "drafting": an earlier start attached a drafter of this artifact. Kept through a plan that
    // fails (a refresh's download or conversion), so a later default start retries it (#1622:
    // a GGUF is otherwise not drafted by default once its manifest holds no attached drafter).
    const auto drafting_status = [](const Json& d) {
        return attached_status(d.value("status", std::string()));
    };
    bool drafting =
        std::any_of(manifest["drafters"].begin(), manifest["drafters"].end(), drafting_status);
    try {
        if (fs::exists(path)) {
            const auto before   = Json::parse(read_file(path));
            const auto old_list = before.value("drafters", Json::array());
            drafting            = drafting || before.value("drafting", false) ||
                       std::any_of(old_list.begin(), old_list.end(), drafting_status);
            auto& drafters = manifest["drafters"];
            for (const auto& old : before.value("drafters", Json::array())) {
                const auto name = old.value("name", std::string());
                if (old.value("status", std::string()) != "attached" || name.empty() ||
                    options.drafter_artifacts.contains(name)) {
                    continue;
                }
                const auto same =
                    std::find_if(drafters.begin(), drafters.end(), [&](const Json& d) {
                        return d.value("name", std::string()) == name;
                    });
                if (same == drafters.end()) {
                    drafters.push_back(old);
                } else {
                    *same = old;
                }
            }
        }
    } catch (const std::exception&) {} // an unreadable earlier manifest holds nothing to keep
    if (drafting) { manifest["drafting"] = true; }
    write_file_atomic(path, manifest.dump(1) + '\n');
    log_line(options.log, "speculation manifest " + path.string());
    return plan;
}

namespace {

// Whether a manifest's drafter was attached from a file (not a component of the target) and that
// file was written again since (another conversion of it, a newer revision): it no longer matches
// the id the manifest recorded, so the start would serve plain on every run ("changed since
// attach"). `gone` counts a missing or unreadable file too.
bool changed_since_attach(const Json& d, bool gone) {
    const auto artifact = d.value("artifact", std::string());
    if (!attached_status(d.value("status", std::string())) || artifact.empty()) { return false; }
    std::error_code error;
    if (!fs::is_regular_file(artifact, error)) { return gone; }
    try {
        return spec::artifact_id_hex(artifact) != d.value("artifact_id", std::string());
    } catch (const std::exception&) { return gone; }
}

// The drafter of a manifest's `entry` as an attach to `plan`'s target checks its converted file
// `drafter` (check_drafter: architecture, kind, engine, vocabulary, the geometry it taps). The
// registry's view of it (its entry geometry: a converted GGUF DFlash drafter's config holds no
// num_target_layers) is the plan's; one the plan does not name, one the user gave, and a
// `bundle`'s, which is its declaration's and never the registry's (whose stale-target refusal the
// bundle's plan bypassed), are checked by their taps alone, as their attach was.
PlannedDrafter check_attached(const DrafterPlan& plan, const Json& entry, const fs::path& drafter,
                              bool bundle) {
    const auto name     = entry.value("name", std::string());
    const auto planned  = std::find_if(plan.drafters.begin(), plan.drafters.end(),
                                       [&](const PlannedDrafter& p) { return p.decl.name == name; });
    const bool declared = planned != plan.drafters.end() && !bundle;
    PlannedDrafter d    = declared ? *planned : PlannedDrafter();
    d.decl              = spec::parse_drafter(entry);
    d.checks.clear();
    // How the file was converted is no check of it: kept, or no later start would mend it.
    if (auto note = ranking_note(entry); !note.empty()) { d.checks.push_back(std::move(note)); }
    if (!declared || entry.value("status", std::string()) == "attached") {
        d.taps_only   = true;
        d.unvalidated = false; // attached once: the engine runs it
    }
    const auto fp = spec::artifact_vocab_fingerprint(drafter, plan.target.pruned_tokens);
    check_drafter(plan.target, artifact_config(drafter), fp ? fp->value : "", d);
    return d;
}

// A drafter that could not be had (no hub and no checkpoint in the cache, downloads off, a
// conversion that failed, one that does not fit) leaves its place to the one an earlier start
// attached under its name, where that one's file is still there and passes the checks. The very
// drafter planned is simply attached: most updates of the registry change nothing of it. Another
// one serves until the one planned can be had (PlannedDrafter::waiting); it never stands in for a
// drafter the user named, but as another conversion of the same checkpoint.
void keep_earlier_drafters(DrafterPlan& plan, const fs::path& target_artifact,
                           const AttachOptions& options) {
    Json manifest, before;
    try {
        manifest = Json::parse(read_file(spec::manifest_path(target_artifact)));
        for (const auto& d : manifest.at("drafters")) {
            before.push_back(spec::served_drafter(manifest, d));
        }
    } catch (const std::exception&) { return; } // no earlier start to take one from
    for (auto& d : plan.drafters) {
        // Not a component of the target, an optional variant, or a file given in this start.
        if (!d.decl.component.empty() || !spec::split_variant(d.decl.name).second.empty() ||
            options.drafter_artifacts.contains(d.decl.name) ||
            !(d.status.starts_with("failed") || d.status.starts_with("incompatible") ||
              d.status == kSkippedDownload)) {
            continue;
        }
        const auto old = std::find_if(before.begin(), before.end(), [&](const Json& entry) {
            return entry.value("name", std::string()) == d.decl.name;
        });
        if (old == before.end() || !attached_status(old->value("status", std::string())) ||
            changed_since_attach(*old, true)) {
            continue;
        }
        const auto file = old->value("artifact", std::string());
        PlannedDrafter kept;
        try {
            kept = check_attached(plan, *old, file, plan.matched_by == "declaration");
        } catch (const std::exception&) { continue; } // a file the checks cannot read
        const bool by_name = d.named || d.required;
        if (!kept.compatible ||
            (by_name && (kept.decl.repo != d.decl.repo || kept.decl.revision != d.decl.revision))) {
            continue;
        }
        // The quantization a --drafter-quant asks for is not the one declared.
        auto asked = d.decl;
        if (!options.conversion.drafter_quant.empty()) {
            asked.quant = options.conversion.drafter_quant;
        }
        // The very one planned serves with nothing to wait for, unless its ranking is found now and
        // was not when it was converted: the one planned would have its short head.
        if (!spec::same_conversion(kept.decl, asked) ||
            resolve_ranking(missing_ranking(*old), options.repository)) {
            kept.waiting           = std::move(asked);
            kept.waiting_status    = d.status;
            kept.fetch_failed      = d.fetch_failed;
            kept.conversion_output = d.conversion_output;
        }
        kept.status      = "cached";
        kept.artifact    = file;
        kept.artifact_id = old->value("artifact_id", std::string());
        kept.commit      = old->value("commit", std::string());
        log_line(options.log,
                 "drafter " + d.decl.name + ": " + file + " (attached by an earlier start)");
        d = std::move(kept);
    }
}

} // namespace

std::vector<std::string> given_drafters_changed(const fs::path& target_artifact) {
    std::vector<std::string> out;
    const auto path = spec::manifest_path(target_artifact);
    if (!fs::exists(path)) { return out; }
    try {
        const auto manifest = Json::parse(read_file(path));
        for (const auto& d : manifest.at("drafters")) {
            if (d.value("status", std::string()) == "attached" && changed_since_attach(d, true)) {
                out.push_back(d.value("name", std::string()));
            }
        }
    } catch (const std::exception&) {}
    return out;
}

namespace {

std::vector<OptionPart> drafter_flag_parts(const ConvertOptions& options) {
    std::vector<OptionPart> parts;
    if (options.round_tiny_scales) { parts.push_back({"--round-tiny-scales", "", ""}); }
    if (options.maintainer_quantize) { parts.push_back({"--maintainer-quantize", "", ""}); }
    if (options.max_file_bytes != ConvertOptions{}.max_file_bytes) {
        const auto value = std::to_string(options.max_file_bytes);
        parts.push_back({"--max-file-bytes", value, value});
    }
    return parts;
}

} // namespace

std::string drafter_options_key(const ConvertOptions& options, std::string* described) {
    return options_key(drafter_flag_parts(options), described);
}

std::string drafter_content_identity(const ConvertOptions& options) {
    auto parts     = drafter_flag_parts(options);
    auto resources = options.resources;
    std::sort(resources.begin(), resources.end());
    for (const auto& [role, path] : resources) {
        // A drafter never reads the chat template: a target with another one (a default target and
        // a custom-template target share the drafter) is the same drafter.
        if (role == "chat_template.jinja") { continue; }
        parts.push_back({"--resource " + role, content_identity(path), path.filename().string()});
    }
    std::string text;
    for (const auto& part : parts) { text += part.name + "=" + part.value + '\n'; }
    return text;
}

std::vector<std::string> refresh_changed_drafters(const fs::path& target_artifact,
                                                  const DrafterCheck& check) {
    std::vector<std::string> refreshed;
    const auto path = spec::manifest_path(target_artifact);
    if (!fs::exists(path)) { return refreshed; }
    try {
        auto manifest = Json::parse(read_file(path));
        // The checks an attach runs (check_attached), against the target described and planned for
        // once, only when a drafter changed.
        std::optional<DrafterPlan> plan;
        const bool bundle = manifest.value("matched_by", std::string()) == "declaration";
        const DrafterCheck attach_checks = [&](const Json& entry, const fs::path& drafter) {
            if (!plan) {
                const auto target = manifest.value("target", Json::object());
                auto described    = describe_artifact(target_artifact, target.value("repo", ""));
                if (described.lineage.empty() && target.contains("lineage")) {
                    described.lineage = target.at("lineage").get<std::vector<std::string>>();
                }
                plan = plan_drafters(std::move(described));
            }
            return check_attached(*plan, entry, drafter, bundle).compatible;
        };
        const DrafterCheck& compatible = check ? check : attach_checks;
        bool refused_any               = false;
        for (auto& d : manifest.at("drafters")) {
            if (!changed_since_attach(d, false)) { continue; }
            // As attach_drafters takes a cached drafter: the file and its conversion report at
            // the path that names the drafter's commit, recipe, quantization and shortlist. A file
            // the user gave (--drafter-artifact, "attached") is theirs: taken as it is now.
            const auto artifact = d.at("artifact").get<std::string>();
            const bool given    = d.value("status", std::string()) == "attached";
            if (!given && !fs::exists(artifact + ".conversion.json")) { continue; }
            // A file the checks refuse, or cannot read, is left as it is: the start serves without
            // it ("changed since attach") and the next one looks at the file again, so a later
            // replacement that passes is taken.
            // The refused file's id is kept on the entry (refused_artifact_id), so an attach does
            // not take that file for a cache of the drafter (attach_drafters converts it again).
            // A file whose id cannot be read is left to an attach (it is no cache either).
            std::string id;
            try {
                id = spec::artifact_id_hex(artifact);
            } catch (const std::exception&) { continue; }
            // Checks that refuse the file or cannot run on it (no text component, a malformed
            // config) refuse it alike.
            bool passes = false;
            try {
                passes = compatible(d, artifact);
            } catch (const std::exception&) { passes = false; }
            if (!passes) {
                if (d.value("refused_artifact_id", std::string()) != id) {
                    d["refused_artifact_id"] = id;
                    refused_any              = true;
                }
                continue;
            }
            // Its status (converted, cached, attached) is kept: only the file changed.
            d["artifact_id"] = id;
            d.erase("refused_artifact_id");
            refreshed.push_back(d.value("name", std::string()));
        }
        if (!refreshed.empty() || refused_any) { write_file_atomic(path, manifest.dump(1) + '\n'); }
    } catch (const std::exception&) {} // an unreadable manifest: drafters_incomplete() plans again
    return refreshed;
}

ManifestState read_manifest_state(const fs::path& artifact) {
    ManifestState state;
    const auto path = spec::manifest_path(artifact);
    if (!fs::exists(path)) { return state; }
    state.exists = true;
    try {
        const auto manifest    = Json::parse(read_file(path));
        state.bundle_planned   = manifest.value("matched_by", std::string()) == "declaration";
        state.attached         = manifest.value("drafting", false);
        state.registry_current = manifest.value("registry_sha256", std::string()) ==
                                 spec::Registry::builtin().source_sha256();
        const auto target = manifest.value("target", Json::object());
        state.gguf_source = target.value("gguf_source", false);
        for (const auto& base : target.value("lineage", Json::array())) {
            if (base.is_string()) { state.lineage.push_back(base.get<std::string>()); }
        }
        for (const auto& entry : manifest.at("drafters")) {
            const auto d      = spec::served_drafter(manifest, entry);
            const auto status = d.value("status", std::string());
            state.attached    = state.attached || attached_status(status);
            // Planned by a build for other GPUs, whose registry gives it another quantization.
            const auto* declared = spec::declared_drafter(manifest, d);
            if (declared != nullptr &&
                d.value("waiting", d).value("quant", std::string()) != declared->quant) {
                state.registry_current = false;
            }
            // Planned by a start that did not find the drafter's ranking, which this one finds.
            if (const auto ranking = missing_ranking(d);
                resolve_ranking(ranking, fs::current_path())) {
                state.registry_current = false;
            }
            // A file the user gave (--drafter-artifact) is not planned again: a plan made without
            // that flag would drop the entry, which the refresh takes back once its file passes.
            if (status != "attached" && changed_since_attach(d, true)) { state.changed = true; }
            // A variant ("<name>.<variant>") is optional; a drafter itself is retried, whatever
            // quantization its kind gives it.
            if (d.value("name", std::string()).find('.') != std::string::npos) { continue; }
            // A bundle's drafter whose file changed and was refused by the refresh is lost like a
            // failed one: only the checkpoint's declaration plans it again.
            if (status != "attached" && state.bundle_planned && changed_since_attach(d, true)) {
                state.bundle_failed = true;
            }
            // The drafter an earlier one serves in place of is tried again as if it had none.
            const auto waiting = d.value("waiting", Json::object()).value("status", std::string());
            if (status.starts_with("failed")) {
                state.failed        = true;
                state.bundle_failed = state.bundle_planned;
            }
            if (waiting.starts_with("failed")) { state.failed = true; }
            // Refused for its vocabulary by a build that did not know the target's pruned tokens.
            if (status.starts_with("incompatible") && !target.contains("pruned_tokens")) {
                state.registry_current = false;
            }
            if (status.starts_with("not in the artifact")) { state.missing_companion = true; }
            if (status == kSkippedDownload || waiting == kSkippedDownload) {
                state.download_skipped = true;
            }
        }
        state.parsed = true;
    } catch (const std::exception&) {}
    return state;
}

std::vector<std::string> full_head_warnings(const fs::path& target_artifact,
                                            const fs::path& repository) {
    std::vector<std::string> out;
    try {
        const auto path = spec::manifest_path(target_artifact);
        if (!fs::exists(path)) { return out; }
        const auto manifest = Json::parse(read_file(path));
        for (const auto& entry : manifest.at("drafters")) {
            const auto ranking = missing_ranking(entry);
            if (ranking.empty() || resolve_ranking(ranking, repository)) { continue; }
            out.push_back("warning: drafter " + entry.value("name", std::string()) +
                          " reads its full output head, which lengthens every round: " +
                          ranking_not_found(ranking, repository) +
                          ", as when it was converted. A start that finds it converts the drafter "
                          "again");
        }
    } catch (const std::exception&) {} // an unreadable manifest is planned again
    return out;
}

bool drafters_incomplete(const ManifestState& state) {
    return !state.parsed || !state.registry_current || state.changed || state.failed ||
           (!state.gguf_source && state.missing_companion);
}

bool drafters_incomplete(const fs::path& target_artifact) {
    return drafters_incomplete(read_manifest_state(target_artifact));
}

DrafterTarget reused_target(DrafterTarget described, const ManifestState& manifest) {
    described.gguf_source = described.gguf_source || manifest.gguf_source;
    for (const auto& base : manifest.lineage) {
        if (std::find(described.lineage.begin(), described.lineage.end(), base) ==
            described.lineage.end()) {
            described.lineage.push_back(base);
        }
    }
    return described;
}

} // namespace ninferno::convert
