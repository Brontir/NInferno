#include "spec/registry.h"

#include "core/ascii.h"
#include "core/file_io.h"
#include "core/sha256.h"

#include "spec/embedded_data.h"
#include "spec/engine_support.h"
#include "spec/json_fields.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <tuple>

namespace ninferno::spec {
namespace {

using Json = nlohmann::json;

std::vector<std::string> strings(const Json& doc, const char* key) {
    const auto it = doc.find(key);
    if (it == doc.end() || it->is_null()) { return {}; }
    return it->get<std::vector<std::string>>();
}

} // namespace

DrafterDecl parse_drafter(const Json& d) {
    DrafterDecl out;
    out.name          = json_text(d, "name");
    out.kind          = d.at("kind").get<std::string>();
    out.repo          = json_text(d, "repo");
    out.revision      = json_text(d, "revision");
    out.recipe        = json_text(d, "recipe");
    out.component     = json_text(d, "component");
    out.license       = json_text(d, "license");
    out.ranking       = json_text(d, "ranking");
    out.gguf          = json_text(d, "gguf");
    out.proposal_rows = d.value("proposal_rows", std::uint64_t{0});
    out.variants      = strings(d, "variants");
    out.quant         = json_text(d, "quant");
    if (out.name.empty()) { out.name = out.kind; }
    if (out.name.find('.') != std::string::npos && out.quant.empty()) {
        throw std::invalid_argument("drafter name '" + out.name +
                                    "': a '.' names a variant (<name>.<variant>)");
    }
    for (const auto& v : out.variants) {
        if (v != "q8" && v != "q4" && v != "nvfp4") {
            throw std::invalid_argument("drafter " + out.name + ": variant '" + v +
                                        "' is not q8, q4 or nvfp4");
        }
    }
    if (!out.variants.empty() && !out.component.empty()) {
        throw std::invalid_argument("drafter " + out.name +
                                    ": a companion component has no variants");
    }
    return out;
}

void apply_kind_rule(DrafterDecl& d, const std::vector<KindInfo>& kinds) {
    if (!d.component.empty()) { return; }
    for (const auto& k : kinds) {
        if (k.name != d.kind) { continue; }
        if (d.recipe.empty()) { d.recipe = k.recipe; }
        if (d.quant.empty()) { d.quant = k.quant; }
        if (d.proposal_rows == 0 && d.ranking.empty()) {
            d.proposal_rows = k.proposal_rows;
            d.ranking       = k.ranking;
        }
    }
}

std::pair<std::string, std::string> split_variant(std::string_view name) {
    const auto dot = name.find('.');
    if (dot == std::string_view::npos) { return {std::string(name), std::string()}; }
    return {std::string(name.substr(0, dot)), std::string(name.substr(dot + 1))};
}

Json drafter_json(const DrafterDecl& d) {
    Json out{{"name", d.name}, {"kind", d.kind}};
    if (!d.repo.empty()) { out["repo"] = d.repo; }
    if (!d.revision.empty()) { out["revision"] = d.revision; }
    if (!d.recipe.empty()) { out["recipe"] = d.recipe; }
    if (!d.component.empty()) { out["component"] = d.component; }
    if (!d.license.empty()) { out["license"] = d.license; }
    if (!d.ranking.empty()) { out["ranking"] = d.ranking; }
    if (!d.gguf.empty()) { out["gguf"] = d.gguf; }
    if (d.proposal_rows) { out["proposal_rows"] = d.proposal_rows; }
    if (!d.variants.empty()) { out["variants"] = d.variants; }
    if (!d.quant.empty()) { out["quant"] = d.quant; }
    return out;
}

bool same_conversion(const DrafterDecl& a, const DrafterDecl& b) {
    return std::tie(a.repo, a.revision, a.gguf, a.recipe, a.quant, a.proposal_rows, a.ranking) ==
           std::tie(b.repo, b.revision, b.gguf, b.recipe, b.quant, b.proposal_rows, b.ranking);
}

std::string drafter_file_tail(const std::string& recipe, const std::string& quant,
                              std::uint64_t proposal_rows) {
    return "." + recipe + (quant.empty() ? "" : "." + quant) +
           (proposal_rows ? "_sl" + std::to_string(proposal_rows) : "") + ".ninferno";
}

ModelEntry parse_model_entry(const Json& item) {
    ModelEntry entry;
    entry.id       = json_text(item, "id");
    entry.engine   = json_text(item, "engine");
    entry.evidence = json_text(item, "evidence");
    if (const auto match = item.find("match"); match != item.end()) {
        entry.repos             = strings(*match, "repos");
        entry.lineage           = strings(*match, "lineage");
        entry.vocab_fingerprint = json_text(*match, "vocab_fingerprint");
        if (const auto g = match->find("geometry"); g != match->end()) {
            entry.geometry.hidden_size       = g->value("hidden_size", std::uint64_t{0});
            entry.geometry.num_hidden_layers = g->value("num_hidden_layers", std::uint64_t{0});
            entry.geometry.vocab_size        = g->value("vocab_size", std::uint64_t{0});
        }
    }
    for (const auto& d : item.value("drafters", Json::array())) {
        entry.drafters.push_back(parse_drafter(d));
    }
    entry.profiles = item.value("profiles", Json::array());
    return entry;
}

std::vector<const MeasuredPair*> Registry::measured(std::string_view target) const {
    std::vector<const MeasuredPair*> out;
    for (const auto& pair : pairs_) {
        if (pair.target == target) { out.push_back(&pair); }
    }
    return out;
}

Registry Registry::parse(const std::string& text) {
    const auto doc = Json::parse(text);
    if (doc.value("schema", 0) != 1) { throw std::runtime_error("drafter registry: unknown schema"); }
    Registry out;
    out.published_ = json_text(doc, "published");
    out.version_   = doc.value("version", std::uint64_t{0});
    // (A named copy: items() of a temporary would dangle inside the loop.)
    const auto kinds = doc.value("kinds", Json::object());
    for (const auto& [name, info] : kinds.items()) {
        KindInfo kind;
        kind.name          = name;
        kind.architectures = strings(info, "architectures");
        kind.recipe        = json_text(info, "recipe");
        const auto by_arch = info.value("quant_by_arch", Json::object());
        kind.quant = by_arch.value(std::to_string(NINFERNO_BUILD_ARCH), json_text(info, "quant"));
        kind.proposal_rows = info.value("proposal_rows", std::uint64_t{0});
        kind.ranking       = json_text(info, "ranking");
        out.kinds_.push_back(std::move(kind));
    }
    for (const auto& item : doc.at("models")) { out.models_.push_back(parse_model_entry(item)); }
    for (auto& entry : out.models_) {
        for (auto& d : entry.drafters) { apply_kind_rule(d, out.kinds_); }
    }
    for (const auto& item : doc.value("pairs", Json::array())) {
        out.pairs_.push_back(parse_pair(item));
    }
    return out;
}

namespace {

std::mutex g_file_mutex;
std::filesystem::path g_file; // Registry::use_file
bool g_read = false;          // builtin() has answered

} // namespace

void Registry::use_file(const std::filesystem::path& path) {
    std::lock_guard lock(g_file_mutex);
    if (g_read && path != g_file) {
        throw std::logic_error("the drafter registry was read before --drafter-registry " +
                               path.string());
    }
    g_file = path;
}

std::filesystem::path Registry::file() {
    std::lock_guard lock(g_file_mutex);
    return g_file;
}

const Registry& Registry::builtin() {
    static const Registry registry = [] {
        std::lock_guard lock(g_file_mutex);
        g_read                 = true;
        const std::string text = !g_file.empty() ? read_file(g_file, "--drafter-registry")
                                                 : std::string(embedded::kDrafterRegistryJson);
        Registry out           = parse(text);
        out.source_sha256_     = sha256_hex(text);
        return out;
    }();
    return registry;
}

const ModelEntry* Registry::by_repo(std::string_view repo) const {
    const auto want = ascii_lower(repo);
    for (const auto& model : models_) {
        for (const auto& name : model.repos) {
            if (ascii_lower(name) == want) { return &model; }
        }
    }
    return nullptr;
}

const ModelEntry* Registry::by_lineage(std::string_view base) const {
    const auto want = ascii_lower(base);
    for (const auto& model : models_) {
        for (const auto& name : model.lineage) {
            if (ascii_lower(name) == want) { return &model; }
        }
    }
    return nullptr;
}

const ModelEntry* Registry::qat_entry(const ModelEntry& entry, std::string_view name) const {
    const std::string text = ascii_lower(name);
    const auto in_word     = [&](std::size_t at) {
        return at < text.size() && std::isalnum(static_cast<unsigned char>(text[at])) != 0;
    };
    for (auto at = text.find("qat"); at != std::string::npos; at = text.find("qat", at + 1)) {
        if ((at == 0 || !in_word(at - 1)) && !in_word(at + 3)) { return by_id(entry.id + "-qat"); }
    }
    return nullptr;
}

std::string engine_for_architecture(std::string_view architecture) {
    if (architecture.starts_with("Gemma4") && architecture.find("Assistant") == std::string::npos) {
        return "gemma4";
    }
    if (architecture.starts_with("Qwen3_5")) { return "qwen3_5"; }
    // Qwen4 (convert/qwen4.cpp's architectures): its own entry, though the Qwen 3.6 MoE geometry
    // it shares would match that model's drafters.
    if (architecture.starts_with("Qwen4")) { return "qwen4"; }
    // NemoChonk (convert/nemochonk.cpp) serves in the Nemotron-H family (engine_family_of):
    // without it a converted artifact found no entry and started the built-in mtp:3 (#1614).
    if (architecture == "NemotronHForCausalLM" || architecture == "NemoChonkForCausalLM") {
        return "nemotron_h";
    }
    // Inkling 2: the converter takes both checkpoint classes (convert/inkling2.cpp).
    if (architecture == "Inkling2LoopForCausalLM" ||
        architecture == "Inkling2LoopForConditionalGeneration") {
        return "inkling2";
    }
    // The dense family: its converted artifacts (dense and MoE, any source), and the checkpoints
    // the registry names drafters for.
    if (architecture == "DenseDecoderForCausalLM" || architecture == "MoeDecoderForCausalLM" ||
        architecture == "MuseGlimmerForConditionalGeneration") {
        return "dense";
    }
    return {};
}

double shape_distance(const Geometry& a, const Geometry& b) {
    if (a.hidden_size == 0 || a.num_hidden_layers == 0 || b.hidden_size == 0 ||
        b.num_hidden_layers == 0) {
        throw std::invalid_argument("shape_distance: incomplete geometry");
    }
    const auto log_ratio = [](std::uint64_t x, std::uint64_t y) {
        return std::abs(std::log2(static_cast<double>(x) / static_cast<double>(y)));
    };
    return log_ratio(a.hidden_size, b.hidden_size) +
           log_ratio(a.num_hidden_layers, b.num_hidden_layers);
}

const ModelEntry* Registry::nearest(std::string_view engine, const Geometry& geometry,
                                    std::string_view fingerprint, bool with_mtp) const {
    const auto complete = [](const Geometry& g) {
        return g.hidden_size != 0 && g.num_hidden_layers != 0 && g.vocab_size != 0;
    };
    if (engine.empty() || !complete(geometry)) { return nullptr; }
    const ModelEntry* best = nullptr;
    double best_distance   = 0;
    for (const auto& model : models_) {
        if (model.engine != engine || !complete(model.geometry) ||
            model.geometry.vocab_size != geometry.vocab_size ||
            (!fingerprint.empty() && !model.vocab_fingerprint.empty() &&
             model.vocab_fingerprint != fingerprint)) {
            continue;
        }
        const double distance = shape_distance(model.geometry, geometry);
        if (distance > kMaxModelDistance) { continue; }
        const bool mtp = std::any_of(model.drafters.begin(), model.drafters.end(),
                                     [](const DrafterDecl& d) { return d.kind == "mtp"; });
        if (distance > 0 && !(with_mtp && mtp)) { continue; }
        if (best == nullptr || distance < best_distance) {
            best          = &model;
            best_distance = distance;
        }
    }
    return best;
}

const ModelEntry* Registry::by_id(std::string_view id) const {
    for (const auto& model : models_) {
        if (model.id == id) { return &model; }
    }
    return nullptr;
}

std::optional<std::string> Registry::kind_for_architecture(std::string_view arch) const {
    for (const auto& kind : kinds_) {
        if (std::find(kind.architectures.begin(), kind.architectures.end(), arch) !=
            kind.architectures.end()) {
            return kind.name;
        }
    }
    return std::nullopt;
}

bool Registry::supported(std::string_view kind, std::string_view engine) const {
    // What the serving Engine runs (spec/engine_support.h), for a kind the registry knows.
    return std::any_of(kinds_.begin(), kinds_.end(),
                       [&](const KindInfo& info) { return info.name == kind; }) &&
           engine_runs_kind(engine, kind);
}

} // namespace ninferno::spec
