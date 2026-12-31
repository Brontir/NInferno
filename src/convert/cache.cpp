#include "convert/cache.h"
#include "artifact/formats.h"
#include "artifact/reader.h"
#include "convert/checks.h"
#include "convert/drafters.h"

#include "convert/acquire.h"
#include "convert/convert.h"
#include "convert/gguf.h"
#include "convert/safetensors.h"

#include "core/cache_file.h"
#include "core/fnv.h"
#include "core/hub_revision.h"
#include "core/sys.h"
#include "spec/manifest.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <optional>
#include <stdexcept>
#include <system_error>

namespace ninferno::convert {

ArtifactCacheDirs artifact_cache_dirs(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    ArtifactCacheDirs out;
    out.beside = dir / ".ninferno-cache";
    // A bare file name's directory is "": the current one. The key is the directory's canonical
    // path (symlinks resolved where the path exists), so one directory has one key however spelled.
    const fs::path where = dir.empty() ? fs::path(".") : dir;
    std::error_code ec;
    fs::path normal = fs::weakly_canonical(where, ec);
    if (ec) {
        std::error_code absolute_ec;
        normal = fs::absolute(where, absolute_ec);
        if (absolute_ec) { normal = where; }
    }
    normal = normal.lexically_normal();
    if (normal.has_relative_path() && normal.filename().empty()) { normal = normal.parent_path(); }
    std::u8string text = normal.generic_u8string();
#ifdef _WIN32
    // Windows' file names are case-insensitive and weakly_canonical keeps the caller's casing: the
    // key is the path's ASCII lower case, so C:/Models/Foo and c:/models/foo share one (#975).
    for (char8_t& c : text) {
        if (c >= u8'A' && c <= u8'Z') c = static_cast<char8_t>(c - u8'A' + u8'a');
    }
#endif
    const std::uint64_t key =
        fnv::bytes(std::string_view(reinterpret_cast<const char*>(text.data()), text.size()));
    char hex[17];
    std::snprintf(hex, sizeof hex, "%016llx", static_cast<unsigned long long>(key));
    if (const fs::path root = sys::cache_dir(); !root.empty()) {
        out.own = root / "converted" / hex;
    }
    return out;
}

bool is_checkpoint_directory(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (!fs::is_directory(path) || !fs::is_regular_file(path / "config.json")) { return false; }
    if (fs::is_regular_file(path / "model.safetensors.index.json") ||
        fs::is_regular_file(path / "model.safetensors") ||
        fs::is_directory(path / ".ninferno-cache")) {
        return true;
    }
    for (const auto& entry : fs::directory_iterator(path)) {
        if (entry.path().extension() == ".safetensors") { return true; }
    }
    return false;
}

bool is_convertible(const std::filesystem::path& path) {
    return is_checkpoint_directory(path) || !gguf_model_files(path).empty();
}

namespace {

// Behind the revision in <artifact>.revision: the drafters read the full output head because the
// token ranking was not found (stamp_revision).
constexpr const char* kNoRanking = "no-ranking";

struct Stamp {
    int revision         = 1; // converted before revisions were kept
    bool ranking_missing = false;
};

Stamp stamp_of(const std::filesystem::path& artifact) {
    std::ifstream in(artifact.string() + ".revision");
    Stamp stamp;
    std::string note;
    if (int revision = 0; in >> revision && revision > 0) { stamp.revision = revision; }
    stamp.ranking_missing = in >> note && note == kNoRanking;
    return stamp;
}

} // namespace

int cached_revision(const std::filesystem::path& artifact) { return stamp_of(artifact).revision; }

bool unquantized_drafter_attention(const std::filesystem::path& artifact) {
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        const OJson report = OJson::parse(stream);
        const auto methods = report.find("methods");
        if (methods == report.end() || !methods->is_array()) { return false; }
        for (const auto& method : *methods) {
            const auto format = method.value("format", std::string());
            if (format != "bf16" && format != "fp16" && format != "fp32") { continue; }
            for (const auto& name : method.value("parameters", OJson::array())) {
                if (!name.is_string()) { continue; }
                const auto& text = name.get_ref<const std::string&>();
                if ((text.starts_with("dflash/") || text.starts_with("dflash2/")) &&
                    text.ends_with("/attention/query")) {
                    return true;
                }
            }
        }
    } catch (const std::exception&) { return false; }
    return false;
}

namespace {

// Whether this start finds the ranking the default proposal head is made by.
bool ranking_found() {
    return resolve_ranking(kDefaultProposalRanking, std::filesystem::current_path()).has_value();
}

// Whether the conversion was asked for the full draft head (its options, recorded beside it).
bool full_head_asked(const std::filesystem::path& artifact) {
    std::ifstream in(artifact.string() + ".options");
    for (std::string line; std::getline(in, line);) {
        if (line == "--no-proposal") { return true; }
    }
    return false;
}

// How the draft head of an artifact stands to the default one this converter gives its target.
enum class DraftHead {
    AsNow, // that one, or none is due: another family, no drafter, --no-proposal
    Full,  // none: the drafters read the full output head
    Older, // one an earlier revision made otherwise
};

// Read off the report of an artifact converted at `revision`, an older one than kCacheRevision.
DraftHead draft_head_at(const std::filesystem::path& artifact, int revision) {
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return DraftHead::AsNow; }
    bool dflash = false, dflash2 = false, mtp = false, proposal = false, mtp_rows = false;
    bool qwen4 = false, wide = false;
    try {
        const OJson report = OJson::parse(stream);
        // Only a Qwen target's (default_proposal).
        const auto& text   = report.at("components").at("text");
        const auto& config = text.at("config");
        const auto type    = config.value("model_type", std::string());
        qwen4              = type == "qwen4_moe_text";
        if (type != "qwen3_5_text" && type != "qwen3_5_moe_text" && !qwen4) {
            return DraftHead::AsNow;
        }
        const auto methods = report.find("methods");
        if (methods == report.end() || !methods->is_array()) { return DraftHead::AsNow; }
        for (const auto& method : *methods) {
            for (const auto& name : method.value("parameters", OJson::array())) {
                if (!name.is_string()) { continue; }
                const auto& text_name = name.get_ref<const std::string&>();
                // The drafters' head and a companion's layers, stored Q4 since revision 11.
                if (text_name == "proposal/head" ||
                    (text_name.starts_with("dflash") && text_name.ends_with("/attention/query"))) {
                    wide = wide || proposal_requantized(artifact::parse_format(
                                       method.value("format", std::string())));
                }
                proposal = proposal || text_name.starts_with("proposal/");
                dflash   = dflash || text_name.starts_with("dflash/");
                dflash2  = dflash2 || text_name.starts_with("dflash2/");
                mtp      = mtp || text_name.starts_with("mtp/");
            }
        }
        // The report records the components as converted (convert.cpp): the head's own rows of
        // MTP (revision 8) in proposal.drafter_rows.
        if (const auto head = text.find("proposal"); head != text.end() && head->is_object()) {
            const auto rows = head->find("drafter_rows");
            mtp_rows = rows != head->end() && rows->is_object() && rows->contains("mtp");
        }
    } catch (const std::exception&) { return DraftHead::AsNow; }
    // Revision 12's: one that drafts without a head was converted where no ranking was found, and
    // nothing said so (or no head paid for it, or the ranking is not of its vocabulary: the
    // conversion that finds the ranking answers that, once).
    if (!proposal && (mtp || dflash || dflash2) && !full_head_asked(artifact)) {
        return DraftHead::Full;
    }
    if (revision >= 11) { return DraftHead::AsNow; }
    if (wide) { return DraftHead::Older; }
    if (!proposal) { return DraftHead::AsNow; }
    // Whether the artifact's head takes the drafter's final hidden states.
    const auto serves = [&](const char* final_hidden) {
        const artifact::Reader reader(artifact);
        return reader.directory().uses.contains(
            {std::string("proposal/head"), std::string(final_hidden)});
    };
    try {
        if (dflash2 && !serves("dflash2/final_hidden")) { return DraftHead::Older; }
        // Qwen4's conversions had revision 8's head from the first.
        if (revision >= 8 || qwen4 || !mtp || revision < 6) { return DraftHead::AsNow; }
        // The head revision 6 gave served DFlash alone, so one with MTP layers takes MTP's use too;
        // and a head made for MTP and DFlash at revisions 6 and 7 has MTP read DFlash's rows, where
        // MTP's own fewer rows now lead it (revision 8).
        if (dflash && !mtp_rows) { return DraftHead::Older; }
        if (revision == 6 && !serves("mtp/final_hidden")) { return DraftHead::Older; }
    } catch (const std::exception&) {}
    return DraftHead::AsNow;
}

// Revision 10's change and epoch 10's: a model converted from a GGUF of this architecture, whose
// rebuilt tokenizer.json declares no normalizer (#1391). An older release reads one of revision 10
// as its own, so such conversions are converted again (qwen4_gguf_normalizer_outdated) and written
// apart (conversion_epoch). One predicate for both.
bool qwen4_gguf_architecture(const std::string& architecture) { return architecture == "qwen4exp"; }

} // namespace

int conversion_epoch(const std::filesystem::path& source) {
    try {
        const auto files = gguf_model_files(source, true);
        if (files.empty()) { return 0; }
        // general.architecture leads a GGUF's metadata (llama.cpp writes it first); a longer head
        // only where a writer put other keys before it.
        std::ifstream in(files.front(), std::ios::binary);
        for (const std::size_t want : {std::size_t{64} << 10, std::size_t{16} << 20}) {
            std::string bytes(want, '\0');
            in.clear();
            in.seekg(0);
            in.read(bytes.data(), static_cast<std::streamsize>(want));
            bytes.resize(static_cast<std::size_t>(in.gcount()));
            const auto prefix =
                parse_gguf_metadata_prefix(reinterpret_cast<const std::byte*>(bytes.data()),
                                           bytes.size(), files.front().string());
            const auto arch = prefix.metadata.find("general.architecture");
            if (arch != prefix.metadata.end() && arch->is_string()) {
                return qwen4_gguf_architecture(arch->get<std::string>()) ? kCacheEpoch : 0;
            }
            if (prefix.complete || bytes.size() < want) { return 0; }
        }
    } catch (const std::exception&) {}
    return 0;
}

namespace {

// The directories `dir_of` names for each epoch up to kCacheEpoch that exists, newest first, then
// its legacy one (epoch 0), there or not.
std::vector<std::filesystem::path>
epoch_directories(const std::function<std::filesystem::path(int)>& dir_of) {
    std::vector<std::filesystem::path> out;
    for (int epoch = kCacheEpoch; epoch > 0; --epoch) {
        std::error_code ec;
        if (auto dir = dir_of(epoch); std::filesystem::is_directory(dir, ec)) {
            out.push_back(std::move(dir));
        }
    }
    out.push_back(dir_of(0));
    return out;
}

} // namespace

std::filesystem::path hub_conversion_root(const std::filesystem::path& repo_dir, int epoch) {
    return repo_dir / (epoch > 0 ? "ninferno-r" + std::to_string(epoch) : std::string("ninferno"));
}

std::vector<std::filesystem::path> hub_conversion_roots(const std::filesystem::path& repo_dir) {
    return epoch_directories([&](int epoch) { return hub_conversion_root(repo_dir, epoch); });
}

std::filesystem::path local_conversion_dir(const std::filesystem::path& cache, int epoch) {
    return epoch > 0 ? cache / "epochs" / ("r" + std::to_string(epoch)) : cache;
}

std::vector<std::filesystem::path> local_conversion_dirs(const std::filesystem::path& cache) {
    return epoch_directories([&](int epoch) { return local_conversion_dir(cache, epoch); });
}

std::filesystem::path local_cache_of(const std::filesystem::path& dir) {
    const auto epoch = conversion_epoch_of(dir.filename().string(), "r");
    if (epoch && *epoch <= kCacheEpoch && dir.parent_path().filename() == "epochs") {
        return dir.parent_path().parent_path();
    }
    return dir;
}

namespace {

// Whether an artifact at `revision` is served as it is (cache_current's rule).
// Revision 9's: an artifact converted from a GGUF before it (its report's "gguf" summary), whose
// tokenizer pair may mix the base model's and the GGUF's files (#1218). An unreadable report: not.
bool gguf_tokenizer_outdated(const std::filesystem::path& artifact, int revision) {
    if (revision >= 9) { return false; }
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        return OJson::parse(stream).contains("gguf");
    } catch (const std::exception&) { return false; }
}

// Revision 10's: an artifact converted from a Qwen4 GGUF (its report's "gguf" summary names the
// qwen4exp architecture) before it, whose rebuilt tokenizer.json declares NFC. An unreadable
// report: not.
bool qwen4_gguf_normalizer_outdated(const std::filesystem::path& artifact, int revision) {
    if (revision >= 10) { return false; }
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        const OJson report = OJson::parse(stream);
        const auto gguf    = report.find("gguf");
        return gguf != report.end() && gguf->is_object() &&
               qwen4_gguf_architecture(gguf->value("architecture", std::string()));
    } catch (const std::exception&) { return false; }
}

// Revision 13's: a Qwen4 artifact from before it whose MTP block is in BF16. One of the options
// that keep BF16 everywhere holds its text layers so too, and is as it was asked for. An unreadable
// report: not.
bool qwen4_mtp_block_outdated(const std::filesystem::path& artifact, int revision) {
    if (revision >= 13) { return false; }
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        const OJson report = OJson::parse(stream);
        if (report.at("components").at("text").at("config").value("model_type", std::string()) !=
                "qwen4_moe_text" ||
            report.contains("gguf")) {
            return false;
        }
        bool block = false, text = false;
        for (const auto& method : report.at("methods")) {
            if (method.value("format", std::string()) != "bf16") { continue; }
            for (const auto& name : method.at("parameters")) {
                const auto& n = name.get_ref<const std::string&>();
                block         = block || n == "mtp/layers/0/moe/experts/0/down";
                text          = text || n == "text/layers/0/moe/experts/0/down";
            }
        }
        return block && !text;
    } catch (const std::exception&) { return false; }
}

// Revision 14: an Inkling 2 artifact from a GGUF whose experts were requantized from NVFP4, made
// without the scales they still need. Its published files have them in the first layer or nowhere.
bool inkling2_scales_left_out(const std::filesystem::path& artifact, int revision) {
    if (revision >= 14) { return false; }
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        const OJson report = OJson::parse(stream);
        if (report.at("components").at("text").at("config").value("model_type", std::string()) !=
                "inkling2_text" ||
            !report.contains("gguf")) {
            return false;
        }
        for (const auto& method : report.at("methods")) {
            if (method.value("format", std::string()) == "nvfp4") { continue; }
            for (const auto& name : method.at("parameters")) {
                const auto& n = name.get_ref<const std::string&>();
                if (n == "text/layers/0/moe/experts/0/gate_up" ||
                    n == "text/layers/0/moe/experts/0/down") {
                    return true;
                }
            }
        }
    } catch (const std::exception&) { return false; }
    return false;
}

// Revision 15: an artifact from a GGUF whose experts' gates and ups have two formats, stored a
// matrix at a time: the Engine reads a bank and refused to start on it.
bool experts_apart(const std::filesystem::path& artifact, int revision) {
    if (revision >= 15) { return false; }
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        const OJson report = OJson::parse(stream);
        if (!report.contains("gguf")) { return false; }
        for (const auto& method : report.at("methods")) {
            const auto& names = method.at("parameters");
            if (names.size() == 1 &&
                names[0].get_ref<const std::string&>().ends_with("/experts/0/gate")) {
                return true;
            }
        }
    } catch (const std::exception&) { return false; }
    return false;
}

// Revision 16: an artifact of Gemma 4 12B from a GGUF, made without the list of tokens the model
// may never generate. Its report does not say whether the file had one; every known file has.
bool gemma4_suppressed_left_out(const std::filesystem::path& artifact, int revision) {
    if (revision >= 16) { return false; }
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        const OJson report = OJson::parse(stream);
        const OJson& text  = report.at("components").at("text").at("config");
        return report.contains("gguf") &&
               text.value("model_type", std::string()) == "gemma4_text" &&
               text.value("num_hidden_layers", 0) == 48 && text.value("hidden_size", 0) == 3840;
    } catch (const std::exception&) { return false; }
}

// Revision 17: a Gemma 4 text artifact whose BF16 embedding has the scale folded in and so stands
// beside the output head's own copy.
bool gemma4_embedding_twice(const std::filesystem::path& artifact, int revision) {
    if (revision >= 17) { return false; }
    std::ifstream stream(artifact.string() + ".conversion.json");
    if (!stream) { return false; }
    try {
        const OJson report = OJson::parse(stream);
        const OJson& text  = report.at("components").at("text").at("config");
        if (text.value("model_type", std::string()) != "gemma4_text" ||
            text.contains("head_rows") || text.value("embedding_scale_at_run_time", false)) {
            return false;
        }
        for (const auto& method : report.at("methods")) {
            if (method.value("format", std::string()) != "bf16") { continue; }
            const auto& names = method.at("parameters");
            if (std::find(names.begin(), names.end(), "text/token_embedding") != names.end()) {
                return true;
            }
        }
    } catch (const std::exception&) { return false; }
    return false;
}

// How a cached artifact stands to this converter's rules.
struct Standing {
    int revision   = 1;
    DraftHead head = DraftHead::AsNow;
    bool serves    = false; // as it is
};

Standing standing_of(const std::filesystem::path& artifact) {
    const Stamp stamp = stamp_of(artifact);
    Standing out{.revision = stamp.revision};
    if (stamp.revision >= kCacheRevision) {
        if (stamp.ranking_missing) { out.head = DraftHead::Full; }
    } else if (stamp.revision < 3 || unquantized_drafter_attention(artifact) ||
               gguf_tokenizer_outdated(artifact, stamp.revision) ||
               qwen4_gguf_normalizer_outdated(artifact, stamp.revision) ||
               qwen4_mtp_block_outdated(artifact, stamp.revision) ||
               inkling2_scales_left_out(artifact, stamp.revision) ||
               experts_apart(artifact, stamp.revision) ||
               gemma4_suppressed_left_out(artifact, stamp.revision) ||
               gemma4_embedding_twice(artifact, stamp.revision)) {
        return out;
    } else {
        out.head = draft_head_at(artifact, stamp.revision);
    }
    // Without the ranking a conversion would give no head, or take the older one away.
    out.serves = out.head == DraftHead::AsNow || !ranking_found();
    return out;
}

} // namespace

bool cache_serves(const std::filesystem::path& artifact) { return standing_of(artifact).serves; }

bool cache_current(const std::filesystem::path& artifact) {
    const Standing standing = standing_of(artifact);
    // An older head a start without the ranking serves keeps its stamp: one that finds the ranking
    // makes it anew.
    if (!standing.serves || standing.revision >= kCacheRevision ||
        standing.head == DraftHead::Older) {
        return standing.serves;
    }
    // Nothing a later revision changed is in it (or no ranking is found to mend it by, which the
    // stamp keeps): stamped current, so its report is not read again. The stamp is the small
    // sidecar beside the artifact, replaced atomically; a read-only cache keeps the old stamp (and
    // reads the report next time).
    try {
        stamp_revision(artifact, standing.head == DraftHead::Full);
    } catch (const std::exception&) {}
    return true;
}

std::string outdated_text(const std::filesystem::path& artifact) {
    const Standing standing = standing_of(artifact);
    if (standing.head == DraftHead::Full) {
        return "the drafters of its cached artifact read the full output head, and this NInferno "
               "has the token ranking a short one is made by";
    }
    return "its cached artifact is conversion revision " + std::to_string(standing.revision) +
           ", this NInferno makes revision " + std::to_string(kCacheRevision);
}

std::string full_head_warning(const std::filesystem::path& artifact) {
    if (!stamp_of(artifact).ranking_missing) { return {}; }
    const std::string cost = "warning: the drafters of " + artifact.filename().string() +
                             " read its full output head, which lengthens every round: ";
    if (ranking_found()) {
        return cost + "it was converted without the token ranking, which this NInferno has: fetch "
                      "or convert the model again to give them a short one";
    }
    return cost + ranking_not_found(kDefaultProposalRanking, std::filesystem::current_path()) +
           ", as when it was converted. A start that finds it converts the model again";
}

void stamp_revision(const std::filesystem::path& artifact, bool ranking_missing) {
    write_file_atomic(artifact.string() + ".revision",
                      std::to_string(kCacheRevision) +
                          (ranking_missing ? std::string(" ") + kNoRanking : "") + "\n");
}

bool checkpoint_has_vision(const std::filesystem::path& checkpoint) {
    std::ifstream stream(checkpoint / "config.json");
    if (!stream) { return false; }
    try {
        const OJson config = OJson::parse(stream);
        return config.contains("vision_config") && config["vision_config"].is_object();
    } catch (const std::exception&) { return false; }
}

std::string source_stamp(const std::filesystem::path& root,
                         std::vector<std::filesystem::path> files) {
    namespace fs = std::filesystem;
    std::map<std::string, std::string> lines; // by name: one line per file, in name order
    for (const auto& file : files) {
        std::error_code size_error, time_error;
        const auto size = fs::file_size(file, size_error);
        const auto time = fs::last_write_time(file, time_error);
        if (size_error || time_error) { continue; }
        // Named from the model's directory, so another spelling of the same path (relative,
        // absolute, a moved directory) is the same source; a file outside it by its full path.
        const auto relative = file.lexically_relative(root);
        std::error_code canonical_error;
        const auto absolute = fs::weakly_canonical(file, canonical_error);
        const auto text     = !relative.empty() && *relative.begin() != ".."
                                  ? relative.generic_u8string()
                                  : (canonical_error ? file : absolute).generic_u8string();
        const std::string name(text.begin(), text.end());
        lines[name] = std::to_string(size) + '\t' + std::to_string(time.time_since_epoch().count());
    }
    std::string out;
    for (const auto& [name, facts] : lines) { out += name + '\t' + facts + '\n'; }
    return out;
}

void stamp_source(const std::filesystem::path& artifact, const std::string& stamp) {
    write_file_atomic(artifact.string() + ".source", stamp);
}

namespace {

std::map<std::string, std::string> stamp_lines(const std::string& stamp) {
    std::map<std::string, std::string> out;
    std::size_t at = 0;
    while (at < stamp.size()) {
        auto end = stamp.find('\n', at);
        if (end == std::string::npos) { end = stamp.size(); }
        const auto line = stamp.substr(at, end - at);
        const auto tab  = line.find('\t');
        if (tab != std::string::npos) { out[line.substr(0, tab)] = line.substr(tab + 1); }
        at = end + 1;
    }
    return out;
}

} // namespace

bool source_changed(const std::filesystem::path& artifact, const std::string& stamp) {
    std::ifstream in(artifact.string() + ".source", std::ios::binary);
    if (!in) {
        try {
            stamp_source(artifact, stamp);
        } catch (const std::exception&) {}
        return false;
    }
    const auto recorded = stamp_lines(
        std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()});
    // Weights the conversion read that are gone are no change (--consume-source removes them);
    // any other file gone (a tokenizer, a template, the configuration), new, or of another size
    // or time is.
    const auto current = stamp_lines(stamp);
    for (const auto& [name, facts] : current) {
        const auto at = recorded.find(name);
        if (at == recorded.end() || at->second != facts) { return true; }
    }
    for (const auto& [name, facts] : recorded) {
        const bool weights = name.ends_with(".safetensors") || name.ends_with(".gguf");
        if (!weights && !current.contains(name)) { return true; }
    }
    return false;
}

std::set<std::filesystem::path> manifest_drafter_files(const std::filesystem::path& artifact) {
    // Read leniently: only drafters[].artifact counts here. A manifest the speculation reader
    // refuses (an older layout, a field missing) still names the files that go with the
    // conversion; a relative path is the conversion's directory's.
    std::set<std::filesystem::path> out;
    std::ifstream in(spec::manifest_path(artifact));
    if (!in) { return out; }
    const auto doc      = nlohmann::json::parse(in, nullptr, false);
    const auto drafters = doc.is_object() ? doc.find("drafters") : doc.end();
    if (!doc.is_object() || drafters == doc.end() || !drafters->is_array()) { return out; }
    std::error_code ec;
    for (const auto& drafter : *drafters) {
        const auto file = drafter.is_object() ? drafter.find("artifact") : drafter.end();
        if (!drafter.is_object() || file == drafter.end() || !file->is_string() ||
            file->get<std::string>().empty()) {
            continue;
        }
        std::filesystem::path path(file->get<std::string>());
        if (path.is_relative()) { path = artifact.parent_path() / path; }
        out.insert(std::filesystem::weakly_canonical(path, ec));
    }
    return out;
}

namespace {

// Whether another holder keeps `file` locked (a live writer's temporary, a held .convert.lock).
bool held(const std::filesystem::path& file) {
    const int fd = sys::open(file, O_RDONLY | O_CLOEXEC);
    if (fd < 0) { return false; }
    const bool busy = sys::lock(fd, false) != 0 && errno == EWOULDBLOCK;
    sys::close(fd);
    return busy;
}

} // namespace

bool conversion_in_progress(const std::filesystem::path& directory) {
    namespace fs          = std::filesystem;
    constexpr auto kYoung = std::chrono::hours(1); // as ArtifactWriter::kStaleAge
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(directory, ec);
         !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
        std::error_code e;
        if (!it->is_regular_file(e) || it->is_symlink(e)) { continue; }
        const auto name = it->path().filename().string();
        if (name == ".convert.lock") {
            if (held(it->path())) { return true; }
        } else if (name.size() > 4 && name[0] == '.' && name.ends_with(".tmp")) {
            const auto written = fs::last_write_time(it->path(), e);
            if (held(it->path()) || (!e && fs::file_time_type::clock::now() - written < kYoung)) {
                return true;
            }
        } else if (name.ends_with(".partial")) {
            return true;
        }
    }
    return false;
}

void remove_artifact(const std::filesystem::path& artifact) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const auto prefix = artifact.filename().string();
    for (const auto& entry : fs::directory_iterator(artifact.parent_path(), ec)) {
        const auto name = entry.path().filename().string();
        if (name == prefix || name.rfind(prefix + ".", 0) == 0) { fs::remove(entry.path(), ec); }
    }
}

std::vector<std::string> remove_orphan_sidecars(const std::filesystem::path& artifact) {
    namespace fs = std::filesystem;
    std::error_code ec;
    // Gone, not merely unreadable: a symlink (to a drive not mounted now) counts as there.
    if (fs::symlink_status(artifact, ec).type() != fs::file_type::not_found) { return {}; }
    const auto base = artifact.string();
    // A conversion that resumes from them (--consume-source's journal, a named partial file).
    for (const char* resumable : {".journal", ".partial"}) {
        if (fs::exists(base + resumable, ec)) { return {}; }
    }
    const auto dir  = artifact.parent_path().empty() ? fs::path(".") : artifact.parent_path();
    const auto name = artifact.filename().string();
    // Every file a conversion writes beside its artifact (convert, acquire, drafters, spec). Not
    // .journal.inputs: a --consume-source run writes it before its journal, and a fresh run
    // writes it anew.
    static constexpr const char* kSidecars[] = {
        ".conversion.json", ".options", ".options-id",       ".snapshot-resources", ".by-name",
        ".revision",        ".source",  ".speculation.json", ".spec_profile.json"};
    const auto part_of = [&](const std::string& file) { // <name>.part-<digits>, the split files
        const std::string prefix = name + ".part-";
        return file.size() > prefix.size() && file.starts_with(prefix) &&
               std::all_of(file.begin() + static_cast<std::ptrdiff_t>(prefix.size()), file.end(),
                           [](char c) { return c >= '0' && c <= '9'; });
    };
    std::vector<fs::path> stale;
    for (const auto& entry : fs::directory_iterator(dir, ec)) {
        std::error_code e;
        if (!entry.is_regular_file(e) || entry.is_symlink(e)) { continue; }
        const auto file = entry.path().filename().string();
        // A writer creating this artifact or a part of it now (its hidden ".<name>....tmp") owns
        // what is there: nothing is touched under it. By conversion_in_progress's rule: locked,
        // or written within the hour (a writer on a file system without locks).
        if (file.starts_with("." + name + ".") && file.ends_with(".tmp")) {
            const auto written = fs::last_write_time(entry.path(), e);
            if (held(entry.path()) || e ||
                fs::file_time_type::clock::now() - written < std::chrono::hours(1)) {
                return {};
            }
        }
        const bool sidecar = std::any_of(std::begin(kSidecars), std::end(kSidecars),
                                         [&](const char* s) { return file == name + s; });
        if (sidecar || part_of(file)) { stale.push_back(entry.path()); }
    }
    std::vector<std::string> removed;
    for (const auto& path : stale) {
        std::error_code e;
        if (fs::remove(path, e)) { removed.push_back(path.filename().string()); }
    }
    std::sort(removed.begin(), removed.end());
    return removed;
}

namespace {

// Whether the weights a cached conversion came from are still there to convert again: a GGUF file
// is; a checkpoint directory is unless --consume-source took its safetensors.
bool source_present(const std::filesystem::path& path) {
    namespace fs = std::filesystem;
    if (fs::is_regular_file(path)) return true;
    if (fs::is_regular_file(path / "model.safetensors.index.json")) return true;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(path, ec)) {
        if (entry.path().extension() == ".safetensors") return true;
    }
    return false;
}

// Whether a checkpoint directory's file is one a conversion reads: weights, configuration,
// tokenizer and chat-template files (not a README, a log or a hidden file).
bool read_by_conversion(const std::filesystem::path& file) {
    const auto name = file.filename().string();
    if (name.starts_with(".")) { return false; }
    const auto ext = file.extension().string();
    return ext == ".safetensors" || ext == ".gguf" || ext == ".json" || ext == ".jinja" ||
           ext == ".model" || ext == ".txt" || ext == ".tiktoken";
}

// The files a conversion of `path` reads: a GGUF model's files and its projector, or a checkpoint
// directory's (read_by_conversion); and each resource the model's directory lacks.
std::vector<std::filesystem::path>
source_files(const std::filesystem::path& path,
             const std::optional<std::filesystem::path>& projector,
             const std::vector<std::pair<std::string, std::filesystem::path>>& resources) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    const bool file = fs::is_regular_file(path);
    if (file) {
        files = gguf_model_files(path);
        if (projector) { files.push_back(*projector); }
        // The MTP sidecar a conversion reads beside a model that dropped its block (#1588):
        // fetched after the model was converted, it converts again.
        if (const auto sidecar = gguf_mtp_sidecar(path)) { files.push_back(*sidecar); }
    } else {
        std::error_code ec;
        for (const auto& entry : fs::directory_iterator(path, ec)) {
            if (entry.is_regular_file(ec) && read_by_conversion(entry.path())) {
                files.push_back(entry.path());
            }
        }
    }
    const auto root = file ? path.parent_path() : path;
    for (const auto& [role, source] : resources) {
        files.push_back(fs::exists(root / role) ? root / role : source);
    }
    return files;
}

// A cached artifact to serve as it is: current and converted from the source as it is now, or
// with nothing left to convert from.
bool serve_cached(const std::filesystem::path& artifact, const std::filesystem::path& source,
                  const std::string& stamp) {
    return std::filesystem::exists(artifact) &&
           (!source_present(source) ||
            (cache_current(artifact) && !source_changed(artifact, stamp)));
}

} // namespace

CachedArtifact
cached_artifact(const std::filesystem::path& path,
                const std::vector<std::pair<std::string, std::filesystem::path>>& resources,
                const std::function<void(const std::string&)>& log, bool consume_source,
                bool vision, bool round_tiny_scales) {
    namespace fs = std::filesystem;
    CachedArtifact out;
    if (!is_convertible(path)) {
        out.path = path;
        return out;
    }
    // Converted as text (and vision) below: the MTP layers are not planned.
    const auto choice = choose_recipe(path, GgufRequest::Model, false);
    out.recipe        = choice.recipe;
    // A GGUF file caches beside itself, named after it (a directory may hold several models'
    // files); a directory caches inside.
    const bool file        = fs::is_regular_file(path);
    ArtifactCacheDirs dirs = artifact_cache_dirs(file ? path.parent_path() : path);
    // One an older release would misread goes to its epoch's directory inside them; the legacy
    // artifact there stays that release's (kCacheEpoch).
    if (const int epoch = conversion_epoch(path); epoch > 0) {
        dirs.beside = local_conversion_dir(dirs.beside, epoch);
        if (!dirs.own.empty()) { dirs.own = local_conversion_dir(dirs.own, epoch); }
    }
    fs::path cache = dirs.beside;
    std::optional<fs::path> projector;
    if (vision && recipe_has_vision(out.recipe)) {
        if (file) {
            projector = gguf_projector_beside(path);
            vision    = projector.has_value();
        } else {
            vision = checkpoint_has_vision(path);
        }
        if (!vision && log) {
            log(std::string("no Vision encoder converted: ") +
                (file ? "no vision projector (mmproj-*.gguf) beside this GGUF model"
                      : "this checkpoint publishes none NInferno runs"));
        }
    } else {
        vision = false;
    }
    const std::string name = (file ? path.stem().string() + "." : std::string()) +
                             (vision ? "vision." : "") + out.recipe + ".ninferno";
    std::error_code exists_ec;
    if (!fs::exists(dirs.beside / name, exists_ec) && !dirs.own.empty() &&
        fs::exists(dirs.own / name, exists_ec)) {
        cache = dirs.own; // converted there before: its directory could not be written
    }
    out.path = cache / name;
    // Taken before the conversion: --consume-source removes the weights it stamps.
    const auto stamp =
        source_stamp(file ? path.parent_path() : path, source_files(path, projector, resources));
    if (serve_cached(out.path, path, stamp)) { return out; }
    // The lock file is the write test: a directory on a read-only disk or share (or one this user
    // cannot write) converts into NInferno's own cache instead (artifact_cache_dirs, #691).
    std::string why; // the last write test's failure, for the error
    const auto open_lock = [&why](const fs::path& dir) {
        std::error_code ec;
        fs::create_directories(dir, ec);
        if (ec) {
            why = dir.string() + ": " + ec.message();
            return -1;
        }
        const int fd  = sys::open(dir / ".convert.lock", O_RDWR | O_CREAT | O_CLOEXEC, 0644);
        const int err = errno;
        if (fd < 0) {
            why = (dir / ".convert.lock").string() + ": " + std::generic_category().message(err);
            return fd;
        }
        // An existing lock file opens in a directory this user cannot write (O_CREAT needs no
        // directory write for a file that exists), so a new entry is made and removed too: the
        // conversion writes its temporary file and the artifact there (#975 review).
        // Per process and created exclusively: no other converter's probe, or one a crash left,
        // is ever opened in its place.
        const fs::path probe = dir / (".convert.probe." + std::to_string(sys::pid()));
        fs::remove(probe, ec); // a crashed run of this pid's
        const int pfd  = sys::open(probe, O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        const int perr = errno;
        std::error_code rm;
        if (pfd >= 0) {
            sys::close(pfd);
            fs::remove(probe, rm);
        }
        if (pfd < 0 || rm) {
            why = probe.string() + ": " +
                  (pfd < 0 ? std::generic_category().message(perr) : rm.message());
            sys::close(fd);
            return -1;
        }
        return fd;
    };
    // Consuming punches the source's shards, which a directory this user cannot write does not
    // allow either: an artifact that goes to the own cache (or was converted there before) refuses
    // --consume-source before converting rather than failing inside it.
    const auto refuse_consume = [&](const std::string& reason) {
        if (consume_source) {
            throw std::runtime_error("cannot write beside " + path.string() + " (" + reason +
                                     "): --consume-source needs a writable model directory");
        }
    };
    if (cache == dirs.own) { refuse_consume("its artifact is in " + dirs.own.string()); }
    int lock = open_lock(cache);
    if (lock < 0 && cache == dirs.beside && !dirs.own.empty()) {
        const std::string beside_why = why;
        cache                        = dirs.own;
        out.path                     = cache / name;
        if (serve_cached(out.path, path, stamp)) { return out; }
        refuse_consume(beside_why);
        if (log) {
            log("cannot write " + dirs.beside.string() + " (" + beside_why + "): converting into " +
                dirs.own.string());
        }
        lock = open_lock(cache);
        if (lock < 0) { why = beside_why + "; " + why; }
    }
    const auto lock_path = cache / ".convert.lock";
    if (lock < 0) { throw std::runtime_error("no writable conversion cache: " + why); }

    struct Close {
        int fd;

        ~Close() { sys::close(fd); }
    } closer{lock};

    if (sys::lock(lock, true) != 0) {
        throw std::runtime_error("cannot lock " + lock_path.string());
    }
    if (serve_cached(out.path, path, stamp)) { return out; }
    if (fs::exists(out.path)) {
        if (log) {
            log("converting " + path.string() + " again: " +
                (cache_current(out.path)
                     ? "its files changed since the cached artifact was converted"
                     : outdated_text(out.path)));
        }
        remove_artifact(out.path);
    }
    // A report without its artifact is what an interrupted conversion leaves behind.
    std::error_code ignored;
    fs::remove(out.path.string() + ".conversion.json", ignored);

    ConvertOptions options;
    options.model          = path;
    options.recipe         = out.recipe;
    options.out            = out.path;
    options.consume_source    = consume_source;
    options.round_tiny_scales = round_tiny_scales;
    options.sources           = choice.sources;
    if (vision) {
        options.components = "text,vision";
        if (projector) { options.sources.emplace_back("vision", *projector); }
    }
    const auto root        = file ? path.parent_path() : path;
    for (const auto& [role, source] : resources) {
        if (!fs::exists(root / role)) { options.resources.emplace_back(role, source); }
    }
    options.log       = log;
    const auto result = convert(options);
    stamp_revision(out.path, result.ranking_missing);
    stamp_source(out.path, stamp);
    out.converted     = true;
    out.seconds       = result.seconds;
    return out;
}

} // namespace ninferno::convert
