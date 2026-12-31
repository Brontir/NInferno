// Which cached artifacts revisions 4 to 8 convert again: an artifact of any recipe whose DFlash
// companion drafter kept its attention projections unquantized (revision 4: qwen3_5_published;
// revision 5: qwen3_5_bf16, the dense Qwen3.5 GGUF default, too), and one with a DFlash /
// DFlash2 companion and no proposal head (revision 6), and one with MTP layers and no head or
// revision 6's DFlash-only head (revision 7), and one whose head serves MTP and DFlash without
// MTP's own leading rows (revision 8), and one converted from a GGUF (revision 9: its tokenizer
// pair from one source), and one converted from a Qwen4 GGUF (revision 10: no normalizer), and one
// that drafts without a head (revision 12: no token ranking was found, and nothing said so); not a
// text-only one. A current older artifact is stamped current, so its
// report is read once. The stamp of what a conversion read tells a checkpoint replaced at the same
// path. Where a conversion an older release would misread goes (the epoch, #1398), and the order
// every lookup takes the trees in.

#include "convert/acquire.h"
#include "convert/cache.h"
#include "convert/checks.h"
#include "convert/drafters.h"
#include "convert/fetch.h"
#include "convert/qwen3_5.h"
#include "core/hub_revision.h"
#include "core/sys.h"
#include "gguf_writer.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cctype>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << std::endl;
        ++failures;
    }
}

// An artifact at `revision` whose report binds `query` (a parameter name) in `format`.
std::filesystem::path artifact(const std::filesystem::path& dir, const std::string& name,
                               int revision, const std::string& query, const std::string& format) {
    const auto path = dir / (name + ".ninferno");
    std::ofstream(path) << "x";
    std::ofstream(path.string() + ".revision") << revision << "\n";
    std::ofstream(path.string() + ".conversion.json")
        << R"({"components": {"text": {"config": {"model_type": "qwen3_5_text"}}}, "methods": [)"
        << R"({"parameters": ["text/layers/0/attention/query"], "format": "nvfp4"},)"
        << R"({"parameters": [")" << query << R"("], "format": ")" << format << R"("}]})";
    return path;
}

// The same with several parameters bound, each in `format`; `proposal`: the text component's
// proposal record as converted (empty: none).
std::filesystem::path artifact_of(const std::filesystem::path& dir, const std::string& name,
                                  int revision, const std::vector<std::string>& parameters,
                                  const std::string& format, const std::string& proposal = "") {
    const auto path = dir / (name + ".ninferno");
    std::ofstream(path) << "x";
    std::ofstream(path.string() + ".revision") << revision << "\n";
    std::ofstream report(path.string() + ".conversion.json");
    report << R"({"components": {"text": {"config": {"model_type": "qwen3_5_text"})"
           << (proposal.empty() ? std::string() : R"(, "proposal": )" + proposal)
           << R"(}}, "methods": [)" << R"({"parameters": [)";
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        report << (i ? "," : "") << '"' << parameters[i] << '"';
    }
    report << R"(], "format": ")" << format << R"("}]})";
    return path;
}

// A GGUF of `architecture` holding its metadata alone (what conversion_epoch reads).
void gguf_of(const std::filesystem::path& path, const std::string& architecture) {
    ninferno::convert::testing::GgufWriter writer;
    writer.kv_str("general.architecture", architecture);
    writer.kv_u32(architecture + ".block_count", 1);
    const auto bytes = writer.finish();
    std::filesystem::create_directories(path.parent_path());
    std::ofstream(path, std::ios::binary)
        .write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
}

// Revision 14: Inkling 2's experts requantized from NVFP4, made without their scales.
void inkling2_scales(const std::filesystem::path& dir) {
    using ninferno::convert::cache_current;
    using ninferno::convert::kCacheRevision;
    const auto made = [&](const std::string& name, int revision, const std::string& gate_up,
                          const std::string& down, bool gguf, const std::string& type) {
        const auto path = dir / ("inkling-" + name + ".ninferno");
        std::ofstream(path) << "x";
        std::ofstream(path.string() + ".revision") << revision << "\n";
        std::ofstream(path.string() + ".conversion.json")
            << R"({"components": {"text": {"config": {"model_type": ")" << type << R"("}}}, )"
            << (gguf ? R"("gguf": {}, )" : "")
            << R"("methods": [{"parameters": ["text/layers/0/moe/experts/0/gate_up"], "format": ")"
            << gate_up << R"("}, {"parameters": ["text/layers/0/moe/experts/0/down"], "format": ")"
            << down << R"("}]})";
        return path;
    };
    const std::string inkling = "inkling2_text";
    check(!cache_current(made("iq3", 13, "ggml_iq2_xxs", "nvfp4", true, inkling)),
          "Inkling 2's IQ3 file made without its scales is converted again");
    check(!cache_current(made("iq2", 13, "ggml_iq1_s", "ggml_q2_0", true, inkling)),
          "and its IQ2 file");
    check(cache_current(made("q4", 13, "nvfp4", "nvfp4", true, inkling)),
          "its Q4 file, whose experts are NVFP4, is current");
    check(cache_current(made("hf", 13, "q8_g32_fp16", "q8_g32_fp16", false, inkling)),
          "one not from a GGUF is current");
    check(cache_current(made("now", kCacheRevision, "ggml_iq2_xxs", "nvfp4", true, inkling)),
          "one made at this revision is current");
    check(cache_current(made("other", 13, "ggml_iq2_xxs", "nvfp4", true, "gemma4_text")),
          "another model's is current");
}

// Revision 15: experts whose gates and ups have two formats, stored a matrix at a time.
void experts_apart(const std::filesystem::path& dir) {
    using ninferno::convert::cache_current;
    using ninferno::convert::kCacheRevision;
    const auto made = [&](const std::string& name, int revision, const std::string& gates,
                          bool gguf = true) {
        const auto path = dir / ("experts-" + name + ".ninferno");
        std::ofstream(path) << "x";
        std::ofstream(path.string() + ".revision") << revision << "\n";
        std::ofstream(path.string() + ".conversion.json")
            << R"({"components": {"text": {"config": {"model_type": "qwen3_5_moe_text"}}}, )"
            << (gguf ? R"("gguf": {}, )" : "") << R"("methods": [{"parameters": [)" << gates
            << R"(], "format": "ggml_iq2_xxs"}]})";
        return path;
    };
    const std::string gate = R"("text/layers/3/moe/experts/0/gate")";
    const std::string bank = gate + R"(, "text/layers/3/moe/experts/0/up")";
    check(!cache_current(made("apart", 14, gate)),
          "experts a matrix at a time are converted again");
    check(cache_current(made("bank", 14, bank)), "experts in one bank are current");
    check(cache_current(made("hf", 14, gate, false)), "so are a checkpoint's");
    check(cache_current(made("now", kCacheRevision, gate)), "and those of this revision");
}

// Revision 17: a Gemma 4 model with its BF16 embedding beside the output head's own copy.
void gemma4_table_twice(const std::filesystem::path& dir) {
    using ninferno::convert::cache_current;
    using ninferno::convert::kCacheRevision;
    const auto made = [&](const std::string& name, int revision, const std::string& format,
                          const std::string& more) {
        const auto path = dir / ("gemma-table-" + name + ".ninferno");
        std::ofstream(path) << "x";
        std::ofstream(path.string() + ".conversion.json")
            << R"({"components": {"text": {"config": {"model_type": "gemma4_text")" << more
            << R"(}}}, "methods": [{"parameters": ["text/token_embedding"], "format": ")" << format
            << R"("}, {"parameters": ["text/output_head"], "format": ")" << format << R"("}]})";
        std::ofstream(path.string() + ".revision") << revision << "\n";
        return path;
    };
    check(!cache_current(made("two", 16, "bf16", "")),
          "a BF16 embedding beside the head's at revision 16 is converted again");
    check(cache_current(made("one", 16, "bf16", R"(, "embedding_scale_at_run_time": true)")),
          "one kept once is current");
    check(cache_current(made("q8", 16, "q8_g32_fp16", "")), "a quantized one too");
    check(cache_current(made("short", 16, "bf16", R"(, "head_rows": 4096)")),
          "a head of a few rows has its own");
    check(cache_current(made("now", kCacheRevision, "bf16", "")), "and one this converter made");
}

// Revision 16: Gemma 4 12B from a GGUF, made without its suppress_tokens.
void gemma4_suppressed(const std::filesystem::path& dir) {
    using ninferno::convert::cache_current;
    using ninferno::convert::kCacheRevision;
    const auto made = [&](const std::string& name, int revision, int layers, int hidden,
                          bool gguf) {
        const auto path = dir / ("gemma-" + name + ".ninferno");
        std::ofstream(path) << "x";
        std::ofstream(path.string() + ".revision") << revision << "\n";
        std::ofstream(path.string() + ".conversion.json")
            << R"({"components": {"text": {"config": {"model_type": "gemma4_text", )"
            << R"("num_hidden_layers": )" << layers << R"(, "hidden_size": )" << hidden << "}}}, "
            << (gguf ? R"("gguf": {}, )" : "") << R"("methods": []})";
        return path;
    };
    check(!cache_current(made("12b", 14, 48, 3840, true)),
          "Gemma 4 12B from a GGUF, made without its suppressed tokens, is converted again");
    check(cache_current(made("12b-hf", 14, 48, 3840, false)),
          "one from a safetensors checkpoint has them and is current");
    check(cache_current(made("31b", 14, 60, 5376, true)), "another Gemma 4 is current");
    check(cache_current(made("now", kCacheRevision, 48, 3840, true)),
          "one made at this revision is current");
}

std::string stamp_text(const std::filesystem::path& artifact) {
    std::ifstream in(artifact.string() + ".revision");
    std::string line;
    std::getline(in, line);
    return line;
}

// Revision 12: an artifact that drafts and holds no head, where the ranking is found (this tree's)
// and where it is not.
void lost_ranking(const std::filesystem::path& dir) {
    using namespace ninferno::convert;
    const std::string now = std::to_string(kCacheRevision);
    const auto hide       = [](bool hidden) {
        ranking_dirs_for_test(hidden ? std::optional(std::vector<std::filesystem::path>{})
                                           : std::nullopt);
    };
    const auto cwd = std::filesystem::current_path();
    std::filesystem::current_path(dir); // resolve_ranking looks in the working directory's tree
    for (const std::string drafter : {"mtp", "dflash", "dflash2"}) {
        for (const int revision : {8, 10, 11}) {
            const auto name = drafter + "-" + std::to_string(revision);
            const auto path = artifact(dir, "lost-" + name, revision,
                                       drafter + "/layers/0/attention/query", "q4_g64_fp16");
            check(!cache_current(path) && !cache_serves(path) &&
                      outdated_text(path).find("full output head") != std::string::npos,
                  "without a head it is converted again: " + name);
            check(cached_revision(path) == revision && full_head_warning(path).empty(),
                  "and keeps its stamp: " + name);
            hide(true);
            check(cache_serves(path) && cached_revision(path) == revision,
                  "a plan without the ranking takes it as it is: " + name);
            check(cache_current(path) && stamp_text(path) == now + " no-ranking" &&
                      full_head_warning(path).find("as when it was converted") != std::string::npos,
                  "a start without the ranking serves it, stamped and warned of: " + name);
            hide(false);
            check(!cache_current(path) && !cache_serves(path) &&
                      full_head_warning(path).find("fetch or convert") != std::string::npos,
                  "one that finds it converts it again by the stamp: " + name);
        }
    }
    // Asked for so, in a conversion of its own.
    const auto asked = artifact(dir, "lost-asked", 11, "mtp/layers/0/attention/query", "bf16");
    std::ofstream(asked.string() + ".options") << "--vocab q8\n--no-proposal\n";
    check(cache_current(asked) && stamp_text(asked) == now, "--no-proposal's full head is current");
    // Revision 11's Q4 is no rule for later ones: --drafter-quant q8 keeps a companion in Q8.
    const auto wide =
        artifact_of(dir, "wide-11", 11, {"dflash/layers/0/attention/query", "proposal/head"},
                    "q8_g32_fp16", R"({"domain": "indexed", "rows": 57344})");
    check(cache_current(wide), "a companion in Q8 at revision 11 is current");
    // A head an earlier revision made otherwise, and no ranking to make it anew by: served, and
    // left for a start that finds one.
    const auto older =
        artifact_of(dir, "older-10", 10, {"mtp/layers/0/attention/query", "proposal/head"},
                    "ggml_q6_k", R"({"domain": "indexed", "rows": 57344})");
    hide(true);
    check(cache_current(older) && stamp_text(older) == "10",
          "an older head is served without the ranking and keeps its stamp");
    hide(false);
    check(!cache_current(older) && outdated_text(older).find("revision 10") != std::string::npos,
          "and made anew with it");
    std::filesystem::current_path(cwd);
}

// #1433: the sidecars of an artifact that is gone (a user or a disk clean-up removed the
// .ninferno) are removed, exactly those of that one output, so the conversion runs again; a real
// artifact, a resumable conversion or a live writer keeps them.
void orphan_sidecars(const std::filesystem::path& dir) {
    namespace fs = std::filesystem;
    using ninferno::convert::remove_orphan_sidecars;
    fs::remove_all(dir);
    fs::create_directories(dir / "target-resources");
    const auto touch    = [&](const std::string& name) { std::ofstream(dir / name) << "x"; };
    const auto there    = [&](const std::string& name) { return fs::exists(dir / name); };
    const std::string a = "d.dflash_published.q8.ninferno";
    const std::vector<std::string> sidecars = {
        ".conversion.json", ".options",  ".options-id",       ".snapshot-resources",
        ".revision",        ".source",   ".speculation.json", ".spec_profile.json",
        ".part-0001",       ".part-0002"};
    // The issue's state: no artifact, its report, options and the drafters' target-resources/.
    for (const auto& s : sidecars) { touch(a + s); }
    // Not its sidecars: another output's, a name that only starts like one, a user's file.
    const std::vector<std::string> others = {"d.dflash_published.q8.ninferno2.options",
                                             "e.ninferno.options",
                                             "d.dflash_published.q8.ninferno.bak",
                                             "d.dflash_published.q8.ninferno.part-x1",
                                             "e.ninferno",
                                             "target-resources/tokenizer.json"};
    for (const auto& other : others) { touch(other); }
    auto removed = remove_orphan_sidecars(dir / a);
    check(removed.size() == sidecars.size(), "every sidecar of the missing artifact is removed (" +
                                                 std::to_string(removed.size()) + ")");
    check(std::none_of(sidecars.begin(), sidecars.end(),
                       [&](const std::string& s) { return there(a + s); }),
          "none of them is left");
    check(std::all_of(others.begin(), others.end(), there),
          "nothing else in the directory is touched");

    // A partial set (a clean-up that took the artifact and its report): the rest goes too.
    touch(a + ".options");
    touch(a + ".revision");
    removed = remove_orphan_sidecars(dir / a);
    check(removed == std::vector<std::string>{a + ".options", a + ".revision"},
          "a partial set of sidecars is removed");
    check(remove_orphan_sidecars(dir / a).empty(), "and nothing is left to remove after");

    // A complete artifact keeps everything: the conversion still refuses to write over it.
    touch(a);
    touch(a + ".conversion.json");
    touch(a + ".options");
    check(remove_orphan_sidecars(dir / a).empty() && there(a) && there(a + ".conversion.json") &&
              there(a + ".options"),
          "a present artifact keeps its sidecars");
    fs::remove(dir / a);

    // A complete artifact split in parts keeps its parts and sidecars.
    touch(a);
    touch(a + ".part-0001");
    check(remove_orphan_sidecars(dir / a).empty() && there(a + ".part-0001") &&
              there(a + ".conversion.json"),
          "a present artifact keeps its parts");
    fs::remove(dir / a);
    fs::remove(dir / (a + ".part-0001"));

    // A --consume-source conversion's journal or a named partial file resumes it: left alone.
    for (const char* resumable : {".journal", ".partial"}) {
        touch(a + resumable);
        check(remove_orphan_sidecars(dir / a).empty() && there(a + ".conversion.json") &&
                  there(a + resumable),
              std::string("a resumable conversion's files are kept (") + resumable + ")");
        fs::remove(dir / (a + resumable));
    }
    // The inputs a --consume-source run records before its journal are never taken as stale.
    touch(a + ".journal.inputs");
    removed = remove_orphan_sidecars(dir / a);
    check(removed.size() == 2 && there(a + ".journal.inputs"),
          "a consume run's recorded inputs are kept");
    fs::remove(dir / (a + ".journal.inputs"));

    // A writer creating it (or a part of it) now holds its temporary locked: nothing is touched
    // under it, however old the temporary.
    const auto old = fs::file_time_type::clock::now() - std::chrono::hours(2);
    for (const std::string temporary :
         {"." + a + ".Ab12Cd.tmp", "." + a + ".part-0001.Ef34Gh.tmp"}) {
        touch(a + ".conversion.json");
        touch(temporary);
        fs::last_write_time(dir / temporary, old);
        const int fd = ninferno::sys::open(dir / temporary, O_RDONLY | O_CLOEXEC);
        check(fd >= 0 && ninferno::sys::lock(fd, true) == 0, "the temporary is locked");
        check(remove_orphan_sidecars(dir / a).empty() && there(a + ".conversion.json"),
              "a live writer's output keeps its files (" + temporary + ")");
        if (fd >= 0) { ninferno::sys::close(fd); }
        // Released and old (the writer died): the report is stale again; the temporary is the
        // writer's own to sweep (ArtifactWriter::remove_stale_temporaries).
        removed = remove_orphan_sidecars(dir / a);
        check(removed == std::vector<std::string>{a + ".conversion.json"} && there(temporary),
              "once released the sidecars go, the temporary stays (" + temporary + ")");
        fs::remove(dir / temporary);
    }
    // An unlocked temporary written within the hour (a writer on a file system without locks).
    touch(a + ".conversion.json");
    touch("." + a + ".Ij56Kl.tmp");
    check(remove_orphan_sidecars(dir / a).empty() && there(a + ".conversion.json"),
          "a young unlocked temporary keeps the files");
    fs::remove(dir / ("." + a + ".Ij56Kl.tmp"));

    // A symlinked artifact whose target is not there now (a drive not mounted) is not gone.
    std::error_code link_error;
    fs::create_symlink(dir / "elsewhere" / a, dir / a, link_error);
    if (!link_error) {
        check(remove_orphan_sidecars(dir / a).empty() && there(a + ".conversion.json"),
              "a dangling symlink artifact keeps its sidecars");
        fs::remove(dir / a);
    }
    fs::remove_all(dir);
}

} // namespace

int main() {
    namespace fs   = std::filesystem;
    const auto dir = fs::temp_directory_path() /
                     ("ninferno_cache_revision_" + std::to_string(ninferno::sys::pid()));
    fs::remove_all(dir);
    fs::create_directories(dir);
    using ninferno::convert::cache_current;
    using ninferno::convert::cached_revision;
    using ninferno::convert::kCacheRevision;
    inkling2_scales(dir);
    experts_apart(dir);
    gemma4_suppressed(dir);
    gemma4_table_twice(dir);
    const auto text = artifact(dir, "text", 3, "text/output_head", "bf16");
    check(cache_current(text), "a text-only artifact at revision 3 is current");
    check(cached_revision(text) == kCacheRevision, "and is stamped the current revision");
    check(cache_current(artifact(dir, "text-4", 4, "text/output_head", "bf16")),
          "a text-only artifact at revision 4 is current");
    const auto bf16 = artifact(dir, "bf16", 3, "dflash/layers/0/attention/query", "bf16");
    check(!cache_current(bf16) && ninferno::convert::unquantized_drafter_attention(bf16),
          "a BF16 DFlash drafter at revision 3 is converted again");
    check(cached_revision(bf16) == 3, "and keeps its stamp");
    check(!cache_current(artifact(dir, "bf16-2", 3, "dflash2/layers/1/attention/query", "bf16")),
          "a BF16 DFlash2 drafter too");
    // Revision 6: a Qwen DFlash companion without a proposal head is converted again (it takes
    // one, the ranking found in this tree). Revision 11: a DFlash2 companion too.
    check(!cache_current(artifact(dir, "q8", 3, "dflash/layers/0/attention/query", "q8_g32_fp16")),
          "a Q8 DFlash drafter without a proposal head at revision 3 is converted again");
    for (const int revision : {3, 10}) {
        check(!cache_current(artifact(dir, "q8-2-" + std::to_string(revision), revision,
                                      "dflash2/layers/0/attention/query", "q8_g32_fp16")),
              "a Q8 DFlash2 drafter without a proposal head at revision " +
                  std::to_string(revision) + " is converted again");
    }
    check(cache_current(artifact(dir, "q8-2-now", kCacheRevision,
                                 "dflash2/layers/0/attention/query", "q8_g32_fp16")),
          "one converted without a head at this revision (--no-proposal) is current");
    lost_ranking(dir);
    check(cache_current(artifact(dir, "q8-head", 3, "proposal/head", "q4_g64_fp16")),
          "an artifact with a proposal head and no companion at revision 3 is current");
    // Revision 5: the GGUF dense default (qwen3_5_bf16) left the companion BF16 through
    // revision 4 (unsloth/Qwen3.6-27B-GGUF + z-lab/Qwen3.6-27B-DFlash).
    check(!cache_current(artifact(dir, "gguf4", 4, "dflash/layers/0/attention/query", "bf16")),
          "a BF16 DFlash drafter at revision 4 is converted again");
    check(!cache_current(
              artifact(dir, "gguf4-q8", 4, "dflash/layers/0/attention/query", "q8_g32_fp16")),
          "a Q8 drafter without a proposal head at revision 4 is converted again");
    check(!cache_current(artifact(dir, "rev5", 5, "dflash/layers/0/attention/query", "q8_g32_fp16")),
          "a companion without a proposal head at revision 5 is converted again");
    check(cache_current(
              artifact(dir, "new", kCacheRevision, "dflash/layers/0/attention/query", "bf16")),
          "this revision is current");
    // Revision 13: the MTP block a Qwen4 checkpoint left in BF16 is stored in Q8.
    {
        const auto report = [&](const std::string& name, const std::string& type,
                                const std::string& text_format, const std::string& mtp_format) {
            const auto path = dir / (name + ".ninferno");
            std::ofstream(path) << "x";
            std::ofstream(path.string() + ".revision") << 12 << "\n";
            std::ofstream(path.string() + ".conversion.json")
                << R"({"components": {"text": {"config": {"model_type": ")" << type
                << R"("}, "proposal": {"domain": "indexed", "rows": 98304}}}, "methods": [)"
                << R"({"parameters": ["proposal/head"], "format": "q4_g64_fp16"},)"
                << R"({"parameters": ["text/layers/0/moe/experts/0/down"], "format": ")"
                << text_format << R"("}, {"parameters": ["mtp/layers/0/moe/experts/0/down"], )"
                << R"("format": ")" << mtp_format << R"("}]})";
            return path;
        };
        const auto wide = report("mtp-bf16", "qwen4_moe_text", "nvfp4", "bf16");
        check(!cache_current(wide) && cached_revision(wide) == 12,
              "a Qwen4 MTP block in BF16 at revision 12 is converted again");
        check(cache_current(report("mtp-q8", "qwen4_moe_text", "nvfp4", "q8_g32_fp16")),
              "one in Q8 is current");
        check(cache_current(report("mtp-all-bf16", "qwen4_moe_text", "bf16", "bf16")),
              "one of a model kept in BF16 is current");
        check(cache_current(report("mtp-qwen36", "qwen3_5_moe_text", "nvfp4", "bf16")),
              "another family's is current");
    }
    // Revision 9: a GGUF's tokenizer pair from one source (#1218): an artifact converted from a
    // GGUF (its report's "gguf" summary) is converted again, a checkpoint's is current.
    {
        const auto gguf = dir / "gguf8.ninferno";
        std::ofstream(gguf) << "x";
        std::ofstream(gguf.string() + ".revision") << 8 << "\n";
        std::ofstream(gguf.string() + ".conversion.json")
            << R"({"components": {"text": {"config": {"model_type": "llama"}}}, "methods": [], )"
            << R"("gguf": {"file": "m.gguf"}})";
        check(!cache_current(gguf),
              "an artifact converted from a GGUF at revision 8 is converted again");
        check(cached_revision(gguf) == 8, "and keeps its stamp");
        const auto plain = dir / "plain8.ninferno";
        std::ofstream(plain) << "x";
        std::ofstream(plain.string() + ".revision") << 8 << "\n";
        std::ofstream(plain.string() + ".conversion.json")
            << R"({"components": {"text": {"config": {"model_type": "llama"}}}, "methods": []})";
        check(cache_current(plain), "a checkpoint's artifact at revision 8 is current");
    }
    // Revision 10: a Qwen4 GGUF's rebuilt tokenizer declares no normalizer: an artifact converted
    // from a qwen4exp GGUF at revision 9 is converted again, another GGUF's is current.
    {
        const auto report = [&](const std::string& name, const std::string& architecture) {
            const auto path = dir / (name + ".ninferno");
            std::ofstream(path) << "x";
            std::ofstream(path.string() + ".revision") << 9 << "\n";
            std::ofstream(path.string() + ".conversion.json")
                << R"({"components": {"text": {"config": {"model_type": "qwen4_moe_text"}}}, )"
                << R"("methods": [], "gguf": {"architecture": ")" << architecture << R"("}})";
            return path;
        };
        const auto qwen4 = report("qwen4-9", "qwen4exp");
        check(!cache_current(qwen4),
              "an artifact converted from a Qwen4 GGUF at revision 9 is converted again");
        check(cached_revision(qwen4) == 9, "and keeps its stamp");
        check(cache_current(report("qwen35-9", "qwen35")),
              "an artifact converted from another GGUF at revision 9 is current");
    }
    // Revision 8: a head serving MTP and DFlash leads with MTP's own rows (drafter_rows).
    const std::vector<std::string> both{"mtp/layers/0/attention/query",
                                        "dflash/layers/0/attention/query", "proposal/head"};
    check(!cache_current(artifact_of(dir, "rev7-both", 7, both, "q8_g32_fp16",
                                     R"({"domain": "indexed", "rows": 147456})")),
          "a head serving MTP and DFlash without MTP's rows at revision 7 is converted again");
    check(cache_current(artifact_of(
              dir, "rev7-rows", 7, both, "q4_g64_fp16",
              R"({"domain": "indexed", "rows": 147456, "drafter_rows": {"mtp": 57344}})")),
          "one with MTP's rows at revision 7 is current");
    check(cache_current(artifact_of(dir, "rev7-mtp", 7,
                                    {"mtp/layers/0/attention/query", "proposal/head"},
                                    "q4_g64_fp16", R"({"domain": "indexed", "rows": 57344})")),
          "an MTP-only head at revision 7 is current (its rows are MTP's)");
    // Revision 11: a head kept in the file's blocks wider than Q4 is converted again.
    const auto head_in = [&](const std::string& format) {
        return cache_current(artifact_of(dir, "rev10-" + format, 10,
                                         {"mtp/layers/0/attention/query", "proposal/head"}, format,
                                         R"({"domain": "indexed", "rows": 57344})"));
    };
    check(!head_in("ggml_q6_k") && !head_in("q8_g32_fp16") && !head_in("bf16") &&
              head_in("ggml_q4_k") && head_in("q4_g64_fp16"),
          "a proposal head in Q6_K or Q8 at revision 10 is converted again, one in Q4 is current");
    // A companion drafter wider than Q4 too, whatever its head is in.
    const auto companion_in = [&](const std::string& drafter, const std::string& format) {
        const auto path = dir / ("rev10-" + drafter + "-" + format + ".ninferno");
        std::ofstream(path) << "x";
        std::ofstream(path.string() + ".revision") << 10 << "\n";
        std::ofstream(path.string() + ".conversion.json")
            << R"({"components": {"text": {"config": {"model_type": "qwen3_5_text"}, )"
            << R"("proposal": {"domain": "indexed", "rows": 57344}}}, "methods": [)"
            << R"({"parameters": ["proposal/head"], "format": "ggml_q4_k"}, {"parameters": [")"
            << drafter << R"(/layers/0/attention/query"], "format": ")" << format << R"("}]})";
        return cache_current(path);
    };
    check(!companion_in("dflash", "q8_g32_fp16") && !companion_in("dflash", "bf16") &&
              !companion_in("dflash2", "q8_g32_fp16") && companion_in("dflash", "q4_g64_fp16"),
          "a companion drafter in Q8 at revision 10 is converted again, one in Q4 is current");
    // Revision 7: MTP layers take the default head too; revision 6's head was DFlash's alone.
    check(!cache_current(artifact(dir, "mtp5", 5, "mtp/layers/0/attention/query", "q8_g32_fp16")),
          "MTP layers without a head at revision 5 are converted again");
    check(!cache_current(artifact(dir, "rev6", 6, "dflash/layers/0/attention/query", "q8_g32_fp16")),
          "a DFlash companion without a head at revision 6 is converted again");
    check(cache_current(artifact_of(dir, "rev6-head", 6,
                                    {"dflash/layers/0/attention/query", "proposal/head"},
                                    "q4_g64_fp16")),
          "a DFlash companion with its revision 6 head and no MTP layers is current");
    check(
        cache_current(artifact_of(
            dir, "rev5-head", 5, {"mtp/layers/0/attention/query", "proposal/head"}, "q4_g64_fp16")),
        "MTP layers with a head made before revision 6 (--proposal: every drafter's) are current");
    check(!cache_current(artifact(dir, "old", 2, "text/output_head", "bf16")), "revision 2 is not");

    // The pre-conversion budget of the default proposal head (convert::planned_proposal_bytes):
    // Qwen3.5-9B Q4_K_M with z-lab's DFlash drafter keeps 163,840 rows of its Q6_K head in Q4
    // (2,176 B a row of the file's 3,360) and their int32 token ids (Codex on #170).
    check(ninferno::convert::planned_proposal_bytes(834355200.0, 5117970432.0, 0.0, {1372703744.0},
                                                    248320,
                                                    4096) == 163840ULL * 2176 + 163840ULL * 4,
          "the planned proposal head counts its rows and their token ids");
    // Qwen3.8-27B UD-Q4_K_S with its DFlash2 drafter in Q4 and its MTP layer: DFlash2 reads the
    // whole head, MTP its leading rows.
    {
        const auto planned = ninferno::convert::planned_proposal(1042944000.0, 15.9e9, 0.3e9,
                                                                 {0.95e9, "dflash2"}, 248320, 5120);
        check(planned.rows.of("dflash2") == 180224 && planned.rows.of("mtp") == 114688 &&
                  planned.rows.of("dflash") == 0 && planned.rows.q4 &&
                  planned.bytes == 180224ULL * (2720 + 4),
              "a DFlash2 companion asks its rows of the head");
        const auto shallow = ninferno::convert::planned_proposal(1042944000.0, 2e9, 0.1e9,
                                                                 {30e9, "dflash2"}, 248320, 5120);
        check(shallow.rows.of("mtp") != 0 &&
                  shallow.bytes == shallow.rows.of("dflash2") * (2720 + 4) &&
                  shallow.rows.of("dflash2") >= shallow.rows.of("mtp"),
              "DFlash2 reads all the rows another drafter asked the head for");
        // Q4_K's blocks (UD-IQ3_XXS's head: 2,880 B a row) are too near Q4's to be rounded again.
        using ninferno::QType;
        using ninferno::convert::proposal_requantized;
        const auto kept =
            ninferno::convert::planned_proposal(248320.0 * 2880, 11.4e9, 0.3e9, {}, 248320, 5120);
        check(!kept.rows.q4 && kept.bytes == kept.rows.of("mtp") * (2880 + 4) &&
                  proposal_requantized(QType::GGML_Q6_K) &&
                  proposal_requantized(QType::GGML_Q5_K) && proposal_requantized(QType::BF16) &&
                  !proposal_requantized(QType::GGML_Q4_K),
              "a head in narrow blocks keeps them");
    }
    // A BF16 checkpoint's head (no stored bytes known) as its default recipe stores it: the MoE's
    // (qwen3_6_35b_a3b) Q6, the dense one's (qwen3_5_bf16) BF16 (Codex on #170). The rows kept are
    // Q4 of either, so as many of them pay.
    {
        using namespace ninferno::convert;
        check(qwen3_5_recipe_head_format(qwen3_5_checkpoint_recipe(true)) == ninferno::QType::Q6_G64_FP16 &&
                  qwen3_5_recipe_head_format(qwen3_5_checkpoint_recipe(false)) == ninferno::QType::BF16,
              "the default recipes' head formats");
        const auto moe   = planned_proposal_bytes(0, 5e9, 0.0, {0.9e9}, 248320, 2048, true);
        const auto dense = planned_proposal_bytes(0, 5e9, 0.0, {0.9e9}, 248320, 2048, false);
        check(dense != 0 && moe == dense, "an unquantized checkpoint's rows are priced as stored");
    }

    // A checkpoint replaced at the same path changes the stamp of what its conversion read; an
    // artifact converted before stamps were kept is stamped on first sight, not converted again.
    using ninferno::convert::source_changed;
    using ninferno::convert::source_stamp;
    const auto weights = dir / "model.safetensors";
    std::ofstream(weights) << "weights";
    std::ofstream(dir / "config.json") << "{}";
    const auto before = source_stamp(dir, {weights, dir / "config.json"});
    check(!source_changed(text, before) && fs::exists(text.string() + ".source"),
          "an unstamped artifact is stamped, not changed");
    check(!source_changed(text, source_stamp(dir, {dir / "config.json", weights})),
          "the same files in another order are the same source");
    fs::create_directories(dir / "sub");
    const auto spelled = dir / "sub" / "..";
    check(!source_changed(text, source_stamp(spelled, {spelled / "model.safetensors",
                                                       spelled / "config.json"})),
          "another spelling of the directory is the same source");
    fs::remove(weights);
    check(!source_changed(text, source_stamp(dir, {weights, dir / "config.json"})),
          "weights removed (--consume-source) are no change");
    std::ofstream(weights) << "other weights";
    check(source_changed(text, source_stamp(dir, {weights, dir / "config.json"})),
          "weights of another size are another source");
    fs::remove(weights);
    std::ofstream(dir / "model-00001-of-00002.safetensors") << "shard";
    check(source_changed(text, source_stamp(dir, {dir / "model-00001-of-00002.safetensors",
                                                  dir / "config.json"})),
          "a new file is another source");
    fs::remove(dir / "model-00001-of-00002.safetensors");
    fs::remove(dir / "config.json");
    check(source_changed(text, source_stamp(dir, {})), "a configuration file gone is a change");
    fs::remove_all(dir);

    // A local commit: a commit id itself, else the one a ref records (refs/<revision>, "main"
    // when none is asked); nothing for a missing ref or a recorded path.
    {
        using ninferno::convert::local_commit;
        const fs::path repo = fs::temp_directory_path() / "ninferno_local_commit_test";
        fs::remove_all(repo);
        fs::create_directories(repo / "refs");
        const std::string id(40, 'a');
        std::ofstream(repo / "refs" / "main") << "c0ffee\n";
        std::ofstream(repo / "refs" / "bad") << "../x";
        check(local_commit(repo, "") == std::optional<std::string>("c0ffee") &&
                  local_commit(repo, "main") == std::optional<std::string>("c0ffee"),
              "the ref's commit, main by default");
        check(local_commit(repo, id) == std::optional<std::string>(id), "a commit id names itself");
        check(!local_commit(repo, "dev") && !local_commit(repo, "bad"),
              "no ref, or a recorded path: no commit");
        fs::remove_all(repo);
    }
    // A conversion's name: <gguf stem>[.vision].<recipe>.ninferno.
    {
        using ninferno::convert::converted_name;
        const auto text = converted_name("m-UD-Q4_K_M.qwen3_5_bf16.ninferno");
        const auto vis  = converted_name("dir/m-Q8_0.vision.qwen3_5_q8.ninferno");
        check(text && text->stem == "m-UD-Q4_K_M" && !text->vision && text->recipe == "qwen3_5_bf16" &&
                  text->label == "UD-Q4_K_M",
              "a text conversion's stem, recipe and label");
        check(vis && vis->stem == "m-Q8_0" && vis->vision && vis->recipe == "qwen3_5_q8" &&
                  vis->label == "Q8_0",
              "a --vision conversion");
        check(!converted_name("m.gguf") && !converted_name("plain.ninferno"),
              "another name is no conversion's");
    }
    // Where a model's artifacts go (#691): beside it, else NInferno's own cache under a key of the
    // directory's absolute path, the same for every spelling of one directory.
    {
        using ninferno::convert::artifact_cache_dirs;
        const fs::path root = fs::temp_directory_path() / "ninferno_cache_dirs_test";
        fs::remove_all(root);
        fs::create_directories(root / "a" / "b");
        fs::create_directories(root / "xdg");
#ifdef _WIN32
        const char* variable = "LOCALAPPDATA";
#else
        const char* variable = "XDG_CACHE_HOME";
#endif
        const std::string saved = ninferno::sys::env(variable);
        const auto put          = [&](const std::string& value) {
#ifdef _WIN32
            return _putenv_s(variable, value.c_str()) == 0;
#else
            return value.empty() ? unsetenv(variable) == 0
                                 : setenv(variable, value.c_str(), 1) == 0;
#endif
        };
        const bool set   = put((root / "xdg").string());
        const auto one   = artifact_cache_dirs(root / "a");
        const auto again = artifact_cache_dirs(root / "a" / "b" / "..");
        const auto other = artifact_cache_dirs(root / "a" / "b");
        check(one.beside == root / "a" / ".ninferno-cache", "beside: <dir>/.ninferno-cache");
        check(set && !one.own.empty() && one.own.parent_path().filename() == "converted" &&
                  one.own.filename().string().size() == 16,
              "own: <cache_dir>/converted/<16 hex digits>");
        check(one.own == again.own, "one directory, one key, however spelled");
        check(one.own != other.own, "another directory, another key");
        // A bare GGUF name's directory is "": the current directory's key, not a shared constant.
        const auto bare = artifact_cache_dirs(fs::path());
        check(!bare.own.empty() && bare.own == artifact_cache_dirs(fs::current_path()).own,
              "a bare file name keys the current directory");
#ifdef _WIN32
        // Case-insensitive names: one key for any casing of the path (#975 review).
        std::string upper = (root / "a").string();
        for (char& c : upper) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
        check(artifact_cache_dirs(fs::path(upper)).own == one.own, "one key for any casing");
        // A tail that does not exist yet keeps the caller's casing in weakly_canonical.
        check(artifact_cache_dirs(fs::path(upper) / "MISSING").own ==
                  artifact_cache_dirs(root / "a" / "missing").own,
              "one key for any casing of a missing tail");
#else
        // A symlink to the directory resolves to it: one key for both spellings (#975 review).
        std::error_code link_ec;
        fs::create_directory_symlink(root / "a", root / "link", link_ec);
        check(link_ec || artifact_cache_dirs(root / "link").own == one.own,
              "one key through a symlink");
#endif
        put(saved);
        fs::remove_all(root);
    }
    // The epoch (#1398): a conversion an older release would misread (from a qwen4exp GGUF) is
    // written to a tree of its own beside the legacy one; every lookup takes that tree first, and
    // an older release's walk of <repo>/ninferno never sees it.
    {
        namespace cv        = ninferno::convert;
        const fs::path root = fs::temp_directory_path() /
                              ("ninferno_cache_epoch_" + std::to_string(ninferno::sys::pid()));
        fs::remove_all(root);
        const auto epoch_name = [](const std::string& prefix, int epoch) {
            return prefix + std::to_string(epoch);
        };
        check(ninferno::hub_conversion_epoch("ninferno") == 0 &&
                  ninferno::hub_conversion_epoch(epoch_name("ninferno-r", cv::kCacheEpoch)) ==
                      cv::kCacheEpoch &&
                  !ninferno::hub_conversion_epoch("ninferno-r") &&
                  !ninferno::hub_conversion_epoch("ninferno-rx") &&
                  !ninferno::hub_conversion_epoch("ninferno-r-1") &&
                  !ninferno::hub_conversion_epoch("snapshots"),
              "a hub repository's conversion directories by name");
        {
            const fs::path cache = "m/.ninferno-cache";
            check(cv::local_conversion_dir(cache, cv::kCacheEpoch) ==
                          cache / "epochs" / epoch_name("r", cv::kCacheEpoch) &&
                      cv::local_conversion_dir(cache, 0) == cache,
                  "a local cache's epoch directory: <cache>/epochs/r<N>");
            check(cv::local_cache_of(cv::local_conversion_dir(cache, cv::kCacheEpoch)) == cache &&
                      cv::local_cache_of(cache) == cache &&
                      cv::local_cache_of(cache / "epochs" / epoch_name("r", cv::kCacheEpoch + 1)) ==
                          cache / "epochs" / epoch_name("r", cv::kCacheEpoch + 1) &&
                      cv::local_cache_of(cache / epoch_name("r", cv::kCacheEpoch)) ==
                          cache / epoch_name("r", cv::kCacheEpoch),
                  "the cache of an epoch's directory; none above this build's epoch");
        }

        // Which sources move: a qwen4exp GGUF (a file, or the directory holding it), nothing else.
        const auto repo = root / "hub" / "models--org--q-GGUF";
        const std::string commit(40, 'c');
        const auto snapshot = repo / "snapshots" / commit;
        gguf_of(snapshot / "q-Q4_K_M.gguf", "qwen4exp");
        gguf_of(snapshot / "o-Q4_K_M.gguf", "qwen35");
        gguf_of(root / "lone" / "q.gguf", "qwen4exp");
        fs::create_directories(root / "checkpoint");
        std::ofstream(root / "checkpoint" / "config.json") << "{}";
        std::ofstream(root / "checkpoint" / "model.safetensors") << "x";
        check(cv::kCacheEpoch >= 10 &&
                  cv::conversion_epoch(snapshot / "q-Q4_K_M.gguf") == cv::kCacheEpoch &&
                  cv::conversion_epoch(root / "lone") == cv::kCacheEpoch,
              "a qwen4exp GGUF converts at the epoch");
        check(cv::conversion_epoch(snapshot / "o-Q4_K_M.gguf") == 0 &&
                  cv::conversion_epoch(root / "checkpoint") == 0 &&
                  cv::conversion_epoch(root / "missing.gguf") == 0,
              "another GGUF, a checkpoint and nothing readable stay in the legacy tree");

        // Where a start writes its conversion (acquire_model).
        const auto epoch_root = repo / epoch_name("ninferno-r", cv::kCacheEpoch);
        cv::FetchResult fetched;
        fetched.repo     = "org/q-GGUF";
        fetched.commit   = commit;
        fetched.snapshot = snapshot;
        fetched.model    = snapshot / "q-Q4_K_M.gguf";
        check(cv::conversion_home(fetched) == epoch_root / commit,
              "a qwen4exp GGUF's conversion goes to <repo>/ninferno-r<epoch>/<commit>");
        fetched.model = snapshot / "o-Q4_K_M.gguf";
        check(cv::conversion_home(fetched) == repo / "ninferno" / commit,
              "another GGUF's stays in <repo>/ninferno/<commit>");
        fetched.commit.clear();
        fetched.snapshot = root / "lone";
        fetched.model    = root / "lone" / "q.gguf";
        check(cv::conversion_home(fetched) ==
                  cv::local_conversion_dir(root / "lone", cv::kCacheEpoch),
              "a URL's beside its file, in epochs/r<epoch>/");

        // The download removed: a conversion of the same file in both trees (the legacy one an
        // older release's), and one in a newer release's epoch.
        fs::remove_all(repo / "snapshots");
        fs::create_directories(repo / "refs");
        std::ofstream(repo / "refs" / "main") << commit << "\n";
        const std::string name = "q-Q4_K_M.qwen4_gguf.ninferno";
        const auto epoch_dir   = epoch_root / commit;
        const auto legacy_dir  = repo / "ninferno" / commit;
        const auto newer_dir   = repo / epoch_name("ninferno-r", cv::kCacheEpoch + 1) / commit;
        for (const auto& [dir, components] :
             {std::pair{epoch_dir, R"({"text": {}, "dflash": {}})"},
              std::pair{legacy_dir, R"({"text": {}})"}, std::pair{newer_dir, R"({"text": {}})"}}) {
            fs::create_directories(dir);
            std::ofstream(dir / name) << "x";
            std::ofstream(dir / (name + ".conversion.json"))
                << R"({"components": )" << components << "}";
        }
        check(cv::hub_conversion_roots(repo) ==
                  std::vector<fs::path>{epoch_root, repo / "ninferno"},
              "the epoch's tree first, the legacy one last, a newer release's never");
        const auto kept = cv::kept_artifact(root / "hub", "org/q-GGUF", "", "Q4_K_M", "");
        check(kept && *kept == epoch_dir / name, "the kept lookup prefers the epoch's conversion");
        const auto drafted =
            cv::cached_conversion_with_drafters(root / "hub", "org/q-GGUF", "", "Q4_K_M");
        check(drafted && *drafted == epoch_dir / name,
              "what a start serves with drafters is the epoch's conversion, not the legacy one");
        // v0.1.0-beta.2 walks <repo>/ninferno recursively (its ninferno-ui) or a commit's
        // directory in it (its converter): it finds its own conversion and nothing else.
        std::vector<fs::path> legacy_walk;
        for (const auto& entry : fs::recursive_directory_iterator(repo / "ninferno")) {
            if (entry.path().extension() == ".ninferno") { legacy_walk.push_back(entry.path()); }
        }
        check(legacy_walk == std::vector<fs::path>{legacy_dir / name},
              "an older release's walk never sees the epoch's conversion");
        // Another model of the repository under the same label, converted by its name (#1777): a
        // start that names the label does not get it, whether the label's own conversion is there
        // or not; its name does.
        const std::string small = "q-0.6B-Q4_K_M.qwen4_gguf.ninferno";
        std::ofstream(epoch_dir / small) << "x";
        std::ofstream(epoch_dir / (small + ".conversion.json"))
            << R"({"components": {"text": {}, "dflash": {}}})";
        std::ofstream(epoch_dir / (small + ".by-name")) << "\n";
        const auto kept_as = [&](const std::string& quant) {
            const auto found = cv::kept_artifact(root / "hub", "org/q-GGUF", "", quant, "");
            return found ? found->filename().string() : std::string();
        };
        check(kept_as("Q4_K_M") == name && kept_as("4bit") == name && kept_as("") == name &&
                  kept_as("q-0.6B-Q4_K_M") == small && kept_as("old/q-0.6b-q4_k_m") == small,
              "a conversion taken by its name answered to a label, or not to its name");
        fs::rename(epoch_dir / name, epoch_dir / "kept.aside");
        fs::remove_all(legacy_dir);
        check(kept_as("Q4_K_M").empty() && kept_as("").empty() &&
                  !cv::cached_conversion_with_drafters(root / "hub", "org/q-GGUF", "", "Q4_K_M"),
              "with the label's own conversion gone, another model's was taken for it");
        fs::rename(epoch_dir / "kept.aside", epoch_dir / name);
        for (const char* suffix : {"", ".conversion.json", ".by-name"}) {
            fs::remove(epoch_dir / (small + suffix));
        }
        fs::create_directories(legacy_dir);
        std::ofstream(legacy_dir / name) << "x";
        std::ofstream(legacy_dir / (name + ".conversion.json"))
            << R"({"components": {"text": {}}})";
        const auto stamp = cv::conversions_stamp(root / "hub", "org/q-GGUF");
        std::ofstream(epoch_dir / name) << "written again";
        check(cv::conversions_stamp(root / "hub", "org/q-GGUF") != stamp,
              "the conversions' stamp covers the epoch's tree");
        // With the epoch's tree gone, the legacy conversion is the one kept.
        fs::remove_all(epoch_root);
        const auto legacy = cv::kept_artifact(root / "hub", "org/q-GGUF", "", "Q4_K_M", "");
        check(legacy && *legacy == legacy_dir / name &&
                  cv::hub_conversion_roots(repo) == std::vector<fs::path>{repo / "ninferno"},
              "without an epoch's tree, the legacy conversion");

        // A local cache directory: its epoch's subdirectory first, then itself.
        const auto cache = root / "lone" / ".ninferno-cache";
        fs::create_directories(cv::local_conversion_dir(cache, cv::kCacheEpoch));
        check(cv::local_conversion_dirs(cache) ==
                  std::vector<fs::path>{cv::local_conversion_dir(cache, cv::kCacheEpoch), cache},
              "a local cache's epoch directory first");

        // commit_conversion: the newest tree with a match decides; several there are refused,
        // not resolved by the legacy copy; a label only the legacy tree holds is found there.
        {
            const auto other  = root / "hub" / "models--org--w-GGUF";
            const auto newest = cv::hub_conversion_root(other, cv::kCacheEpoch) / commit;
            const auto old    = other / "ninferno" / commit;
            const auto put    = [](const fs::path& dir, const std::string& file) {
                fs::create_directories(dir);
                std::ofstream(dir / file) << "x";
                std::ofstream(dir / (file + ".conversion.json")) << "{}";
            };
            put(newest, "w-Q4_K_M.r.ninferno");
            put(newest, "w-Q4_0.r.ninferno");
            put(old, "w-Q4_K_M.r.ninferno");
            put(old, "w-Q8_0.r.ninferno");
            check(!cv::commit_conversion(other, commit, "", "4bit", ""),
                  "two 4-bit conversions in the epoch's tree: none, not the legacy one");
            const auto q4 = cv::commit_conversion(other, commit, "", "Q4_K_M", "");
            const auto q8 = cv::commit_conversion(other, commit, "", "Q8_0", "");
            check(q4 && *q4 == newest / "w-Q4_K_M.r.ninferno" && q8 &&
                      *q8 == old / "w-Q8_0.r.ninferno",
                  "an exact label in the epoch's tree; one only the legacy tree holds, there");
        }

        // v0.1.0-beta.2's ninferno-ui lists a --models-dir as below (08c371369 App::local_json:
        // two levels deep), and plans a snapshot's .ninferno only with a .ninferno-cache parent:
        // neither ever meets an epoch's artifact, of a GGUF in the models directory itself or one
        // level down; each still meets its own legacy one.
        {
            const auto models = root / "models";
            std::vector<fs::path> legacy, epoch;
            for (const auto& home : {models, models / "sub"}) {
                gguf_of(home / "q.gguf", "qwen4exp");
                const auto beside = home / ".ninferno-cache";
                const auto moved =
                    cv::local_conversion_dir(beside, cv::conversion_epoch(home / "q.gguf"));
                for (const auto& dir : {beside, moved}) {
                    fs::create_directories(dir);
                    std::ofstream(dir / "q.qwen4_gguf.ninferno") << "x";
                }
                legacy.push_back(beside / "q.qwen4_gguf.ninferno");
                epoch.push_back(moved / "q.qwen4_gguf.ninferno");
            }
            std::vector<fs::path> listed;
            std::error_code ec;
            for (auto it = fs::recursive_directory_iterator(
                     models, fs::directory_options::skip_permission_denied, ec);
                 it != fs::recursive_directory_iterator(); it.increment(ec)) {
                if (ec) { break; }
                if (it.depth() >= 2) { it.disable_recursion_pending(); }
                const auto& path = it->path();
                if (it->is_regular_file(ec) && path.extension() == ".ninferno") {
                    listed.push_back(path);
                }
            }
            std::sort(listed.begin(), listed.end());
            std::sort(legacy.begin(), legacy.end());
            check(listed == legacy,
                  "beta.2's --models-dir listing never meets an epoch's artifact");
            check(std::none_of(epoch.begin(), epoch.end(),
                               [](const fs::path& p) {
                                   return p.parent_path().filename() == ".ninferno-cache";
                               }),
                  "nor its plan of a snapshot's conversions");
        }
        fs::remove_all(root);
    }
    orphan_sidecars(fs::temp_directory_path() /
                    ("ninferno_orphan_sidecars_" + std::to_string(ninferno::sys::pid())));
    if (failures == 0) { std::cout << "cache revision: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
