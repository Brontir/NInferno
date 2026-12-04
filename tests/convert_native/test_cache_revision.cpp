// Which cached artifacts revisions 4 to 8 convert again: an artifact of any recipe whose DFlash
// companion drafter kept its attention projections unquantized (revision 4: qwen3_5_published;
// revision 5: qwen3_5_bf16, the dense Qwen3.5 GGUF default, too), and one with a DFlash /
// DFlash2 companion and no proposal head (revision 6), and one with MTP layers and no head or
// revision 6's DFlash-only head (revision 7), and one whose head serves MTP and DFlash without
// MTP's own leading rows (revision 8), and one converted from a GGUF (revision 9: its tokenizer
// pair from one source), and one converted from a Qwen4 GGUF (revision 10: no normalizer); not a
// text-only one. A current older artifact is stamped current, so its
// report is read once. The stamp of what a conversion read tells a checkpoint replaced at the same
// path.

#include "convert/acquire.h"
#include "convert/cache.h"
#include "convert/checks.h"
#include "convert/fetch.h"
#include "convert/qwen3_5.h"
#include "core/sys.h"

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
    // one, the ranking found in this tree); DFlash2 takes none.
    check(!cache_current(artifact(dir, "q8", 3, "dflash/layers/0/attention/query", "q8_g32_fp16")),
          "a Q8 DFlash drafter without a proposal head at revision 3 is converted again");
    check(cache_current(artifact(dir, "q8-2", 3, "dflash2/layers/0/attention/query", "q8_g32_fp16")),
          "a Q8 DFlash2 drafter at revision 3 is current");
    check(cache_current(artifact(dir, "q8-head", 3, "proposal/head", "ggml_q6_k")) ,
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
    check(cache_current(artifact(dir, "new", 10, "dflash/layers/0/attention/query", "bf16")),
          "revision 10 is current");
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
            std::ofstream(path.string() + ".revision")
                << 9
                << "
                   ";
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
              dir, "rev7-rows", 7, both, "q8_g32_fp16",
              R"({"domain": "indexed", "rows": 147456, "drafter_rows": {"mtp": 57344}})")),
          "one with MTP's rows at revision 7 is current");
    check(cache_current(artifact_of(dir, "rev7-mtp", 7,
                                    {"mtp/layers/0/attention/query", "proposal/head"},
                                    "q8_g32_fp16", R"({"domain": "indexed", "rows": 57344})")),
          "an MTP-only head at revision 7 is current (its rows are MTP's)");
    // Revision 7: MTP layers take the default head too; revision 6's head was DFlash's alone.
    check(!cache_current(artifact(dir, "mtp5", 5, "mtp/layers/0/attention/query", "q8_g32_fp16")),
          "MTP layers without a head at revision 5 are converted again");
    check(!cache_current(artifact(dir, "rev6", 6, "dflash/layers/0/attention/query", "q8_g32_fp16")),
          "a DFlash companion without a head at revision 6 is converted again");
    check(cache_current(artifact_of(dir, "rev6-head", 6,
                                    {"dflash/layers/0/attention/query", "proposal/head"},
                                    "q8_g32_fp16")),
          "a DFlash companion with its revision 6 head and no MTP layers is current");
    check(cache_current(artifact_of(dir, "rev5-head", 5,
                                    {"mtp/layers/0/attention/query", "proposal/head"},
                                    "q8_g32_fp16")),
          "MTP layers with a head made before revision 6 (--proposal: every drafter's) are current");
    check(!cache_current(artifact(dir, "old", 2, "text/output_head", "bf16")), "revision 2 is not");

    // The pre-conversion budget of the default proposal head (convert::planned_proposal_bytes):
    // Qwen3.5-9B Q4_K_M with z-lab's DFlash drafter keeps 147,456 rows of its Q6_K head (3,360 B a
    // row) and their int32 token ids (Codex on #170).
    check(ninferno::convert::planned_proposal_bytes(834355200.0, 5117970432.0, 0.0, 1372703744.0,
                                                    248320, 4096) ==
              147456ULL * 3360 + 147456ULL * 4,
          "the planned proposal head counts its rows and their token ids");
    // A BF16 checkpoint's head (no stored bytes known) as its default recipe stores it: the MoE's
    // (qwen3_6_35b_a3b) Q6, the dense one's (qwen3_5_bf16) BF16 (Codex on #170). The MoE's smaller
    // head is a smaller share of the round: more rows than a BF16 head would get.
    {
        using namespace ninferno::convert;
        check(qwen3_5_recipe_head_format(qwen3_5_checkpoint_recipe(true)) == ninferno::QType::Q6_G64_FP16 &&
                  qwen3_5_recipe_head_format(qwen3_5_checkpoint_recipe(false)) == ninferno::QType::BF16,
              "the default recipes' head formats");
        const auto moe   = planned_proposal_bytes(0, 5e9, 0.0, 0.9e9, 248320, 2048, true);
        const auto dense = planned_proposal_bytes(0, 5e9, 0.0, 0.9e9, 248320, 2048, false);
        check(dense != 0 && moe > dense, "the MoE checkpoint's head priced at its recipe's Q6");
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
    if (failures == 0) { std::cout << "cache revision: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}
