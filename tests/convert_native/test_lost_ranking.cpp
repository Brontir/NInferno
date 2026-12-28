// A model whose drafters lack their short output head because the token ranking was not found
// (DECISIONS 230), through the whole acquisition: a hub cache on disk (offline) holding a small
// Qwen 3.5 checkpoint with its MTP layer, started by a program that finds the ranking and by one
// that does not, in turns.
//   - a start without the ranking converts the model with the full head, warns once where it looked
//     and what that costs, and warns in one line on every later start;
//   - a start that finds the ranking converts such an artifact again, once, and says why; one an
//     earlier NInferno left without a head and without a word too;
//   - with the download gone the artifact is served as it is, after a warning;
//   - an artifact with its head, one asked for without it (--no-proposal) and one no short head
//     pays for are converted once and served silently.
// CPU, no hub.

#include "artifact/reader.h"
#include "convert/acquire.h"
#include "convert/cache.h"
#include "convert/drafters.h"
#include "support/temp_dir.h"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace cv = ninferno::convert;

int failures = 0;

void check(bool ok, const std::string& what) {
    if (!ok) {
        std::cerr << "FAIL " << what << std::endl;
        ++failures;
    }
}

constexpr std::uint64_t kVocab = 24576; // three steps of a short head's rows (kDraftHeadRowStep)
constexpr const char* kRepo    = "org/tiny-qwen";
constexpr const char* kCommit  = "c0ffee0123456789abcdef0123456789abcdef01";
constexpr const char* kRanking = "ranking.train.counts.i64";

using Specs = std::vector<std::pair<std::string, std::vector<std::uint64_t>>>;

void write_safetensors(const fs::path& path, const Specs& specs) {
    std::string header   = "{";
    std::uint64_t offset = 0;
    for (const auto& [name, shape] : specs) {
        std::uint64_t bytes = 2;
        std::string dims;
        for (const auto d : shape) {
            bytes *= d;
            dims += (dims.empty() ? "" : ",") + std::to_string(d);
        }
        header += (offset ? "," : "") + std::string("\"") + name +
                  "\":{\"dtype\":\"BF16\",\"shape\":[" + dims + "],\"data_offsets\":[" +
                  std::to_string(offset) + "," + std::to_string(offset + bytes) + "]}";
        offset += bytes;
    }
    header += "}";
    while (header.size() % 8) { header += " "; }
    std::ofstream out(path, std::ios::binary);
    const std::uint64_t length = header.size();
    out.write(reinterpret_cast<const char*>(&length), 8);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    std::vector<std::uint16_t> values(offset / 2);
    std::uint32_t state = 7;
    for (auto& value : values) {
        state = state * 1664525u + 1013904223u;
        // A small BF16 value: sign, exponent 120..127, a random mantissa.
        value = static_cast<std::uint16_t>(
            ((state >> 31) << 15) | ((120u + ((state >> 24) & 7u)) << 7) | ((state >> 8) & 0x7Fu));
    }
    out.write(reinterpret_cast<const char*>(values.data()), static_cast<std::streamsize>(offset));
}

// One attention layer and the MTP layer, 64 wide: the head is nearly all a round reads.
void write_checkpoint(const fs::path& dir) {
    fs::create_directories(dir);
    const std::uint64_t h = 64, inter = 128, heads = 2, kv = 1, d = 32;
    std::ofstream(dir / "config.json") << R"({"architectures": ["Qwen3_5ForCausalLM"],
        "hidden_act": "silu", "attention_bias": false, "attn_output_gate": true,
        "hidden_size": 64, "vocab_size": )"
                                       << kVocab << R"(, "num_hidden_layers": 1,
        "layer_types": ["full_attention"], "max_position_embeddings": 4096,
        "tie_word_embeddings": false, "rms_norm_eps": 1e-06, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 32, "intermediate_size": 128,
        "rope_parameters": {"rope_type": "default", "mrope_interleaved": true,
                            "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25,
                            "rope_theta": 10000000},
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false})";
    std::string vocab;
    for (std::uint64_t i = 0; i < kVocab; ++i) {
        vocab += (i ? ",\"t" : "\"t") + std::to_string(i) + "\":" + std::to_string(i);
    }
    std::ofstream(dir / "tokenizer.json")
        << R"({"version": "1.0", "added_tokens": [], "model": {"type": "BPE", "vocab": {)" << vocab
        << R"(}, "merges": []}})";
    std::ofstream(dir / "tokenizer_config.json") << R"({"bos_token": "t1", "eos_token": "t2"})";
    std::ofstream(dir / "chat_template.jinja")
        << "{% for message in messages %}{{ message.content }}{% endfor %}";
    std::ofstream(dir / "generation_config.json") << R"({"bos_token_id": 1, "eos_token_id": 2})";
    Specs specs{{"model.embed_tokens.weight", {kVocab, h}},
                {"lm_head.weight", {kVocab, h}},
                {"model.norm.weight", {h}},
                {"mtp.fc.weight", {h, 2 * h}},
                {"mtp.pre_fc_norm_embedding.weight", {h}},
                {"mtp.pre_fc_norm_hidden.weight", {h}},
                {"mtp.norm.weight", {h}}};
    for (const std::string p : {"model.layers.0.", "mtp.layers.0."}) {
        specs.insert(specs.end(), {{p + "input_layernorm.weight", {h}},
                                   {p + "post_attention_layernorm.weight", {h}},
                                   {p + "self_attn.q_proj.weight", {2 * heads * d, h}},
                                   {p + "self_attn.k_proj.weight", {kv * d, h}},
                                   {p + "self_attn.v_proj.weight", {kv * d, h}},
                                   {p + "self_attn.o_proj.weight", {h, heads * d}},
                                   {p + "self_attn.q_norm.weight", {d}},
                                   {p + "self_attn.k_norm.weight", {d}},
                                   {p + "mlp.gate_proj.weight", {inter, h}},
                                   {p + "mlp.up_proj.weight", {inter, h}},
                                   {p + "mlp.down_proj.weight", {h, inter}}});
    }
    write_safetensors(dir / "model.safetensors", specs);
}

// A few tokens take nearly every count: a short head pays. `counted` false: no token has any, and
// none does.
void write_ranking(const fs::path& dir, bool counted = true) {
    fs::create_directories(dir);
    std::vector<std::int64_t> counts(kVocab, counted ? 1 : 0);
    for (std::size_t i = 0; counted && i < 4096; ++i) { counts[i] = 100000; }
    std::ofstream(dir / kRanking, std::ios::binary)
        .write(reinterpret_cast<const char*>(counts.data()),
               static_cast<std::streamsize>(counts.size() * sizeof(std::int64_t)));
}

std::string text_of(const fs::path& path) {
    std::ifstream in(path);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

struct Start {
    bool converted = false;
    bool head      = false; // the artifact holds a proposal head
    fs::path artifact;
    std::vector<std::string> warnings;
    std::string again; // "converting ... again: ..."

    [[nodiscard]] bool silent() const { return !converted && warnings.empty() && again.empty(); }

    [[nodiscard]] bool warned(const std::string& part) const {
        return warnings.size() == 1 && warnings.front().find(part) != std::string::npos;
    }
};

struct Bench {
    fs::path work;

    // A start of the model by a program that looks for rankings in `rankings` alone.
    [[nodiscard]] Start start(const fs::path& rankings, bool full_head = false) const {
        cv::ranking_dirs_for_test(std::vector<fs::path>{rankings});
        Start out;
        cv::AcquireOptions options;
        options.fetch.cache              = work / "hub";
        options.reuse                    = true;
        options.convert.proposal_default = !full_head;
        options.log                      = [&](const std::string& line) {
            if (line.starts_with("warning: ")) { out.warnings.push_back(line); }
            if (line.starts_with("converting ") && line.find(" again: ") != std::string::npos) {
                out.again += line;
            }
        };
        options.convert.log = options.log;
        const auto acquired = cv::acquire_model(kRepo, options);
        out.converted       = acquired.conversion.has_value();
        out.artifact        = acquired.artifact;
        const ninferno::artifact::Reader reader(out.artifact);
        out.head = reader.directory().bindings.contains("proposal/head");
        check(reader.directory().components.contains("mtp"), "the artifact keeps its MTP layer");
        return out;
    }

    [[nodiscard]] fs::path stamp(const Start& start) const {
        return start.artifact.string() + ".revision";
    }
};

const std::string kNow = std::to_string(cv::kCacheRevision);

} // namespace

int main() {
#ifdef _WIN32
    _putenv_s("HF_HUB_OFFLINE", "1");
#else
    setenv("HF_HUB_OFFLINE", "1", 1);
#endif
    const TempDir scratch("ninferno_lost_ranking");
    const auto& work = scratch.path();
    const Bench bench{work};
    const auto repo = work / "hub" / "models--org--tiny-qwen", snapshots = repo / "snapshots";
    write_checkpoint(snapshots / kCommit);
    fs::create_directories(repo / "refs");
    std::ofstream(repo / "refs" / "main") << kCommit;
    const auto with = work / "with", without = work / "without", bare = work / "bare";
    write_ranking(with);
    write_ranking(bare, false);
    // The working directory is the first place looked in: not this repository's tree.
    fs::create_directories(work / "empty");
    fs::current_path(work / "empty");

    // Case 1: converted where no ranking is found.
    auto now = bench.start(without);
    check(now.converted && !now.head,
          "without the ranking the model is converted with its full head");
    check(now.warned(kRanking) && now.warned(without.string()) &&
              now.warned((work / "empty" / "tools" / "spec" / "rankings").string()) &&
              now.warned("mtp") && now.warned("lengthens every round"),
          "the conversion warns where it looked and what that costs");
    check(text_of(bench.stamp(now)) == kNow + " no-ranking\n", "the artifact is stamped so");
    check(cv::cached_revision(now.artifact) == cv::kCacheRevision,
          "an older release reads the revision of that stamp");

    // Case 3: such an artifact started again where the ranking is not found either.
    for (int i = 0; i < 2; ++i) {
        now = bench.start(without);
        check(!now.converted && now.again.empty() && now.warned("as when it was converted") &&
                  now.warned(without.string()),
              "a later start without the ranking serves it after one warning");
    }

    // Case 2: started where the ranking is found: converted again, once.
    now = bench.start(with);
    check(now.converted && now.head && now.warnings.empty() &&
              now.again.find("read the full output head") != std::string::npos,
          "a start that finds the ranking converts the artifact again and says why: " + now.again);
    check(text_of(bench.stamp(now)) == kNow + "\n", "the new artifact carries the plain stamp");
    check(bench.start(with).silent(), "once");
    check(bench.start(without).silent(),
          "one with its head is served silently without the ranking");

    // The same for what an earlier NInferno left without a head and without a word, at any
    // revision.
    for (const int revision : {8, 10, 11}) {
        fs::remove_all(repo / "ninferno");
        (void)bench.start(without);
        const auto name = " (revision " + std::to_string(revision) + ")";
        std::ofstream(bench.stamp(now)) << revision << "\n";
        now = bench.start(without);
        check(!now.converted && now.warnings.size() == 1 &&
                  text_of(bench.stamp(now)) == kNow + " no-ranking\n",
              "an earlier NInferno's artifact without a head is stamped so without the ranking" +
                  name);
        std::ofstream(bench.stamp(now)) << revision << "\n";
        now = bench.start(with);
        check(now.converted && now.head, "and converted again where the ranking is found" + name);
        check(bench.start(with).silent(), "once" + name);
    }

    // The full head asked for (--no-proposal): its own conversion, never made anew for that.
    now = bench.start(with, true);
    check(now.converted && !now.head && now.warnings.empty(), "--no-proposal keeps the full head");
    std::ofstream(bench.stamp(now)) << 11 << "\n";
    now = bench.start(with, true);
    check(now.silent() && !now.head && text_of(bench.stamp(now)) == kNow + "\n",
          "and is served as asked, an earlier NInferno's too");
    now = bench.start(without, true);
    check(now.silent(), "without a warning where the ranking is not found");

    // No short head pays for this ranking: the conversion that finds it answers that once.
    fs::remove_all(repo / "ninferno");
    (void)bench.start(without);
    now = bench.start(bare);
    check(now.converted && !now.head && now.warnings.empty() &&
              text_of(bench.stamp(now)) == kNow + "\n",
          "a ranking no short head pays for leaves the full one");
    check(bench.start(bare).silent(), "and the model is not converted again for it");

    // The download gone: nothing to convert from.
    fs::remove_all(repo / "ninferno");
    (void)bench.start(without);
    fs::remove_all(snapshots);
    now = bench.start(with);
    check(!now.converted && !now.head && now.warned("fetch or convert the model again"),
          "with the download gone the artifact is served after a warning");
    now = bench.start(without);
    check(!now.converted && now.warned("as when it was converted"),
          "and where the ranking is not found");

    fs::current_path(fs::temp_directory_path()); // out of the directory removed now
    if (failures == 0) { std::cout << "lost ranking: ok\n"; }
    return failures == 0 ? 0 : 1;
}
