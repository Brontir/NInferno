// Checks ninferno::text::Tokenizer against fixtures written by tools/text/tokenizer_fixtures.py.
//
//     test_tokenizer <model dir> [<model dir> ...]
//
// Each model directory holds tokenizer.json, optionally tokenizer_config.json, and fixture.json
// with reference ids and decoded strings from the Hugging Face `tokenizers` library. Every text
// must encode to exactly the reference ids (with and without special tokens) and every
// reference id sequence must decode to exactly the reference string. Exit status is non-zero
// on any mismatch. Without arguments only the built-in refusal and pattern checks run.

#include "text/encoded_runs.h"
#include "text/kept_build.h"
#include "text/onig_unicode.h"
#include "text/onig_unicode_tables.h"
#include "text/pattern.h"
#include "text/tokenizer.h"
#include "text/tokenizer_ids.h"
#include "support/files.h"

#include <nlohmann/json.hpp>

#include <utf8proc/utf8proc.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

using Json  = nlohmann::json;
using Clock = std::chrono::steady_clock;
namespace fs = std::filesystem;
using ninferno::text::Pattern;
using ninferno::text::ByteSpan;
using ninferno::text::EncodedRun;
using ninferno::text::EncodedRuns;
using ninferno::text::EncodeOptions;
using ninferno::text::Tokenizer;

constexpr int kReportedMismatches = 4;

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

std::string escaped(const std::string& text, std::size_t limit = 60) {
    const std::string dumped = Json(text).dump(-1, ' ', false, Json::error_handler_t::replace);
    return dumped.size() > limit ? dumped.substr(0, limit) + "...\"" : dumped;
}

std::string describe(const Tokenizer& tokenizer, const std::vector<int>& ids, std::size_t at) {
    std::string out;
    const std::size_t begin = at >= 3 ? at - 3 : 0;
    const std::size_t end   = std::min(ids.size(), at + 4);
    for (std::size_t i = begin; i < end; ++i) {
        const auto token = tokenizer.id_to_token(ids[i]);
        out += (i == at ? " >" : " ") + std::to_string(ids[i]) + ":" +
               escaped(token.value_or("?"), 24);
    }
    return out.empty() ? " (end)" : out;
}

struct ModelResult {
    int texts          = 0;
    int checks         = 0;
    int mismatches     = 0;
    std::size_t bytes  = 0;
    double encode_secs = 0;
};

class ModelCheck {
public:
    ModelCheck(const Tokenizer& tokenizer, std::string model) : tokenizer_(tokenizer), model_(std::move(model)) {}

    void ids(const std::string& what, const std::vector<int>& got, const Json& expected) {
        ++result.checks;
        const auto want = expected.get<std::vector<int>>();
        if (got == want) { return; }
        std::size_t at = 0;
        while (at < got.size() && at < want.size() && got[at] == want[at]) { ++at; }
        report(what + ": ids differ at index " + std::to_string(at) + " (got " +
               std::to_string(got.size()) + ", want " + std::to_string(want.size()) + ")\n      want" +
               describe(tokenizer_, want, at) + "\n      got " + describe(tokenizer_, got, at));
    }

    void text(const std::string& what, const std::string& got, const Json& expected) {
        ++result.checks;
        const auto want = expected.get<std::string>();
        if (got == want) { return; }
        std::size_t at = 0;
        while (at < got.size() && at < want.size() && got[at] == want[at]) { ++at; }
        const std::size_t from = at >= 16 ? at - 16 : 0;
        report(what + ": decoded text differs at byte " + std::to_string(at) + "\n      want " +
               escaped(want.substr(from, 48)) + "\n      got  " + escaped(got.substr(from, 48)));
    }

    void failure(const std::string& what, const std::exception& ex) {
        ++result.checks;
        report(what + ": threw " + ex.what());
    }

    ModelResult result;

private:
    void report(const std::string& message) {
        if (result.mismatches++ < kReportedMismatches) {
            std::cout << "  MISMATCH " << model_ << " " << message << "\n";
        }
    }

    const Tokenizer& tokenizer_;
    std::string model_;
};

bool check_model(const fs::path& dir) {
    const std::string name = dir.filename().string();
    const std::string config =
        fs::exists(dir / "tokenizer_config.json") ? read_file(dir / "tokenizer_config.json") : "";
    const auto load_start = Clock::now();
    std::optional<Tokenizer> loaded;
    try {
        loaded.emplace(read_file(dir / "tokenizer.json"), config);
    } catch (const std::exception& ex) {
        std::cout << name << ": REFUSED " << ex.what() << "\n";
        return false;
    }
    const Tokenizer& tokenizer = *loaded;
    const double load_secs     = seconds_since(load_start);
    const auto ids = ninferno::text::tokenizer_id_count(read_file(dir / "tokenizer.json"), "");
    if (ids && *ids != tokenizer.vocab_size()) {
        std::cout << name << ": " << *ids << " ids counted, " << tokenizer.vocab_size() << " are\n";
        return false;
    }
    const Json fixture         = Json::parse(read_file(dir / "fixture.json"));

    ModelCheck check(tokenizer, name);
    for (const Json& item : fixture.at("cases")) {
        const std::string label = item.at("name").get<std::string>();
        const std::string text  = item.at("text").get<std::string>();
        ++check.result.texts;
        try {
            const auto start     = Clock::now();
            const auto ids       = tokenizer.encode(text, false);
            const double elapsed = seconds_since(start);
            if (label.starts_with("corpus:")) {
                // Best of three runs, so a scheduler hiccup does not decide the figure.
                double best = elapsed;
                for (int run = 0; run < 2; ++run) {
                    const auto again = Clock::now();
                    (void)tokenizer.encode(text, false);
                    best = std::min(best, seconds_since(again));
                }
                check.result.bytes += text.size();
                check.result.encode_secs += best;
            }
            check.ids(label + " encode", ids, item.at("ids"));
            check.ids(label + " encode+special", tokenizer.encode(text, true), item.at("ids_special"));
            const auto special = item.at("ids_special").get<std::vector<int>>();
            const auto plain   = item.at("ids").get<std::vector<int>>();
            check.text(label + " decode", tokenizer.decode(special, false), item.at("decoded"));
            check.text(label + " decode skip", tokenizer.decode(special, true), item.at("decoded_skip"));
            check.text(label + " decode plain", tokenizer.decode(plain, false), item.at("decoded_plain"));
        } catch (const std::exception& ex) {
            check.failure(label, ex);
        }
    }
    for (const Json& item : fixture.value("decode_cases", Json::array())) {
        const std::string label = item.at("name").get<std::string>();
        const auto ids          = item.at("ids").get<std::vector<int>>();
        try {
            check.text(label, tokenizer.decode(ids, false), item.at("decoded"));
            check.text(label + " skip", tokenizer.decode(ids, true), item.at("decoded_skip"));
        } catch (const std::exception& ex) {
            check.failure(label, ex);
        }
    }

    const ModelResult& r = check.result;
    const double mbps    = r.encode_secs > 0 ? static_cast<double>(r.bytes) / 1e6 / r.encode_secs : 0;
    std::printf("%-16s %-44s texts %3d  checks %4d  mismatches %d  encode %.1f MB/s (%.2f MB)  load %.2f s\n",
                name.c_str(), fixture.value("repo", std::string{}).c_str(), r.texts, r.checks,
                r.mismatches, mbps, static_cast<double>(r.bytes) / 1e6, load_secs);
    return r.mismatches == 0;
}

// An overflow check (EncodeOptions::overflow_check_only) stops once the pieces' bytes prove the
// text needs more ids than max_tokens; the count it answers is the bounded encoding's, a text
// within the limit encodes exactly as without it, and a vocabulary that can drop a character
// gets no bound.
bool check_overflow_check() {
    // A byte fallback over every byte: each byte of a piece has a token, so the bound holds.
    Json vocab = {{"a", 0}, {"b", 1}, {"ab", 2}};
    for (int byte = 0; byte < 256; ++byte) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        vocab[name] = 3 + byte;
    }
    const Tokenizer tokenizer(
        Json{{"model",
              {{"type", "BPE"}, {"byte_fallback", true}, {"vocab", vocab}, {"merges", {"a b"}}}}}
            .dump());
    const auto encode = [&](const Tokenizer& t, const std::string& text, std::size_t limit,
                            bool check) {
        return t
            .encode_with_boundaries(
                text, {}, EncodeOptions{.max_tokens = limit, .overflow_check_only = check})
            .input_ids;
    };
    const std::size_t over = encode(tokenizer, std::string(1U << 20, 'a'), 1001, true).size();
    const std::string text = "abababa";
    const bool exact =
        encode(tokenizer, text, 100, true) == tokenizer.encode_with_boundaries(text, {}).input_ids;
    const std::size_t bounded = encode(tokenizer, std::string(500, 'b'), 100, false).size();
    const std::size_t early   = encode(tokenizer, std::string(500, 'b'), 100, true).size();
    // Without a token for every byte a character can vanish (no unk token): no bound, no early
    // stop.
    const Tokenizer dropping(
        R"({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]}})");
    const std::size_t dropped = encode(dropping, std::string(5000, 'c'), 10, true).size();
    const bool ok = over == 1001 && exact && bounded == 100 && early == 100 && dropped == 0;
    if (!ok) {
        std::cout << "  OVERFLOW CHECK over=" << over << " bounded=" << bounded
                  << " early=" << early << " exact=" << exact << " dropped=" << dropped << "\n";
    }
    return ok;
}

// The runs encoded last (EncodeOptions::kept) are read back for the same run alone: not for the
// same bytes at the other end of a control token, quoted instead of written by the template, or
// left unfinished at a limit.
bool check_kept_runs() {
    // Metaspace marks the text's first run and no later one; "[x]" is a token in what the template
    // writes and three letters in a quotation; and every byte has a token, so a limit can stop.
    Json vocab = {{"\u2581", 0},   {"a", 1}, {"b", 2}, {"ab", 3},
                  {"\u2581ab", 4}, {"[", 5}, {"x", 6}, {"]", 7}};
    for (int byte = 0; byte < 256; ++byte) {
        char name[8];
        std::snprintf(name, sizeof(name), "<0x%02X>", byte);
        vocab[name] = 8 + byte;
    }
    Json json;
    json["model"]         = {{"type", "BPE"},
                             {"byte_fallback", true},
                             {"vocab", vocab},
                             {"merges", {"a b", "\u2581 ab"}}};
    json["pre_tokenizer"] = {{"type", "Metaspace"},
                             {"replacement", "\u2581"},
                             {"prepend_scheme", "first"},
                             {"split", false}};
    json["added_tokens"]  = Json::array(
        {Json{{"id", 264}, {"content", "<s>"}, {"special", true}, {"normalized", false}},
          Json{{"id", 265}, {"content", "[x]"}, {"special", false}, {"normalized", true}}});
    const Tokenizer tokenizer(json.dump());

    bool ok           = true;
    const auto expect = [&](bool condition, const std::string& what) {
        if (!condition) { std::cout << "  KEPT RUNS " << what << "\n"; }
        ok &= condition;
    };
    const std::string run = "abababababababababab[x]abababababababababab";

    struct Text {
        std::string text;
        std::vector<ByteSpan> quoted;
        std::vector<std::size_t> cuts;
    };

    const std::vector<Text> texts{{run, {}, {0, 5, 6, 20, run.size()}},
                                  {"<s>" + run, {}, {3, 7, 8, 26}},
                                  {run, {{0, run.size()}}, {21, 22}},
                                  {"<s>" + run + "<s>" + run, {{3, 3 + run.size()}}, {25, 60}}};
    const auto encode = [&](const Text& text, EncodedRuns* kept, std::size_t limit = 1000) {
        return tokenizer.encode_with_boundaries(
            text.text, text.cuts,
            {.max_tokens = limit, .overflow_check_only = limit != 1000, .kept = kept}, text.quoted);
    };
    const auto same = [](const auto& a, const auto& b) {
        return a.input_ids == b.input_ids &&
               std::equal(a.boundaries.begin(), a.boundaries.end(), b.boundaries.begin(),
                          b.boundaries.end(), [](const auto& x, const auto& y) {
                              return x.exact_frontier == y.exact_frontier &&
                                     x.stable_frontier == y.stable_frontier;
                          });
    };
    std::vector<std::vector<int>> all;
    for (const Text& text : texts) { all.push_back(encode(text, nullptr).input_ids); }
    expect(all[0] != all[2] && std::vector<int>(all[1].begin() + 1, all[1].end()) != all[0],
           "the same run encodes alike everywhere: the texts test nothing");
    for (const std::size_t first : {0U, 1U, 2U, 3U}) {
        EncodedRuns kept;
        (void)encode(texts[first], &kept, 4); // unfinished
        for (int round = 0; round < 2; ++round) {
            for (std::size_t i = 0; i < texts.size(); ++i) {
                const Text& text = texts[(first + i) % texts.size()];
                expect(same(encode(text, &kept), encode(text, nullptr)),
                       "changed the encoding of " + escaped(text.text));
            }
        }
    }

    // What is found is what was kept, and only by its text, the way it was encoded and its cuts.
    EncodedRuns kept;
    const auto mark = [](int id) {
        return std::make_shared<const EncodedRun>(EncodedRun{.ids = {id}, .cuts = {}});
    };
    const std::vector<std::size_t> cut{7};
    kept.keep(run, 1, {}, mark(77));
    expect(tokenizer.encode_with_boundaries(run, {}, {.kept = &kept}).input_ids == all[0],
           "read a run that was encoded in another way");
    kept.keep(run, 3, {}, mark(78));
    expect(tokenizer.encode_with_boundaries(run, {}, {.kept = &kept}).input_ids ==
               std::vector<int>{78},
           "a run that is kept was encoded again");
    expect(!kept.find(run, 3, cut) && !kept.find(run + "a", 3, {}) && !kept.find("ab", 3, {}),
           "found what nobody kept");
    kept.keep(run, 3, cut, mark(79));
    expect(kept.find(run, 3, cut)->ids.front() == 79 && kept.find(run, 3, {})->ids.front() == 78,
           "mistook the cuts of a run");

    // Room for two: the one used longest ago goes, and one that is larger than all of it never
    // comes in.
    const auto name = [](int i) { return std::string(100, static_cast<char>('a' + i)); };
    EncodedRuns one;
    one.keep(name(0), 0, {}, mark(0));
    EncodedRuns two(2 * one.bytes());
    two.keep(name(0), 0, {}, mark(0));
    two.keep(name(1), 0, {}, mark(1));
    (void)two.find(name(0), 0, {});
    two.keep(name(2), 0, {}, mark(2));
    two.keep(std::string(1000, 'z'), 0, {}, mark(3));
    expect(two.find(name(0), 0, {}) && !two.find(name(1), 0, {}) && two.find(name(2), 0, {}) &&
               two.bytes() == 2 * one.bytes(),
           "gave up another than the one used longest ago");

    // Requests that share them and crowd one another out.
    EncodedRuns shared(4 * one.bytes());
    std::atomic<int> wrong = 0;
    std::vector<std::thread> workers;
    for (int worker = 0; worker < 4; ++worker) {
        workers.emplace_back([&, worker] {
            for (int i = 0; i < 400; ++i) {
                const std::string text = "<s>" + name((i * 7 + worker) % 9) + run;
                wrong += tokenizer.encode_with_boundaries(text, {}, {.kept = &shared}).input_ids !=
                         tokenizer.encode_with_boundaries(text, {}).input_ids;
            }
        });
    }
    for (std::thread& worker : workers) { worker.join(); }
    expect(wrong == 0 && shared.bytes() <= 4 * one.bytes(),
           "requests at once read one another's runs");
    return ok;
}

// Constructs that must be refused rather than tokenized wrongly, and settings read past.
bool check_refusals() {
    const std::string model =
        R"("model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]})";
    const std::vector<std::pair<std::string, std::string>> cases = {
        {R"({"model": {"type": "WordPiece", "vocab": {}}})", "WordPiece"},
        {R"({"normalizer": {"type": "BertNormalizer"}, )" + model + "}", "BertNormalizer"},
        {R"({"pre_tokenizer": {"type": "Whitespace"}, )" + model + "}", "Whitespace"},
        {R"({"decoder": {"type": "CTC"}, )" + model + "}", "CTC"},
        {R"({"post_processor": {"type": "RobertaProcessing"}, )" + model + "}", "RobertaProcessing"},
        {R"({"pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(a)\\1"}, "behavior": "Isolated"}, )" + model + "}", "escape"},
        {R"({"pre_tokenizer": {"type": "Split", "pattern": {"Regex": "(?<=a)b"}, "behavior": "Isolated"}, )" + model + "}", "lookbehind"},
        {R"({"pre_tokenizer": {"type": "Split", "pattern": {"Regex": "\\p{Han}+"}, "behavior": "Isolated"}, )" + model + "}", "Han"},
        {R"({"pre_tokenizer": {"type": "Split", "pattern": {"Regex": "a*"}, "behavior": "Isolated"}, )" + model + "}", "empty string"},
        {R"({"model": {"type": "BPE", "dropout": 0.1, "vocab": {"a": 0}, "merges": []}})", "dropout"},
        {R"({"added_tokens": [{"id": 7, "content": "<x>", "special": true}], )" + model + "}", "assigns 3"},
        {R"({"model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 15999999}, "merges": ["a b"]}})",
         "far beyond"},
    };
    bool ok = true;
    for (const auto& [json, needle] : cases) {
        try {
            Tokenizer tokenizer(json);
            std::cout << "  REFUSAL MISSING for " << needle << "\n";
            ok = false;
        } catch (const std::invalid_argument& ex) {
            if (std::string(ex.what()).find(needle) == std::string::npos) {
                std::cout << "  REFUSAL message lacks \"" << needle << "\": " << ex.what() << "\n";
                ok = false;
            }
        }
    }
    // truncation and padding are read past, as transformers does by default: the encoding is
    // neither cut to max_length nor padded to a fixed length.
    try {
        const Tokenizer tokenizer(
            R"({"truncation": {"direction": "Right", "max_length": 1, "strategy": "LongestFirst", "stride": 0}, )"
            R"("padding": {"strategy": {"Fixed": 8}, "direction": "Right", "pad_to_multiple_of": null, "pad_id": 0, "pad_type_id": 0, "pad_token": "a"}, )" +
            model + "}");
        const std::vector<int> ids = tokenizer.encode("ababab", true);
        if (ids != std::vector<int>{2, 2, 2}) {
            std::cout << "  truncation/padding changed the encoding:";
            for (int id : ids) { std::cout << " " << id; }
            std::cout << "\n";
            ok = false;
        }
    } catch (const std::exception& ex) {
        std::cout << "  truncation/padding refused: " << ex.what() << "\n";
        ok = false;
    }
    try {
        Tokenizer tokenizer("{" + model + "}");
        (void)tokenizer.encode("a\xFF", false);
        std::cout << "  REFUSAL MISSING for invalid UTF-8 input\n";
        ok = false;
    } catch (const std::invalid_argument&) {
    }
    return ok;
}

bool check_patterns() {
    struct Case {
        const char* regex;
        const char* text;
        std::vector<std::string> matches;
    };
    const std::vector<Case> cases = {
        {R"(\s+(?!\S)|\s+)", "a   b", {"  ", " "}},
        {R"((?i:'s|'t)|\p{L}+)", "IT'S it'ſ", {"IT", "'S", "it", "'ſ"}},
        {R"(\p{N}{1,3})", "1234567", {"123", "456", "7"}},
        {R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+)", "HelloWORLDx", {"Hello", "WORLDx"}},
        {R"(a+?b|a++)", "aaab aaa", {"aaab", "aaa"}},
        {R"(\x{1F600}|[A-C]{2,})", "ABCD😀", {"ABC", "😀"}},
    };
    bool ok = true;
    for (const Case& c : cases) {
        const Pattern pattern(c.regex);
        std::vector<std::string> got;
        const std::string text = c.text;
        for (const auto& span : pattern.find_all(text)) { got.push_back(text.substr(span.begin, span.end - span.begin)); }
        if (got != c.matches) {
            std::cout << "  PATTERN " << c.regex << " on " << escaped(text) << " gave";
            for (const auto& m : got) { std::cout << " " << escaped(m); }
            std::cout << "\n";
            ok = false;
        }
    }
    return ok;
}

// Code points assigned or re-categorised in Unicode 17 must be classed as Unicode 16 does,
// because tokenizers' Oniguruma is Unicode 16.0.0. The pieces below are what tokenizers 0.23.3
// cuts the Qwen3 and gpt-oss split regexes into (tools/text/pretokenizer_unicode_cases.py).
bool check_unicode_tables() {
    namespace onig = ninferno::text::onig_unicode;
    bool ok        = true;

    // The table is exactly the code points where utf8proc (Unicode 17) and Unicode 16 differ.
    std::size_t differing = 0;
    for (char32_t cp = 0; cp <= 0x10FFFF; ++cp) {
        if (cp >= 0xD800 && cp <= 0xDFFF) { continue; }
        if (onig::category(cp) != utf8proc_category(static_cast<utf8proc_int32_t>(cp))) {
            ++differing;
        }
    }
    if (differing != 4804 || onig::differing_code_points() != 4804) {
        std::cout << "  UNICODE TABLE covers " << differing << " code points, expected 4804\n";
        ok = false;
    }
    // U+0295 was Ll in Unicode 16 (Lo since 17); the rest are unassigned (Cn) in 16.
    for (const char32_t cp : {0xC5C, 0xCDC, 0xA7CE, 0x323B0, 0x33479, 0x10ED0}) {
        ok &= onig::category(cp) == UTF8PROC_CATEGORY_CN;
    }
    ok &= onig::category(0x295) == UTF8PROC_CATEGORY_LL;
    // The ends of Ext I (Unicode 15) and the code point after Ext J are not in the table.
    ok &= onig::category(0x323AF) == UTF8PROC_CATEGORY_LO;
    ok &= onig::category(0x3347A) == UTF8PROC_CATEGORY_CN;
    ok &= std::string(onig::kOnigUnicodeVersion) == "16.0.0";
    // Tripwire: a utf8proc update changes what the table is a difference against; regenerate
    // it with tools/text/generate_onig_unicode_tables.py and update the count above.
    if (std::string(utf8proc_unicode_version()) != onig::kUtf8procUnicodeVersion) {
        std::cout << "  UTF8PROC is Unicode " << utf8proc_unicode_version()
                  << ", table made against " << onig::kUtf8procUnicodeVersion
                  << ": regenerate onig_unicode_tables.h\n";
        ok = false;
    }
    // Unicode 17 gave U+A7D3 and U+A7D5 capitals (U+A7D2, U+A7D4); in 16 they map to themselves.
    for (const char32_t cp : {0xA7D3, 0xA7D5}) {
        ok &= onig::to_upper(cp) == cp && onig::to_lower(cp) == cp;
    }
    // New in 17, so without case maps in 16: capitals A7D2/A7D4, A7CE/A7CF, 16EA0/16EBB.
    for (const char32_t cp : {0xA7D2, 0xA7D4, 0xA7CE, 0xA7CF, 0x16EA0, 0x16EBB}) {
        ok &= onig::to_upper(cp) == cp && onig::to_lower(cp) == cp;
    }
    // The table's one old code point, U+0295, has no case maps either way.
    ok &= onig::to_upper(0x295) == 0x295 && onig::to_lower(0x295) == 0x295;
    ok &= onig::to_upper('a') == 'A' && onig::to_lower(0x10D) == 0x10D &&
          onig::to_upper(0x10D) == 0x10C;
    if (!ok) { std::cout << "  UNICODE TABLE boundary categories wrong\n"; }

    const char* const kQwen3 =
        R"((?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+)";
    const char* const kGptOss =
        R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

    struct Case {
        const char* regex;
        std::string text;
        std::vector<std::string> pieces;
    };

    const std::vector<Case> cases = {
#include "pretokenizer_unicode_cases.inc"
    };

    // (?i) over non-ASCII literals, as tokenizers 0.23.3 matches them: U+00E9 folds with
    // U+00C9; U+A7D3 does not fold with U+A7D2, nor U+A7CF with U+A7CE (unassigned in 16).
    struct Fold {
        const char* regex;
        std::string text;
        bool matches;
    };

    const std::vector<Fold> folds = {
        {R"((?i:\x{E9}))", "\xC3\x89", true},
        {R"((?i:\x{A7D3}))", "\xEA\x9F\x93", true},
        {R"((?i:\x{A7D3}))", "\xEA\x9F\x92", false},
        {R"((?i:\x{A7CF}))", "\xEA\x9F\x8E", false},
    };
    for (const Fold& f : folds) {
        const bool matched = !Pattern(f.regex).find_all(f.text).empty();
        if (matched != f.matches) {
            std::cout << "  UNICODE (?i) " << f.regex << " on " << escaped(f.text) << " gave "
                      << matched << "\n";
            ok = false;
        }
    }
    for (const Case& c : cases) {
        const Pattern pattern(c.regex);
        std::vector<std::string> got;
        for (const auto& span : pattern.find_all(c.text)) {
            got.push_back(c.text.substr(span.begin, span.end - span.begin));
        }
        if (got != c.pieces) {
            std::cout << "  UNICODE 17 PIECES " << (c.regex == kQwen3 ? "qwen3 " : "gpt-oss ")
                      << escaped(c.text) << " gave";
            for (const auto& m : got) { std::cout << " " << escaped(m); }
            std::cout << "\n";
            ok = false;
        }
    }
    return ok;
}

} // namespace

// The special ids a TemplateProcessing puts before a document (what a causal score starts every
// window from): <s> for "<s> $A", nothing for "$A </s>" or without a template.
bool check_template_prefix() {
    const std::string model =
        R"("added_tokens": [{"id": 3, "content": "<s>", "special": true}, {"id": 4, "content": "</s>", "special": true}], )"
        R"("model": {"type": "BPE", "vocab": {"a": 0, "b": 1, "ab": 2}, "merges": ["a b"]})";
    const auto with = [&](const std::string& single) {
        return Tokenizer(R"({"post_processor": {"type": "TemplateProcessing", "single": )" + single +
                         R"(, "special_tokens": {"<s>": {"id": "<s>", "ids": [3], "tokens": ["<s>"]}, )"
                         R"("</s>": {"id": "</s>", "ids": [4], "tokens": ["</s>"]}}}, )" + model + "}")
            .template_prefix();
    };
    const auto front = with(R"([{"SpecialToken": {"id": "<s>", "type_id": 0}}, {"Sequence": {"id": "A", "type_id": 0}}])");
    const auto back  = with(R"([{"Sequence": {"id": "A", "type_id": 0}}, {"SpecialToken": {"id": "</s>", "type_id": 0}}])");
    const auto none  = Tokenizer("{" + model + "}").template_prefix();
    const bool ok    = front == std::vector<int>{3} && back.empty() && none.empty();
    if (!ok) { std::cout << "  TEMPLATE PREFIX wrong\n"; }
    return ok;
}

// The ids counted in one pass over the files (text/tokenizer_ids.h).
bool check_id_count() {
    using ninferno::text::tokenizer_id_count;
    const std::string added = R"([{"id": 3, "content": "<a>", "special": true},{"content":"\\\"}",)"
                              R"("id" : 4 , "lstrip":false, "x": [1, {"id": 90}, "]"]}])";
    const std::string text  = R"({ "version" : "1.0", "added_tokens" : )" + added + R"(,
      "normalizer": {"type": "NFC", "vocab": {"z": 70}}, "none": null, "empty": {}, "list": [ ],
      "model": {"type":"BPE", "vocab": {"a": 0, "\"": 1, "b\\\\": 2}, "merges": ["a b", ["c", "d"]]}})";
    bool ok                 = true;
    const auto want         = [&](const char* what, std::string_view json, std::string_view config,
                          std::optional<std::uint32_t> count) {
        const auto got = tokenizer_id_count(json, config);
        if (got == count) { return; }
        std::cout << "id count, " << what << ": " << (got ? std::to_string(*got) : "none") << "\n";
        ok = false;
    };
    want("vocabulary and added tokens", text, "", 5);
    want("a decoder's ids too", text,
         R"({"x": {"9": 1}, "added_tokens_decoder": {"4": {"content": "y"}, "5": {}}})", 6);
    want("a gap", text, R"({"added_tokens_decoder": {"6": {}}})", std::nullopt);
    want("no vocabulary", R"({"model": {"type": "BPE"}})", "", std::nullopt);
    want("a list of pieces", R"({"model": {"vocab": [["a", -1.5]]}})", "", std::nullopt);
    want("an empty vocabulary", R"({"model": {"vocab": {}}})", "", std::nullopt);
    want("an id that is none", R"({"model": {"vocab": {"a": -1}}})", "", std::nullopt);
    want("an id out of reach", R"({"model": {"vocab": {"a": 4000000000}}})", "", std::nullopt);
    want("an added token without a text",
         R"({"model": {"vocab": {"a": 0}},)"
         R"("added_tokens": [{"id": 1, "content": ""}]})",
         "", std::nullopt);
    for (std::size_t cut = 0; cut + 1 < text.size(); ++cut) {
        want("a file cut short", std::string_view(text).substr(0, cut), "", std::nullopt);
    }
    std::string holed        = text;
    holed[text.find("null")] = '\0';
    want("a zero byte", holed, "", std::nullopt);
    return ok;
}

// What a start builds beside its choice and then loads (text/kept_build.h).
bool check_kept_build() {
    ninferno::text::KeptBuild<std::string> kept;
    std::atomic<int> builds = 0;
    const auto of           = [&](std::string_view json) {
        return kept.of(json, "config", "generation", [&] {
            ++builds;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (json == "broken") { throw std::runtime_error("broken"); }
            return std::make_shared<const std::string>(json);
        });
    };
    std::vector<std::shared_ptr<const std::string>> got(8);
    std::vector<std::thread> threads;
    for (auto& out : got) {
        threads.emplace_back([&] { out = of("a"); });
    }
    for (auto& thread : threads) { thread.join(); }
    bool ok = builds == 1;
    for (const auto& out : got) { ok = ok && out == got.front() && *out == "a"; }
    ok = ok && *of("b") == "b" && builds == 2 && *of("a") == "a" && builds == 3; // the last alone
    for (int i = 0; i < 2; ++i) {
        try {
            (void)of("broken");
            ok = false;
        } catch (const std::runtime_error&) {}
    }
    ok = ok && builds == 5 && *of("a") == "a" && builds == 6;
    if (!ok) { std::cout << "kept build: " << builds << " builds\n"; }
    return ok;
}

int main(int argc, char** argv) {
    bool ok = true;
    ok &= check_id_count();
    ok &= check_kept_build();
    ok &= check_patterns();
    ok &= check_unicode_tables();
    ok &= check_template_prefix();
    ok &= check_refusals();
    ok &= check_overflow_check();
    ok &= check_kept_runs();
    std::cout << "pattern and refusal checks: " << (ok ? "ok" : "FAILED") << "\n";
    for (int i = 1; i < argc; ++i) {
        try {
            ok &= check_model(argv[i]);
        } catch (const std::exception& ex) {
            std::cout << argv[i] << ": ERROR " << ex.what() << "\n";
            ok = false;
        }
    }
    std::cout << (ok ? "ALL PASSED" : "FAILURES") << "\n";
    return ok ? 0 : 1;
}
