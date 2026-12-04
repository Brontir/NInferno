// A Qwen tokenizer.json whose normalizer is null (Qwen4's tokenizer-compat/tokenizer.json) loads
// and encodes text as given, without NFC, as Qwen4's reference tokenizer (tiktoken.model through
// tokenization_qwen4.py) does: the ids in tokenizer_null_normalizer_fixture.h are that
// reference's, written by ref_tokenizer_null_normalizer.py from the real snapshot and embedded, so
// no Python at test time. Regenerate with
//   python tests/models/qwen3_5/ref_tokenizer_null_normalizer.py QWEN4_DIR \
//       tests/models/qwen3_5/tokenizer_null_normalizer_fixture.h
// The normalizer NFC (and an omitted one) keeps NFC; any other normalizer is still refused.

#include "models/qwen3_5/frontend/tokenizer.h"
#include "tokenizer_null_normalizer_fixture.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fi  = ninferno::models::qwen3_5::frontend;
namespace fix = null_normalizer_fixture;

// normalizer: nullopt leaves the field out.
std::string tokenizer_json(const std::optional<nlohmann::json>& normalizer) {
    nlohmann::json vocab = nlohmann::json::object();
    for (const auto& symbol : fix::kVocab) { vocab[std::string(symbol.text)] = symbol.id; }
    nlohmann::json merges = nlohmann::json::array();
    for (const auto& [left, right] : fix::kMerges) {
        merges.push_back({std::string(left), std::string(right)});
    }
    nlohmann::json added = nlohmann::json::array();
    for (const auto& token : fix::kAdded) {
        added.push_back({{"id", token.id},
                         {"content", std::string(token.text)},
                         {"single_word", false},
                         {"lstrip", false},
                         {"rstrip", false},
                         {"normalized", false},
                         {"special", true}});
    }
    const nlohmann::json byte_level = {{"type", "ByteLevel"},
                                       {"add_prefix_space", false},
                                       {"trim_offsets", false},
                                       {"use_regex", false}};
    nlohmann::json root             = {{"version", "1.0"},
                                       {"added_tokens", std::move(added)},
                                       {"pre_tokenizer",
                                        {{"type", "Sequence"},
                                         {"pretokenizers",
                                          {{{"type", "Split"},
                                            {"pattern", {{"Regex", std::string(fix::kSplit)}}},
                                            {"behavior", "Isolated"},
                                            {"invert", false}},
                                           byte_level}}}},
                                       {"post_processor", byte_level},
                                       {"decoder", byte_level},
                                       {"model",
                                        {{"type", "BPE"},
                                         {"dropout", nullptr},
                                         {"continuing_subword_prefix", ""},
                                         {"end_of_word_suffix", ""},
                                         {"ignore_merges", false},
                                         {"vocab", std::move(vocab)},
                                         {"merges", std::move(merges)}}}};
    if (normalizer) { root["normalizer"] = *normalizer; }
    return root.dump();
}

fi::Tokenizer make_tokenizer(const std::string& json) {
    return fi::Tokenizer({.tokenizer_json         = json,
                          .tokenizer_config_json  = "{}",
                          .generation_config_json = R"({"eos_token_id":[248046]})"});
}

std::string ids_text(const std::vector<int>& ids) {
    std::string text;
    for (const int id : ids) { text += (text.empty() ? "" : " ") + std::to_string(id); }
    return text;
}

int check(const char* name, const std::optional<nlohmann::json>& normalizer,
          std::vector<int> fix::Case::* expected) {
    const std::string json        = tokenizer_json(normalizer);
    const fi::Tokenizer tokenizer = make_tokenizer(json);
    int failures                  = 0;
    for (std::size_t index = 0; index < fix::kCases.size(); ++index) {
        const fix::Case& item      = fix::kCases[index];
        const std::vector<int> got = tokenizer.encode(item.text);
        if (got != item.*expected) {
            std::fprintf(stderr, "normalizer %s, case %zu: ids [%s], expected [%s]\n", name, index,
                         ids_text(got).c_str(), ids_text(item.*expected).c_str());
            ++failures;
        }
        // Without NFC the text comes back byte for byte.
        if (expected == &fix::Case::reference && tokenizer.decode(got) != item.text) {
            std::fprintf(stderr, "normalizer %s, case %zu: decode differs\n", name, index);
            ++failures;
        }
    }
    return failures;
}

} // namespace

int main() {
    try {
        int failures = check("null", nlohmann::json(nullptr), &fix::Case::reference);
        failures += check("NFC", nlohmann::json{{"type", "NFC"}}, &fix::Case::nfc);
        failures += check("omitted", std::nullopt, &fix::Case::nfc);
        // The fixture tells the two apart: NFC changes some texts' ids.
        std::size_t differ = 0;
        for (const auto& item : fix::kCases) { differ += item.reference != item.nfc ? 1 : 0; }
        if (differ == 0) {
            std::fprintf(stderr, "no fixture text tells null from NFC\n");
            ++failures;
        }
        // Any other normalizer is still refused, not run as identity or NFC.
        for (const nlohmann::json& other :
             {nlohmann::json{{"type", "NFKC"}}, nlohmann::json{{"type", "Lowercase"}}}) {
            try {
                (void)make_tokenizer(tokenizer_json(other));
                std::fprintf(stderr, "normalizer %s was accepted\n", other.dump().c_str());
                ++failures;
            } catch (const std::invalid_argument&) {}
        }
        std::printf("tokenizer null normalizer: %zu texts, %zu differ under NFC, %d failures\n",
                    fix::kCases.size(), differ, failures);
        return failures == 0 ? 0 : 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "tokenizer null normalizer: %s\n", ex.what());
        return 1;
    }
}
