#pragma once

// The built-in speculation-tuning corpus (src/spec/data/spec_corpus.json, compiled in): a few
// prompts per task family, as text for engines that render prompts themselves, and as rendered
// ids per vocabulary fingerprint for engines that carry no tokenizer.

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::spec {

inline constexpr const char* kFamilies[] = {"math", "code", "prose", "thinking"};

// The tokens of each answer a tune's plain decode writes: a token a step whatever the text is, so
// the first ones time it. A configuration that drafts writes the whole answer, for what its drafts
// yield depends on it.
inline constexpr std::int32_t kPlainTuneTokens = 64;

struct CorpusPrompt {
    std::string id;
    std::string family;
    bool thinking = false;
    // Asked at temperature 0; else with the model's own sampling, as a request that names none.
    bool greedy             = true;
    std::int32_t max_tokens = 0;
    std::string text;
};

struct CorpusTokens {
    std::string label;
    std::vector<std::int32_t> stops;
    std::map<std::string, std::vector<std::int32_t>> prompts; // by prompt id
};

struct Corpus {
    std::vector<CorpusPrompt> prompts;
    std::map<std::string, CorpusTokens> tokens; // by vocabulary fingerprint

    // The rendered ids for a vocabulary, if the corpus carries them.
    [[nodiscard]] const CorpusTokens* tokens_for(const std::string& fingerprint) const;
};

// The compiled-in corpus (a tool's --corpus FILE loads another with load_corpus).
[[nodiscard]] const Corpus& builtin_corpus();
[[nodiscard]] Corpus load_corpus(const std::filesystem::path& path);
[[nodiscard]] Corpus parse_corpus(const std::string& json_text);

} // namespace ninferno::spec
