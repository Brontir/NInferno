#pragma once

#include <cstdint>
#include <optional>
#include <string_view>

namespace ninferno::text {

// How many ids a tokenizer.json gives tokens: those of model.vocab and added_tokens, and those of
// tokenizer_config.json's added_tokens_decoder (`tokenizer_config`, "" for none). What a tokenizer
// built of the files calls its vocab_size, from one pass over their text: some 10 ms for a file of
// 12 MB, where building it takes a third of a second. nullopt where the ids are not 0, 1, 2, ...
// without a gap or the text is not laid out so: the tokenizer itself then has to tell.
[[nodiscard]] std::optional<std::uint32_t> tokenizer_id_count(std::string_view tokenizer_json,
                                                              std::string_view tokenizer_config);

} // namespace ninferno::text
