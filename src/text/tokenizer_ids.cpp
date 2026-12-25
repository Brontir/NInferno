#include "text/tokenizer_ids.h"

#include <charconv>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace ninferno::text {
namespace {

// A pass over JSON text that keeps nothing of it. Throws std::invalid_argument where the text is
// not what the caller asks for; what it passes over (skip) is not checked.
class JsonPass {
public:
    explicit JsonPass(std::string_view text) : at_(text.data()), end_(text.data() + text.size()) {}

    // The object here: `each` gets a key as it is written, escapes and all, and passes its value.
    template <class F>
    void object(F&& each) {
        need('{');
        if (take('}')) { return; }
        do {
            const std::string_view key = string();
            need(':');
            each(key);
        } while (take(','));
        need('}');
    }

    // The array here: `each` passes an item.
    template <class F>
    void array(F&& each) {
        need('[');
        if (take(']')) { return; }
        do { each(); } while (take(','));
        need(']');
    }

    std::string_view string() {
        need('"');
        const char* const begin = at_;
        for (const char* quote = at_;; ++quote) {
            quote = static_cast<const char*>(
                std::memchr(quote, '"', static_cast<std::size_t>(end_ - quote)));
            if (quote == nullptr) { fail(); }
            const char* text_end = quote;
            while (text_end > begin && text_end[-1] == '\\') { --text_end; }
            if ((quote - text_end) % 2 == 0) {
                at_ = quote + 1;
                return {begin, static_cast<std::size_t>(quote - begin)};
            }
        }
    }

    std::uint32_t id() {
        blank();
        std::uint32_t out        = 0;
        const auto [next, error] = std::from_chars(at_, end_, out);
        if (error != std::errc()) { fail(); }
        at_ = next;
        return out;
    }

    void skip() {
        int depth = 0;
        do {
            blank();
            if (at_ == end_) { fail(); }
            switch (*at_) {
            case '"':
                (void)string();
                break;
            case '{':
            case '[':
                ++depth, ++at_;
                break;
            case '}':
            case ']':
                --depth, ++at_;
                break;
            case ',':
            case ':':
                ++at_;
                break;
            default: { // a number, true, false or null
                const char* const from = at_;
                while (at_ != end_ && std::strchr(",:]} \t\r\n", *at_) == nullptr) { ++at_; }
                if (at_ == from) { fail(); }
            }
            }
        } while (depth > 0);
    }

private:
    [[noreturn]] static void fail() { throw std::invalid_argument("not a tokenizer's layout"); }

    void blank() {
        while (at_ != end_ && (*at_ == ' ' || *at_ == '\n' || *at_ == '\r' || *at_ == '\t')) {
            ++at_;
        }
    }

    bool take(char c) {
        blank();
        if (at_ == end_ || *at_ != c) { return false; }
        ++at_;
        return true;
    }

    void need(char c) {
        if (!take(c)) { fail(); }
    }

    const char* at_;
    const char* end_;
};

} // namespace

std::optional<std::uint32_t> tokenizer_id_count(std::string_view tokenizer_json,
                                                std::string_view tokenizer_config) {
    constexpr std::uint32_t kMostIds = 1U << 24;
    std::vector<bool> given;
    std::size_t distinct = 0;
    const auto give      = [&](std::uint32_t id) {
        if (id >= kMostIds) { throw std::invalid_argument("an id beyond any vocabulary"); }
        if (id >= given.size()) { given.resize(std::size_t{id} + 1); }
        if (!given[id]) { ++distinct; }
        given[id] = true;
    };
    try {
        bool vocabulary = false;
        JsonPass json(tokenizer_json);
        json.object([&](std::string_view key) {
            if (key == "model") {
                json.object([&](std::string_view field) {
                    if (field != "vocab") { return json.skip(); }
                    vocabulary = true;
                    json.object([&](std::string_view) { give(json.id()); });
                });
            } else if (key == "added_tokens") {
                json.array([&] {
                    json.object([&](std::string_view field) {
                        if (field == "id") {
                            give(json.id());
                        } else if (field != "content") {
                            json.skip();
                        } else if (json.string().empty()) {
                            throw std::invalid_argument("a token without a text");
                        }
                    });
                });
            } else {
                json.skip();
            }
        });
        if (!vocabulary) { return std::nullopt; }
        if (!tokenizer_config.empty()) {
            JsonPass config(tokenizer_config);
            config.object([&](std::string_view key) {
                if (key != "added_tokens_decoder") { return config.skip(); }
                config.object([&](std::string_view id) {
                    give(JsonPass(id).id());
                    config.skip();
                });
            });
        }
    } catch (const std::invalid_argument&) { return std::nullopt; }
    if (given.empty() || distinct != given.size()) { return std::nullopt; }
    return static_cast<std::uint32_t>(given.size());
}

} // namespace ninferno::text
