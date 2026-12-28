#pragma once

#include "text/token_codec.h"

#include <cstddef>
#include <list>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninferno::text {

// A run of text between two added tokens, encoded, and where the offsets inside it that were asked
// for fall among its ids (frontiers count from its first).
struct EncodedRun {
    std::vector<int> ids;
    std::vector<TokenBoundaryResult> cuts;
};

// The runs one tokenizer encoded last. Every turn of a conversation brings all that was said before
// once more, and a run encodes the same whatever stands around it: what is kept of it is found by
// its text, compared whole. Safe to share between threads.
class EncodedRuns {
public:
    // The least bytes of text worth a look: a shorter run is encoded as fast as it is found.
    static constexpr std::size_t kShortest = 32;

    // max_bytes bounds the texts and ids kept, about 2 bytes for each of text: 32 MiB are some
    // four million tokens, more than the contexts one card holds.
    explicit EncodedRuns(std::size_t max_bytes = 32U << 20U) : max_bytes_(max_bytes) {}

    // The encoding kept of `text` with the offsets `cuts`, null where there is none. `how` is what
    // else the tokenizer's result depends on.
    [[nodiscard]] std::shared_ptr<const EncodedRun> find(std::string_view text, unsigned how,
                                                         std::span<const std::size_t> cuts);
    // Those used longest ago make room for it.
    void keep(std::string_view text, unsigned how, std::span<const std::size_t> cuts,
              std::shared_ptr<const EncodedRun> run);

    [[nodiscard]] std::size_t bytes() const;

private:
    struct Entry {
        std::size_t hash = 0;
        std::string text;
        unsigned how = 0;
        std::vector<std::size_t> cuts;
        std::shared_ptr<const EncodedRun> run;

        [[nodiscard]] std::size_t bytes() const noexcept;
    };

    const std::size_t max_bytes_;
    mutable std::mutex mutex_;
    std::list<Entry> entries_; // the last used first
    std::unordered_multimap<std::size_t, std::list<Entry>::iterator> by_hash_;
    std::size_t bytes_ = 0;
};

} // namespace ninferno::text
