#pragma once

#include "ninferno/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <vector>

namespace ninferno::serve {

// The last raw prompts (POST /v1/completions), to tell where the next one will part from this one.
//
// A chat's prompt says by its messages where a later one goes on from. An editor's does not: it
// sends the file around the cursor at every pause, and each request differs from the one before by
// what was typed since, somewhere in the middle. So the place up to which two requests in a row
// agree is kept as an anchor, and the next keystrokes read the file from there and not from its
// beginning. That holds for any markup of a gap, and for any client that sends a long text again
// with another end.
class RawPromptHistory {
public:
    // The prompts kept: one for each of the files and chats that take turns.
    static constexpr std::size_t kPrompts = 8;
    // Under this many tokens a prompt is read in one pass anyway.
    static constexpr std::size_t kLeastShared = 256;
    // Left out before the place where the prompts part: a word typed on, or a few characters taken
    // back, changes the tokens just before it too.
    static constexpr std::size_t kMargin = 16;

    // Where to keep an anchor in `prompt`, 0 for nowhere, and remembers it.
    [[nodiscard]] std::uint32_t anchor(std::span<const TokenId> prompt) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::size_t shared = 0, from = prompts_.size();
        for (std::size_t i = 0; i < prompts_.size(); ++i) {
            const std::vector<TokenId>& other = prompts_[i];
            const auto parted                 = static_cast<std::size_t>(
                std::mismatch(prompt.begin(), prompt.end(), other.begin(), other.end()).first -
                prompt.begin());
            if (parted >= kLeastShared && parted > shared) {
                shared = parted;
                from   = i;
            }
        }
        // It takes the place of the prompt it goes on from, or of the one unused the longest.
        if (from != prompts_.size()) {
            prompts_.erase(prompts_.begin() + static_cast<std::ptrdiff_t>(from));
        } else if (prompts_.size() == kPrompts) {
            prompts_.erase(prompts_.begin());
        }
        prompts_.emplace_back(prompt.begin(), prompt.end());
        return static_cast<std::uint32_t>(shared == 0 ? 0 : shared - kMargin);
    }

private:
    std::mutex mutex_;
    std::vector<std::vector<TokenId>> prompts_; // the oldest first
};

} // namespace ninferno::serve
