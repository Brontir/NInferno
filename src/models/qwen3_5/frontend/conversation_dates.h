#pragma once

#include "core/fnv.h"
#include "models/qwen3_5/frontend/chat_template.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <ctime>
#include <mutex>
#include <span>
#include <unordered_map>

namespace ninferno::models::qwen3_5::frontend {

// The time each conversation began, for templates that write today's date ahead of the messages
// (strftime_now): with the clock of each request, the date changes at midnight in the middle of a
// conversation and the whole of it is read again. A request holds no more of its past than its
// messages, so a conversation is known by those before its first assistant turn, the same ones its
// cached prefix begins with. A request without an assistant turn begins one, today.
class ConversationDates {
public:
    [[nodiscard]] std::time_t began(std::span<const ChatMessage> messages, std::time_t now) {
        std::uint64_t opening = fnv::kOffset;
        std::size_t count     = 0;
        while (count < messages.size() && messages[count].role != ChatRole::Assistant) {
            const ChatMessage& message = messages[count++];
            opening = fnv::mix(opening, static_cast<std::uint64_t>(message.role));
            for (const ChatPart& part : message.parts) {
                opening = fnv::mix(fnv::bytes(part.text, opening), part.media.bytes.size());
            }
        }
        if (count == 0) { return now; }
        const std::lock_guard lock(mutex_);
        if (count == messages.size()) {
            began_[opening] = now;
        } else {
            now = began_.try_emplace(opening, now).first->second;
        }
        if (began_.size() > kMaximumConversations) {
            began_.erase(
                std::min_element(began_.begin(), began_.end(),
                                 [](const auto& a, const auto& b) { return a.second < b.second; }));
        }
        return now;
    }

private:
    static constexpr std::size_t kMaximumConversations = 4096;

    std::mutex mutex_;
    std::unordered_map<std::uint64_t, std::time_t> began_;
};

} // namespace ninferno::models::qwen3_5::frontend
