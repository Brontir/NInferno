#pragma once

// How soon an idle conversation is expected back: what the context cache's plans count the loss of
// its checkpoints by (docs/maintainer/resource-scheduling-and-context-cache.md, 8.3).

#include "runtime/contract/resources.h"

#include <algorithm>
#include <cstdint>

namespace ninferno::runtime {

// The requests over which the uses of a prefix are counted: of a shared one, how many of the last
// 32 asked for it; of a conversation, how many of the next 32 are expected to be its turns.
inline constexpr std::uint32_t kDemandWindowCapacity = 32;

// One use, and one request of a pause, in the fixed point both are kept in.
inline constexpr std::uint32_t kPaceUnit = 1U << 16U;

// A conversation's turns, by the numbers of their requests among all that were admitted.
struct ConversationPace {
    std::uint64_t first   = 0;
    std::uint64_t latest  = 0;
    std::uint32_t returns = 0; // turns after the first
};

// The requests this server admits between two turns of one conversation: a running mean of the
// pauses seen, a sixteenth of the way to each. Where it starts is soon forgotten.
class UsualPause {
public:
    void observe(std::uint64_t requests) noexcept {
        const std::uint64_t pause = std::min<std::uint64_t>(requests, 1U << 20U) * kPaceUnit;
        if (pause > mean_) {
            mean_ += (pause - mean_) / 16U;
        } else {
            mean_ -= (mean_ - pause) / 16U;
        }
    }

    [[nodiscard]] std::uint64_t value() const noexcept { return mean_; }

private:
    std::uint64_t mean_ = 8ULL * kPaceUnit;
};

// The uses expected of an idle conversation over the next kDemandWindowCapacity requests, in
// 1/65536, at the admission of request `next`: the window over its pause. Its pause is the mean of
// its own, begun with one the server is used to (four times that without a session key); once it
// has been silent for longer, its silence. So a conversation counts in full until it is late,
// however long its pauses are. A disposable one is not expected back, whatever it did before:
// sixteen times what the server is used to.
[[nodiscard]] inline std::uint32_t expected_uses(RetentionClass retention,
                                                 const ConversationPace& pace, std::uint64_t next,
                                                 const UsualPause& usual) noexcept {
    const auto from = [&](std::uint64_t first_pause) {
        return (first_pause + (pace.latest - pace.first) * kPaceUnit) / (pace.returns + 1ULL);
    };
    std::uint64_t pause = 0;
    switch (retention) {
    case RetentionClass::LiveSession:
        pause = from(usual.value());
        break;
    case RetentionClass::RecentPrivate:
        pause = from(4U * usual.value());
        break;
    case RetentionClass::Disposable:
        pause = 16U * usual.value();
        break;
    case RetentionClass::SharedStable:
        return 0; // its uses are counted, not expected
    }
    const std::uint64_t silence     = std::max<std::uint64_t>(next - pace.latest, 1U) * kPaceUnit;
    constexpr std::uint64_t kWindow = std::uint64_t{kDemandWindowCapacity} * kPaceUnit;
    return static_cast<std::uint32_t>(kWindow * kPaceUnit / std::max(pause, silence));
}

} // namespace ninferno::runtime
