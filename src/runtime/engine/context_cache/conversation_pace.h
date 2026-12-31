#pragma once

// How soon an idle conversation is expected back: what the context cache's plans count the loss of
// its checkpoints by (docs/maintainer/resource-scheduling-and-context-cache.md, 8.3).

#include "runtime/contract/resources.h"

#include <algorithm>
#include <array>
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
    std::uint32_t waited  = 0; // of them, those that others were admitted before

    [[nodiscard]] friend bool operator==(const ConversationPace&,
                                         const ConversationPace&) noexcept = default;
};

// The pace after another turn, at request `number`.
[[nodiscard]] inline ConversationPace next_turn(ConversationPace pace,
                                                std::uint64_t number) noexcept {
    pace.waited += number - pace.latest > 1U ? 1U : 0U;
    pace.latest = number;
    ++pace.returns;
    return pace;
}

// The requests this server admits between two turns of one conversation: the mean of the pauses
// seen, begun with one of 8, and from the fifteenth on a running one, a sixteenth of the way to
// each.
class UsualPause {
public:
    void observe(std::uint64_t requests) noexcept {
        const std::uint64_t pause = std::min<std::uint64_t>(requests, 1U << 20U) * kPaceUnit;
        weight_                   = std::min(weight_ + 1U, 16U);
        if (pause > mean_) {
            mean_ += (pause - mean_) / weight_;
        } else {
            mean_ -= (mean_ - pause) / weight_;
        }
    }

    [[nodiscard]] std::uint64_t value() const noexcept { return mean_; }

private:
    std::uint64_t mean_   = 8ULL * kPaceUnit;
    std::uint32_t weight_ = 1;
};

// A share of the turns on this server, counted, and begun as one turn in `turns`. The counts are
// halved at 64, so what turns did long ago fades.
class TurnShare {
public:
    explicit constexpr TurnShare(std::uint32_t turns) noexcept : turns_(turns) {}

    void observe(bool is_one) noexcept {
        if (turns_ == 64U) {
            turns_ /= 2U;
            ones_ /= 2U;
        }
        ++turns_;
        ones_ += is_one ? 1U : 0U;
    }

    // In 1/kPaceUnit.
    [[nodiscard]] std::uint32_t value() const noexcept {
        return static_cast<std::uint32_t>(std::uint64_t{ones_} * kPaceUnit / turns_);
    }

private:
    std::uint32_t turns_;
    std::uint32_t ones_ = 1;
};

// How many conversations come back for another turn, of those that have had as many: one that is
// over looks like one that pauses, and a one-time request like the first turn of a conversation.
// Counted after one, two and three turns and after four or more, over the last 32 to 64 of each,
// beside four that are never forgotten: where none has come back for long, one that has just spoken
// still counts for more than an old one.
class ReturnShares {
public:
    // `first` of those four came back after one turn; after more turns all did.
    explicit constexpr ReturnShares(std::uint32_t first) noexcept : first_(first) {}

    // A turn of a conversation, after `returns` others.
    void observe(std::uint32_t returns) noexcept {
        if (returns != 0) {
            Count& before   = after_[std::min(returns - 1U, kMost)];
            before.returned = std::min(before.returned + 1U, before.all);
        }
        Count& now = after_[std::min(returns, kMost)];
        if (now.all == 64U) { now = {.all = 32U, .returned = now.returned / 2U}; }
        ++now.all;
    }

    // In 1/kPaceUnit.
    [[nodiscard]] std::uint32_t value(std::uint32_t returns) const noexcept {
        const Count& count       = after_[std::min(returns, kMost)];
        const std::uint64_t came = (returns == 0 ? first_ : 4U) + count.returned;
        return static_cast<std::uint32_t>(came * kPaceUnit / (4U + count.all));
    }

private:
    struct Count {
        std::uint32_t all = 0, returned = 0;
    };

    static constexpr std::uint32_t kMost = 3;
    std::array<Count, kMost + 1U> after_{};
    std::uint32_t first_;
};

// What this server is used to: the pause between two turns of a conversation, the share of the
// turns that others were admitted before, and those of the conversations that come back. Every turn
// seems to have such a pause until one is seen, every session to go on, and one of four
// conversations that name none.
struct UsualPace {
    UsualPause pause;
    TurnShare waited{1U};
    ReturnShares sessions{4U}, nameless{1U};

    void observe(std::uint64_t requests) noexcept {
        pause.observe(requests);
        waited.observe(requests > 1U);
    }

    // Of the conversations of a class that is expected back.
    [[nodiscard]] const ReturnShares& returning(RetentionClass retention) const noexcept {
        return retention == RetentionClass::RecentPrivate ? nameless : sessions;
    }

    [[nodiscard]] ReturnShares& returning(RetentionClass retention) noexcept {
        return retention == RetentionClass::RecentPrivate ? nameless : sessions;
    }
};

// Which of its points a conversation goes on from.
//
// The end of the last answer, or the end of the question before it: that is up to the chat template
// and the client. One that hands the answer back as it was generated goes on from its end, one that
// leaves the reasoning out never does, and which it is shows at the first turns.
//
// Or an anchor before one of the questions, when that question is asked in other words. The turn
// after that goes on with the new question, or, `back`, from where the chat stood before it: a
// question aside, as some clients ask for a title.
struct TurnPoints {
    TurnShare answer_end{2U};
    TurnShare edit{16U};
    TurnShare back{2U};

    // Of the turns, those that go back `questions` questions.
    [[nodiscard]] std::uint32_t edits(std::uint32_t questions) const noexcept {
        std::uint64_t share = kPaceUnit;
        for (; questions != 0 && share != 0; --questions) {
            share = share * edit.value() / kPaceUnit;
        }
        return static_cast<std::uint32_t>(share);
    }
};

// The turns expected of a conversation over the next kDemandWindowCapacity requests, in 1/65536,
// at the admission of request `next`: the window over its pause, by the share of the conversations
// that have come back after as many turns. Its pause is the mean of its own, begun with one the
// server is used to; once it has been silent for longer, its silence. So a conversation counts the
// same until it is late, however long its pauses are. A disposable one is not expected back: it
// counts only against another of its kind.
[[nodiscard]] inline std::uint32_t expected_turns(RetentionClass retention,
                                                  const ConversationPace& pace, std::uint64_t next,
                                                  const UsualPace& usual) noexcept {
    if (retention == RetentionClass::Disposable) { return 1; }
    if (retention == RetentionClass::SharedStable) { return 0; } // its uses are counted
    const std::uint64_t pause =
        (usual.pause.value() + (pace.latest - pace.first) * kPaceUnit) / (pace.returns + 1ULL);
    const std::uint64_t silence     = std::max<std::uint64_t>(next - pace.latest, 1U) * kPaceUnit;
    const std::uint64_t share       = usual.returning(retention).value(pace.returns);
    constexpr std::uint64_t kWindow = std::uint64_t{kDemandWindowCapacity} * kPaceUnit;
    return static_cast<std::uint32_t>(kWindow * share / std::max(pause, silence));
}

// Of them, those that go on from a state that has waited while others were served: the share of its
// own turns that did, begun with one as the server is used to. A turn that follows the last one at
// once goes on from what that one has just left: a person who asks ten questions in a row and then
// begins another chat has needed a state to wait not once. One that may come back stays above one
// that is not expected to, however long it is silent.
[[nodiscard]] inline std::uint32_t expected_uses(RetentionClass retention,
                                                 const ConversationPace& pace, std::uint64_t next,
                                                 const UsualPace& usual) noexcept {
    const std::uint64_t turns  = expected_turns(retention, pace, next, usual);
    const std::uint64_t waited = pace.waited * std::uint64_t{kPaceUnit} + usual.waited.value();
    const std::uint64_t uses   = turns * (waited / (pace.returns + 1ULL)) / kPaceUnit;
    if (retention == RetentionClass::Disposable || turns == 0) {
        return static_cast<std::uint32_t>(turns);
    }
    return static_cast<std::uint32_t>(std::max<std::uint64_t>(uses, 2U));
}

} // namespace ninferno::runtime
