#pragma once

// Where one request's text copies from, over its rounds (SpeculativeOptions::ngram_draft_tokens).
// copy_proposal looks for the text's last tokens anew each round: after an edit it needs several
// equal tokens again, takes the last place that has them, and breaks wherever the text changes the
// same name. CopyFinder keeps the place, goes on near it, and writes the edits it has seen into
// what it proposes. Host-only, so CPU tests check it.
//
// Tokens a round, copy_proposal's and these (DECISIONS 277): a file with a name changed 31 -> 49,
// one out of a numbered listing 4.6 -> 47, JSON with a value changed everywhere 15 -> 29, chats
// alike.

#include "models/qwen3_5/frontend/copy_hints.h"
#include "models/qwen3_5/program/planning/copy_proposal.h"
#include "ninferno/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace ninferno::models::qwen3_5::detail {

class CopyFinder {
public:
    using Tokens = std::span<const TokenId>;

    // The copy the next round of a request may verify: at most `limit` tokens, written to `out`.
    // `text` is its context, which only grows from call to call. `match` of the result is what the
    // copy counts as behind it (copy_miss_chance): the equal tokens, all those the copy has held
    // for where it goes on, and three times the equal ones where it goes on behind an edit, near
    // the place it left.
    CopyProposal propose(Tokens text, const CopyHints& hints, std::size_t min_match,
                         std::size_t limit, TokenId* out) {
        follow(text, hints);
        said_.clear();
        if (limit == 0) { return {}; }

        Found best;
        if (place_) {
            best = place_->broken ? resume(*place_, text, hints) : go_on(*place_, text, hints);
        }
        const Found back   = left_ ? resume(*left_, text, hints) : Found{};
        const bool returns = back.behind > best.behind;
        if (returns) { best = back; }
        CopyPlace found;
        bool listing = false;
        if (best.behind < kLongestCopyMatch) {
            const auto search = [&](Tokens source, bool numberless) {
                if (source.size() <= min_match) { return; }
                const CopyPlace at = copy_place(source, source.size() - 1, text, min_match);
                if (at.match > std::max(best.behind, found.match)) {
                    found   = at;
                    listing = numberless;
                }
            };
            search(hints.listings, true);
            search(text, false);
        }

        if (found.match != 0) {
            if (place_ && place_->held >= kWorthReturning) { leave(text.size()); }
            place_ = Place{.listing = listing, .next = found.next, .held = found.match};
        } else if (best.behind == 0) {
            return {};
        } else {
            if (returns) {
                std::swap(place_, left_);
                if (!left_->broken) { left_->break_at(left_->next, text.size()); }
            }
            const bool goes_on = !place_->broken;
            if (!goes_on) { learn(text, hints, best); }
            place_->broken = false;
            place_->next   = best.next;
            place_->held   = best.behind;
            if (!goes_on) { place_->into = 0; }
        }
        // One token more: the round adds one of the target's own behind the copy.
        write(source_of(*place_, text, hints), hints, limit + 1);
        const std::size_t tokens = std::min(limit, said_.size());
        for (std::size_t i = 0; i < tokens; ++i) { out[i] = said_[i].token; }
        return {.tokens = tokens, .match = std::min(place_->held, kMostBehind)};
    }

private:
    // Where a broken copy may go on: from kBefore tokens before the place it left to kAhead past it
    // and past as many more as the text has written since, at most kWritten.
    static constexpr std::size_t kBefore  = 8;
    static constexpr std::size_t kAhead   = 64;
    static constexpr std::size_t kWritten = 256;
    // The equal tokens it needs there.
    static constexpr std::size_t kResumeMatch = 2;
    // The tokens a copy counts as behind it at most, and those it has held for to be worth a
    // return after another one.
    static constexpr std::size_t kMostBehind     = 64;
    static constexpr std::size_t kWorthReturning = 8;
    // The tokens back in which a listing's number is looked for.
    static constexpr std::size_t kLongestLine = 256;
    // The longest edit kept, on either side, and the edits kept, the newest.
    static constexpr std::size_t kEditTokens = 8;
    static constexpr std::size_t kEdits      = 16;

    // A copy's place in its source. A broken one: `next` is the source's token the text did not
    // take, and `wrote` where in the text its own begins. `into`: the tokens the text has written
    // of the edit made at `next`.
    struct Place {
        bool listing      = false; // the source is CopyHints::listings, not the text
        bool broken       = false;
        std::size_t next  = 0;
        std::size_t into  = 0;
        std::size_t wrote = 0;
        std::size_t held  = 0; // the tokens it has held for

        void break_at(std::size_t source, std::size_t text) noexcept {
            broken = true;
            next   = source;
            into   = 0;
            wrote  = text;
        }
    };

    // Something the text wrote for something of its source: `now` for `was`, or, behind the token
    // `after`, a number `moved` away from the source's (a listing's line numbers), with `after`
    // itself, the spaces before it, left out where the number stands `bare`.
    struct Edit {
        std::vector<TokenId> was, now;
        std::optional<TokenId> after;
        std::int64_t moved = 0;
        bool bare          = false;
        std::uint32_t held = 1, missed = 0;

        [[nodiscard]] bool same_place(const Edit& other) const {
            return after == other.after && was == other.was;
        }

        [[nodiscard]] bool same(const Edit& other) const {
            return now == other.now && moved == other.moved && bare == other.bare;
        }

        // A number may have changed for its own sake: it moves with the last once two have.
        [[nodiscard]] bool good() const noexcept { return held > missed + (after ? 1U : 0U); }
    };

    // A proposed token: the source's token it stands for, and the edit it belongs to. An edit that
    // writes nothing belongs to the token behind it.
    struct Said {
        TokenId token    = 0;
        std::size_t from = 0;
        std::size_t into = 0; // its place in the edit
        int edit         = -1;
        bool edit_ends   = false;
    };

    struct Found {
        std::size_t next   = 0;
        std::size_t behind = 0;
        std::size_t match  = 0;
    };

    // A run of digits: [begin, end) of its tokens.
    struct Number {
        std::size_t begin  = 0;
        std::size_t end    = 0;
        std::int64_t value = 0;
    };

    static Tokens source_of(const Place& place, Tokens text, const CopyHints& hints) noexcept {
        return place.listing ? Tokens(hints.listings) : text;
    }

    void leave(std::size_t text_size) {
        left_ = place_;
        if (!left_->broken) { left_->break_at(left_->next, text_size); }
    }

    // What the text wrote since the last call against what the copy said, and past that against its
    // source.
    void follow(Tokens text, const CopyHints& hints) {
        if (text.size() < read_) { *this = {}; } // another text
        // A number the text had perhaps not written whole is an edit once the copy went on behind
        // it.
        const auto guess =
            read_ < text.size() && !said_.empty() && said_.front().token == text[read_]
                ? std::exchange(guess_, std::nullopt)
                : std::nullopt;
        guess_.reset();
        if (place_ && !place_->broken) {
            Place& place        = *place_;
            const Tokens source = source_of(place, text, hints);
            for (std::size_t at = read_; at < text.size(); ++at) {
                const std::size_t i = at - read_;
                if (i >= said_.size()) {
                    if (place.into == 0 && place.next < source.size() &&
                        source[place.next] == text[at]) {
                        ++place.next;
                        ++place.held;
                        continue;
                    }
                    place.break_at(place.next, at - place.into);
                    break;
                }
                const Said& said = said_[i];
                if (said.token != text[at]) {
                    if (said.edit >= 0) { ++edits_[static_cast<std::size_t>(said.edit)].missed; }
                    place.break_at(said.from, at - said.into);
                    break;
                }
                if (said.edit_ends) { ++edits_[static_cast<std::size_t>(said.edit)].held; }
                const Said& next = i + 1 < said_.size() ? said_[i + 1] : said_end_;
                place.next       = next.from;
                place.into       = next.into;
                ++place.held;
            }
        }
        if (guess) { keep(*guess); }
        read_ = text.size();
    }

    static Found go_on(const Place& place, Tokens text, const CopyHints& hints) noexcept {
        const Tokens source = source_of(place, text, hints);
        if (place.next >= source.size() || source[place.next] < 0) { return {}; }
        const std::size_t match = copy_match(source, place.next, text);
        return {.next = place.next, .behind = std::max(place.held, match), .match = match};
    }

    static bool is_digit(const CopyHints& hints, TokenId token) noexcept {
        return hints.digits && std::ranges::find(*hints.digits, token) != hints.digits->end();
    }

    // The most equal tokens near the place a copy left; of two such places the one that skips as
    // much of the source as the text wrote.
    static Found resume(const Place& place, Tokens text, const CopyHints& hints) noexcept {
        const Tokens source = source_of(place, text, hints);
        const auto line     = line_number(source, place.next, hints);
        // Another line number than the source's: it may end here, and equal digits say little.
        if (line && line->end < source.size() && source[line->end] >= 0) {
            const auto wrote = number_near(text, place.wrote, hints);
            if (wrote && wrote->end == text.size()) {
                return {.next = line->end, .behind = 2 * kResumeMatch};
            }
        }
        const std::size_t written = text.size() - place.wrote;
        const std::size_t even    = place.next + written;
        const std::size_t begin   = place.next > kBefore ? place.next - kBefore : 0U;
        // A copy of the text itself stays before what it wrote.
        const std::size_t end = std::min(
            place.listing || source.empty() ? source.size() : std::min(place.wrote, source.size()),
            place.next + kAhead + std::min(written, kWritten));
        Found best;
        std::size_t best_skew = 0;
        for (std::size_t next = begin + 1; next < source.size() && next <= end; ++next) {
            if (source[next - 1] != text.back() || source[next] < 0) { continue; }
            // Not inside another line number: its first digits say little of its last.
            if (line && is_digit(hints, source[next]) && is_digit(hints, text.back())) { continue; }
            const std::size_t match = copy_match(source, next, text);
            const std::size_t skew  = next > even ? next - even : even - next;
            if (match >= kResumeMatch &&
                (match > best.match || (match == best.match && skew < best_skew))) {
                best      = {.next = next, .behind = 3 * match, .match = match};
                best_skew = skew;
            }
        }
        return best;
    }

    static std::optional<Number> number_at(Tokens tokens, std::size_t at, const CopyHints& hints) {
        if (at >= tokens.size() || !is_digit(hints, tokens[at])) { return std::nullopt; }
        Number number{.begin = at, .end = at};
        while (number.begin > 0 && is_digit(hints, tokens[number.begin - 1])) { --number.begin; }
        while (number.end < tokens.size() && is_digit(hints, tokens[number.end])) { ++number.end; }
        if (number.end - number.begin > 9) { return std::nullopt; }
        for (std::size_t i = number.begin; i < number.end; ++i) {
            number.value = number.value * 10 +
                           (std::ranges::find(*hints.digits, tokens[i]) - hints.digits->begin());
        }
        return number;
    }

    // The number a break fell into, or right behind.
    static std::optional<Number> number_near(Tokens tokens, std::size_t at,
                                             const CopyHints& hints) {
        auto number = number_at(tokens, at, hints);
        if (!number && at > 0) { number = number_at(tokens, at - 1, hints); }
        return number && number->begin > 0 ? number : std::nullopt;
    }

    // That number of a source, or the one behind the spaces at the break, where it counts lines:
    // the one before it behind the same token is one less.
    static std::optional<Number> line_number(Tokens source, std::size_t at,
                                             const CopyHints& hints) {
        auto number = number_near(source, at, hints);
        if (!number) { number = number_at(source, at + 1, hints); }
        if (!number) { return std::nullopt; }
        const TokenId after = source[number->begin - 1];
        const std::size_t first =
            number->begin > kLongestLine ? number->begin - kLongestLine : std::size_t{1};
        for (std::size_t i = number->begin - 1; i-- > first;) {
            if (source[i - 1] != after || !is_digit(hints, source[i])) { continue; }
            const auto before = number_at(source, i, hints);
            if (before && before->value + 1 == number->value) { return number; }
        }
        return std::nullopt;
    }

    // The edit between the break of the copy and where it goes on.
    void learn(Tokens text, const CopyHints& hints, const Found& on) {
        const Place& place = *place_;
        if (on.next < place.next) { return; }
        const Tokens source = source_of(place, text, hints);
        const std::size_t equal =
            std::min({on.match, text.size() - place.wrote, on.next - place.next});
        Edit edit;
        const auto was         = line_number(source, place.next, hints);
        const auto now         = number_near(text, place.wrote, hints);
        const bool same_spaces = was && now && source[was->begin - 1] == text[now->begin - 1];
        const bool no_spaces   = was && now && !same_spaces && was->begin >= 2 &&
                               source[was->begin - 2] == text[now->begin - 1];
        if (same_spaces || no_spaces) {
            edit.after = source[was->begin - 1];
            edit.moved = now->value - was->value;
            edit.bare  = no_spaces;
        } else {
            const Tokens gone  = source.subspan(place.next, on.next - equal - place.next);
            const Tokens wrote = text.subspan(place.wrote, text.size() - equal - place.wrote);
            if (gone.empty() || gone.size() > kEditTokens || wrote.size() > kEditTokens) { return; }
            edit.was.assign(gone.begin(), gone.end());
            edit.now.assign(wrote.begin(), wrote.end());
        }
        if (now && now->end == text.size()) {
            guess_ = std::move(edit);
        } else {
            keep(edit);
        }
    }

    void keep(const Edit& edit) {
        const auto known =
            std::ranges::find_if(edits_, [&](const Edit& other) { return other.same_place(edit); });
        if (known == edits_.end()) {
            if (edits_.size() == kEdits) { edits_.erase(edits_.begin()); }
            edits_.push_back(edit);
        } else if (known->same(edit)) {
            ++known->held;
        } else {
            *known = edit;
        }
    }

    // The source from the copy's place on with the known edits made, at most `limit` tokens.
    void write(Tokens source, const CopyHints& hints, std::size_t limit) {
        std::size_t at   = place_->next;
        std::size_t into = place_->into;
        std::optional<Said> skipped; // an edit that wrote nothing, right before `at`
        while (said_.size() < limit && at < source.size() && source[at] >= 0) {
            int edit         = -1;
            std::size_t next = at + 1;
            std::string number;
            for (std::size_t e = 0; e < edits_.size(); ++e) {
                const Edit& known = edits_[e];
                if (!known.good()) { continue; }
                if (!known.after) {
                    if ((edit < 0 || at + known.was.size() > next) &&
                        known.was.size() <= source.size() - at &&
                        std::equal(known.was.begin(), known.was.end(),
                                   source.begin() + static_cast<std::ptrdiff_t>(at))) {
                        edit = static_cast<int>(e);
                        next = at + known.was.size();
                    }
                    continue;
                }
                // Behind the spaces, or in place of them.
                const std::size_t begin = known.bare ? at + 1 : at;
                if (edit >= 0 || begin == 0 || source[begin - 1] != *known.after) { continue; }
                const auto was = number_at(source, begin, hints);
                if (was && was->begin == begin && was->value + known.moved >= 0) {
                    edit   = static_cast<int>(e);
                    next   = was->end;
                    number = std::to_string(was->value + known.moved);
                }
            }
            if (edit < 0) {
                if (into != 0) { break; }
                Said said  = skipped.value_or(Said{.from = at});
                said.token = source[at];
                said_.push_back(said);
                skipped.reset();
                at = next;
                continue;
            }
            const Edit& made      = edits_[static_cast<std::size_t>(edit)];
            const std::size_t now = made.after ? number.size() : made.now.size();
            for (; into < now && said_.size() < limit; ++into) {
                const TokenId token =
                    made.after ? (*hints.digits)[static_cast<std::size_t>(number[into] - '0')]
                               : made.now[into];
                said_.push_back({.token     = token,
                                 .from      = at,
                                 .into      = into,
                                 .edit      = edit,
                                 .edit_ends = into + 1 == now});
            }
            if (into < now) { break; }
            if (now == 0) { skipped = Said{.from = at, .edit = edit, .edit_ends = true}; }
            into = 0;
            at   = next;
        }
        said_end_ = {.from = at, .into = into};
    }

    std::optional<Place> place_, left_; // the copy, and the one before it, broken
    std::vector<Edit> edits_;
    std::optional<Edit> guess_;
    std::vector<Said> said_; // the last proposal
    Said said_end_;          // the place behind it
    std::size_t read_ = 0;   // the text's tokens at the last call
};

} // namespace ninferno::models::qwen3_5::detail
