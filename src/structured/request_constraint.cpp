#include "structured/request_constraint.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <string>
#include <utility>

namespace ninferno::structured {

namespace {

// Longest whitespace run between a reasoning section the model opened itself and the constrained
// text, as CompilerOptions::reasoning_whitespace_run allows after a prompt's reasoning section.
constexpr std::size_t kGapBytes = 4;

// What joint() may look back at, in bytes: several objects of an array.
constexpr std::size_t kWrittenBytes = 1024;
// The earlier places of a kind that joint() tries: after a closing quote a colon, a comma or a
// bracket may follow.
constexpr std::size_t kJointTries = 4;
// Bytes of text a draft is expected to need at most, so that a chain's text is not cut short.
constexpr std::size_t kDraftBytes      = 12;
constexpr std::string_view kJointBytes = " \t\n\r:,{}[]\"";

bool blank(std::string_view bytes) noexcept {
    return !bytes.empty() && std::all_of(bytes.begin(), bytes.end(), [](char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    });
}

// Bytes held at the start of an answer header that the presentation drops when the output ends on
// them: header markup ("<|" or "="), as chat::is_cut_content_header decides (the bytes held always
// begin a header). Plain bytes (" ") it publishes as the answer.
bool cut_header(std::string_view held) noexcept {
    return held.find("<|") != std::string_view::npos || held.find('=') != std::string_view::npos;
}

// `bytes` as far as it is whole characters: a grammar dictates bytes, and two names may begin with
// the same half of one. Empty where it starts inside a character.
std::string_view whole_characters(std::string_view bytes) noexcept {
    const auto inside = [](char c) { return (static_cast<unsigned char>(c) & 0xC0U) == 0x80U; };
    if (!bytes.empty() && inside(bytes.front())) { return {}; }
    std::size_t last = bytes.size();
    while (last != 0 && inside(bytes[last - 1])) { --last; }
    if (last == 0) { return {}; }
    const auto lead          = static_cast<unsigned char>(bytes[last - 1]);
    const std::size_t length = lead < 0x80U ? 1 : lead < 0xE0U ? 2 : lead < 0xF0U ? 3 : 4;
    return last - 1 + length == bytes.size() ? bytes : bytes.substr(0, last - 1);
}

// How `bytes` continues `marker` after `matched` bytes: 0 when it does not, else the bytes of
// the token that lie on the marker (all of them, or fewer when the token completes it and goes
// on).
std::size_t on_marker(std::string_view marker, std::size_t matched,
                      std::string_view bytes) noexcept {
    if (bytes.empty() || matched >= marker.size()) { return 0; }
    const std::size_t rest = marker.size() - matched;
    const std::size_t take = std::min(rest, bytes.size());
    return marker.compare(matched, take, bytes.substr(0, take)) == 0 ? take : 0;
}

} // namespace

std::size_t ReasoningGate::feed(std::string_view bytes) noexcept {
    if (open_) { return std::string_view::npos; }
    for (std::size_t offset = 0; offset < bytes.size(); ++offset) {
        const char byte = bytes[offset];
        // The marker has no repeated prefix for the models NInferno serves ("</think>"), but a
        // general failure function keeps the detector exact for any marker.
        while (matched_ != 0 && byte != marker_[matched_]) {
            std::size_t fallback = 0;
            for (std::size_t length = matched_ - 1; length != 0; --length) {
                if (marker_.compare(0, length, marker_, matched_ - length, length) == 0) {
                    fallback = length;
                    break;
                }
            }
            matched_ = fallback;
        }
        if (byte == marker_[matched_]) { ++matched_; }
        if (matched_ == marker_.size()) {
            open_    = true;
            matched_ = 0;
            return offset + 1;
        }
    }
    return std::string_view::npos;
}

RequestConstraint::RequestConstraint(std::shared_ptr<const CompiledConstraint> compiled,
                                     bool starts_in_reasoning, bool may_open_reasoning,
                                     bool strips_headers)
    : compiled_(compiled), matcher_(std::move(compiled)),
      view_(vocabulary_view(matcher_.compiled())) {
    const std::string& close = view_.vocabulary->reasoning_close;
    reads_header_            = reads_answer_header(*compiled_);
    headers_ = strips_headers && !reads_header_ && !view_.vocabulary->content_open.empty();
    const bool headers       = headers_;
    gate_.close              = ReasoningGate(close, true);
    if (close.empty()) {
        gate_.mode = ConstraintGate::Mode::Open;
    } else if (starts_in_reasoning) {
        gate_.mode  = ConstraintGate::Mode::Reasoning;
        gate_.close = ReasoningGate(close, false);
    } else if (may_open_reasoning && !view_.vocabulary->reasoning_open.empty()) {
        gate_.mode         = ConstraintGate::Mode::Pending;
        gate_.header_alive = headers;
        return;
    }
    // An answer the model begins without reasoning may carry its header too (the output
    // presentation drops it there as well).
    if (gate_.mode == ConstraintGate::Mode::Open && headers) {
        gate_.mode        = ConstraintGate::Mode::Header;
        gate_.header_next = ConstraintGate::Mode::Open;
    }
}

bool RequestConstraint::on_header(std::string_view held, std::string_view bytes) const noexcept {
    // A token the presentation does not show (a stop token) continues no header.
    if (bytes.empty()) { return false; }
    for (const std::string& header : view_.vocabulary->content_open) {
        if (held.size() + bytes.size() > header.size()) { continue; }
        if (header.compare(0, held.size(), held) == 0 &&
            header.compare(held.size(), bytes.size(), bytes) == 0) {
            return true;
        }
    }
    return false;
}

bool RequestConstraint::is_stop(TokenId token) const noexcept {
    const auto& stops = view_.vocabulary->stop_token_ids;
    return std::find(stops.begin(), stops.end(), token) != stops.end();
}

void RequestConstraint::admit_header(std::uint32_t* row, std::string_view held,
                                     ConstraintGate::Mode next) const {
    for (const TokenId token : *view_.header_candidates) {
        const std::string_view bytes = view_.presented(token);
        bool admit                   = on_header(held, bytes);
        if (!admit && !bytes.empty()) {
            // A token that completes a header and goes on: what lies past the header enters the
            // answer's text (enter_text, from the grammar's start: nothing reached it yet).
            const std::string text = std::string(held) + std::string(bytes);
            for (const std::string& header : view_.vocabulary->content_open) {
                if (text.size() <= header.size() || !std::string_view(text).starts_with(header)) {
                    continue;
                }
                std::string_view rest = std::string_view(text).substr(header.size());
                std::size_t run       = 0;
                while (next == ConstraintGate::Mode::Gap && run < rest.size() && run < kGapBytes &&
                       blank(rest.substr(run, 1))) {
                    ++run;
                }
                rest.remove_prefix(run);
                ConstraintMatcher fresh(compiled_);
                admit = rest.empty() || fresh.accept_bytes(rest);
                break;
            }
        }
        if (admit) {
            row[static_cast<std::uint32_t>(token) >> 5U] |=
                1U << (static_cast<std::uint32_t>(token) & 31U);
        }
    }
}

void RequestConstraint::violate(std::string reason) noexcept {
    if (violated_) { return; }
    violated_ = true;
    try {
        violation_ = std::move(reason);
    } catch (...) {}
}

void RequestConstraint::write_row(std::uint32_t* row, const ConstraintGate& gate,
                                  ConstraintMatcher& matcher) {
    const std::size_t words = view_.mask_words;
    const auto admit        = [&](TokenId token) {
        row[static_cast<std::uint32_t>(token) >> 5U] |=
            1U << (static_cast<std::uint32_t>(token) & 31U);
    };
    switch (gate.mode) {
    case ConstraintGate::Mode::Reasoning:
        std::memcpy(row, view_.no_stop_mask, words * sizeof(std::uint32_t));
        return;
    case ConstraintGate::Mode::Open:
        matcher.fill_mask(row);
        return;
    case ConstraintGate::Mode::Gap:
        matcher.fill_mask(row);
        for (const TokenId token : *view_.blank_tokens) {
            if (gate.gap_bytes + view_.presented(token).size() <= kGapBytes) { admit(token); }
        }
        return;
    case ConstraintGate::Mode::Pending: {
        if (gate.grammar_alive) {
            matcher.fill_mask(row);
        } else {
            std::memset(row, 0, words * sizeof(std::uint32_t));
        }
        const std::string_view marker = view_.vocabulary->reasoning_open;
        for (const TokenId token : *view_.open_candidates) {
            if (gate.open_alive && on_marker(marker, gate.open_matched, view_.presented(token)) != 0) {
                admit(token);
            }
        }
        if (gate.header_alive) {
            // As in the Header mode: no stop inside header markup the presentation would drop
            // (the bytes held may be the grammar's whole answer too, " to=").
            if (cut_header(gate.header_held)) {
                for (const std::int32_t stop : view_.vocabulary->stop_token_ids) {
                    row[static_cast<std::uint32_t>(stop) >> 5U] &=
                        ~(1U << (static_cast<std::uint32_t>(stop) & 31U));
                }
            }
            admit_header(row, gate.header_held, ConstraintGate::Mode::Open);
        }
        return;
    }
    case ConstraintGate::Mode::Header: {
        // Beside the header's continuation, what the answer's text admits after the bytes held,
        // as they would enter it (enter_text): the Gap's whitespace run first where it follows a
        // reasoning section the model opened, the rest to the grammar.
        const std::string_view held = gate.header_held;
        const bool gap              = gate.header_next == ConstraintGate::Mode::Gap;
        std::size_t run             = 0;
        while (gap && run < held.size() && gate.gap_bytes + run < kGapBytes &&
               blank(held.substr(run, 1))) {
            ++run;
        }
        const std::string_view text = held.substr(run);
        if (text.empty()) {
            matcher.fill_mask(row);
            for (const TokenId token : *view_.blank_tokens) {
                if (gap && gate.gap_bytes + run + view_.presented(token).size() <= kGapBytes) {
                    admit(token);
                }
            }
        } else if (matcher.accept_bytes(text)) {
            matcher.fill_mask(row);
            matcher.rollback(1);
        } else {
            std::memset(row, 0, words * sizeof(std::uint32_t));
        }
        // A stop token does not end the output inside header markup (advance refuses it there),
        // even where the grammar would accept the bytes held as a whole answer: the presentation
        // drops them. Plain bytes held (" ") it publishes, so the grammar decides.
        if (cut_header(held)) {
            for (const std::int32_t stop : view_.vocabulary->stop_token_ids) {
                row[static_cast<std::uint32_t>(stop) >> 5U] &=
                    ~(1U << (static_cast<std::uint32_t>(stop) & 31U));
            }
        }
        admit_header(row, held, gate.header_next);
        return;
    }
    }
}

void RequestConstraint::reopen(Track& track) {
    // Before the open marker the grammar was at its start (Pending holds only while every token
    // lies on the marker), so the text after the reasoning starts a fresh matcher. A speculative
    // round takes a scratch one and leaves the committed matcher to its own rollback.
    if (track.simulate) {
        if (!track.scratch) { track.main_steps = track.steps; }
        scratch_.emplace(compiled_);
        track.matcher = &*scratch_;
        track.steps   = 0;
        track.scratch = true;
    } else {
        matcher_ = ConstraintMatcher(compiled_);
    }
}

bool RequestConstraint::after_reasoning(ConstraintGate& gate, std::string_view tail, Track& track,
                                        std::string& why) {
    // A whitespace run the gap admits, then the grammar's text.
    std::size_t at = 0;
    while (at < tail.size() && gate.gap_bytes < kGapBytes && blank(tail.substr(at, 1))) {
        ++at;
        ++gate.gap_bytes;
    }
    if (at == tail.size()) { return true; }
    gate.mode = ConstraintGate::Mode::Open;
    if (!track.matcher->accept_bytes(tail.substr(at))) {
        why = "content following the reasoning terminator is not admitted by the constraint";
        return false;
    }
    ++track.steps;
    return true;
}

bool RequestConstraint::enter_text(ConstraintGate& gate, ConstraintGate::Mode next,
                                   std::string_view bytes, Track& track, std::string& why) {
    gate.header_held.clear();
    if (next == ConstraintGate::Mode::Gap) {
        gate.mode = ConstraintGate::Mode::Gap;
        return after_reasoning(gate, bytes, track, why);
    }
    gate.mode = ConstraintGate::Mode::Open;
    if (bytes.empty()) { return true; }
    if (!track.matcher->accept_bytes(bytes)) {
        why = "the answer's first bytes are not admitted by the constraint";
        return false;
    }
    ++track.steps;
    return true;
}

bool RequestConstraint::header_bytes(ConstraintGate& gate, std::string_view bytes, Track& track,
                                     std::string& why) {
    // As the output presentation strips a header (strip_content_header): a whole header is
    // dropped, bytes that may still begin one are held, anything else is the answer's text.
    const std::string held = gate.header_held + std::string(bytes);
    for (const std::string& header : view_.vocabulary->content_open) {
        if (std::string_view(held).starts_with(header)) {
            return enter_text(gate, gate.header_next, std::string_view(held).substr(header.size()),
                              track, why);
        }
    }
    if (on_header({}, held)) {
        gate.header_held = held;
        return true;
    }
    return enter_text(gate, gate.header_next, held, track, why);
}

bool RequestConstraint::after_close(ConstraintGate& gate, std::string_view tail,
                                    ConstraintGate::Mode next, Track& track, std::string& why) {
    if (!headers_) { return enter_text(gate, next, tail, track, why); }
    gate.mode        = ConstraintGate::Mode::Header;
    gate.header_next = next;
    gate.header_held.clear();
    return tail.empty() || header_bytes(gate, tail, track, why);
}

bool RequestConstraint::advance(ConstraintGate& gate, TokenId token, Track& track,
                                std::string& why) {
    ConstraintMatcher& matcher = *track.matcher;
    switch (gate.mode) {
    case ConstraintGate::Mode::Open:
        if (matcher.terminated()) {
            why = "a token was committed after the constrained output ended";
            return false;
        }
        if (!matcher.accept_token(token)) {
            why = "committed token " + std::to_string(token) + " is not admitted by the constraint";
            return false;
        }
        ++track.steps;
        return true;
    case ConstraintGate::Mode::Gap: {
        const std::string_view bytes = view_.presented(token);
        if (blank(bytes) && gate.gap_bytes + bytes.size() <= kGapBytes) {
            gate.gap_bytes += bytes.size();
            return true;
        }
        gate.mode = ConstraintGate::Mode::Open;
        if (!advance(gate, token, track, why)) {
            gate.mode = ConstraintGate::Mode::Gap;
            return false;
        }
        return true;
    }
    case ConstraintGate::Mode::Header: {
        const std::string_view bytes = view_.presented(token);
        // A stop token (shown or not, preserve_special_tokens) is the answer's, after the bytes
        // held, which the presentation publishes unless they are header markup it cut short. Any
        // other token's bytes go through the header (header_bytes); one it does not show is a
        // control token the grammar decides.
        if (!bytes.empty() && !is_stop(token)) { return header_bytes(gate, bytes, track, why); }
        if (cut_header(gate.header_held)) {
            why = "committed token " + std::to_string(token) + " interrupts an answer header";
            return false;
        }
        const ConstraintGate saved = gate;
        const std::string held     = gate.header_held;
        if (!enter_text(gate, gate.header_next, held, track, why) ||
            !advance(gate, token, track, why)) {
            gate = saved;
            return false;
        }
        return true;
    }
    case ConstraintGate::Mode::Reasoning: {
        const std::string_view bytes = view_.presented(token);
        const std::size_t tail       = gate.close.feed(bytes);
        if (tail == std::string_view::npos) { return true; }
        // A reasoning section the prompt opened goes straight to the grammar, which carries its
        // own whitespace prefix (follows_reasoning); one the model opened to the Gap. Either may
        // take an answer header first.
        const auto next =
            gate.self_opened ? ConstraintGate::Mode::Gap : ConstraintGate::Mode::Open;
        return after_close(gate, bytes.substr(tail), next, track, why);
    }
    case ConstraintGate::Mode::Pending: {
        const std::string_view bytes  = view_.presented(token);
        if ((bytes.empty() || is_stop(token)) && gate.header_alive &&
            cut_header(gate.header_held)) {
            why = "committed token " + std::to_string(token) + " interrupts an answer header";
            return false;
        }
        const std::string_view marker = view_.vocabulary->reasoning_open;
        const std::size_t on = gate.open_alive ? on_marker(marker, gate.open_matched, bytes) : 0;
        const bool opens              = on != 0 && gate.open_matched + on == marker.size();
        const bool header    = gate.header_alive && on_header(gate.header_held, bytes);
        bool grammar         = false;
        if (gate.grammar_alive && !matcher.terminated()) {
            // A grammar that spells the open marker itself takes only the marker's bytes of the
            // token that completes it: the bytes past them are the reasoning's.
            const bool accepted = opens && reads_header_ && on < bytes.size()
                                      ? matcher.accept_bytes(bytes.substr(0, on))
                                      : matcher.accept_token(token);
            if (accepted) {
                grammar = true;
                ++track.steps;
            }
        }
        if (opens) {
            // The model opened its reasoning: the grammar waits for its terminator. It restarts
            // after it, unless it read the marker itself (reads_answer_header): it then goes on
            // from the marker, so its rule for what may follow a reasoning section holds.
            gate.mode        = ConstraintGate::Mode::Reasoning;
            gate.close       = ReasoningGate(view_.vocabulary->reasoning_close, false);
            gate.self_opened = true;
            if (!(reads_header_ && grammar)) { reopen(track); }
            const std::string_view rest = bytes.substr(on);
            if (!rest.empty()) {
                const std::size_t tail = gate.close.feed(rest);
                if (tail != std::string_view::npos) {
                    return after_close(gate, rest.substr(tail), ConstraintGate::Mode::Gap, track,
                                       why);
                }
            }
            return true;
        }
        if (gate.header_alive && !bytes.empty()) {
            const std::string held = gate.header_held + std::string(bytes);
            for (const std::string& h : view_.vocabulary->content_open) {
                if (std::string_view(held).starts_with(h)) {
                    // The model began its answer with a header: the grammar starts after it, with
                    // what the token holds past it (as strip_content_header passes it on).
                    reopen(track);
                    return enter_text(gate, ConstraintGate::Mode::Open,
                                      std::string_view(held).substr(h.size()), track, why);
                }
            }
        }
        if (on != 0 || header) {
            if (on != 0) {
                gate.open_matched += on;
            } else {
                gate.open_alive = false;
            }
            if (header) {
                gate.header_held += bytes;
            } else {
                gate.header_alive = false;
                gate.header_held.clear();
            }
            if (!grammar) { gate.grammar_alive = false; }
            return true;
        }
        if (grammar) {
            // The text started: what it took while it could still have been the marker stays.
            gate.mode = ConstraintGate::Mode::Open;
            return true;
        }
        why = "committed token " + std::to_string(token) +
              " neither opens the reasoning nor is admitted by the constraint";
        return false;
    }
    }
    return false;
}

void RequestConstraint::fill_round(std::span<const TokenId> drafts, std::uint32_t* masks,
                                   std::size_t stride_words, std::uint32_t* progress) noexcept {
    const auto started      = std::chrono::steady_clock::now();
    const std::size_t words = view_.mask_words;
    const std::size_t rows  = drafts.size() + 1;
    const auto row_at       = [&](std::size_t index) { return masks + index * stride_words; };
    // A large grammar can take longer over a wide verify window than the kernels wait for a
    // silent host; each row computed tells them the host is still working.
    const auto advanced = [&] {
        if (progress != nullptr) {
            std::atomic_ref<std::uint32_t>(*progress).fetch_add(1U, std::memory_order_relaxed);
        }
    };
    const auto stop_only    = [&] {
        for (std::size_t index = 0; index < rows; ++index) {
            std::memcpy(row_at(index), view_.stop_only_mask, words * sizeof(std::uint32_t));
        }
    };
    if (violated_) {
        stop_only();
        return;
    }

    Track track{.matcher = &matcher_, .simulate = true};
    const auto restore = [&] {
        matcher_.rollback(
            static_cast<std::uint32_t>(track.scratch ? track.main_steps : track.steps));
        scratch_.reset();
    };
    try {
        ConstraintGate gate = gate_;
        const auto deadline = started + round_masks_limit_;
        track.matcher->set_mask_deadline(deadline);
        write_row(row_at(0), gate, *track.matcher);
        advanced();
        bool consumable = true;
        std::string why;
        for (std::size_t index = 0; index < drafts.size(); ++index) {
            // A draft the row admits is always admitted here; one it does not ends what
            // acceptance can consume (the masked choice at this column differs from it).
            if (consumable && !advance(gate, drafts[index], track, why)) { consumable = false; }
            if (std::chrono::steady_clock::now() > deadline) { throw MaskTooSlow(); }
            if (consumable && !track.matcher->terminated()) {
                track.matcher->set_mask_deadline(deadline); // a reopened grammar has a new one
                write_row(row_at(index + 1), gate, *track.matcher);
                advanced();
            } else {
                // Not consumable by acceptance: its draft was rejected or the output already
                // ended. Any non-empty row is sound; repeat the previous one.
                consumable = false;
                std::memcpy(row_at(index + 1), row_at(index), words * sizeof(std::uint32_t));
            }
        }
        restore();
        masked_positions_ += rows;
    } catch (const MaskTooSlow&) {
        // The matchers stay as they are: a violated constraint calls them no more.
        too_slow_ = true;
        violate("its token masks take too long to compute: the grammar can read one text in too "
                "many ways. Avoid a counted group whose parts can follow or contain one another");
        stop_only();
    } catch (const std::exception& error) {
        try {
            restore();
        } catch (...) {}
        violate(std::string("grammar matcher failed while computing a mask: ") + error.what());
        stop_only();
    } catch (...) {
        violate("grammar matcher failed while computing a mask");
        stop_only();
    }
    const auto elapsed =
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - started)
                                       .count());
    mask_host_ns_ += elapsed; // telemetry only (stats().mask_host_seconds)
}

std::string RequestConstraint::joint(std::string_view text, bool dictated) {
    if (text.empty() || matcher_.terminated()) { return {}; }
    if (matcher_.accept_bytes("x")) { // inside a string: its text is the model's
        matcher_.rollback(1);
        return {};
    }
    // Whitespace after whitespace of its own it does not write: a grammar that takes any takes it
    // again after each, and the chain would be a row of spaces.
    const bool spaced   = dictated && blank(text.substr(text.size() - 1));
    const auto admitted = [&](std::string_view run) {
        if (run.empty() || (spaced && blank(run.substr(0, 1))) || !matcher_.accept_bytes(run)) {
            return false;
        }
        matcher_.rollback(1);
        return true;
    };
    // The joints before this place, the nearest first: those after the same byte, a closing quote
    // or a bracket, before those after any other (`true` is followed as a name was).
    const char last = text.back();
    std::array<std::string_view, 2 * kJointTries> runs;
    std::size_t count = 0;
    for (const bool same : {true, false}) {
        const std::size_t most = count + kJointTries;
        for (std::size_t at = text.size() - 1; at != 0 && count < most;) {
            at = same ? text.rfind(last, at - 1) : text.find_last_not_of(kJointBytes, at - 1);
            if (at == std::string_view::npos) { break; }
            const std::size_t end = text.find_first_not_of(kJointBytes, at + 1);
            if (end == std::string_view::npos) { continue; }
            std::string_view run = text.substr(at + 1, end - at - 1);
            // A string's own closing quote is not what follows it.
            if (!same && run.starts_with('"')) { run.remove_prefix(1); }
            if (!run.empty()) { runs[count++] = run; }
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        if (admitted(runs[i])) { return std::string(runs[i]); }
    }
    // Before a value of another kind: the part of a joint the grammar still admits.
    for (std::size_t i = 0; i < count; ++i) {
        for (std::string_view run = runs[i]; run.size() > 1;) {
            run.remove_suffix(1);
            if (admitted(run)) { return std::string(run); }
        }
    }
    return {};
}

std::string RequestConstraint::dictated_text(std::string text, std::string forced,
                                             std::size_t bytes) {
    std::string out;
    std::uint32_t steps = 0;
    while (true) {
        if (forced.empty()) { forced = joint(text, !out.empty()); }
        if (forced.empty() || !matcher_.accept_bytes(forced)) { break; }
        ++steps;
        out += forced;
        text += forced;
        if (out.size() >= bytes || matcher_.terminated()) { break; }
        forced = matcher_.forced_text();
    }
    matcher_.rollback(steps);
    return out;
}

bool RequestConstraint::dictates() const noexcept {
    return view_.vocabulary->encode && !violated_ && gate_.mode == ConstraintGate::Mode::Open &&
           !declares_free_grammar(*compiled_);
}

DictatedChain RequestConstraint::dictate(std::span<const TokenId> drafts,
                                         std::span<TokenId> chain) noexcept {
    if (!dictates()) { return {}; }
    const auto started  = std::chrono::steady_clock::now();
    std::uint32_t steps = 0;
    std::size_t count   = 0;
    std::size_t from    = chain.size(); // the first dictated token's place
    try {
        std::string text = written_;
        const auto take  = [&](TokenId token) {
            if (count == chain.size() || matcher_.terminated() || !matcher_.accept_token(token)) {
                return false;
            }
            ++steps;
            chain[count++] = token;
            text += view_.presented(token);
            return true;
        };
        std::size_t at = 0;
        std::string forced;
        for (; count < chain.size() && !matcher_.terminated(); ++at) {
            forced = matcher_.forced_text();
            if (at == drafts.size()) { break; }
            const std::string_view bytes = view_.presented(drafts[at]);
            // The drafter's own spelling of the dictated text is the likelier one.
            const bool agrees =
                forced.empty() ||
                (!bytes.empty() && (forced.starts_with(bytes) || bytes.starts_with(forced)));
            if (!agrees || !take(drafts[at])) { break; }
            forced.clear();
        }
        if (count < chain.size() && !matcher_.terminated() &&
            (at == drafts.size() || !forced.empty())) {
            const std::string dictation =
                dictated_text(text, std::move(forced), (chain.size() - count) * kDraftBytes);
            const std::string_view ahead = whole_characters(dictation);
            from                         = count;
            if (!ahead.empty()) {
                for (const TokenId token : view_.vocabulary->encode(ahead)) {
                    if (!take(token)) { break; }
                }
            }
        }
        matcher_.rollback(steps);
    } catch (const std::exception& error) {
        violate(std::string("grammar matcher failed while drafting: ") + error.what());
        return {};
    } catch (...) {
        violate("grammar matcher failed while drafting");
        return {};
    }
    mask_host_ns_ +=
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - started)
                                       .count());
    return count > from ? DictatedChain{count, from} : DictatedChain{};
}

bool RequestConstraint::only_stops(ConstraintMatcher& matcher) {
    if (!matcher.completed()) { return false; }
    // Most answers that could end here could go on too, and a byte or two tell.
    for (const std::string_view byte : {" ", "\n", "a", "0", "\"", ",", "."}) {
        if (matcher.accept_bytes(byte)) {
            matcher.rollback(1);
            return false;
        }
    }
    std::vector<std::uint32_t> mask(view_.mask_words);
    matcher.set_mask_deadline(std::chrono::steady_clock::now() + round_masks_limit_);
    matcher.fill_mask(mask.data());
    for (std::size_t word = 0; word < mask.size(); ++word) {
        if ((mask[word] & ~view_.stop_only_mask[word]) != 0) { return false; }
    }
    return true;
}

std::vector<TokenId> RequestConstraint::dictated_end(std::span<const TokenId> sampled,
                                                     std::size_t most) noexcept {
    if (most == 0 || violated_ || !view_.vocabulary->encode || declares_free_grammar(*compiled_)) {
        return {};
    }
    const auto started = std::chrono::steady_clock::now();
    std::vector<TokenId> out;
    Track track{.matcher = &matcher_, .simulate = true};
    const auto find = [&] {
        ConstraintGate gate = gate_;
        std::string why;
        for (const TokenId token : sampled) {
            if (track.matcher->terminated() || !advance(gate, token, track, why)) { return; }
        }
        ConstraintMatcher& matcher = *track.matcher;
        if (gate.mode != ConstraintGate::Mode::Open || matcher.terminated()) { return; }
        std::string text;
        std::uint32_t steps = 0;
        for (std::string forced = matcher.forced_text(); !forced.empty();
             forced             = matcher.forced_text()) {
            if (text.size() + forced.size() > most * kDraftBytes || !matcher.accept_bytes(forced)) {
                matcher.rollback(steps);
                return;
            }
            ++steps;
            text += forced;
        }
        const bool ends = only_stops(matcher) && whole_characters(text).size() == text.size();
        matcher.rollback(steps);
        if (!ends) { return; }
        // The same text as tokens, and the first stop token that the grammar takes behind it.
        std::uint32_t taken = 0;
        const auto take     = [&](TokenId token) {
            if (!matcher.accept_token(token)) { return false; }
            ++taken;
            out.push_back(token);
            return true;
        };
        bool whole = true;
        if (!text.empty()) {
            for (const TokenId token : view_.vocabulary->encode(text)) {
                whole = whole && take(token);
            }
        }
        const auto& stops = view_.vocabulary->stop_token_ids;
        if (!whole || std::none_of(stops.begin(), stops.end(), take) || out.size() > most) {
            out.clear();
        }
        matcher.rollback(taken);
    };
    try {
        find();
        matcher_.rollback(
            static_cast<std::uint32_t>(track.scratch ? track.main_steps : track.steps));
        scratch_.reset();
    } catch (const std::exception& error) {
        violate(std::string("grammar matcher failed at the end of an answer: ") + error.what());
        return {};
    } catch (...) {
        violate("grammar matcher failed at the end of an answer");
        return {};
    }
    mask_host_ns_ +=
        static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                       std::chrono::steady_clock::now() - started)
                                       .count());
    return out;
}

void RequestConstraint::commit(std::span<const TokenId> tokens) noexcept {
    try {
        std::string why;
        for (const TokenId token : tokens) {
            if (violated_) { return; }
            Track track{.matcher = &matcher_, .simulate = false};
            if (!advance(gate_, token, track, why)) { violate(why); }
            if (gate_.mode == ConstraintGate::Mode::Open) {
                written_ += view_.presented(token);
                if (written_.size() > 2 * kWrittenBytes) {
                    written_.erase(0, written_.size() - kWrittenBytes);
                }
            }
        }
    } catch (const std::exception& error) {
        violate(std::string("grammar matcher failed on a committed token: ") + error.what());
    } catch (...) {
        violate("grammar matcher failed on a committed token");
    }
}

void RequestConstraint::record_device_fault() noexcept {
    violate("the device did not observe the token mask release in time; the round was sampled "
            "without its mask");
}

OutputConstraintStats RequestConstraint::stats() const {
    OutputConstraintStats out;
    out.active    = true;
    out.violated  = violated_;
    out.violation = violation_;
    out.too_slow          = too_slow_;
    out.complete  = !violated_ && gate_.mode == ConstraintGate::Mode::Open && matcher_.completed();
    out.masked_positions  = masked_positions_;
    out.mask_host_seconds = static_cast<double>(mask_host_ns_) * 1.0e-9;
    return out;
}

} // namespace ninferno::structured
