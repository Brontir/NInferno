#pragma once

#include "ninferno/types.h"
#include "structured/constraint.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno::structured {

// Byte-level detector for the reasoning-section terminator in the presented output stream. It
// mirrors the output presentation, which splits reasoning from content at the same bytes.
class ReasoningGate {
public:
    ReasoningGate() = default;
    ReasoningGate(std::string marker, bool open) : marker_(std::move(marker)), open_(open) {}

    [[nodiscard]] bool open() const noexcept { return open_; }

    // Feeds one token's presented bytes. Returns the byte offset just past the marker when this
    // token completes it (the gate is then open), or npos.
    std::size_t feed(std::string_view bytes) noexcept;

private:
    std::string marker_;
    std::size_t matched_ = 0;
    bool open_           = true;
};

// A chain of drafts with what a grammar dictates in them (RequestConstraint::dictate): its length,
// and its first token that the grammar wrote; the ones before it are the drafts'.
struct DictatedChain {
    std::size_t length = 0;
    std::size_t from   = 0;
};

// Where a constrained output stands relative to its constrained text.
struct ConstraintGate {
    enum class Mode : std::uint8_t {
        // Before the first token of a model that opens its reasoning itself (Gemma 4's
        // <|channel>thought, gpt-oss's analysis channel, Qwen3's <think>): a token continues
        // either the reasoning open marker or the constrained text, which ever it can.
        Pending,
        // Inside a reasoning section: unconstrained, stop tokens withheld, until its terminator.
        Reasoning,
        // After a reasoning section the model opened: a short whitespace run before the text.
        Gap,
        // Where the answer may begin with a header (GrammarVocabulary::content_open): at the
        // output start and after a reasoning terminator. Bytes are held while they spell the start
        // of a header; a whole header is dropped, as the output presentation drops it, and
        // anything else is the answer's (header_next).
        Header,
        // The constrained text: every token masked by the grammar.
        Open,
    };
    Mode mode = Mode::Open;
    // Pending: bytes of the open marker matched so far, and whether the grammar admitted every
    // token too.
    std::size_t open_matched = 0;
    bool grammar_alive       = true;
    // Reasoning: the model opened it (its terminator leads to the Gap, not straight to the text).
    bool self_opened = false;
    // Gap: whitespace bytes taken.
    std::size_t gap_bytes = 0;
    // Pending: the open marker can still be what the model writes.
    bool open_alive = true;
    // Pending: an answer header can still be (header_held the bytes of it so far).
    bool header_alive = false;
    // Header and Pending: the bytes held that begin a header.
    std::string header_held;
    // Header: where the answer's text starts, with or without its header: the Gap after a
    // reasoning section the model opened, else the grammar.
    Mode header_next = Mode::Open;
    // Reasoning: the terminator detector.
    ReasoningGate close;
};

// One request's constrained-decoding state. The Engine worker owns it; nothing here is shared.
//
// Positions sampled while the reasoning section is open are unconstrained except that stop
// tokens are withheld, so a request cannot finish before its constrained content. From the token
// after the reasoning terminator (or from the first token when there is no reasoning), every
// position is masked by the grammar, and stop tokens are admitted only where the grammar accepts
// end of output. A model that opens its reasoning itself may do so at the first token: until a
// token departs from the open marker, rows admit both the marker's continuation and the grammar.
class RequestConstraint {
public:
    // may_open_reasoning: the model may open a reasoning section itself at the first token (the
    // prompt allows it and the output is presented, not raw), as the output session splits it.
    // strips_headers: the output presentation drops an answer header (GrammarVocabulary::
    // content_open) the answer begins with, so the grammar starts after one; a raw output keeps
    // it, and the grammar reads it. A grammar that spells the header itself
    // (reads_answer_header) reads it either way, and goes on across a reasoning section the model
    // opens from the open marker it read, instead of restarting after the terminator.
    RequestConstraint(std::shared_ptr<const CompiledConstraint> compiled, bool starts_in_reasoning,
                      bool may_open_reasoning = false, bool strips_headers = true);

    // Every round of a constrained request is masked, including rounds inside an open reasoning
    // section (stop tokens only). Writes drafts.size()+1 mask rows of stride_words each. Row j
    // admits the tokens that may follow the committed output plus drafts[0..j). Rows after a draft
    // the grammar rejects, or after an accepted stop token, are not consumable by acceptance and
    // repeat the last valid row. The matcher is restored before returning. On an internal failure
    // the constraint is marked violated and every row admits only stop tokens, which ends the
    // request. So does a round whose masks take longer than kRoundMasksLimit: the engine thread
    // computes them, so every other request waits meanwhile. A non-null progress counter is
    // advanced after every row computed.
    void fill_round(std::span<const TokenId> drafts, std::uint32_t* masks, std::size_t stride_words,
                    std::uint32_t* progress = nullptr) noexcept;

    // The samplers' own wait for a silent host (ops::kTokenMaskReleaseWaitNs): a constraint this
    // slow answers at a word or two a second, and its first slow round is the last.
    static constexpr std::chrono::milliseconds kRoundMasksLimit{1500};

    // Another limit, for a test.
    void limit_round_masks(std::chrono::nanoseconds limit) noexcept { round_masks_limit_ = limit; }

    // Whether dictate() may add to the next round's drafts: in the constrained text, with a
    // tokenizer, and not for a client's free grammar, whose time has no bound.
    [[nodiscard]] bool dictates() const noexcept;

    // A round's drafts with what the grammar dictates in them. The chain follows `drafts` as long
    // as the grammar admits them; where it dictates other text (a property's name the drafter does
    // not know) or the drafts end, it goes on with the dictated text and, where the grammar would
    // take any whitespace and punctuation, with what this answer wrote in the same place before
    // (joint). Writes the chain to `chain`, as far as it has room. Empty where the grammar adds
    // nothing to `drafts`, and where dictates() is false. A wrong guess costs a draft: the target
    // draws every token under its mask.
    [[nodiscard]] DictatedChain dictate(std::span<const TokenId> drafts,
                                        std::span<TokenId> chain) noexcept;

    // The rest of the output, its stop token last, where the grammar leaves no choice behind the
    // committed tokens: one text, and then nothing but the end. Whatever the model computed, its
    // masks would admit this alone. Empty where there is a choice, where it takes more than `most`
    // tokens, and where dictates() is false.
    [[nodiscard]] std::vector<TokenId> dictated_end(std::size_t most) noexcept;

    // Advances with tokens the Engine committed to the sequence (model-sampled or injected).
    void commit(std::span<const TokenId> tokens) noexcept;

    // The device reported that a mask could not be applied in time for this request.
    void record_device_fault() noexcept;

    [[nodiscard]] bool violated() const noexcept { return violated_; }

    // The next mask rows are a client's free grammar's (declares_free_grammar), which the engine
    // prices at runtime::MaskRowClass::FreeGrammar: before the first token (Pending), in the Gap
    // and in the constrained text the matcher computes them. Inside a reasoning section a row only
    // copies the no-stop mask, so it is not, until a committed token passes the terminator. A
    // pure function of the spec and the committed tokens; no decision reads how long a row took
    // (mask_host_seconds in stats() is telemetry).
    [[nodiscard]] bool free_grammar_rows() const noexcept {
        return declares_free_grammar(*compiled_) && gate_.mode != ConstraintGate::Mode::Reasoning;
    }
    [[nodiscard]] OutputConstraintStats stats() const;
    [[nodiscard]] std::uint32_t mask_words() const noexcept { return view_.mask_words; }

private:
    // The matcher a token advances and the steps it took there.
    struct Track {
        ConstraintMatcher* matcher = nullptr;
        // Successful accepts on `matcher` (a speculative round rolls them back).
        std::int64_t steps = 0;
        bool simulate      = false;
        // A speculative round moved to the scratch matcher; main_steps are the committed one's.
        bool scratch            = false;
        std::int64_t main_steps = 0;
    };

    // Moves `gate` and the track's matcher past one token. False when the token is not
    // admitted (a committed one is then a violation).
    bool advance(ConstraintGate& gate, TokenId token, Track& track, std::string& why);
    // Bytes after a self-opened reasoning's terminator: the Gap, then the grammar.
    bool after_reasoning(ConstraintGate& gate, std::string_view tail, Track& track,
                         std::string& why);
    // Bytes after a reasoning terminator: an answer header where the model has them, then `next`
    // (the Gap or the grammar).
    bool after_close(ConstraintGate& gate, std::string_view tail, ConstraintGate::Mode next,
                     Track& track, std::string& why);
    // Bytes in the Header mode: held while they begin a header, dropped with a whole one.
    bool header_bytes(ConstraintGate& gate, std::string_view bytes, Track& track,
                      std::string& why);
    // The answer's text from `bytes` on, in `next` (the Gap or the grammar).
    bool enter_text(ConstraintGate& gate, ConstraintGate::Mode next, std::string_view bytes,
                    Track& track, std::string& why);
    // Whether `held` followed by `bytes` begins or is a header, and is not past one.
    [[nodiscard]] bool on_header(std::string_view held, std::string_view bytes) const noexcept;
    // Admits the tokens that continue a header from `held`, and those that complete one and go
    // on into text the answer admits (it starts in `next`, the Gap or the grammar).
    void admit_header(std::uint32_t* row, std::string_view held, ConstraintGate::Mode next) const;
    [[nodiscard]] bool is_stop(TokenId token) const noexcept;
    // What the answer wrote after an earlier place that ends as `text` does, where the grammar
    // admits it here: the whitespace and punctuation up to the next word. "" inside a string.
    // `dictated`: the end of `text` is not the answer's but of this chain.
    [[nodiscard]] std::string joint(std::string_view text, bool dictated);
    // The dictated bytes from here on, joints among them, and `forced` first.
    [[nodiscard]] std::string dictated_text(std::string text, std::string forced,
                                            std::size_t bytes);
    // forced_text() behind the committed tokens, asked for once.
    [[nodiscard]] const std::string& forced_here();
    // Whether the grammar admits stop tokens and nothing else.
    [[nodiscard]] bool only_stops(ConstraintMatcher& matcher);
    // The grammar restarts after a reasoning section the model opened.
    void reopen(Track& track);
    void violate(std::string reason) noexcept;
    void write_row(std::uint32_t* row, const ConstraintGate& gate, ConstraintMatcher& matcher);

    std::shared_ptr<const CompiledConstraint> compiled_;
    ConstraintMatcher matcher_;
    std::optional<ConstraintMatcher> scratch_;
    ConstraintVocabularyView view_;
    ConstraintGate gate_;
    // The answer may begin with a header the gate steps through (strips_headers, a format that
    // has them, and a grammar that does not spell them itself).
    bool headers_ = false;
    // The grammar spells the answer header and the reasoning open marker (reads_answer_header).
    bool reads_header_ = false;
    bool violated_ = false;
    bool too_slow_                              = false;
    std::chrono::nanoseconds round_masks_limit_ = kRoundMasksLimit;
    std::string violation_;
    // The end of the constrained text committed so far, for joint().
    std::string written_;
    std::optional<std::string> forced_; // forced_here()
    std::uint64_t masked_positions_ = 0;
    std::uint64_t mask_host_ns_     = 0;
};

} // namespace ninferno::structured
