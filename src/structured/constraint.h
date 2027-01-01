#pragma once

#include "ninferno/types.h"
#include "structured/vocabulary.h"

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace ninferno::structured {

struct CompilerOptions {
    // Largest accepted schema, regex, grammar or structural-tag text, and choice list.
    std::size_t max_definition_bytes = 256U * 1024U;
    std::size_t max_choices          = 4096;
    // A compile that does not finish in time returns "constraint_compile_timeout". It then keeps
    // running with nobody waiting (an orphan) and caches its result, so a client's retry finds it.
    // An orphan is cancelled, oldest first, as soon as another request needs a compile slot. Any
    // compile, waited for or not, is cancelled once it has run compile_runtime_multiple *
    // compile_timeout in total, however often it is asked for again. A cancelled compile stops at
    // its next token-mask checkpoint, frees its slot and threads, and caches nothing; a request
    // that was waiting on it compiles afresh within its own timeout. Only the token-mask phase
    // and the gaps between the build steps before it have checkpoints; a build step itself runs to
    // its end, and a cancelled compile keeps its slot and its table entry until its worker is out,
    // so a request for the same constraint waits for it instead of starting a second copy. At most
    // max_concurrent compiles run at once; a request that cannot start one within the timeout gets
    // "constraint_compiler_busy".
    std::chrono::milliseconds compile_timeout{10000};
    // Total run time of one compile, in timeouts (at least 1). A policy constant, not a derived
    // one: it caps the CPU a single pathological constraint can burn at five timeouts, and a client
    // that retries once per timeout still sees a compile that needs up to five of them finish and
    // be cached (the first request waits one, each of the four retries one more).
    std::uint32_t compile_runtime_multiple = 5;
    // Test hooks. checkpoint_hook runs on a compile worker thread before every cancel decision
    // (it may block); clock_ns replaces the steady clock (nanoseconds) for the run-time cap.
    std::function<void()> checkpoint_hook;
    std::function<std::int64_t()> clock_ns;
    std::uint32_t max_concurrent = 4;
    // Compiled constraints are cached by their exact spec up to this many bytes.
    std::size_t cache_bytes = 512ULL << 20U;
    int compile_threads     = 8;
    // Longest insignificant whitespace run between JSON tokens (unless compact_json), and longest
    // leading whitespace run after a reasoning section (follows_reasoning).
    int json_whitespace_run      = 64;
    int reasoning_whitespace_run = 4;
};

class CompiledConstraint;

// Per-vocabulary grammar compiler. Thread-safe; compile() is called from request threads.
class ConstraintCompiler {
public:
    ConstraintCompiler(GrammarVocabulary vocabulary, CompilerOptions options = {});
    ~ConstraintCompiler();
    ConstraintCompiler(const ConstraintCompiler&)            = delete;
    ConstraintCompiler& operator=(const ConstraintCompiler&) = delete;

    // Throws OutputConstraintError; never returns null. A caller that is `given_up` while it
    // waits gets RequestError (Cancelled) within kCancellationPoll; the compile goes on as one
    // that timed out does.
    static constexpr std::chrono::milliseconds kCancellationPoll{50};
    [[nodiscard]] std::shared_ptr<const CompiledConstraint>
    compile(const OutputConstraintSpec& spec, const std::function<bool()>& given_up = {}) const;

    [[nodiscard]] const GrammarVocabulary& vocabulary() const noexcept;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

// A mask passed its matcher's deadline.
class MaskTooSlow : public std::runtime_error {
public:
    MaskTooSlow() : std::runtime_error("the token mask took too long") {}
};

// One request's position in a compiled constraint. Not thread-safe.
class ConstraintMatcher {
public:
    explicit ConstraintMatcher(std::shared_ptr<const CompiledConstraint> compiled);
    ~ConstraintMatcher();
    ConstraintMatcher(ConstraintMatcher&&) noexcept;
    ConstraintMatcher& operator=(ConstraintMatcher&&) noexcept;

    // Each successful accept is one rollback step.
    [[nodiscard]] bool accept_token(TokenId token);
    [[nodiscard]] bool accept_bytes(std::string_view bytes);
    void rollback(std::uint32_t steps);
    // Writes mask_words() words: the tokens admitted next. Padding words are zero.
    void fill_mask(std::uint32_t* words);
    // A mask still being computed at `deadline` throws MaskTooSlow. The matcher takes no further
    // call then.
    void set_mask_deadline(std::chrono::steady_clock::time_point deadline);
    // The bytes the grammar leaves no choice about, from here to where it has one: the rest of a
    // property's name, never whitespace it would take or leave. Not after a stop token.
    [[nodiscard]] std::string forced_text();
    // The grammar accepted a stop token.
    [[nodiscard]] bool terminated() const;
    // The text accepted so far is a complete sentence of the grammar.
    [[nodiscard]] bool completed() const;

    [[nodiscard]] const CompiledConstraint& compiled() const noexcept { return *compiled_; }

private:
    struct State;
    std::shared_ptr<const CompiledConstraint> compiled_;
    std::unique_ptr<State> state_;
};

// Vocabulary-derived facts a request needs besides the matcher.
struct ConstraintVocabularyView {
    const GrammarVocabulary* vocabulary = nullptr;
    bool special_tokens_visible         = false;
    std::uint32_t mask_words            = 0;
    // Every token except the stop tokens: the mask while the constrained text has not started.
    const std::uint32_t* no_stop_mask = nullptr;
    // Only the stop tokens: the mask that ends a request whose constraint failed.
    const std::uint32_t* stop_only_mask = nullptr;
    // Tokens that spell part of the reasoning open marker (at any offset), of an answer header
    // (GrammarVocabulary::content_open), and whitespace-only tokens of up to four bytes: what a
    // request may sample beside its grammar before it.
    const std::vector<TokenId>* open_candidates   = nullptr;
    const std::vector<TokenId>* header_candidates = nullptr;
    const std::vector<TokenId>* blank_tokens      = nullptr;

    // The bytes the output presentation shows for a token.
    [[nodiscard]] std::string_view presented(TokenId token) const noexcept;
};

[[nodiscard]] ConstraintVocabularyView vocabulary_view(const CompiledConstraint& compiled) noexcept;

// Whether a constraint holds a client's free grammar, an EBNF definition: context-free, as nested
// and ambiguous as the client wrote it, so the engine declares no bound on the host time of its
// mask rows (runtime::MaskRowClass::FreeGrammar). That is a grammar spec, or a client's structural
// tag with a format of type "grammar" anywhere in it. Every other constraint is a grammar the
// engine shapes (a JSON Schema or object, a choice list, a structural tag of other formats, the
// tool-call markup the Engine renders, also Gemma 4's with its own argument grammar,
// OutputConstraintSpec::engine_rendered) or a regular language (a regex). A pure function of the
// spec, whose every input the compile cache's key holds: nothing is measured.
[[nodiscard]] bool declares_free_grammar(const OutputConstraintSpec& spec);
[[nodiscard]] bool declares_free_grammar(const CompiledConstraint& compiled) noexcept;

// The grammar spells the answer header and the reasoning open marker itself
// (OutputConstraintSpec::reads_answer_header): a request's matcher neither drops the header nor
// restarts the grammar after a reasoning section the model opened.
[[nodiscard]] bool reads_answer_header(const CompiledConstraint& compiled) noexcept;

// Host memory of the compiled grammar, as the compile cache counts it.
[[nodiscard]] std::size_t memory_bytes(const CompiledConstraint& compiled) noexcept;

} // namespace ninferno::structured
