#pragma once

#include "ninferno/score_detail.h"
#include "ninferno/types.h"

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace ninferno {

class PreparedPrompt {
public:
    PreparedPrompt() noexcept;
    ~PreparedPrompt();

    PreparedPrompt(PreparedPrompt&&) noexcept;
    PreparedPrompt& operator=(PreparedPrompt&&) noexcept;

    PreparedPrompt(const PreparedPrompt&)            = delete;
    PreparedPrompt& operator=(const PreparedPrompt&) = delete;

    [[nodiscard]] const PromptSummary& summary() const noexcept;
    [[nodiscard]] const PromptPreparationStats& preparation_stats() const noexcept;
    // The prompt as the model reads it, valid as long as this object holds it.
    [[nodiscard]] std::span<const TokenId> token_ids() const noexcept;
    // False for a default-constructed or moved-from prompt (submit takes the prompt).
    [[nodiscard]] explicit operator bool() const noexcept;

private:
    class Impl;
    explicit PreparedPrompt(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class GenerationHandle {
public:
    GenerationHandle() noexcept;
    ~GenerationHandle();

    GenerationHandle(GenerationHandle&&) noexcept;
    GenerationHandle& operator=(GenerationHandle&&) noexcept;

    GenerationHandle(const GenerationHandle&)            = delete;
    GenerationHandle& operator=(const GenerationHandle&) = delete;

    // False for a default-constructed or moved-from handle.
    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept;

    // Blocks until the request ends and returns its result (see Engine::submit for the sink).
    // A cancellation that fires ends the request early with its output so far.
    GenerationResult wait(OutputSink* sink = nullptr, const CancellationView& cancellation = {});
    // Blocks until the request leaves the admission queue for execution (true) or ends before
    // that (false: wait() then returns or throws what ended it, such as a queue timeout). A
    // cancellation that fires while it waits cancels the request. The handle stays waitable, so
    // a server can send a stream's status and headers only once the request runs.
    bool wait_admitted(const CancellationView& cancellation = {});

private:
    class Impl;
    explicit GenerationHandle(std::unique_ptr<Impl> impl) noexcept;
    std::unique_ptr<Impl> impl_;

    friend class Engine;
};

class Engine {
public:
    explicit Engine(EngineOptions options);
    ~Engine();

    Engine(Engine&&) noexcept;
    Engine& operator=(Engine&&) noexcept;

    Engine(const Engine&)            = delete;
    Engine& operator=(const Engine&) = delete;

    [[nodiscard]] PreparedPrompt prepare(PromptInput input,
                                         const PreparationControl& control = {}) const;

    // Raw token input is retained for repeatable correctness and performance measurement.
    // allow_prefix_identity false keeps the prompt out of prefix reuse (neither restored from nor
    // captured into the context cache). `parts_at`: the place a later prompt is expected to part
    // from this one at; the context cache keeps its state a little before it (kPartsNowhere: none;
    // kPartsAtGap: where the text before the cursor ends, read from the prompt's own markers).
    [[nodiscard]] PreparedPrompt prepare_tokens(std::vector<TokenId> token_ids,
                                                bool allow_prefix_identity = true,
                                                std::uint32_t parts_at     = kPartsNowhere) const;

    // Artifact-tokenizer raw-text encoding. No chat template or implicit special token is added.
    [[nodiscard]] std::vector<TokenId> tokenize_text(std::string_view text) const;
    // The exact bytes of each token (special tokens' text included; empty for an id the
    // tokenizer does not define or past its vocabulary). The vocabulary is built on first use.
    // Thread-safe.
    [[nodiscard]] std::vector<std::string> token_bytes(std::span<const TokenId> tokens) const;
    // The token a document starts with when the model's tokenizer adds one (Gemma 4's <bos>):
    // a causal score of text that starts mid-document begins from it. nullopt when it adds none.
    [[nodiscard]] std::optional<TokenId> document_start_token() const;

    // Returns log p(tokens[i] | tokens[0..i)) for i in [first_target,tokens.size()).
    [[nodiscard]] std::vector<float> score_tokens(std::vector<TokenId> tokens,
                                                  std::uint32_t first_target);
    // The same, and per target position the distribution detail `request` asks for (`detail`'s
    // vectors are replaced): the top_k most probable tokens, the log-probabilities of given ids.
    [[nodiscard]] std::vector<float> score_tokens(std::vector<TokenId> tokens,
                                                  std::uint32_t first_target,
                                                  const ScoreDetailRequest& request,
                                                  ScoreDetail& detail);

    [[nodiscard]] std::uint32_t count_tokens(PromptInput input,
                                             const PreparationControl& control = {}) const;
    [[nodiscard]] ModelSamplingDefaults sampling_defaults() const;

    // Compiles a constrained-decoding specification against this Engine's tokenizer. Thread-safe
    // and independent of the execution worker; identical specifications share one compiled
    // constraint. Throws OutputConstraintError for an invalid, unsupported, oversized or
    // too-slow-to-compile specification, and RequestError (Cancelled) once `cancellation` gives the
    // wait up. The result is passed in RequestOptions::constraint.
    [[nodiscard]] std::shared_ptr<const OutputConstraint>
    compile_output_constraint(const OutputConstraintSpec& spec,
                              const CancellationView& cancellation = {}) const;

    // Establishes queue membership synchronously with a fixed output consumer mode. Destroying an
    // unconsumed handle cancels its request; wait() owns result consumption and may run
    // independently from GPU execution. Streaming mode requires a non-null sink in wait() and
    // publishes one exact GenerationStart before output deltas; Aggregate mode requires a null
    // sink. Observation options request protocol-neutral publication facts without changing the
    // execution request.
    [[nodiscard]] GenerationHandle
    submit(PreparedPrompt prompt, RequestOptions options,
           OutputConsumerMode consumer_mode                       = OutputConsumerMode::Aggregate,
           GenerationObservationOptions observation               = {},
           std::chrono::steady_clock::time_point pending_deadline = {});

    // submit, then wait: streaming into a non-null sink, aggregate with a null one.
    GenerationResult generate(PreparedPrompt prompt, RequestOptions options,
                              OutputSink* sink                     = nullptr,
                              const CancellationView& cancellation = {});

    [[nodiscard]] const EngineOptions& options() const;
    [[nodiscard]] LoadSummary load_summary() const;
    [[nodiscard]] ModelMetadata model_metadata() const;
    [[nodiscard]] MemorySummary memory_summary() const;
    [[nodiscard]] RuntimeStats runtime_stats() const;
    [[nodiscard]] MediaCacheSummary media_cache_summary() const;
    // False once the execution worker has stopped (a device failure or shutdown): no request
    // submitted afterwards will run.
    [[nodiscard]] bool is_available() const;

    // Restarts the peak counters MemorySummary reports.
    void reset_memory_peaks() noexcept;

    // A router's keep of `session` (ContextCacheHints::session_key under CacheRetentionHint::Kept)
    // ends: its cached context falls to the private weight, still found by the session's next
    // turn. InFlight: a turn of the session still runs under its keep; ask again after it.
    KeptSessionRelease release_kept_session(std::string_view session);

private:
    class Impl;
    std::shared_ptr<Impl> impl_;
};

// The dry run of an Engine's memory plan (ninferno-serve --plan): the plan ladder of these options
// with every rung's bytes and the rung the free Device memory picks now, as an Engine built with
// them would before its kernel warm-up (after which it picks again on what is left). The family
// load uploads the weights (the planner sizes each rung from the bound model) and releases them on
// return; no tuner, warm-up or Program runs. Throws as the Engine does for invalid options; a plan
// that fits no rung is reported (rung 0, the refusal in `advice`), not thrown.
[[nodiscard]] PlanSummary plan_engine(EngineOptions options);

} // namespace ninferno
