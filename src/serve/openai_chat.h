#pragma once

// OpenAI Chat Completions wire adapter, and that of the older Completions endpoint, which differs
// by its prompt and by the shape of a choice. Parsing produces one protocol envelope plus an
// executable GenerationRequest; response builders consume protocol-neutral GenerationOutcome
// values.

#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::serve {

struct GenerationOutcome;
struct ServedLogprob;

struct OpenAIChatRequest {
    std::string model;
    GenerationRequest generation;
    bool stream                 = false;
    bool include_usage          = false;
    bool output_tokens_explicit = false;
    // llama.cpp-compatible response observations. Final timings remain unconditional;
    // timings_per_token controls cumulative timing snapshots on streamed output chunks and,
    // together with return_progress, on prompt-progress chunks.
    bool timings_per_token = false;
    bool return_progress   = false;
    bool text_completion   = false; // POST /v1/completions
};

OpenAIChatRequest parse_chat_completion_request(const RequestJson& body,
                                                const RequestLimits& limits,
                                                bool auto_system_shared_prefix = true);

// POST /v1/completions: a raw prompt, no template, no tools, nothing read into the answer.
OpenAIChatRequest parse_completion_request(const RequestJson& body, const RequestLimits& limits);

struct OpenAIChatResponseIdentity {
    std::string id;
    std::string model;
    std::int64_t created = 0;
    // The request's custom tools: their calls are answered as {"type": "custom", "custom": {...}}.
    std::vector<std::string> custom_tools;
    bool text_completion = false; // the answer's choices carry a text, not a message
};

OpenAIChatResponseIdentity make_openai_chat_response_identity(std::string model,
                                                              bool text_completion = false);
std::string make_chat_completion_response(const OpenAIChatResponseIdentity& identity,
                                          const GenerationOutcome& outcome);

class OpenAIChatStream {
public:
    OpenAIChatStream(OpenAIChatResponseIdentity identity, bool include_usage,
                     bool timings_per_token = false, bool return_progress = false,
                     bool usage_chunk_choice = false);

    std::string start();
    void note_start(const ninferno::GenerationStart& start);
    std::string initial_prompt_progress();
    std::string prompt_progress(const ninferno::PromptProgress& progress);
    void note_timing(const ninferno::GenerationTimingObservation& timing);
    std::string reasoning_delta(const std::string& text);
    std::string content_delta(const std::string& text);
    // Nothing for a custom tool, whose input is read out of the whole arguments.
    std::vector<std::string> tool_call_delta(const ninferno::ToolCallDelta& delta);
    // Held until the next event, which carries them in its choice's logprobs.content.
    void note_logprobs(const std::vector<ServedLogprob>& entries);
    std::vector<std::string> finish(const GenerationOutcome& outcome);

private:
    nlohmann::json live_timings_json() const;
    // The first event's delta also carries the assistant role.
    nlohmann::json opening(nlohmann::json delta);
    // One stream event: its delta goes through opening(), so no event path can drop the role.
    std::string stream_event(nlohmann::json delta, nlohmann::json finish_reason,
                             nlohmann::json timings, const GenerationOutcome* outcome = nullptr);

    OpenAIChatResponseIdentity identity_;
    std::string reasoning_;
    std::string content_;
    StreamedCall call_;
    std::optional<ninferno::GenerationTimingObservation> live_timing_;
    nlohmann::json pending_logprobs_ = nlohmann::json::array();
    std::size_t logprob_offset_             = 0; // characters of the text before those
    std::uint32_t prompt_tokens_            = 0;
    std::uint32_t cached_tokens_            = 0;
    std::uint32_t last_progress_tokens_     = 0;
    std::uint64_t last_progress_elapsed_ns_ = 0;
    bool include_usage_                     = false;
    bool timings_per_token_                 = false;
    bool return_progress_                   = false;
    bool usage_chunk_choice_                = false;
    bool started_                           = false;
    bool role_sent_                         = false;
    bool admitted_                          = false;
    bool progress_started_                  = false;
    bool content_started_                   = false;
    bool finished_                          = false;
};

} // namespace ninferno::serve
