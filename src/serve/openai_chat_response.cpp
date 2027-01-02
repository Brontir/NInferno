#include "serve/openai_chat.h"

#include "serve/generation_service.h"
#include "serve/openai_common.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninferno::serve {
namespace {

using Json = nlohmann::json;

struct CompletionUsage {
    int prompt_tokens     = 0;
    int completion_tokens = 0;
    int cached_tokens     = 0;
    int reasoning_tokens  = 0;
};

struct CompletionTimings {
    std::uint32_t cache_n          = 0;
    std::uint32_t prompt_n         = 0;
    double prompt_ms               = 0.0;
    double prompt_per_token_ms     = 0.0;
    double prompt_per_second       = 0.0;
    std::uint32_t predicted_n      = 0; // decoded tokens
    std::uint32_t injected_n       = 0; // the Engine's own, in the usage beside them
    double predicted_ms            = 0.0;
    double predicted_per_token_ms  = 0.0;
    double predicted_per_second    = 0.0;
    std::uint64_t draft_n          = 0;
    std::uint64_t draft_n_accepted = 0;
    // Constrained decoding only: mask rows computed on the host and the host time they took.
    std::uint64_t constraint_masked_n = 0;
    double constraint_mask_ms         = 0.0;
    // The speculation the request ran (config, selection, reason, fallback, floor, ...).
    Json speculation;
};

double finite_nonnegative(double value) {
    return std::isfinite(value) && value > 0.0 ? value : 0.0;
}

double milliseconds_per_token(std::uint32_t tokens, double milliseconds) {
    return tokens == 0 ? 0.0 : milliseconds / static_cast<double>(tokens);
}

double tokens_per_second(std::uint32_t tokens, double milliseconds) {
    return milliseconds > 0.0 ? 1000.0 * static_cast<double>(tokens) / milliseconds : 0.0;
}

CompletionTimings make_completion_timings(std::uint32_t prompt_tokens, std::uint32_t cached_tokens,
                                          std::uint32_t generated_tokens,
                                          std::uint32_t injected_tokens, double prompt_ms,
                                          double generation_ms, std::uint64_t draft_tokens = 0,
                                          std::uint64_t accepted_draft_tokens = 0) {
    CompletionTimings timings;
    timings.cache_n             = std::min(cached_tokens, prompt_tokens);
    timings.prompt_n            = prompt_tokens - timings.cache_n;
    timings.prompt_ms           = finite_nonnegative(prompt_ms);
    timings.prompt_per_token_ms = milliseconds_per_token(timings.prompt_n, timings.prompt_ms);
    timings.prompt_per_second   = tokens_per_second(timings.prompt_n, timings.prompt_ms);

    timings.injected_n                   = std::min(injected_tokens, generated_tokens);
    timings.predicted_n                  = generated_tokens - timings.injected_n;
    timings.predicted_ms                 = finite_nonnegative(generation_ms);
    const std::uint32_t decode_intervals = timings.predicted_n > 0 ? timings.predicted_n - 1 : 0;
    timings.predicted_per_token_ms = milliseconds_per_token(decode_intervals, timings.predicted_ms);
    timings.predicted_per_second   = tokens_per_second(decode_intervals, timings.predicted_ms);
    timings.draft_n                = draft_tokens;
    timings.draft_n_accepted       = accepted_draft_tokens;
    return timings;
}

Json timings_json(const CompletionTimings& timings) {
    Json output = {{"cache_n", timings.cache_n},
                   {"prompt_n", timings.prompt_n},
                   {"prompt_ms", timings.prompt_ms},
                   {"prompt_per_token_ms", timings.prompt_per_token_ms},
                   {"prompt_per_second", timings.prompt_per_second},
                   {"predicted_n", timings.predicted_n},
                   {"predicted_ms", timings.predicted_ms},
                   {"predicted_per_token_ms", timings.predicted_per_token_ms},
                   {"predicted_per_second", timings.predicted_per_second}};
    if (timings.injected_n != 0) { output["injected_n"] = timings.injected_n; }
    if (timings.draft_n != 0) {
        output["draft_n"]          = timings.draft_n;
        output["draft_n_accepted"] = timings.draft_n_accepted;
    }
    if (!timings.speculation.is_null()) { output["speculation"] = timings.speculation; }
    if (timings.constraint_masked_n != 0) {
        output["constraint_masked_n"] = timings.constraint_masked_n;
        output["constraint_mask_ms"]  = timings.constraint_mask_ms;
    }
    return output;
}

CompletionTimings outcome_timings(const GenerationOutcome& outcome) {
    CompletionTimings timings = make_completion_timings(
        static_cast<std::uint32_t>(std::max(0, outcome.prompt_tokens)),
        outcome.metrics.prefix_cache_hit_tokens,
        static_cast<std::uint32_t>(std::max(0, outcome.completion_tokens)),
        outcome.thinking.injected_tokens + outcome.metrics.constraint_dictated_tokens,
        outcome.metrics.prompt_wall_seconds * 1000.0,
        outcome.metrics.generation_wall_seconds * 1000.0, outcome.metrics.speculative_draft_tokens,
        outcome.metrics.speculative_accepted_tokens);
    timings.constraint_masked_n = outcome.metrics.constraint_masked_positions;
    if (!outcome.metrics.speculative_config.empty()) {
        timings.speculation = speculation_summary_json(outcome.metrics);
        timings.speculation.update(Json{
            {"floor", outcome.metrics.speculative_floor},
            {"watchdog_tripped", outcome.metrics.speculative_watchdog_tripped},
            {"rounds", outcome.metrics.speculative_rounds},
            {"fallback_steps", outcome.metrics.speculative_fallback_steps},
            {"step_downs", outcome.metrics.speculative_step_downs},
            {"final_draft_window", outcome.metrics.speculative_final_draft_window},
            {"plain_steps", outcome.metrics.speculative_plain_steps},
            {"wide_rounds", outcome.metrics.speculative_wide_rounds},
            {"capped_rounds", outcome.metrics.speculative_capped_rounds},
            {"copy_rounds", outcome.metrics.speculative_copy_rounds},
            {"copy_accepted_tokens", outcome.metrics.speculative_copy_accepted},
            {"side_drafted_tokens", outcome.metrics.speculative_side_drafted},
            {"mended_rounds", outcome.metrics.speculative_mended_rounds},
            {"shared_trip_deferrals", outcome.metrics.speculative_trips_held},
            {"load_plain", outcome.metrics.speculative_load_plain},
            {"context_plain", outcome.metrics.speculative_context_plain},
            {"constraint_fallback_steps", outcome.metrics.speculative_constraint_fallback_steps}});
    }
    timings.constraint_mask_ms =
        finite_nonnegative(outcome.metrics.constraint_mask_host_seconds * 1000.0);
    return timings;
}

CompletionTimings observation_timings(std::uint32_t prompt_tokens, std::uint32_t cached_tokens,
                                      const ninferno::GenerationTimingObservation& observation) {
    constexpr double kNanosecondsToMilliseconds = 1.0e-6;
    return make_completion_timings(
        prompt_tokens, cached_tokens, observation.generated_tokens, observation.injected_tokens,
        static_cast<double>(observation.prompt_elapsed_ns) * kNanosecondsToMilliseconds,
        static_cast<double>(observation.generation_elapsed_ns) * kNanosecondsToMilliseconds);
}

// Prompt-only live snapshot for prompt-progress chunks: no output token is committed yet, so the
// predicted fields stay zero and the prompt rates span the processed suffix, not the full prompt.
CompletionTimings progress_timings(std::uint32_t total_tokens, std::uint32_t cached_tokens,
                                   std::uint32_t processed_tokens, std::uint64_t elapsed_ns) {
    constexpr double kNanosecondsToMilliseconds = 1.0e-6;
    CompletionTimings timings;
    timings.cache_n        = std::min(cached_tokens, total_tokens);
    timings.prompt_n       = total_tokens - timings.cache_n;
    const double prompt_ms =
        finite_nonnegative(static_cast<double>(elapsed_ns) * kNanosecondsToMilliseconds);
    const std::uint32_t processed_suffix =
        processed_tokens > timings.cache_n ? processed_tokens - timings.cache_n : 0;
    timings.prompt_ms           = prompt_ms;
    timings.prompt_per_token_ms = milliseconds_per_token(processed_suffix, prompt_ms);
    timings.prompt_per_second   = tokens_per_second(processed_suffix, prompt_ms);
    return timings;
}

Json prompt_progress_json(std::uint32_t total, std::uint32_t cached, std::uint32_t processed,
                          std::uint64_t elapsed_ns) {
    return Json{{"total", total},
                {"cache", cached},
                {"processed", processed},
                {"time_ms", elapsed_ns / 1000000ULL}};
}

const char* finish_reason(ninferno::FinishReason reason) {
    switch (reason) {
    case ninferno::FinishReason::OutputLimit:
    case ninferno::FinishReason::ContextCapacity:
    case ninferno::FinishReason::DeviceMemory:
    case ninferno::FinishReason::Repetition:
        return "length";
    case ninferno::FinishReason::None:
    case ninferno::FinishReason::StopToken:
    case ninferno::FinishReason::StopString:
    case ninferno::FinishReason::Cancelled:
        return "stop";
    }
    return "stop";
}

const char* chat_finish_reason(const GenerationOutcome& outcome) {
    return calls_end_turn(outcome) ? "tool_calls" : finish_reason(outcome.finish_reason);
}

// `length` is the only name the schema has for an answer the device's memory cut, and it reads as
// the client's own limit. vLLM's `stop_reason` beside it says what ended the answer.
void name_memory_cut(Json& choice, const GenerationOutcome& outcome) {
    if (outcome.finish_reason == ninferno::FinishReason::DeviceMemory) {
        choice["stop_reason"] = ninferno::finish_reason_name(outcome.finish_reason);
    }
}

std::vector<ToolCall>
materialize_tool_calls(const std::vector<ninferno::GeneratedToolCall>& generated) {
    return tool_calls_of(generated, [](std::size_t) { return new_openai_chat_tool_call_id(); });
}

Json tool_calls_json(const std::vector<ToolCall>& calls, bool include_index,
                     const std::vector<std::string>& custom_tools) {
    Json output = Json::array();
    for (std::size_t index = 0; index < calls.size(); ++index) {
        const ToolCall& call = calls[index];
        const bool custom =
            std::find(custom_tools.begin(), custom_tools.end(), call.name) != custom_tools.end();
        Json value =
            custom
                ? Json{{"id", call.id},
                       {"type", "custom"},
                       {"custom", Json{{"name", call.name},
                                       {"input", custom_tool_call_input(call.arguments_json)}}}}
                : Json{{"id", call.id},
                       {"type", "function"},
                       {"function", Json{{"name", call.name}, {"arguments", call.arguments_json}}}};
        if (include_index) { value["index"] = static_cast<int>(index); }
        output.push_back(std::move(value));
    }
    return output;
}

Json usage_json(const CompletionUsage& usage) {
    const int cached_tokens = std::clamp(usage.cached_tokens, 0, usage.prompt_tokens);
    return Json{{"prompt_tokens", usage.prompt_tokens},
                {"prompt_tokens_details", Json{{"cached_tokens", cached_tokens}}},
                {"completion_tokens", usage.completion_tokens},
                {"completion_tokens_details",
                 Json{{"reasoning_tokens", std::max(0, usage.reasoning_tokens)}}},
                {"total_tokens", usage.prompt_tokens + usage.completion_tokens}};
}

CompletionUsage usage_from(const GenerationOutcome& outcome) {
    return CompletionUsage{
        .prompt_tokens     = outcome.prompt_tokens,
        .completion_tokens = outcome.completion_tokens,
        .cached_tokens     = static_cast<int>(outcome.metrics.prefix_cache_hit_tokens),
        .reasoning_tokens  = outcome.reasoning_tokens,
    };
}

Json base_payload(const OpenAIChatResponseIdentity& identity, const char* object) {
    return Json{{"id", identity.id},
                {"object", identity.text_completion ? "text_completion" : object},
                {"created", identity.created},
                {"model", identity.model}};
}

// The Completions endpoint's log probabilities, four lists of equal length, from the Chat form of
// them. `offset` is the place of the first token in the answer, in characters, and moves on.
Json completion_logprobs(const Json& content, std::size_t& offset) {
    Json tokens = Json::array(), chosen = Json::array(), top = Json::array();
    Json places = Json::array();
    bool any    = false;
    for (const Json& entry : content) {
        const auto& token = entry.at("token").get_ref<const std::string&>();
        tokens.push_back(token);
        chosen.push_back(entry.at("logprob"));
        places.push_back(offset);
        offset += static_cast<std::size_t>(std::count_if(token.begin(), token.end(), [](char c) {
            return (static_cast<unsigned char>(c) & 0xC0U) != 0x80U;
        }));
        Json alternatives = Json::object();
        for (const Json& other : entry.at("top_logprobs")) {
            alternatives[other.at("token").get<std::string>()] = other.at("logprob");
        }
        any = any || !alternatives.empty();
        top.push_back(std::move(alternatives));
    }
    return Json{{"tokens", std::move(tokens)},
                {"token_logprobs", std::move(chosen)},
                {"top_logprobs", any ? std::move(top) : Json(nullptr)},
                {"text_offset", std::move(places)}};
}

Json stream_choice(const OpenAIChatResponseIdentity& identity, Json delta,
                   Json finish_reason = nullptr, Json logprobs = nullptr) {
    if (identity.text_completion) {
        return Json{{"index", 0},
                    {"text", delta.value("content", std::string())},
                    {"logprobs", std::move(logprobs)},
                    {"finish_reason", std::move(finish_reason)}};
    }
    return Json{{"index", 0},
                {"delta", std::move(delta)},
                {"logprobs", std::move(logprobs)},
                {"finish_reason", std::move(finish_reason)}};
}

std::string event(Json payload) { return "data: " + payload.dump() + "\n\n"; }

std::string chunk(const OpenAIChatResponseIdentity& identity, Json delta, Json finish_reason,
                  bool include_usage, Json timings = nullptr, Json logprobs = nullptr,
                  const GenerationOutcome* outcome = nullptr) {
    Json payload       = base_payload(identity, "chat.completion.chunk");
    payload["choices"] = Json::array(
        {stream_choice(identity, std::move(delta), std::move(finish_reason), std::move(logprobs))});
    if (outcome != nullptr) { name_memory_cut(payload["choices"][0], *outcome); }
    if (include_usage) { payload["usage"] = nullptr; }
    if (!timings.is_null()) { payload["timings"] = std::move(timings); }
    return event(std::move(payload));
}

std::string usage_chunk(const OpenAIChatResponseIdentity& identity, const CompletionUsage& usage,
                        Json timings, bool with_choice) {
    Json payload       = base_payload(identity, "chat.completion.chunk");
    payload["choices"] =
        with_choice ? Json::array({stream_choice(identity, Json::object())}) : Json::array();
    payload["usage"]   = usage_json(usage);
    payload["timings"] = std::move(timings);
    return event(std::move(payload));
}

void require_prefix(std::string_view complete, std::string_view streamed, const char* channel) {
    if (!complete.starts_with(streamed)) {
        throw std::logic_error(std::string("streamed ") + channel +
                               " does not match terminal output");
    }
}

} // namespace

OpenAIChatResponseIdentity make_openai_chat_response_identity(std::string model,
                                                              bool text_completion) {
    return OpenAIChatResponseIdentity{
        .id      = text_completion ? new_openai_completion_id() : new_openai_chat_completion_id(),
        .model   = std::move(model),
        .created = unix_time_now(),
        .text_completion = text_completion,
    };
}

std::string make_chat_completion_response(const OpenAIChatResponseIdentity& identity,
                                          const GenerationOutcome& outcome) {
    Json message = {{"role", "assistant"}, {"content", outcome.text}, {"refusal", nullptr}};
    const bool has_tool_calls = !outcome.tool_calls.empty();
    const bool calls_end      = calls_end_turn(outcome);
    // vLLM/SGLang-compatible reasoning_content preserves the Engine's Reasoning/Content split.
    if (!outcome.reasoning.empty()) { message["reasoning_content"] = outcome.reasoning; }
    if (has_tool_calls) {
        const std::vector<ToolCall> calls = materialize_tool_calls(outcome.tool_calls);
        message["content"]    = outcome.text.empty() ? Json(nullptr) : Json(outcome.text);
        message["tool_calls"]             = tool_calls_json(calls, false, identity.custom_tools);
    }

    Json payload = base_payload(identity, "chat.completion");
    if (identity.text_completion) {
        std::size_t offset = 0;
        payload["choices"] = Json::array({stream_choice(
            identity, Json{{"content", outcome.text}}, chat_finish_reason(outcome),
            outcome.logprobs
                ? completion_logprobs(openai_logprob_content(*outcome.logprobs), offset)
                : Json(nullptr))});
    } else {
        payload["choices"] = Json::array(
            {Json{{"index", 0},
                  {"message", std::move(message)},
                  {"logprobs", outcome.logprobs
                                   ? Json{{"content", openai_logprob_content(*outcome.logprobs)},
                                          {"refusal", nullptr}}
                                   : Json(nullptr)},
                  {"finish_reason", Json(chat_finish_reason(outcome))}}});
    }
    name_memory_cut(payload["choices"][0], outcome);
    payload["usage"]   = usage_json(usage_from(outcome));
    payload["timings"] = timings_json(outcome_timings(outcome));
    return payload.dump();
}

OpenAIChatStream::OpenAIChatStream(OpenAIChatResponseIdentity identity, bool include_usage,
                                   bool timings_per_token, bool return_progress,
                                   bool usage_chunk_choice)
    : identity_(std::move(identity)), include_usage_(include_usage),
      timings_per_token_(timings_per_token), return_progress_(return_progress),
      usage_chunk_choice_(usage_chunk_choice) {}

// The stream opens with an SSE comment, which sends the headers at once and which clients skip.
// The assistant role travels in the first event's delta: with the first token (vLLM, SGLang and
// llama.cpp send it then), or with the first prompt-progress chunk when the client asked for
// progress. A role chunk before prefill made clients that time the first chunk (llama-benchy)
// report prefill orders of magnitude too fast.
std::string OpenAIChatStream::start() {
    if (started_ || finished_) { throw std::logic_error("OpenAI Chat stream already started"); }
    started_ = true;
    return ": stream\n\n";
}

Json OpenAIChatStream::opening(Json delta) {
    if (role_sent_) { return delta; }
    role_sent_    = true;
    delta["role"] = "assistant";
    return delta;
}

std::string OpenAIChatStream::stream_event(Json delta, Json finish_reason, Json timings,
                                           const GenerationOutcome* outcome) {
    Json logprobs = nullptr;
    if (!pending_logprobs_.empty()) {
        logprobs          = identity_.text_completion
                                ? completion_logprobs(pending_logprobs_, logprob_offset_)
                                : Json{{"content", std::move(pending_logprobs_)}, {"refusal", nullptr}};
        pending_logprobs_ = Json::array();
    }
    return chunk(identity_, opening(std::move(delta)), std::move(finish_reason), include_usage_,
                 std::move(timings), std::move(logprobs), outcome);
}

void OpenAIChatStream::note_logprobs(const std::vector<ServedLogprob>& entries) {
    if (!started_ || finished_) { throw std::logic_error("invalid OpenAI Chat logprobs state"); }
    for (Json& item : openai_logprob_content(entries)) { pending_logprobs_.push_back(std::move(item)); }
}

void OpenAIChatStream::note_start(const ninferno::GenerationStart& start) {
    if (!started_ || admitted_ || finished_ ||
        start.reused_prompt_tokens > start.prompt.prompt_tokens) {
        throw std::logic_error("invalid OpenAI Chat generation-start state");
    }
    admitted_      = true;
    prompt_tokens_ = start.prompt.prompt_tokens;
    cached_tokens_ = start.reused_prompt_tokens;
}

std::string OpenAIChatStream::initial_prompt_progress() {
    if (!return_progress_ || !started_ || !admitted_ || progress_started_ || finished_) {
        throw std::logic_error("invalid OpenAI Chat initial prompt-progress state");
    }
    progress_started_         = true;
    last_progress_tokens_     = cached_tokens_;
    last_progress_elapsed_ns_ = 0;
    Json payload              = base_payload(identity_, "chat.completion.chunk");
    payload["choices"]        = Json::array({stream_choice(identity_, opening(Json::object()))});
    if (include_usage_) { payload["usage"] = nullptr; }
    payload["prompt_progress"] =
        prompt_progress_json(prompt_tokens_, cached_tokens_, cached_tokens_, 0);
    if (timings_per_token_) {
        payload["timings"] =
            timings_json(progress_timings(prompt_tokens_, cached_tokens_, cached_tokens_, 0));
    }
    return event(std::move(payload));
}

std::string OpenAIChatStream::prompt_progress(const ninferno::PromptProgress& progress) {
    if (!return_progress_ || !started_ || !admitted_ || !progress_started_ || finished_ ||
        progress.total_prompt_tokens != prompt_tokens_ ||
        progress.reused_prompt_tokens != cached_tokens_ ||
        progress.processed_prompt_tokens < last_progress_tokens_ ||
        progress.processed_prompt_tokens > prompt_tokens_ ||
        progress.elapsed_ns < last_progress_elapsed_ns_) {
        throw std::logic_error("invalid OpenAI Chat prompt-progress state");
    }
    last_progress_tokens_     = progress.processed_prompt_tokens;
    last_progress_elapsed_ns_ = progress.elapsed_ns;
    Json payload              = base_payload(identity_, "chat.completion.chunk");
    payload["choices"]        = Json::array({stream_choice(identity_, Json::object())});
    if (include_usage_) { payload["usage"] = nullptr; }
    payload["prompt_progress"] =
        prompt_progress_json(progress.total_prompt_tokens, progress.reused_prompt_tokens,
                             progress.processed_prompt_tokens, progress.elapsed_ns);
    if (timings_per_token_) {
        payload["timings"] = timings_json(progress_timings(
            progress.total_prompt_tokens, progress.reused_prompt_tokens,
            progress.processed_prompt_tokens, progress.elapsed_ns));
    }
    return event(std::move(payload));
}

void OpenAIChatStream::note_timing(const ninferno::GenerationTimingObservation& timing) {
    if (!timings_per_token_ || !started_ || !admitted_ || finished_ ||
        timing.generated_tokens == 0) {
        throw std::logic_error("invalid OpenAI Chat live-timing state");
    }
    if (live_timing_ && (timing.generated_tokens < live_timing_->generated_tokens ||
                         timing.prompt_elapsed_ns != live_timing_->prompt_elapsed_ns ||
                         timing.generation_elapsed_ns < live_timing_->generation_elapsed_ns)) {
        throw std::logic_error("OpenAI Chat live timings are not cumulative");
    }
    live_timing_ = timing;
}

Json OpenAIChatStream::live_timings_json() const {
    if (!timings_per_token_) { return nullptr; }
    if (!live_timing_ || !admitted_) {
        throw std::logic_error("OpenAI Chat output has no committed timing observation");
    }
    return timings_json(observation_timings(prompt_tokens_, cached_tokens_, *live_timing_));
}

std::string OpenAIChatStream::reasoning_delta(const std::string& text) {
    if (!started_ || finished_ || content_started_) {
        throw std::logic_error("invalid OpenAI Chat reasoning delta state");
    }
    reasoning_ += text;
    return stream_event(Json{{"reasoning_content", text}}, nullptr, live_timings_json());
}

std::string OpenAIChatStream::content_delta(const std::string& text) {
    if (!started_ || finished_) {
        throw std::logic_error("invalid OpenAI Chat content delta state");
    }
    content_started_ = true;
    content_ += text;
    return stream_event(Json{{"content", text}}, nullptr, live_timings_json());
}

std::vector<std::string> OpenAIChatStream::tool_call_delta(const ninferno::ToolCallDelta& delta) {
    if (!started_ || finished_) {
        throw std::logic_error("invalid OpenAI Chat tool-call delta state");
    }
    Json call{{"index", 0}, {"function", Json{{"arguments", delta.arguments}}}};
    if (!delta.name.empty()) {
        const std::vector<std::string>& custom = identity_.custom_tools;
        if (std::find(custom.begin(), custom.end(), delta.name) != custom.end()) { return {}; }
        call_.id                 = new_openai_chat_tool_call_id();
        call_.name               = delta.name;
        call["id"]               = call_.id;
        call["type"]             = "function";
        call["function"]["name"] = delta.name;
    }
    if (!call_.sent()) { return {}; }
    call_.arguments += delta.arguments;
    return {stream_event(Json{{"tool_calls", Json::array({std::move(call)})}}, nullptr,
                         live_timings_json())};
}

std::vector<std::string> OpenAIChatStream::finish(const GenerationOutcome& outcome) {
    if (!started_ || finished_) {
        throw std::logic_error("invalid OpenAI Chat stream finish state");
    }
    finished_ = true;
    require_prefix(outcome.reasoning, reasoning_, "reasoning");
    require_prefix(outcome.text, content_, "content");

    const Json final_timings  = timings_json(outcome_timings(outcome));
    const Json output_timings = timings_per_token_ ? final_timings : Json(nullptr);
    std::vector<std::string> events;
    const std::string reasoning_suffix = outcome.reasoning.substr(reasoning_.size());
    if (!reasoning_suffix.empty()) {
        if (content_started_) {
            throw std::logic_error("terminal reasoning appeared after streamed content");
        }
        events.push_back(
            stream_event(Json{{"reasoning_content", reasoning_suffix}}, nullptr, output_timings));
    }
    const std::string content_suffix = outcome.text.substr(content_.size());
    if (!content_suffix.empty()) {
        events.push_back(stream_event(Json{{"content", content_suffix}}, nullptr, output_timings));
    }

    if (!outcome.tool_calls.empty()) {
        Json calls = tool_calls_json(materialize_tool_calls(outcome.tool_calls), true,
                                     identity_.custom_tools);
        if (const std::optional<std::string> rest = call_.rest(outcome.tool_calls);
            call_.sent() && rest) {
            calls[0] = Json{{"index", 0}, {"function", Json{{"arguments", *rest}}}};
        } else if (call_.sent()) {
            for (Json& call : calls) { call["index"] = call["index"].get<int>() + 1; }
        }
        events.push_back(
            stream_event(Json{{"tool_calls", std::move(calls)}}, nullptr, output_timings));
    }
    // The terminal event carries the final timings unless the usage chunk that follows does.
    const char* reason = chat_finish_reason(outcome);
    events.push_back(stream_event(Json::object(), reason,
                                  include_usage_ ? Json(nullptr) : final_timings, &outcome));
    if (include_usage_) {
        events.push_back(
            usage_chunk(identity_, usage_from(outcome), final_timings, usage_chunk_choice_));
    }
    events.emplace_back("data: [DONE]\n\n");
    return events;
}

} // namespace ninferno::serve
