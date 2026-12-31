#include "serve/anthropic_messages.h"

#include "serve/generation_service.h"
#include "serve/openai_common.h"
#include "serve/request_validation.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninferno::serve {
namespace {

using Json        = nlohmann::json;
using OrderedJson = nlohmann::ordered_json;

constexpr std::string_view kHiddenThinkingPrefix = "ninferno-hidden-thinking-v1:";
constexpr std::string_view kBase64Url =
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";

std::string event(const char* type, Json payload) {
    return std::string("event: ") + type + "\ndata: " + payload.dump() + "\n\n";
}

std::string tool_use_start(int index, const std::string& id, const std::string& name) {
    return event(
        "content_block_start",
        Json{{"type", "content_block_start"},
             {"index", index},
             {"content_block",
              Json{{"type", "tool_use"}, {"id", id}, {"name", name}, {"input", Json::object()}}}});
}

std::string tool_use_input(int index, const std::string& partial_json) {
    return event("content_block_delta", Json{{"type", "content_block_delta"},
                                             {"index", index},
                                             {"delta", Json{{"type", "input_json_delta"},
                                                            {"partial_json", partial_json}}}});
}

std::string block_stop(int index) {
    return event("content_block_stop", Json{{"type", "content_block_stop"}, {"index", index}});
}

std::vector<ToolCall> materialize_tool_calls(const GenerationOutcome& outcome) {
    return tool_calls_of(outcome.tool_calls,
                         [](std::size_t) { return random_identifier("toolu_"); });
}

OrderedJson parse_tool_input(const ToolCall& call) {
    OrderedJson input = OrderedJson::parse(call.arguments_json, nullptr, false);
    if (input.is_discarded() || !input.is_object()) {
        throw std::logic_error("Engine produced non-object Anthropic tool input");
    }
    return input;
}

struct StopPresentation {
    const char* reason = "end_turn";
    Json sequence      = nullptr;
};

StopPresentation stop_presentation(const GenerationOutcome& outcome) {
    // Complete calls end the turn with tool_use, unless the output was cut short (then the client
    // must see max_tokens, or the context window) or a call was dropped as unfinished (then the
    // stop that dropped it): the client must not take the calls for all the model meant to make.
    if (calls_end_turn(outcome)) { return StopPresentation{.reason = "tool_use"}; }
    switch (outcome.finish_reason) {
    case ninferno::FinishReason::OutputLimit:
    case ninferno::FinishReason::Repetition:
        return StopPresentation{.reason = "max_tokens"};
    case ninferno::FinishReason::ContextCapacity:
    case ninferno::FinishReason::DeviceMemory: // no room for more context, not max_tokens
        return StopPresentation{.reason = "model_context_window_exceeded"};
    case ninferno::FinishReason::StopString:
        if (!outcome.matched_stop_string) {
            throw std::logic_error("stop-string terminal result has no matched declaration");
        }
        return StopPresentation{.reason   = "stop_sequence",
                                .sequence = *outcome.matched_stop_string};
    case ninferno::FinishReason::StopToken:
    case ninferno::FinishReason::None:
        return StopPresentation{.reason = "end_turn"};
    case ninferno::FinishReason::Cancelled:
        throw std::logic_error("cancelled generation cannot be serialized as an Anthropic message");
    }
    throw std::logic_error("unknown Engine finish reason");
}

Json final_usage(const GenerationOutcome& outcome) {
    const int prompt = std::max(0, outcome.prompt_tokens);
    const int cached = static_cast<int>(std::min<std::uint64_t>(
        outcome.metrics.prefix_cache_hit_tokens, static_cast<std::uint64_t>(prompt)));
    Json usage{
        {"input_tokens", prompt - cached},
        {"cache_creation_input_tokens", nullptr},
        {"cache_read_input_tokens", cached},
        {"cache_creation", nullptr},
        {"output_tokens", std::max(0, outcome.completion_tokens)},
        {"output_tokens_details", Json{{"thinking_tokens", std::max(0, outcome.reasoning_tokens)}}},
        {"server_tool_use", Json{{"web_search_requests", 0}, {"web_fetch_requests", 0}}},
        {"service_tier", nullptr},
        {"inference_geo", nullptr}};
    // The speculation the request ran, under an extension key Anthropic clients ignore.
    if (Json speculation = speculation_summary_json(outcome.metrics); !speculation.is_null()) {
        usage["ninferno"] = Json{{"speculation", std::move(speculation)}};
    }
    return usage;
}

Json streaming_start_usage(int input_tokens, std::optional<int> cache_read_input_tokens) {
    const int prompt = std::max(0, input_tokens);
    std::optional<int> cached;
    if (cache_read_input_tokens) { cached = std::clamp(*cache_read_input_tokens, 0, prompt); }
    return Json{{"input_tokens", cached ? prompt - *cached : prompt},
                {"cache_creation_input_tokens", nullptr},
                {"cache_read_input_tokens", cached ? Json(*cached) : Json(nullptr)},
                {"cache_creation", nullptr},
                {"output_tokens", 0},
                {"server_tool_use", Json{{"web_search_requests", 0}, {"web_fetch_requests", 0}}},
                {"service_tier", nullptr},
                {"inference_geo", nullptr}};
}

void append(std::vector<std::string>& target, std::vector<std::string> source) {
    target.insert(target.end(), std::make_move_iterator(source.begin()),
                  std::make_move_iterator(source.end()));
}

void require_prefix(std::string_view complete, std::string_view streamed, const char* channel) {
    if (!complete.starts_with(streamed)) {
        throw std::logic_error(std::string("streamed Anthropic ") + channel +
                               " does not match terminal output");
    }
}

} // namespace

std::string new_anthropic_request_id() { return random_identifier("req_"); }

AnthropicResponseIdentity make_anthropic_response_identity(std::string request_id,
                                                           std::string model) {
    return AnthropicResponseIdentity{.request_id = std::move(request_id),
                                     .message_id = random_identifier("msg_"),
                                     .model      = std::move(model)};
}

ApiError normalize_anthropic_error(ApiError error) {
    if (error.param == "reasoning_effort") { error.param = "output_config.effort"; }
    if (error.code == "server_overloaded" || error.status == 429) {
        error.status = 529;
        error.type   = "overloaded_error";
        return error;
    }
    if (error.code == "request_queue_timeout" || error.code == "media_fetch_timeout" ||
        error.status == 504) {
        error.status = 504;
        error.type   = "timeout_error";
        return error;
    }
    switch (error.status) {
    case 400:
        error.type = "invalid_request_error";
        break;
    case 401:
        error.type = "authentication_error";
        break;
    case 403:
        error.type = "permission_error";
        break;
    case 404:
        error.type = "not_found_error";
        break;
    case 413:
        error.type = "request_too_large";
        break;
    default:
        if (error.status >= 500) { error.type = "api_error"; }
        break;
    }
    return error;
}

std::string make_anthropic_error_body(const ApiError& api_error, const std::string& request_id) {
    const ApiError error = normalize_anthropic_error(api_error);
    return Json{{"type", "error"},
                {"error", Json{{"type", error.type}, {"message", error.message}}},
                {"request_id", request_id}}
        .dump();
}

std::string make_anthropic_sse_error(const ApiError& error, const std::string& request_id) {
    return std::string("event: error\ndata: ") + make_anthropic_error_body(error, request_id) +
           "\n\n";
}

std::string encode_hidden_thinking_signature(std::string_view reasoning) {
    std::string out(kHiddenThinkingPrefix);
    out.reserve(out.size() + (reasoning.size() + 2) / 3 * 4);
    std::uint32_t bits = 0;
    int pending        = 0;
    for (const char ch : reasoning) {
        bits = (bits << 8) | static_cast<unsigned char>(ch);
        pending += 8;
        while (pending >= 6) {
            pending -= 6;
            out.push_back(kBase64Url[(bits >> pending) & 0x3F]);
        }
    }
    if (pending > 0) { out.push_back(kBase64Url[(bits << (6 - pending)) & 0x3F]); }
    return out;
}

std::optional<std::string> decode_hidden_thinking_signature(std::string_view signature) {
    if (!signature.starts_with(kHiddenThinkingPrefix)) { return std::nullopt; }
    signature.remove_prefix(kHiddenThinkingPrefix.size());
    if (signature.size() % 4 == 1) { return std::nullopt; }
    std::string out;
    out.reserve(signature.size() / 4 * 3 + 2);
    std::uint32_t bits = 0;
    int pending        = 0;
    for (const char ch : signature) {
        const std::size_t value = kBase64Url.find(ch);
        if (value == std::string_view::npos) { return std::nullopt; }
        bits = (bits << 6) | static_cast<std::uint32_t>(value);
        pending += 6;
        if (pending >= 8) {
            pending -= 8;
            out.push_back(static_cast<char>((bits >> pending) & 0xFF));
        }
    }
    return out;
}

std::string make_anthropic_messages_response(const AnthropicResponseIdentity& identity,
                                             const GenerationOutcome& outcome,
                                             AnthropicThinkingDisplay display) {
    OrderedJson content = OrderedJson::array();
    if (!outcome.reasoning.empty()) {
        // Claude clients expect a non-empty opaque value. The response identity already has the
        // required lifetime, so visible Thinking introduces no independent state or credential;
        // hidden Thinking carries its own text for the client to echo back.
        const bool hidden = display == AnthropicThinkingDisplay::Omitted;
        content.push_back(
            OrderedJson{{"type", "thinking"},
                        {"thinking", hidden ? std::string() : outcome.reasoning},
                        {"signature", hidden ? encode_hidden_thinking_signature(outcome.reasoning)
                                             : identity.message_id}});
    }
    if (!outcome.text.empty()) {
        content.push_back(OrderedJson{{"type", "text"}, {"text", outcome.text}});
    }
    for (const ToolCall& call : materialize_tool_calls(outcome)) {
        content.push_back(OrderedJson{{"type", "tool_use"},
                                      {"id", call.id},
                                      {"name", call.name},
                                      {"input", parse_tool_input(call)}});
    }
    const StopPresentation stop = stop_presentation(outcome);
    return OrderedJson{{"id", identity.message_id},
                       {"type", "message"},
                       {"role", "assistant"},
                       {"model", identity.model},
                       {"content", std::move(content)},
                       {"stop_reason", stop.reason},
                       {"stop_sequence", stop.sequence},
                       {"usage", final_usage(outcome)}}
        .dump();
}

std::string make_anthropic_count_tokens_response(int input_tokens) {
    return Json{{"input_tokens", input_tokens}}.dump();
}

AnthropicMessagesStream::AnthropicMessagesStream(AnthropicResponseIdentity identity,
                                                 int input_tokens, AnthropicThinkingDisplay display)
    : identity_(std::move(identity)), display_(display), input_tokens_(input_tokens) {}

std::string AnthropicMessagesStream::start() { return start_with_cache(std::nullopt); }

std::string AnthropicMessagesStream::start(const ninferno::GenerationStart& generation) {
    if (generation.prompt.prompt_tokens != static_cast<std::uint32_t>(input_tokens_)) {
        throw std::logic_error("Anthropic stream prompt count differs from Engine start");
    }
    return start_with_cache(static_cast<int>(generation.reused_prompt_tokens));
}

std::string AnthropicMessagesStream::start_with_cache(std::optional<int> cache_read_input_tokens) {
    if (started_ || finished_) { throw std::logic_error("Anthropic stream already started"); }
    started_ = true;
    const Json message{{"id", identity_.message_id},
                       {"type", "message"},
                       {"role", "assistant"},
                       {"model", identity_.model},
                       {"content", Json::array()},
                       {"stop_reason", nullptr},
                       {"stop_sequence", nullptr},
                       {"usage", streaming_start_usage(input_tokens_, cache_read_input_tokens)}};
    return event("message_start", Json{{"type", "message_start"}, {"message", message}});
}

std::vector<std::string> AnthropicMessagesStream::reasoning_delta(const std::string& text) {
    if (!started_ || finished_ || text_open_) {
        throw std::logic_error("invalid Anthropic reasoning delta state");
    }
    std::vector<std::string> events;
    if (!thinking_open_) {
        thinking_index_ = next_index_++;
        thinking_open_  = true;
        events.push_back(
            event("content_block_start",
                  Json{{"type", "content_block_start"},
                       {"index", thinking_index_},
                       {"content_block",
                        Json{{"type", "thinking"}, {"thinking", ""}, {"signature", ""}}}}));
    }
    reasoning_ += text;
    if (!text.empty() && display_ == AnthropicThinkingDisplay::Visible) {
        events.push_back(
            event("content_block_delta",
                  Json{{"type", "content_block_delta"},
                       {"index", thinking_index_},
                       {"delta", Json{{"type", "thinking_delta"}, {"thinking", text}}}}));
    }
    return events;
}

std::vector<std::string> AnthropicMessagesStream::close_thinking() {
    std::vector<std::string> events;
    if (!thinking_open_) { return events; }
    events.push_back(
        event("content_block_delta",
              Json{{"type", "content_block_delta"},
                   {"index", thinking_index_},
                   {"delta", Json{{"type", "signature_delta"},
                                  {"signature", display_ == AnthropicThinkingDisplay::Omitted
                                                    ? encode_hidden_thinking_signature(reasoning_)
                                                    : identity_.message_id}}}}));
    events.push_back(event("content_block_stop",
                           Json{{"type", "content_block_stop"}, {"index", thinking_index_}}));
    thinking_open_ = false;
    return events;
}

std::vector<std::string> AnthropicMessagesStream::content_delta(const std::string& text) {
    if (!started_ || finished_) { throw std::logic_error("invalid Anthropic text delta state"); }
    std::vector<std::string> events = close_thinking();
    if (!text_open_) {
        text_index_ = next_index_++;
        text_open_  = true;
        events.push_back(event("content_block_start",
                               Json{{"type", "content_block_start"},
                                    {"index", text_index_},
                                    {"content_block", Json{{"type", "text"}, {"text", ""}}}}));
    }
    content_ += text;
    if (!text.empty()) {
        events.push_back(event("content_block_delta",
                               Json{{"type", "content_block_delta"},
                                    {"index", text_index_},
                                    {"delta", Json{{"type", "text_delta"}, {"text", text}}}}));
    }
    return events;
}

std::vector<std::string> AnthropicMessagesStream::close_text() {
    if (!text_open_) { return {}; }
    text_open_ = false;
    return {
        event("content_block_stop", Json{{"type", "content_block_stop"}, {"index", text_index_}})};
}

std::vector<std::string>
AnthropicMessagesStream::tool_call_delta(const ninferno::ToolCallDelta& delta) {
    if (!started_ || finished_) {
        throw std::logic_error("invalid Anthropic tool-call delta state");
    }
    std::vector<std::string> events;
    if (!delta.name.empty()) {
        append(events, close_thinking());
        append(events, close_text());
        call_.id    = random_identifier("toolu_");
        call_.name  = delta.name;
        call_index_ = next_index_++;
        events.push_back(tool_use_start(call_index_, call_.id, delta.name));
    }
    call_.arguments += delta.arguments;
    events.push_back(tool_use_input(call_index_, delta.arguments));
    return events;
}

std::vector<std::string> AnthropicMessagesStream::finish(const GenerationOutcome& outcome) {
    if (!started_ || finished_) { throw std::logic_error("invalid Anthropic stream finish state"); }
    require_prefix(outcome.reasoning, reasoning_, "reasoning");
    require_prefix(outcome.text, content_, "content");

    std::vector<std::string> events;
    const std::string reasoning_suffix = outcome.reasoning.substr(reasoning_.size());
    if (!reasoning_suffix.empty()) {
        if (text_open_) {
            throw std::logic_error("terminal Anthropic reasoning appeared after streamed text");
        }
        append(events, reasoning_delta(reasoning_suffix));
    }
    std::vector<ToolCall> calls = materialize_tool_calls(outcome);
    for (const ToolCall& call : calls) { (void)parse_tool_input(call); }
    if (call_.sent()) {
        if (const std::optional<std::string> rest = call_.rest(outcome.tool_calls)) {
            events.push_back(tool_use_input(call_index_, *rest));
            calls.erase(calls.begin());
        }
        events.push_back(block_stop(call_index_));
    }
    const std::string content_suffix = outcome.text.substr(content_.size());
    if (!content_suffix.empty()) { append(events, content_delta(content_suffix)); }
    append(events, close_thinking());
    append(events, close_text());

    for (const ToolCall& call : calls) {
        const int index = next_index_++;
        events.push_back(tool_use_start(index, call.id, call.name));
        events.push_back(tool_use_input(index, call.arguments_json));
        events.push_back(block_stop(index));
    }

    const StopPresentation stop = stop_presentation(outcome);
    events.push_back(event("message_delta", Json{{"type", "message_delta"},
                                                 {"delta", Json{{"stop_reason", stop.reason},
                                                                {"stop_sequence", stop.sequence}}},
                                                 {"usage", final_usage(outcome)}}));
    events.push_back(event("message_stop", Json{{"type", "message_stop"}}));
    finished_ = true;
    return events;
}

std::string AnthropicMessagesStream::error(const ApiError& api_error) const {
    return make_anthropic_sse_error(api_error, identity_.request_id);
}

} // namespace ninferno::serve
