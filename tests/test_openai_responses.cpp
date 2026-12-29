// Host-only contract tests for the OpenAI Responses adapter. These tests keep request parsing,
// previous_response_id state reconstruction, output encoding, and SSE sequencing independent of
// an Engine instance.

#include "serve/generation_service.h"
#include "serve/openai_responses.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <functional>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = ninferno::serve::RequestJson;
using namespace ninferno::serve;

constexpr char kReasoningSummaryPlaceholder[] =
    "Reasoning summary is not supported. (NInferno: OpenAI Responses API)";

// Equal as JSON values, whatever the key order: the response side builds its objects as
// nlohmann::json (sorted keys) and this file's Json keeps insertion order, whose == compares it.
bool same_json(const Json& a, const Json& b) {
    return nlohmann::json::parse(a.dump()) == nlohmann::json::parse(b.dump());
}

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

RequestLimits limits() {
    RequestLimits value;
    value.default_max_tokens = 256;
    return value;
}

std::string api_code(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& exception) { return exception.error().code; } catch (...) {
        return "wrong_exception";
    }
    return {};
}

ApiError api_error(const std::function<void()>& action) {
    try {
        action();
    } catch (const ApiException& exception) { return exception.error(); } catch (...) {
        return ApiError{.status = 0, .message = "wrong exception"};
    }
    return ApiError{.status = 0, .message = "no exception"};
}

Json parse_event(const std::string& wire) {
    const std::size_t newline = wire.find('\n');
    if (!wire.starts_with("event: ") || newline == std::string::npos || !wire.ends_with("\n\n")) {
        throw std::runtime_error("invalid SSE framing");
    }
    const std::string type   = wire.substr(7, newline - 7);
    const std::string prefix = "data: ";
    if (wire.compare(newline + 1, prefix.size(), prefix) != 0) {
        throw std::runtime_error("missing SSE data field");
    }
    const std::size_t begin = newline + 1 + prefix.size();
    Json payload            = Json::parse(wire.substr(begin, wire.size() - begin - 2));
    if (payload.at("type") != type) { throw std::runtime_error("SSE type mismatch"); }
    return payload;
}

ChatTurn text_turn(ninferno::ChatRole role, std::string text) {
    ChatTurn turn;
    turn.role = role;
    ContentPart part;
    part.kind     = ContentKind::Text;
    part.type_raw = role == ninferno::ChatRole::Assistant ? "output_text" : "input_text";
    part.text     = std::move(text);
    turn.content.push_back(std::move(part));
    return turn;
}

ChatTurn call_turn(std::initializer_list<std::pair<const char*, const char*>> calls) {
    ChatTurn turn;
    turn.role = ninferno::ChatRole::Assistant;
    for (const auto& [id, name] : calls) {
        turn.tool_calls.push_back(
            ToolCall{.id = id, .name = name, .arguments_json = R"({"value":1})"});
    }
    return turn;
}

StoredOpenAIResponse stored_parent(OpenAIResponseContext context) {
    StoredOpenAIResponse record;
    record.id                = "resp_parent";
    record.session_key       = "responses-session";
    record.response          = Json{{"id", record.id}, {"object", "response"}};
    record.context           = std::move(context);
    record.preserve_thinking = true;
    return record;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                            = "answer";
    outcome.reasoning                       = "thought";
    outcome.prompt_tokens                   = 11;
    outcome.completion_tokens               = 7;
    outcome.reasoning_tokens                = 3;
    outcome.finish_reason                   = ninferno::FinishReason::StopToken;
    outcome.metrics.prefix_cache_hit_tokens = 4;
    return outcome;
}

int test_basic_request_and_resolution() {
    const Json body = {{"model", "qwen3.6-27b"},
                       {"input", "hello"},
                       {"instructions", "be concise"},
                       {"max_output_tokens", 64},
                       {"temperature", 0.3},
                       {"top_p", 0.8},
                       {"reasoning", Json{{"effort", "medium"}}},
                       {"metadata", Json{{"trace", "abc"}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());

    int failures = 0;
    failures += check(request.prompt.model == "qwen3.6-27b", "model parsed");
    failures += check(request.prompt.input_turns.size() == 1 &&
                          request.prompt.input_turns[0].role == ninferno::ChatRole::User &&
                          request.prompt.input_turns[0].content[0].text == "hello",
                      "string input normalized to a user turn");
    failures +=
        check(request.prompt.input_items.size() == 1 &&
                  request.prompt.input_items[0].at("type") == "message" &&
                  request.prompt.input_items[0].at("content")[0].at("type") == "input_text" &&
                  request.prompt.input_items[0].contains("id"),
              "canonical input Item built");
    failures += check(request.prompt.instructions && *request.prompt.instructions == "be concise",
                      "instructions retained outside current input state");
    failures += check(request.requested_max_output_tokens == 64 &&
                          request.prompt.generation.max_tokens == 64,
                      "explicit output budget reaches generation request");
    failures +=
        check(request.prompt.generation.reasoning_effort == ninferno::ReasoningEffort::Medium,
              "reasoning effort parsed");
    failures += check(request.store && !request.stream && request.parallel_tool_calls,
                      "Responses defaults applied");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_current", true);
    failures += check(resolved.generation.messages.size() == 2 &&
                          resolved.generation.messages[0].role == ninferno::ChatRole::Developer &&
                          resolved.generation.messages[0].content[0].text == "be concise" &&
                          resolved.generation.messages[1].content[0].text == "hello",
                      "instructions and current input composed in model order");
    failures +=
        check(resolved.session_key == "resp_current" &&
                  resolved.cache_hints.session_key == "resp_current" &&
                  resolved.cache_hints.retention == ninferno::CacheRetentionHint::LiveSession &&
                  resolved.cache_hints.update_session_index,
              "stored root response receives one live Engine session");

    const OpenAIResponsesResolvedPrompt stateless =
        resolve_openai_responses_prompt(request.prompt, store, "resp_stateless", false);
    failures +=
        check(!stateless.session_key && !stateless.cache_hints.session_key &&
                  stateless.cache_hints.retention == ninferno::CacheRetentionHint::Default &&
                  !stateless.cache_hints.update_session_index,
              "a stateless root response did not keep Chat's default retention");
    return failures;
}

int test_budgets_and_nonsemantic_hints() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    const OpenAIResponsesCreateRequest omitted =
        parse_openai_responses_create_request(base, limits());
    failures +=
        check(!omitted.requested_max_output_tokens && omitted.prompt.generation.max_tokens == 256,
              "omitted output budget uses the server default without changing its echo");
    for (const int budget : {0, 1, 15}) {
        Json body                 = base;
        body["max_output_tokens"] = budget;
        const OpenAIResponsesCreateRequest parsed =
            parse_openai_responses_create_request(body, limits());
        failures += check(parsed.requested_max_output_tokens == budget &&
                              parsed.prompt.generation.max_tokens == budget,
                          "non-negative output budget accepted");
    }

    for (const char* name : {"thinking_token_budget", "thinking_budget", "thinking_budget_tokens",
                             "reasoning_budget_tokens"}) {
        Json body  = base;
        body[name] = 512;
        failures += check(parse_openai_responses_create_request(body, limits())
                                  .prompt.generation.thinking_budget == 512U,
                          "a thinking budget reaches the Engine under other servers' names");
        body[name] = 0;
        const ApiError refused =
            api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
        failures += check(refused.status == 400 && refused.param == name,
                          "a thinking budget of zero is refused by its name");
    }

    Json hints = base;
    hints.update({{"background", false},
                  {"client_metadata", Json{{"session_id", "session-1"}, {"trace", Json::array()}}},
                  {"include", Json::array()},
                  {"max_tool_calls", 0},
                  {"prompt_cache_key", "stable-prefix"},
                  {"prompt_cache_retention", "24h"},
                  {"prompt_cache_options",
                   Json{{"mode", "explicit"}, {"ttl", "30m"}, {"future_hint", true}}},
                  {"safety_identifier", "local-user"},
                  {"service_tier", "auto"},
                  {"stream_options", Json{{"include_obfuscation", false}}},
                  {"text", Json{{"format", Json{{"type", "text"}}}, {"verbosity", "medium"}}},
                  {"top_logprobs", 0},
                  {"truncation", "disabled"},
                  {"user", "legacy-user"}});
    const OpenAIResponsesCreateRequest accepted =
        parse_openai_responses_create_request(hints, limits());
    failures += check(accepted.max_tool_calls == 0,
                      "typed nonsemantic hints are accepted without changing generation");

    hints["client_metadata"] = nullptr;
    failures += check(parse_openai_responses_create_request(hints, limits()).prompt.model == "m",
                      "null client_metadata is neutral");

    Json depth        = base;
    depth["ninferno"] = Json{{"draft_tokens", 0}};
    failures += check(parse_openai_responses_create_request(depth, limits())
                              .prompt.generation.draft_tokens == 0U,
                      "ninferno.draft_tokens reaches the request (0: plain)");
    failures += check(!parse_openai_responses_create_request(base, limits())
                           .prompt.generation.draft_tokens,
                      "no ninferno extension names no depth");
    return failures;
}

int test_reasoning_encrypted_content_request() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    Json body       = base;
    body["include"] = Json::array({"reasoning.encrypted_content"});
    const OpenAIResponsesCreateRequest requested =
        parse_openai_responses_create_request(body, limits());
    failures += check(requested.include_reasoning_encrypted_content &&
                          requested.prompt.input_turns.size() == 1 &&
                          requested.prompt.input_turns[0].content[0].text == "hello",
                      "reasoning encrypted content is retained without changing prompt input");

    body["include"] = Json::array();
    failures += check(!parse_openai_responses_create_request(body, limits())
                           .include_reasoning_encrypted_content,
                      "empty include retains the omitted behavior");

    body["include"] = Json::array({"reasoning.encrypted_content",
                                    "reasoning.encrypted_content"});
    failures += check(parse_openai_responses_create_request(body, limits())
                          .include_reasoning_encrypted_content,
                      "duplicate supported include entries are idempotent");

    body["include"] = Json::array({"message.output_text.logprobs"});
    {
        // #295: the output_text's log probabilities, with top_logprobs alternatives.
        const auto asked = parse_openai_responses_create_request(body, limits());
        failures += check(asked.include_logprobs &&
                              asked.prompt.generation.sampling.logprobs == 0U,
                          "include message.output_text.logprobs asks for log probabilities");
        body["top_logprobs"] = 3;
        const auto top       = parse_openai_responses_create_request(body, limits());
        failures += check(top.top_logprobs == 3 && top.prompt.generation.sampling.logprobs == 3U,
                          "top_logprobs reaches the sampler");
        body.erase("include");
        failures += check(parse_openai_responses_create_request(body, limits()).include_logprobs,
                          "nonzero top_logprobs alone asks for log probabilities");
        body["top_logprobs"] = 0;
        failures += check(!parse_openai_responses_create_request(body, limits())
                               .prompt.generation.sampling.logprobs,
                          "top_logprobs 0 without the include asks for nothing");
        body.erase("top_logprobs");
    }
    body["include"] = Json::array({"file_search_call.results"});
    const ApiError unsupported =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(unsupported.status == 400 && unsupported.param == "include" &&
                          unsupported.code == "include_not_supported",
                      "unsupported additional output fields fail precisely");

    body["include"] = Json::array({true});
    const ApiError invalid_entry =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(invalid_entry.status == 400 && invalid_entry.param == "include" &&
                          invalid_entry.message == "include entries must be strings",
                      "include rejects non-string entries");

    body["include"] = "reasoning.encrypted_content";
    const ApiError invalid_shape =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(invalid_shape.status == 400 && invalid_shape.param == "include" &&
                          invalid_shape.message == "include must be an array",
                      "include rejects a non-array value");

    body["include"] = nullptr;
    const ApiError null_shape =
        api_error([&] { (void)parse_openai_responses_create_request(body, limits()); });
    failures += check(null_shape.status == 400 && null_shape.param == "include" &&
                          null_shape.message == "include must be an array",
                      "include rejects null when the field is present");
    return failures;
}

// A session carried over from OpenAI replays reasoning Items with only a summary and encrypted
// content: they are left out of the prompt with a request-log note, not a 400 for the session.
int test_reasoning_items_without_text() {
    const auto body = [](Json reasoning) {
        return Json{
            {"model", "m"},
            {"input",
             Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "hi"}},
                          std::move(reasoning),
                          Json{{"type", "message"}, {"role", "assistant"}, {"content", "hello"}},
                          Json{{"type", "message"}, {"role", "user"}, {"content", "again"}}})}};
    };
    int failures = 0;
    for (const Json& reasoning :
         {Json{{"id", "rs_openai"},
               {"type", "reasoning"},
               {"summary", Json::array({Json{{"type", "summary_text"}, {"text", "Thought."}}})},
               {"encrypted_content", "gAAAA-opaque"}},
          Json{{"id", "rs_openai"},
               {"type", "reasoning"},
               {"summary", Json::array()},
               {"content", nullptr},
               {"encrypted_content", "gAAAA-opaque"}}}) {
        const OpenAIResponsesCreateRequest request =
            parse_openai_responses_create_request(body(reasoning), limits());
        failures +=
            check(request.prompt.input_turns.size() == 3 &&
                      request.prompt.input_turns[1].role == ninferno::ChatRole::Assistant &&
                      request.prompt.input_turns[1].reasoning_content.empty() &&
                      request.prompt.generation.notes.size() == 1 &&
                      request.prompt.generation.notes[0].find("rs_openai") != std::string::npos,
                  "a reasoning Item without text was refused or left no note");
    }
    return failures;
}

int test_typed_items_and_cache_markers() {
    const Json body = {
        {"model", "m"},
        {"input",
         Json::array(
             {Json{{"id", "rs_1"},
                   {"type", "reasoning"},
                   {"summary", Json::array()},
                   {"content",
                    Json::array({Json{{"type", "reasoning_text"}, {"text", "use tools"}}})}},
              Json{{"id", "fc_1"},
                   {"type", "function_call"},
                   {"call_id", "call_1"},
                   {"name", "weather"},
                   {"arguments", R"({"city":"Paris"})"}},
              Json{{"id", "fco_1"},
                   {"type", "function_call_output"},
                   {"call_id", "call_1"},
                   {"output",
                    Json::array({Json{{"type", "input_text"},
                                      {"text", "20C"},
                                      {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}},
                                 Json{{"type", "input_image"},
                                      {"image_url", "data:image/png;base64,AA=="},
                                      {"detail", "auto"}}})}},
              Json{{"id", "msg_refusal"},
                   {"type", "message"},
                   {"role", "assistant"},
                   {"status", "incomplete"},
                   {"phase", "commentary"},
                   {"content",
                    Json::array({Json{{"type", "refusal"}, {"refusal", "cannot answer that"}}})}},
              Json{{"id", "msg_1"},
                   {"type", "message"},
                   {"role", "user"},
                   {"content", Json::array({Json{
                                   {"type", "input_text"},
                                   {"text", "describe"},
                                   {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}}})}}})}};

    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.prompt.input_turns.size() == 4 &&
                          request.prompt.input_turns[0].role == ninferno::ChatRole::Assistant &&
                          request.prompt.input_turns[0].reasoning_content == "use tools" &&
                          request.prompt.input_turns[0].tool_calls.size() == 1,
                      "reasoning and function call form one assistant turn");
    failures += check(request.prompt.input_turns[1].role == ninferno::ChatRole::Tool &&
                          request.prompt.input_turns[1].content.size() == 2 &&
                          request.prompt.input_turns[1].content[0].cache_boundary_after &&
                          request.prompt.input_turns[1].content[0].cache_boundary_after->kind ==
                              ninferno::PromptCacheMarkerKind::SharedStablePrefix &&
                          request.prompt.input_turns[1].content[1].kind == ContentKind::Image,
                      "typed multimodal tool output and explicit cache marker preserved");
    failures += check(request.prompt.input_turns[2].role == ninferno::ChatRole::Assistant &&
                          request.prompt.input_turns[2].content[0].text == "cannot answer that" &&
                          request.prompt.input_items[3].at("status") == "incomplete" &&
                          request.prompt.input_items[3].at("phase") == "commentary",
                      "refusal text and harmless assistant metadata are accepted");
    failures += check(request.prompt.input_turns[3].content[0].cache_boundary_after &&
                          request.prompt.input_turns[3].content[0].cache_boundary_after->kind ==
                              ninferno::PromptCacheMarkerKind::SharedStablePrefix,
                      "message cache marker preserved");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_typed", true);
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[1].tool_call_id == "call_1",
                      "typed Items survive call-graph normalization");
    const ninferno::PromptInput translated = to_prompt_input(
        resolved.generation, ResolvedPromptSemantics{}, [](const ContentPart& part) {
            ninferno::OwnedMedia media;
            media.kind  = part.kind == ContentKind::Image ? ninferno::MediaKind::Image
                                                          : ninferno::MediaKind::Video;
            media.bytes = {1};
            return media;
        });
    failures += check(translated.context_cache.markers.size() == 2 &&
                          translated.context_cache.markers[0].kind ==
                              ninferno::PromptCacheMarkerKind::SharedStablePrefix &&
                          translated.context_cache.markers[0].location ==
                              ninferno::PromptCacheMarkerLocation::MessagePartBoundary &&
                          translated.context_cache.markers[1].kind ==
                              ninferno::PromptCacheMarkerKind::SharedStablePrefix,
                      "Responses breakpoints become shared Engine part boundaries");
    return failures;
}

int test_instructions_shared_head() {
    const Json body = {{"model", "m"}, {"instructions", "agent head"}, {"input", "first task"}};
    OpenAIResponsesStore store(8, 1ULL << 20);
    int failures = 0;
    for (const bool enabled : {true, false}) {
        const auto request  = parse_openai_responses_create_request(body, limits(), enabled);
        const auto resolved = resolve_openai_responses_prompt(
            request.prompt, store, enabled ? "resp_on" : "resp_off", false);
        const ninferno::PromptInput translated =
            to_prompt_input(resolved.generation, ResolvedPromptSemantics{}, {});
        const bool head_marked = !resolved.generation.messages.empty() &&
                                 resolved.generation.messages.front().cache_boundary_after;
        // The automatic boundary at the end of the input is there either way (#313).
        failures += check(head_marked == enabled &&
                              translated.context_cache.markers.size() == (enabled ? 2U : 1U),
                          enabled ? "instructions end in a shared-head candidate"
                                  : "the switch off leaves the instructions unmarked");
    }
    return failures;
}

// The automatic boundary lands on the resolved conversation's last input, as on Chat: an
// identical repeat finds the prompt the first request wrote (#313).
int test_automatic_boundary_on_input() {
    int failures = 0;
    OpenAIResponsesStore store(8, 1ULL << 20);
    for (const Json& input :
         {Json("say ok"), Json::array({Json{{"role", "user"}, {"content", "say ok"}}})}) {
        const Json body     = {{"model", "m"}, {"input", input}, {"store", false}};
        const auto request  = parse_openai_responses_create_request(body, limits());
        const auto resolved = resolve_openai_responses_prompt(request.prompt, store, "resp_auto",
                                                              false);
        const ninferno::PromptInput translated =
            to_prompt_input(resolved.generation, ResolvedPromptSemantics{}, {});
        failures += check(!resolved.generation.messages.empty() &&
                              !resolved.generation.messages.back().content.empty() &&
                              resolved.generation.messages.back().content.back().cache_boundary_after &&
                              translated.context_cache.markers.size() == 1U,
                          "the input's end carries the automatic shared boundary");
    }
    return failures;
}

int test_contiguous_assistant_items() {
    const Json body = {
        {"model", "m"},
        {"input", Json::array({Json{{"id", "msg_user"},
                                    {"type", "message"},
                                    {"role", "user"},
                                    {"content", "Inspect the file"}},
                               Json{{"id", "msg_preamble"},
                                    {"type", "message"},
                                    {"role", "assistant"},
                                    {"status", "incomplete"},
                                    {"phase", "commentary"},
                                    {"content", Json::array({Json{{"type", "output_text"},
                                                                  {"text", "Let me check:"},
                                                                  {"prompt_cache_breakpoint",
                                                                   Json{{"mode", "explicit"}}}}})}},
                               Json{{"id", "fc_read"},
                                    {"type", "function_call"},
                                    {"call_id", "call_read"},
                                    {"name", "read_file"},
                                    {"arguments", R"({"path":"a"})"}},
                               Json{{"id", "fco_read"},
                                    {"type", "function_call_output"},
                                    {"call_id", "call_read"},
                                    {"output", "contents"}},
                               Json{{"id", "msg_continue"},
                                    {"type", "message"},
                                    {"role", "user"},
                                    {"content", "Continue"}}})}};

    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.prompt.input_turns.size() == 4,
                      "contiguous assistant message and call created an extra turn");
    const ChatTurn& assistant = request.prompt.input_turns[1];
    failures +=
        check(assistant.role == ninferno::ChatRole::Assistant && assistant.content.size() == 1 &&
                  assistant.content[0].text == "Let me check:" &&
                  assistant.content[0].cache_boundary_after &&
                  assistant.content[0].cache_boundary_after->kind ==
                      ninferno::PromptCacheMarkerKind::SharedStablePrefix &&
                  assistant.tool_calls.size() == 1 && assistant.tool_calls[0].id == "call_read",
              "assistant preamble, cache marker and function call were not coalesced");
    failures += check(request.prompt.input_turns[2].role == ninferno::ChatRole::Tool &&
                          request.prompt.input_turns[2].tool_call_id == "call_read",
                      "function result did not end the assistant Item group");
    failures += check(request.prompt.input_items.size() == 5 &&
                          request.prompt.input_items[1].at("id") == "msg_preamble" &&
                          request.prompt.input_items[1].at("phase") == "commentary" &&
                          request.prompt.input_items[2].at("type") == "function_call",
                      "semantic grouping changed canonical Responses Item order or metadata");

    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_grouped", true);
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[1].content.size() == 1 &&
                          resolved.generation.messages[1].tool_calls.size() == 1,
                      "call-graph normalization split the coalesced assistant turn");
    return failures;
}

bool same_assistant_turn(const ChatTurn& left, const ChatTurn& right) {
    if (left.role != ninferno::ChatRole::Assistant || right.role != ninferno::ChatRole::Assistant ||
        left.reasoning_content != right.reasoning_content ||
        left.content.size() != right.content.size() ||
        left.tool_calls.size() != right.tool_calls.size()) {
        return false;
    }
    for (std::size_t index = 0; index < left.content.size(); ++index) {
        if (left.content[index].kind != right.content[index].kind ||
            left.content[index].type_raw != right.content[index].type_raw ||
            left.content[index].text != right.content[index].text ||
            left.content[index].cache_boundary_after != right.content[index].cache_boundary_after) {
            return false;
        }
    }
    for (std::size_t index = 0; index < left.tool_calls.size(); ++index) {
        if (left.tool_calls[index].id != right.tool_calls[index].id ||
            left.tool_calls[index].name != right.tool_calls[index].name ||
            left.tool_calls[index].arguments_json != right.tool_calls[index].arguments_json) {
            return false;
        }
    }
    return true;
}

int test_response_output_history_round_trip() {
    const OpenAIResponsesCreateRequest source = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "Inspect both files"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"reasoning", Json{{"effort", "low"}, {"summary", "auto"}}},
             {"store", false}},
        limits());
    GenerationOutcome outcome;
    outcome.reasoning     = "I should inspect both paths.";
    outcome.text          = "Let me check:";
    outcome.finish_reason = ninferno::FinishReason::StopToken;
    outcome.tool_calls.push_back(ninferno::GeneratedToolCall{
        .name = "Edit",
        .arguments_json =
            R"({"file_path":"/tmp/probe.cpp","old_string":"old","new_string":"new"})"});
    outcome.tool_calls.push_back(
        ninferno::GeneratedToolCall{.name = "read_file", .arguments_json = R"({"path":"b"})"});
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_round_trip", 1, source, {}, outcome);

    Json input = Json::array(
        {Json{{"type", "message"}, {"role", "user"}, {"content", "Inspect both files"}}});
    for (const Json& item : built.output_items) { input.push_back(item); }
    for (const Json& item : built.output_items) {
        if (item.at("type") == "function_call") {
            input.push_back(Json{{"type", "function_call_output"},
                                 {"call_id", item.at("call_id")},
                                 {"output", "contents"}});
        }
    }
    input.push_back(Json{{"type", "message"}, {"role", "user"}, {"content", "Continue"}});
    Json plain_input = input;
    for (Json& item : plain_input) {
        if (item.at("type") == "reasoning") { item.erase("encrypted_content"); }
    }
    const OpenAIResponsesCreateRequest replay = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", input},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"store", false}},
        limits());
    const OpenAIResponsesCreateRequest plain_replay = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", std::move(plain_input)}, {"store", false}}, limits());

    int failures = 0;
    failures += check(
        built.output_history.size() == 1 && replay.prompt.input_turns.size() == 5 &&
            built.output_items[0].at("encrypted_content") == outcome.reasoning &&
            same_assistant_turn(replay.prompt.input_turns[1], built.output_history[0]) &&
            same_assistant_turn(replay.prompt.input_turns[1], plain_replay.prompt.input_turns[1]),
        "Reasoning Items did not round-trip without changing prompt or cache semantics");
    const auto edit_item =
        std::find_if(built.output_items.begin(), built.output_items.end(), [](const Json& item) {
            return item.at("type") == "function_call" && item.at("name") == "Edit";
        });
    failures += check(
        edit_item != built.output_items.end() &&
            !Json::parse(edit_item->at("arguments").get<std::string>()).contains("replace_all"),
        "Responses output changed an omitted optional tool argument");

    GenerationOutcome incomplete;
    incomplete.reasoning     = "unfinished reasoning";
    incomplete.finish_reason = ninferno::FinishReason::OutputLimit;
    const BuiltOpenAIResponse reasoning_only =
        make_openai_response_object("resp_reasoning_only", 1, source, {}, incomplete);
    const Json reasoning_replay = {
        {"model", "m"},
        {"input",
         Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "Start"}},
                      reasoning_only.output_items[0],
                      Json{{"type", "message"}, {"role", "user"}, {"content", "Continue"}}})}};
    const OpenAIResponsesCreateRequest parsed_reasoning =
        parse_openai_responses_create_request(reasoning_replay, limits());
    failures += check(reasoning_only.output_history.size() == 1 &&
                          parsed_reasoning.prompt.input_turns.size() == 3 &&
                          same_assistant_turn(parsed_reasoning.prompt.input_turns[1],
                                              reasoning_only.output_history[0]),
                      "reasoning-only incomplete output could not be replayed");
    return failures;
}

// Empty function_call arguments (a tool without parameters) lower as {}, as Chat history does;
// arguments that are not a JSON object stay refused.
int test_empty_function_call_arguments() {
    const auto input = [](const char* arguments) {
        return Json{{"model", "m"},
                    {"input",
                     Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "time?"}},
                                  Json{{"type", "function_call"},
                                       {"call_id", "call_1"},
                                       {"name", "get_time"},
                                       {"arguments", arguments}},
                                  Json{{"type", "function_call_output"},
                                       {"call_id", "call_1"},
                                       {"output", "12:04"}}})}};
    };
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(input(""), limits());
    int failures = check(request.prompt.input_turns.size() >= 2 &&
                             request.prompt.input_turns[1].tool_calls.size() == 1 &&
                             request.prompt.input_turns[1].tool_calls[0].arguments_json == "{}",
                         "empty function_call arguments did not lower as {}");
    // Arguments text that is not a JSON object is kept as sent (the renderer shows it under "raw"):
    // refusing it would fail every later request of the session.
    for (const char* kept : {" ", "[]", "1", "{\"city\":"}) {
        const OpenAIResponsesCreateRequest replay =
            parse_openai_responses_create_request(input(kept), limits());
        failures += check(replay.prompt.input_turns.size() >= 2 &&
                              replay.prompt.input_turns[1].tool_calls.size() == 1 &&
                              replay.prompt.input_turns[1].tool_calls[0].arguments_json == kept,
                          "non-object function_call arguments were not kept as sent");
    }
    return failures;
}

int test_assistant_item_boundaries_and_errors() {
    const Json first  = Json{{"type", "message"}, {"role", "assistant"}, {"content", "first "}};
    const Json second = Json{{"type", "message"}, {"role", "assistant"}, {"content", "second"}};
    const OpenAIResponsesCreateRequest grouped = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input",
              Json::array({first, second,
                           Json{{"type", "message"}, {"role", "user"}, {"content", "boundary"}},
                           first,
                           Json{{"type", "message"}, {"role", "user"}, {"content", "done"}}})}},
        limits());
    int failures = 0;
    failures += check(grouped.prompt.input_turns.size() == 4 &&
                          grouped.prompt.input_turns[0].content.size() == 2 &&
                          grouped.prompt.input_turns[0].content[0].text == "first " &&
                          grouped.prompt.input_turns[0].content[1].text == "second" &&
                          grouped.prompt.input_turns[2].content.size() == 1,
                      "assistant content Items were not grouped or user boundary was ignored");

    const Json reasoning =
        Json{{"type", "reasoning"},
             {"content", Json::array({Json{{"type", "reasoning_text"}, {"text", "thought"}}})}};
    const Json call = Json{
        {"type", "function_call"}, {"call_id", "call_1"}, {"name", "lookup"}, {"arguments", "{}"}};
    const auto rejected = [&](Json input) {
        return api_error([&] {
            (void)parse_openai_responses_create_request(
                Json{{"model", "m"}, {"input", std::move(input)}}, limits());
        });
    };
    const ApiError reasoning_after_content = rejected(Json::array({first, reasoning}));
    failures +=
        check(reasoning_after_content.status == 400 &&
                  reasoning_after_content.type == "invalid_request_error" &&
                  reasoning_after_content.code == "invalid_assistant_history" &&
                  reasoning_after_content.param == "input" &&
                  reasoning_after_content.message.find(
                      "reasoning cannot follow assistant message content") != std::string::npos,
              "reasoning after assistant content did not fail precisely");
    // LiteLLM's adapter sends a turn's calls before its text: one turn, its result behind it, and
    // what else came between them (a note, another agent's message) behind the results.
    const Json note = Json{{"type", "message"}, {"role", "developer"}, {"content", "between"}};
    const Json output =
        Json{{"type", "function_call_output"}, {"call_id", "call_1"}, {"output", "found"}};
    const auto reordered = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "go"}},
                                    call, first, note, output, second})}},
        limits());
    OpenAIResponsesStore empty_store(8, 1ULL << 20);
    const std::vector<ChatTurn> ordered =
        resolve_openai_responses_prompt(reordered.prompt, empty_store, std::nullopt, true)
            .generation.messages;
    failures += check(
        ordered.size() == 5 && ordered[1].role == ninferno::ChatRole::Assistant &&
            ordered[1].tool_calls.size() == 1 && ordered[1].content.at(0).text == "first " &&
            ordered[2].role == ninferno::ChatRole::Tool &&
            ordered[3].content.at(0).text == "between" && ordered[4].content.at(0).text == "second",
        "Items between a call and its output broke the turn");
    const ApiError duplicate_reasoning = rejected(Json::array({reasoning, reasoning}));
    failures +=
        check(duplicate_reasoning.code == "invalid_assistant_history" &&
                  duplicate_reasoning.message.find(
                      "reasoning cannot follow another reasoning Item") != std::string::npos,
              "duplicate reasoning Items were silently overwritten");

    // Reasoning before each parallel call is one turn: the reasonings in order, then the calls.
    const Json reasoning_2 = Json{
        {"type", "reasoning"},
        {"content", Json::array({Json{{"type", "reasoning_text"}, {"text", "second thought"}}})}};
    const Json call_2 = Json{
        {"type", "function_call"}, {"call_id", "call_2"}, {"name", "lookup"}, {"arguments", "{}"}};
    const OpenAIResponsesCreateRequest interleaved = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "go"}},
                                    reasoning, call, reasoning_2, call_2})}},
        limits());
    failures += check(interleaved.prompt.input_turns.size() == 2 &&
                          interleaved.prompt.input_turns[1].reasoning_content ==
                              "thought\n\nsecond thought" &&
                          interleaved.prompt.input_turns[1].tool_calls.size() == 2 &&
                          interleaved.prompt.input_turns[1].tool_calls[1].id == "call_2",
                      "reasoning between parallel calls did not join one turn");
    return failures;
}

int test_tools_and_effective_subset() {
    const Json weather = {{"type", "function"},
                          {"name", "weather"},
                          {"description", "Get weather"},
                          {"parameters", Json{{"type", "object"}}},
                          {"strict", false}};
    const Json clock   = {{"type", "function"},
                          {"name", "clock"},
                          {"allowed_callers", Json::array({"direct"})},
                          {"defer_loading", false}};
    const Json body    = {
        {"model", "m"},
        {"input", "time"},
        {"tools", Json::array({weather, clock})},
        {"tool_choice",
            Json{{"type", "allowed_tools"},
                 {"mode", "auto"},
                 {"tools", Json::array({Json{{"type", "function"}, {"name", "clock"}}})}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures = 0;
    failures += check(request.tools.size() == 2 && request.prompt.generation.tools.size() == 1 &&
                          request.prompt.generation.tools[0].name == "clock",
                      "wire tool list and effective callable subset remain distinct");

    Json none           = body;
    none["tool_choice"] = "none";
    const OpenAIResponsesCreateRequest disabled =
        parse_openai_responses_create_request(none, limits());
    failures += check(disabled.prompt.generation.tool_choice.mode == ToolChoiceMode::None &&
                          !disabled.prompt.generation.uses_tools(),
                      "tool_choice none disables generation tools without deleting their echo");

    const Json ordered = Json::parse(
        R"({"model":"m","input":"probe","tools":[{"type":"function","name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}]})");
    const OpenAIResponsesCreateRequest ordered_request =
        parse_openai_responses_create_request(ordered, limits());
    const ninferno::PromptInput ordered_prompt =
        to_prompt_input(ordered_request.prompt.generation, ResolvedPromptSemantics{}, {});
    failures += check(
        ordered_prompt.options.tool_jsons.size() == 1 &&
            ordered_prompt.options.tool_jsons.front() ==
                R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}})",
        "OpenAI Responses changed tool-schema member order before PromptInput");

    // Codex declares a hosted web search in every request.
    for (const char* hosted : {"web_search", "web_search_preview", "web_search_2025_08_26"}) {
        const Json codex = {{"model", "m"},
                            {"input", "hi"},
                            {"tools", Json::array({Json{{"type", hosted}}, weather})}};
        const OpenAIResponsesCreateRequest codex_request =
            parse_openai_responses_create_request(codex, limits());
        failures += check(codex_request.prompt.generation.tools.size() == 1 &&
                              codex_request.prompt.generation.tools[0].name == "weather",
                          "a hosted web search tool is not left out of the prompt");
    }
    return failures;
}

// A custom tool (Codex's apply_patch, freeform) is served as a single-string-input function: its
// call comes back as a custom_tool_call Item carrying that string, streamed as
// custom_tool_call_input events, and its replay in input history is read back the same way.
int test_custom_tools() {
    const Json patch_tool = {{"type", "custom"},
                             {"name", "apply_patch"},
                             {"description", "Apply a patch."},
                             {"format", Json{{"type", "grammar"},
                                             {"syntax", "lark"},
                                             {"definition", "start: \"*** Begin Patch\""}}}};
    const Json body = {{"model", "m"}, {"input", "edit"}, {"tools", Json::array({patch_tool})}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    int failures      = 0;
    const auto& tools = request.prompt.generation.tools;
    failures += check(tools.size() == 1 && tools[0].name == "apply_patch" &&
                          Json::parse(tools[0].input_schema_json).at("required") ==
                              Json::array({"input"}) &&
                          tools[0].input_schema_json.find("*** Begin Patch") != std::string::npos &&
                          request.tool_identities.at("apply_patch").custom &&
                          request.tools[0].at("type") == "custom",
                      "a custom tool was not served as a single-string-input function");

    GenerationOutcome outcome;
    outcome.finish_reason = ninferno::FinishReason::StopToken;
    outcome.tool_calls.push_back(ninferno::GeneratedToolCall{
        .name = "apply_patch", .arguments_json = R"({"input":"*** Begin Patch\n"})"});
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_custom", 1, request, {}, outcome);
    const Json& item = built.body.at("output").at(0);
    failures += check(item.at("type") == "custom_tool_call" && item.at("name") == "apply_patch" &&
                          item.at("input") == "*** Begin Patch\n" && !item.contains("arguments") &&
                          built.output_history[0].tool_calls[0].arguments_json ==
                              R"({"input":"*** Begin Patch\n"})",
                      "a custom tool's call was not a custom_tool_call Item with its input");

    OpenAIResponsesCreateRequest stream_request = request;
    stream_request.stream                       = true;
    OpenAIResponsesEventStream stream("resp_custom_stream", 1, stream_request, {});
    (void)stream.start();
    const OpenAIResponsesStreamFinish streamed = stream.finish(outcome);
    bool saw_delta = false, saw_done = false, saw_function_event = false;
    for (const std::string& wire : streamed.events_before_terminal) {
        const Json event       = parse_event(wire);
        const std::string type = event.at("type").get<std::string>();
        saw_function_event     = saw_function_event || type.starts_with("response.function_call");
        if (type == "response.custom_tool_call_input.delta") {
            saw_delta = event.at("delta") == "*** Begin Patch\n";
        } else if (type == "response.custom_tool_call_input.done") {
            saw_done = event.at("input") == "*** Begin Patch\n";
        }
    }
    failures += check(saw_delta && saw_done && !saw_function_event,
                      "a custom tool's call did not stream as custom_tool_call_input events");

    const Json history = {
        {"model", "m"},
        {"tools", Json::array({patch_tool})},
        {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "edit"}},
                               Json{{"type", "custom_tool_call"},
                                    {"call_id", "call_patch"},
                                    {"name", "apply_patch"},
                                    {"input", "*** Begin Patch\n"}},
                               Json{{"type", "custom_tool_call_output"},
                                    {"call_id", "call_patch"},
                                    {"output", "Done!"}}})}};
    const OpenAIResponsesCreateRequest replay =
        parse_openai_responses_create_request(history, limits());
    const auto& turns = replay.prompt.input_turns;
    failures += check(
        turns.size() == 3 && turns[1].tool_calls.size() == 1 &&
            turns[1].tool_calls[0].name == "apply_patch" &&
            turns[1].tool_calls[0].arguments_json == R"({"input":"*** Begin Patch\n"})" &&
            turns[2].role == ninferno::ChatRole::Tool && turns[2].tool_call_id == "call_patch" &&
            replay.prompt.input_items[1].at("type") == "custom_tool_call" &&
            replay.prompt.input_items[2].at("type") == "custom_tool_call_output",
        "a custom tool's replayed call and output were not read back");

    Json named           = body;
    named["tool_choice"] = Json{{"type", "custom"}, {"name", "apply_patch"}};
    const OpenAIResponsesCreateRequest forced =
        parse_openai_responses_create_request(named, limits());
    failures += check(forced.prompt.generation.tool_choice.named == "apply_patch",
                      "tool_choice of a custom tool was not enforced by name");
    return failures;
}

int test_namespace_tools() {
    const Json clock_namespace = {
        {"type", "namespace"},
        {"name", "mcp__clock"},
        {"description", "Clock service"},
        {"tools", Json::array({Json{{"type", "function"},
                                    {"name", "now"},
                                    {"description", "Read the current time"},
                                    {"parameters", Json{{"type", "object"}}},
                                    {"strict", false},
                                    {"allowed_callers", Json::array({"direct"})},
                                    {"defer_loading", false}}})}};
    const Json weather_namespace = {
        {"type", "namespace"},
        {"name", "mcp__weather"},
        {"description", "Weather service"},
        {"tools", Json::array({Json{{"type", "function"}, {"name", "now"}}})}};
    const Json body = {{"model", "m"},
                       {"input", "time"},
                       {"tools", Json::array({clock_namespace, weather_namespace})},
                       {"tool_choice", Json{{"type", "allowed_tools"},
                                            {"mode", "auto"},
                                            {"tools", Json::array({Json{{"type", "function"},
                                                                        {"namespace", "mcp__clock"},
                                                                        {"name", "now"}}})}}}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());

    int failures = 0;
    failures += check(request.tools.size() == 2 && request.tools[0].at("type") == "namespace" &&
                          request.tools[0].at("tools")[0].at("name") == "now",
                      "wire namespace grouping is retained in the response echo");
    failures += check(request.prompt.generation.tools.size() == 1 &&
                          request.prompt.generation.tools[0].name == "mcp__clock__now" &&
                          request.prompt.generation.tools[0].description ==
                              "Clock service\n\nRead the current time",
                      "allowed namespace function lowers to one Engine tool with shared context");
    failures +=
        check(request.tool_identities.at("mcp__clock__now").name == "now" &&
                  request.tool_identities.at("mcp__clock__now").wire_namespace == "mcp__clock",
              "Engine identity has an explicit reversible wire mapping");

    GenerationOutcome outcome;
    outcome.finish_reason = ninferno::FinishReason::StopToken;
    outcome.tool_calls.push_back(ninferno::GeneratedToolCall{
        .name = "mcp__clock__now", .arguments_json = R"({"timezone":"UTC"})"});
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_namespace", 1, request, {}, outcome);
    const Json& output = built.body.at("output").at(0);
    failures += check(output.at("name") == "now" && output.at("namespace") == "mcp__clock" &&
                          built.output_history[0].tool_calls[0].name == "mcp__clock__now",
                      "terminal response restores wire identity while stored history stays flat");

    OpenAIResponsesCreateRequest stream_request = request;
    stream_request.stream                       = true;
    OpenAIResponsesEventStream stream("resp_namespace_stream", 1, stream_request, {});
    (void)stream.start();
    const OpenAIResponsesStreamFinish streamed = stream.finish(outcome);
    bool saw_added                             = false;
    bool saw_done                              = false;
    bool saw_item_done                         = false;
    for (const std::string& wire : streamed.events_before_terminal) {
        const Json event = parse_event(wire);
        if (event.at("type") == "response.output_item.added" &&
            event.at("item").at("type") == "function_call") {
            saw_added = event.at("item").at("name") == "now" &&
                        event.at("item").at("namespace") == "mcp__clock";
        } else if (event.at("type") == "response.function_call_arguments.done") {
            saw_done = event.at("name") == "now" && event.at("namespace") == "mcp__clock";
        } else if (event.at("type") == "response.output_item.done" &&
                   event.at("item").at("type") == "function_call") {
            saw_item_done = event.at("item").at("name") == "now" &&
                            event.at("item").at("namespace") == "mcp__clock";
        }
    }
    failures += check(saw_added && saw_done && saw_item_done,
                      "every named SSE function-call event restores the namespace identity");

    const Json history = {
        {"model", "m"},
        {"input", Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "time"}},
                               Json{{"type", "function_call"},
                                    {"call_id", "call_clock"},
                                    {"namespace", "mcp__clock"},
                                    {"name", "now"},
                                    {"arguments", "{}"}},
                               Json{{"type", "function_call_output"},
                                    {"call_id", "call_clock"},
                                    {"namespace", "mcp__clock"},
                                    {"name", "now"},
                                    {"output", "12:00"}}})}};
    const OpenAIResponsesCreateRequest replay =
        parse_openai_responses_create_request(history, limits());
    OpenAIResponsesStore store(8, 1ULL << 20);
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(replay.prompt, store, "resp_replay", true);
    failures += check(resolved.generation.messages[1].tool_calls[0].name == "mcp__clock__now" &&
                          resolved.generation.messages[2].tool_result_name == "mcp__clock__now" &&
                          replay.prompt.input_items[1].at("namespace") == "mcp__clock" &&
                          replay.prompt.input_items[2].at("namespace") == "mcp__clock",
                      "stateless namespaced call history validates and preserves wire identity");

    Json mismatch                = history;
    mismatch["input"][2]["name"] = "later";
    const OpenAIResponsesCreateRequest mismatched =
        parse_openai_responses_create_request(mismatch, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(mismatched.prompt, store,
                                                                "resp_mismatch", true);
                      }) == "invalid_tool_history",
                      "tool output identity must agree with its call_id");

    (void)store.put(stored_parent(append_openai_response_context(
        {}, {text_turn(ninferno::ChatRole::User, "time"),
             call_turn({{"call_stored_clock", "mcp__clock__now"}})})));
    const OpenAIResponsesCreateRequest stored_replay = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"previous_response_id", "resp_parent"},
             {"input", Json::array({Json{{"type", "function_call_output"},
                                         {"call_id", "call_stored_clock"},
                                         {"namespace", "mcp__clock"},
                                         {"name", "now"},
                                         {"output", "12:00"}}})}},
        limits());
    const OpenAIResponsesResolvedPrompt stored_resolved =
        resolve_openai_responses_prompt(stored_replay.prompt, store, "resp_stored_replay", true);
    failures +=
        check(stored_resolved.generation.messages.back().tool_call_id == "call_stored_clock" &&
                  stored_resolved.generation.messages.back().tool_result_name == "mcp__clock__now",
              "namespaced tool result validates against previous_response_id history");

    Json collision           = body;
    collision["tool_choice"] = "auto";
    collision["tools"].push_back(Json{{"type", "function"}, {"name", "mcp__clock__now"}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(collision, limits());
                      }) == "duplicate_tool_name",
                      "plain and namespaced Engine identities cannot collide");

    Json nested_custom                 = body;
    nested_custom["tool_choice"]       = "auto";
    nested_custom["tools"][0]["tools"] = Json::array({Json{{"type", "custom"}, {"name", "raw"}}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(nested_custom, limits());
                      }) == "tool_type_not_supported",
                      "namespace custom tools remain explicitly unsupported");

    Json oversized           = body;
    oversized["tool_choice"] = "auto";
    oversized["tools"] =
        Json::array({Json{{"type", "namespace"},
                          {"name", std::string(kMaximumToolNameLength, 'n')},
                          {"tools", Json::array({Json{{"type", "function"}, {"name", "tool"}}})}}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(oversized, limits());
                      }) == "invalid_tool_name",
                      "flattened identities must fit the Engine tool-name contract");
    return failures;
}

// Codex's multi-agent, tool search and compaction Items.
int test_codex_items() {
    const Json user = Json{{"type", "message"}, {"role", "user"}, {"content", "go"}};
    const Json found =
        Json{{"type", "function"}, {"name", "eta"}, {"defer_loading", true}, {"description", "x"}};
    const Json search = Json{{"type", "tool_search"},
                             {"execution", "client"},
                             {"description", "find tools"},
                             {"parameters", Json{{"type", "object"}}}};
    Json body{{"model", "m"}, {"tools", Json::array({search, found})}};
    const auto parse = [&](Json input) {
        body["input"] = std::move(input);
        return parse_openai_responses_create_request(body, limits());
    };
    const auto names = [](const OpenAIResponsesCreateRequest& request) {
        std::string out;
        for (const ToolDefinition& tool : request.prompt.generation.tools) {
            out += tool.name + " ";
        }
        return out;
    };
    const auto text_of = [](const ChatTurn& turn) { return turn.content.at(0).text; };

    const OpenAIResponsesCreateRequest first = parse(Json::array({user}));
    int failures =
        check(names(first) == "tool_search " && first.prompt.generation.notes.size() == 1,
              "a deferred tool was offered, or the client's tool search was not");
    GenerationOutcome outcome;
    outcome.finish_reason = ninferno::FinishReason::StopToken;
    outcome.tool_calls.push_back({.name = "tool_search", .arguments_json = R"({"query":"eta"})"});
    const Json made = make_openai_response_object("r", 1, first, {}, outcome).output_items.at(0);
    failures += check(made.at("type") == "tool_search_call" && made.at("execution") == "client" &&
                          made.at("arguments") == Json{{"query", "eta"}} && !made.contains("name"),
                      "a tool search call was answered as " + made.dump());
    OpenAIResponsesEventStream searching("r", 1, first, {});
    (void)searching.start();
    std::string events;
    for (const std::string& wire : searching.finish(outcome).events_before_terminal) {
        events += parse_event(wire).at("type").get<std::string>() + " ";
    }
    failures += check(events == "response.output_item.added response.output_item.done ",
                      "a tool search call streamed " + events);

    // The call comes back with what the client found, which is offered from then on.
    const Json result =
        Json{{"type", "tool_search_output"},
             {"execution", "client"},
             {"call_id", made.at("call_id")},
             {"status", "completed"},
             {"tools", Json::array({found, Json{{"type", "namespace"},
                                                {"name", "web"},
                                                {"tools", Json::array({found})}}})}};
    const auto loaded = parse(Json::array({user, made, result}));
    failures +=
        check(names(loaded) == "tool_search eta web__eta " &&
                  loaded.prompt.generation.notes.empty() && loaded.prompt.input_turns.size() == 3 &&
                  loaded.prompt.input_turns[1].tool_calls.at(0).name == "tool_search" &&
                  text_of(loaded.prompt.input_turns[2]) == "Tools available: eta, web__eta",
              "a tool_search_output did not load its tools: " + names(loaded));

    // Messages between agents, and a hosted service's agent actions.
    const auto agents = parse(Json::array(
        {Json{{"type", "agent_message"},
              {"author", "/root"},
              {"recipient", "/root/a"},
              {"content",
               Json::array({Json{{"type", "input_text"}, {"text", "Payload:\n"}},
                            Json{{"type", "encrypted_content"}, {"encrypted_content", "do it"}}})}},
         Json{{"type", "multi_agent_call"},
              {"call_id", "c"},
              {"action", "spawn_agent"},
              {"arguments", "{\"task_name\":\"b\"}"}},
         Json{{"type", "multi_agent_call_output"},
              {"call_id", "c"},
              {"action", "spawn_agent"},
              {"output", Json::array({Json{{"type", "output_text"}, {"text", "started"}}})}}}));
    const auto& turns = agents.prompt.input_turns;
    failures +=
        check(turns.size() == 3 && turns[0].role == ninferno::ChatRole::User &&
                  text_of(turns[0]) == "Payload:\ndo it" &&
                  turns[1].tool_calls.at(0).name == "spawn_agent" &&
                  turns[2].role == ninferno::ChatRole::Tool && text_of(turns[2]) == "started",
              "multi-agent Items were not read");

    // A compaction_trigger asks for a summary, which comes back as a compaction Item and stands for
    // the conversation in the next request.
    body["tool_choice"] = "required";
    const auto compact  = parse(Json::array({user, Json{{"type", "compaction_trigger"}}}));
    body.erase("tool_choice");
    failures +=
        check(compact.prompt.compaction && compact.prompt.input_turns.size() == 2 &&
                  compact.prompt.input_turns[1].role == ninferno::ChatRole::User &&
                  !compact.prompt.generation.uses_tools() &&
                  !compact.prompt.generation.output_constraint && names(compact) == "tool_search ",
              "a compaction_trigger did not ask for a summary in text");
    outcome               = sample_outcome();
    const auto summarized = make_openai_response_object("r", 1, compact, {}, outcome).output_items;
    const Json item       = summarized.back();
    failures += check(item.at("type") == "compaction" && item.at("encrypted_content").is_string(),
                      "a summary was not returned as a compaction Item");
    OpenAIResponsesEventStream compacting("r", 1, compact, {});
    (void)compacting.start();
    const auto streamed = compacting.finish(outcome);
    failures += check(parse_event(streamed.events_before_terminal.back()).at("item") ==
                              streamed.response.output_items.back() &&
                          streamed.response.output_items.back().at("type") == "compaction",
                      "the compaction Item was not streamed");
    outcome.finish_reason = ninferno::FinishReason::OutputLimit;
    failures += check(
        make_openai_response_object("r", 1, compact, {}, outcome).output_items.back().at("type") !=
            "compaction",
        "a summary the output limit cut was returned as whole");
    const auto resumed = parse(
        Json::array({item, Json{{"type", "compaction"}, {"encrypted_content", "gAAAA"}}, user}));
    failures += check(resumed.prompt.input_turns.size() == 2 &&
                          text_of(resumed.prompt.input_turns[0]).ends_with("\n\nanswer"),
                      "a compaction Item did not carry its summary");
    failures += check(api_error([&] {
                          (void)parse(Json::array({Json{{"type", "compaction_trigger"}}, user}));
                      }).status == 400,
                      "a compaction_trigger inside the input was accepted");
    return failures;
}

int test_explicit_rejections() {
    const Json base = {{"model", "m"}, {"input", "hello"}};
    int failures    = 0;

    Json value     = base;
    value["tools"] = Json::array({Json{{"type", "function"}, {"name", "f"}, {"strict", true}}});
    failures += check(parse_openai_responses_create_request(value, limits())
                          .prompt.generation.output_constraint->tools.at(0)
                          .strict,
                      "strict function schema is enforced by a tool-call constraint");

    value         = base;
    value["text"] = Json{{"format", Json{{"type", "xml"}}}};
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "response_format_not_supported",
                      "unsupported text.format is rejected explicitly");
    value         = base;
    value["text"] = Json{{"format", Json{{"type", "json_schema"},
                                         {"name", "reply"},
                                         {"strict", true},
                                         {"schema", Json{{"type", "object"}}}}}};
    {
        const auto parsed = parse_openai_responses_create_request(value, limits());
        failures += check(parsed.prompt.generation.output_constraint &&
                              parsed.prompt.generation.output_constraint->kind ==
                                  ninferno::OutputConstraintKind::JsonSchema &&
                              parsed.text_format.value("name", "") == "reply",
                          "text.format json_schema is enforced and echoed");
    }
    value["text"] = Json{{"format", Json{{"type", "json_object"}}}};
    failures += check(parse_openai_responses_create_request(value, limits())
                              .prompt.generation.output_constraint->kind ==
                          ninferno::OutputConstraintKind::JsonObject,
                      "text.format json_object is enforced");

    value               = base;
    value["background"] = true;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "background_not_supported",
                      "background execution is rejected explicitly");

    value                 = base;
    value["conversation"] = "conv_1";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "conversations_not_supported",
                      "unavailable platform state is rejected explicitly");

    value               = base;
    value["truncation"] = "auto";
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "truncation_not_supported",
                      "lossy server truncation is rejected explicitly");

    value                  = base;
    value["made_up_field"] = 1;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(value, limits());
                      }) == "unknown_parameter",
                      "unknown request parameter is rejected");

    for (const Json invalid : {Json("trace"), Json::array(), Json(7)}) {
        value                    = base;
        value["client_metadata"] = invalid;
        failures += check(api_code([&] {
                              (void)parse_openai_responses_create_request(value, limits());
                          }) == "invalid_type",
                          "client_metadata rejects malformed top-level shapes");
    }
    return failures;
}

int test_previous_response_call_graph() {
    OpenAIResponsesStore store(16, 1ULL << 20);
    const OpenAIResponseContext context =
        append_openai_response_context({}, {text_turn(ninferno::ChatRole::User, "run both"),
                                            call_turn({{"call_a", "alpha"}, {"call_b", "beta"}})});
    (void)store.put(stored_parent(context));

    const Json reordered_body = {
        {"model", "m"},
        {"previous_response_id", "resp_parent"},
        {"input",
         Json::array(
             {Json{{"type", "function_call_output"}, {"call_id", "call_b"}, {"output", "B"}},
              Json{{"type", "function_call_output"}, {"call_id", "call_a"}, {"output", "A"}}})}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(reordered_body, limits());
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request.prompt, store, "resp_child", true);
    int failures = 0;
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[2].tool_call_id == "call_a" &&
                          resolved.generation.messages[3].tool_call_id == "call_b",
                      "complete tool results are normalized to declaration order");
    failures += check(resolved.session_key == "responses-session" &&
                          resolved.generation.preserve_thinking == true &&
                          !resolved.preserve_thinking_semantic_change,
                      "parent continuation inherits session and prompt semantics");

    const OpenAIResponsesResolvedPrompt disposable =
        resolve_openai_responses_prompt(request.prompt, store, "resp_disposable", false);
    failures +=
        check(disposable.session_key == "responses-session" &&
                  disposable.cache_hints.retention == ninferno::CacheRetentionHint::Disposable &&
                  !disposable.cache_hints.update_session_index,
              "store=false consumes parent session without advancing it");

    Json partial     = reordered_body;
    partial["input"] = Json::array(
        {Json{{"type", "function_call_output"}, {"call_id", "call_b"}, {"output", "B"}}});
    const OpenAIResponsesCreateRequest invalid =
        parse_openai_responses_create_request(partial, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(invalid.prompt, store,
                                                                "resp_invalid", true);
                      }) == "invalid_tool_history",
                      "non-prefix partial tool results are rejected");

    Json unknown     = reordered_body;
    unknown["input"] = Json::array(
        {Json{{"type", "function_call_output"}, {"call_id", "call_unknown"}, {"output", "x"}}});
    const OpenAIResponsesCreateRequest unknown_request =
        parse_openai_responses_create_request(unknown, limits());
    failures += check(api_code([&] {
                          (void)resolve_openai_responses_prompt(unknown_request.prompt, store,
                                                                "resp_unknown", true);
                      }) == "invalid_tool_history",
                      "unknown tool result call_id is rejected");

    OpenAIResponsesCreateRequest missing_parent = request;
    missing_parent.prompt.previous_response_id  = "resp_missing";
    const ApiError missing                      = api_error([&] {
        (void)resolve_openai_responses_prompt(missing_parent.prompt, store, "resp_new", true);
    });
    failures += check(missing.status == 400 && missing.code == "previous_response_not_found" &&
                          missing.type == "invalid_request_error" &&
                          missing.param == "previous_response_id",
                      "a missing parent response is the 400 clients retry on");
    return failures;
}

int test_response_object() {
    const OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "hello"},
             {"include", Json::array({"reasoning.encrypted_content"})},
             {"reasoning", Json{{"effort", "low"}, {"summary", "concise"}}},
             {"store", false}},
        limits());
    OpenAIResponsesRuntimeValues runtime;
    runtime.temperature = 0.6F;
    runtime.top_p       = 0.95F;
    const BuiltOpenAIResponse built =
        make_openai_response_object("resp_test", 123, request, runtime, sample_outcome());
    const Json& response = built.body;
    int failures         = 0;
    const Json summary =
        Json::array({Json{{"type", "summary_text"}, {"text", kReasoningSummaryPlaceholder}}});
    failures += check(response.at("object") == "response" && response.at("status") == "completed" &&
                          response.at("completed_at").is_number_integer(),
                      "completed response has a completion timestamp");
    failures +=
        check(response.at("reasoning").at("summary") == "concise" &&
                  same_json(response.at("output")[0].at("summary"), summary) &&
                  response.at("output")[0].at("content")[0].at("text") == "thought" &&
                  response.at("output")[0].at("encrypted_content") == "thought",
              "reasoning placeholders preserve raw reasoning in both replays");
    failures += check(response.at("max_output_tokens").is_null(),
                      "omitted output budget remains null in the response");
    failures += check(response.at("output").size() == 2 &&
                          response.at("output")[0].at("type") == "reasoning" &&
                          response.at("output")[1].at("type") == "message",
                      "reasoning and message are emitted as typed output Items");
    failures += check(
        response.at("usage").at("input_tokens_details").at("cached_tokens") == 4 &&
            response.at("usage").at("output_tokens") == 7 &&
            response.at("usage").at("output_tokens_details").at("reasoning_tokens") == 3 &&
            response.at("usage").at("total_tokens") == 18 && built.output_history.size() == 1 &&
            built.output_history[0].reasoning_content == "thought",
        "summary placeholder does not enter usage or persisted reasoning history");

    const OpenAIResponsesCreateRequest omitted_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"store", false}}, limits());
    const BuiltOpenAIResponse omitted_summary = make_openai_response_object(
        "resp_omitted_summary", 123, omitted_request, runtime, sample_outcome());
    failures += check(omitted_summary.body.at("reasoning").at("summary").is_null() &&
                          omitted_summary.body.at("output")[0].at("summary").empty() &&
                          !omitted_summary.body.at("output")[0].contains("encrypted_content"),
                      "omitted reasoning output options retain the default Item shape");
    failures += check(!omitted_summary.body.at("usage").contains("ninferno"),
                      "usage carries no extension without a speculation config");
    GenerationOutcome speculated             = sample_outcome();
    speculated.metrics.speculative_config    = "mtp:3";
    speculated.metrics.speculative_selection = "explicit";
    speculated.metrics.speculative_reason    = "--spec";
    speculated.metrics.speculative_fallback  = "step_down";
    const Json extension =
        make_openai_response_object("resp_spec", 123, omitted_request, runtime, speculated)
            .body.at("usage")
            .at("ninferno")
            .at("speculation");
    failures +=
        check(extension.at("config") == "mtp:3" && extension.at("selection") == "explicit" &&
                  extension.at("reason") == "--spec" && extension.at("fallback") == "step_down" &&
                  !extension.contains("note"),
              "usage.ninferno.speculation carries the speculation fallback");

    GenerationOutcome answer_only = sample_outcome();
    answer_only.reasoning.clear();
    answer_only.reasoning_tokens = 0;
    const BuiltOpenAIResponse without_reasoning =
        make_openai_response_object("resp_answer_only", 123, request, runtime, answer_only);
    failures += check(without_reasoning.body.at("reasoning").at("summary") == "concise" &&
                          without_reasoning.body.at("output").size() == 1 &&
                          without_reasoning.body.at("output")[0].at("type") == "message",
                      "requested summary does not invent a reasoning Item");

    GenerationOutcome incomplete = sample_outcome();
    incomplete.text.clear();
    incomplete.finish_reason = ninferno::FinishReason::OutputLimit;
    const BuiltOpenAIResponse limited =
        make_openai_response_object("resp_limit", 123, request, runtime, incomplete);
    failures += check(limited.body.at("status") == "incomplete" &&
                          limited.body.at("completed_at").is_null() &&
                          limited.body.at("output").size() == 1 &&
                          limited.body.at("output")[0].at("type") == "reasoning" &&
                          limited.body.at("output")[0].at("encrypted_content") == "thought",
                      "reasoning-only incomplete output does not invent an empty message");

    GenerationOutcome tools = sample_outcome();
    tools.text.clear();
    tools.reasoning.clear();
    tools.tool_calls.push_back(
        ninferno::GeneratedToolCall{.name = "weather", .arguments_json = R"({"city":"Paris"})"});
    const BuiltOpenAIResponse tool_response =
        make_openai_response_object("resp_tool", 123, request, runtime, tools);
    const Json& item = tool_response.body.at("output").at(0);
    failures += check(item.at("type") == "function_call" &&
                          item.at("call_id").get<std::string>().starts_with("call_") &&
                          tool_response.output_history[0].tool_calls[0].id ==
                              item.at("call_id").get<std::string>(),
                      "wire and continuation history share one stable function call_id");
    return failures;
}

int test_sse_sequence_and_failures() {
    OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(Json{{"model", "m"},
                                                   {"input", "hello"},
                                                   {"include", Json::array(
                                                                   {"reasoning.encrypted_content"})},
                                                   {"reasoning", Json{{"summary", "detailed"}}},
                                                   {"stream", true}},
                                              limits());
    OpenAIResponsesEventStream encoder("resp_stream", 123, request, {});
    std::vector<std::string> wire = encoder.start();
    std::vector<std::string> next = encoder.reasoning_delta("thought");
    wire.insert(wire.end(), next.begin(), next.end());
    next = encoder.content_delta("ans");
    wire.insert(wire.end(), next.begin(), next.end());
    OpenAIResponsesStreamFinish finish = encoder.finish(sample_outcome());
    wire.insert(wire.end(), finish.events_before_terminal.begin(),
                finish.events_before_terminal.end());
    wire.push_back(encoder.terminal(finish.response));

    int failures                    = 0;
    std::uint64_t expected_sequence = 0;
    std::string text_deltas;
    std::string summary_deltas;
    std::string reasoning_id;
    std::vector<std::string> event_types;
    const Json summary =
        Json::array({Json{{"type", "summary_text"}, {"text", kReasoningSummaryPlaceholder}}});
    for (const std::string& event : wire) {
        failures += check(event.find("[DONE]") == std::string::npos,
                          "Responses stream does not use Chat [DONE]");
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        event_types.push_back(type);
        failures += check(payload.at("sequence_number") == expected_sequence++,
                          "SSE sequence numbers are contiguous");
        if (type == "response.output_item.added" && payload.at("item").at("type") == "reasoning") {
            reasoning_id = payload.at("item").at("id").get<std::string>();
            failures += check(payload.at("output_index") == 0 &&
                                  same_json(payload.at("item").at("summary"), summary) &&
                                  !payload.at("item").contains("encrypted_content"),
                              "reasoning output_item.added defers raw encrypted content");
        } else if (type == "response.output_item.done" &&
                   payload.at("item").at("type") == "reasoning") {
            failures += check(payload.at("output_index") == 0 &&
                                  payload.at("item").at("id") == reasoning_id &&
                                  same_json(payload.at("item").at("summary"), summary) &&
                                  payload.at("item").at("encrypted_content") == "thought",
                              "reasoning output_item.done carries the complete raw mirror");
        } else if (type.starts_with("response.reasoning_summary_")) {
            failures +=
                check(payload.at("item_id") == reasoning_id && payload.at("output_index") == 0 &&
                          payload.at("summary_index") == 0,
                      "reasoning summary events retain stable Item indices");
            if (type == "response.reasoning_summary_part.added") {
                failures +=
                    check(same_json(payload.at("part"), Json{{"type", "summary_text"}, {"text", ""}}),
                          "reasoning summary part starts empty");
            } else if (type == "response.reasoning_summary_text.delta") {
                summary_deltas += payload.at("delta").get<std::string>();
            } else if (type == "response.reasoning_summary_text.done") {
                failures += check(payload.at("text") == kReasoningSummaryPlaceholder,
                                  "reasoning summary text done carries the placeholder");
            } else if (type == "response.reasoning_summary_part.done") {
                failures += check(same_json(payload.at("part"), summary.at(0)),
                                  "reasoning summary part done carries the placeholder");
            }
        }
        if (type == "response.output_text.delta") {
            text_deltas += payload.at("delta").get<std::string>();
        }
    }
    const std::vector<std::string> expected_types = {"response.created",
                                                     "response.in_progress",
                                                     "response.output_item.added",
                                                     "response.reasoning_summary_part.added",
                                                     "response.reasoning_summary_text.delta",
                                                     "response.reasoning_summary_text.done",
                                                     "response.reasoning_summary_part.done",
                                                     "response.content_part.added",
                                                     "response.reasoning_text.delta",
                                                     "response.reasoning_text.done",
                                                     "response.content_part.done",
                                                     "response.output_item.done",
                                                     "response.output_item.added",
                                                     "response.content_part.added",
                                                     "response.output_text.delta",
                                                     "response.output_text.delta",
                                                     "response.output_text.done",
                                                     "response.content_part.done",
                                                     "response.output_item.done",
                                                     "response.completed"};
    failures +=
        check(event_types == expected_types && summary_deltas == kReasoningSummaryPlaceholder,
              "SSE emits the complete reasoning summary lifecycle in order");
    failures += check(
        parse_event(wire.front()).at("type") == "response.created" &&
            parse_event(wire.back()).at("type") == "response.completed" &&
            parse_event(wire.back()).at("response").at("reasoning").at("summary") == "detailed" &&
            same_json(parse_event(wire.back()).at("response").at("output")[0].at("summary"), summary) &&
            parse_event(wire.back())
                    .at("response")
                    .at("output")[0]
                    .at("encrypted_content") == "thought" &&
            text_deltas == "answer",
        "SSE starts, reconstructs output, and terminates canonically");

    OpenAIResponsesCreateRequest no_summary_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream no_summary_stream("resp_no_summary", 123, no_summary_request, {});
    std::vector<std::string> no_summary_wire = no_summary_stream.start();
    next                                     = no_summary_stream.reasoning_delta("thought");
    no_summary_wire.insert(no_summary_wire.end(), next.begin(), next.end());
    OpenAIResponsesStreamFinish no_summary_finish = no_summary_stream.finish(sample_outcome());
    no_summary_wire.insert(no_summary_wire.end(), no_summary_finish.events_before_terminal.begin(),
                           no_summary_finish.events_before_terminal.end());
    bool saw_summary_event = false;
    bool saw_empty_summary = false;
    bool saw_encrypted_content = false;
    for (const std::string& event : no_summary_wire) {
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        saw_summary_event = saw_summary_event || type.starts_with("response.reasoning_summary_");
        if ((type == "response.output_item.added" || type == "response.output_item.done") &&
            payload.at("item").at("type") == "reasoning") {
            saw_empty_summary = payload.at("item").at("summary").empty();
            saw_encrypted_content =
                saw_encrypted_content || payload.at("item").contains("encrypted_content");
        }
    }
    failures += check(!saw_summary_event && saw_empty_summary && !saw_encrypted_content,
                      "omitted reasoning options emit neither summary nor encrypted placeholders");

    OpenAIResponsesEventStream failed("resp_failed", 123, std::move(request), {});
    (void)failed.start();
    const Json failure = parse_event(failed.failed(
        ApiError{.status = 500, .type = "server_error", .message = "stopped", .code = "stopped"}));
    failures += check(failure.at("type") == "response.failed" &&
                          failure.at("response").at("status") == "failed" &&
                          failure.at("response").at("completed_at").is_null(),
                      "runtime failure uses response.failed with no completion timestamp");

    OpenAIResponsesCreateRequest cancelled_request = parse_openai_responses_create_request(
        Json{{"model", "m"}, {"input", "hello"}, {"stream", true}}, limits());
    OpenAIResponsesEventStream cancelled("resp_cancelled", 123, cancelled_request, {});
    (void)cancelled.start();
    GenerationOutcome cancelled_outcome;
    cancelled_outcome.finish_reason                    = ninferno::FinishReason::Cancelled;
    const OpenAIResponsesStreamFinish cancelled_finish = cancelled.finish(cancelled_outcome);
    const Json cancelled_terminal = parse_event(cancelled.terminal(cancelled_finish.response));
    failures += check(cancelled_terminal.at("type") == "response.failed" &&
                          cancelled_terminal.at("response").at("status") == "cancelled",
                      "cancelled generation uses the protocol terminal failure event");
    return failures;
}

int test_input_tokens_uses_shared_state_path() {
    OpenAIResponsesStore store(8, 1ULL << 20);
    (void)store.put(stored_parent(
        append_openai_response_context({}, {text_turn(ninferno::ChatRole::User, "parent"),
                                            text_turn(ninferno::ChatRole::Assistant, "answer")})));

    const OpenAIResponsesPromptRequest request = parse_openai_responses_input_tokens_request(
        Json{{"model", "m"},
             {"previous_response_id", "resp_parent"},
             {"instructions", "count this"},
             {"input", "next"},
             {"tools",
              Json::array(
                  {Json{{"type", "namespace"},
                        {"name", "mcp__clock"},
                        {"tools", Json::array({Json{{"type", "function"}, {"name", "now"}}})}}})}},
        limits());
    const OpenAIResponsesResolvedPrompt resolved =
        resolve_openai_responses_prompt(request, store, std::nullopt, false);
    int failures = 0;
    failures += check(resolved.generation.messages.size() == 4 &&
                          resolved.generation.messages[0].role == ninferno::ChatRole::Developer &&
                          resolved.generation.messages.back().content[0].text == "next",
                      "input token counting resolves instructions, parent, and current input");
    failures += check(resolved.generation.tools.size() == 1 &&
                          resolved.generation.tools[0].name == "mcp__clock__now",
                      "input token counting uses the namespace tool translation path");
    failures += check(nlohmann::json::parse(make_openai_response_input_tokens_body(9)) ==
                          nlohmann::json{{"object", "response.input_tokens"}, {"input_tokens", 9}},
                      "input token count response shape");
    return failures;
}

// Codex can declare its tools in additional_tools input Items instead of the request's tools, and
// appends another Item when they change: its definitions replace earlier ones where they stand,
// a namespace keeps its first description, and the Items make no message.
int test_additional_tools_items() {
    const Json clock_namespace = {
        {"type", "namespace"},
        {"name", "mcp__clock"},
        {"description", "Clock service"},
        {"tools", Json::array({Json{{"type", "function"}, {"name", "now"}}})}};
    const Json update = {{"type", "namespace"},
                         {"name", "mcp__clock"},
                         {"description", "This is an incremental namespace update."},
                         {"tools", Json::array({Json{{"type", "function"}, {"name", "later"}}})}};
    const Json body   = {
        {"model", "m"},
        {"input", Json::array({Json{{"type", "additional_tools"},
                                      {"role", "developer"},
                                      {"tools", Json::array({Json{{"type", "function"},
                                                                  {"name", "weather"},
                                                                  {"description", "Get weather"}},
                                                             clock_namespace})}},
                                 Json{{"type", "message"}, {"role", "user"}, {"content", "time"}},
                                 Json{{"type", "additional_tools"},
                                      {"role", "developer"},
                                      {"tools", Json::array({Json{{"type", "function"},
                                                                  {"name", "weather"},
                                                                  {"description", "Get weather v2"}},
                                                             update})}}})}};
    const OpenAIResponsesCreateRequest request =
        parse_openai_responses_create_request(body, limits());
    const auto& tools = request.prompt.generation.tools;
    int failures      = 0;
    failures +=
        check(tools.size() == 3 && tools[0].name == "weather" &&
                  tools[0].description == "Get weather v2" && tools[1].name == "mcp__clock__now" &&
                  tools[2].name == "mcp__clock__later" &&
                  tools[2].description.starts_with("Clock service"),
              "additional_tools Items did not join, replace and keep namespace context");
    failures += check(request.tools.size() == 2 && request.tools[0].at("name") == "weather" &&
                          request.tools[0].at("description") == "Get weather v2" &&
                          request.tools[1].at("tools").size() == 2 &&
                          request.tools[1].at("description") == "Clock service",
                      "the wire tool echo does not hold the latest definitions in place");
    failures += check(request.prompt.input_items.size() == 3 &&
                          request.prompt.input_items[0].at("type") == "additional_tools" &&
                          request.prompt.input_turns.size() == 1,
                      "additional_tools Items were not kept as Items without a message");

    Json repeated     = body;
    repeated["tools"] = Json::array({Json{{"type", "function"}, {"name", "same"}},
                                     Json{{"type", "function"}, {"name", "same"}}});
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(repeated, limits());
                      }) == "duplicate_tool_name",
                      "a tool repeated within the request's own tools was accepted");
    Json missing = body;
    missing["input"][0].erase("tools");
    failures += check(api_error([&] {
                          (void)parse_openai_responses_create_request(missing, limits());
                      }).status == 400,
                      "an additional_tools Item without a tools array was accepted");
    return failures;
}

} // namespace

int test_input_item_limit() {
    int failures = 0;
    const Json input =
        Json::array({Json{{"type", "message"}, {"role", "user"}, {"content", "a"}},
                     Json{{"type", "message"}, {"role", "assistant"}, {"content", "b"}},
                     Json{{"type", "message"}, {"role", "user"}, {"content", "c"}}});
    const Json body      = Json{{"model", "qwen"}, {"input", input}};
    RequestLimits narrow = limits();
    narrow.max_messages  = 2;
    const ApiError error =
        api_error([&] { (void)parse_openai_responses_create_request(body, narrow); });
    failures +=
        check(error.status == 400 && error.code == "too_many_messages" && error.param == "input",
              "Responses input over the message limit is a 400");
    failures += check(api_code([&] {
                          (void)parse_openai_responses_input_tokens_request(body, narrow);
                      }) == "too_many_messages",
                      "input_tokens over the message limit is a 400");
    narrow.max_messages = 3;
    failures +=
        check(api_code([&] { (void)parse_openai_responses_create_request(body, narrow); }).empty(),
              "Responses input at the message limit is accepted");

    // #527: a replayed call's arguments are kept as text and parsed again by the chat template, so
    // `[0,0,...` as arguments is measured at the request, not built there.
    std::string many = "[";
    for (int i = 0; i < 50; ++i) { many += i == 0 ? "0" : ",0"; }
    many += "]";
    const Json call_body       = Json{{"model", "qwen"},
                                      {"input", Json::array({Json{{"type", "function_call"},
                                                                  {"call_id", "call_1"},
                                                                  {"name", "f"},
                                                                  {"arguments", many}}})}};
    RequestLimits few_values   = limits();
    few_values.max_json_values = 40;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(call_body, few_values);
                      }) == "request_json_too_large",
                      "function_call arguments over the value limit are accepted");
    few_values.max_json_values = 60;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(call_body, few_values);
                      }).empty(),
                      "function_call arguments within the value limit are refused");
    // Each call is under the limit, all of them are over it: the template parses them together.
    Json calls = Json::array();
    for (int i = 0; i < 3; ++i) {
        calls.push_back(Json{{"type", "function_call"},
                             {"call_id", "call_" + std::to_string(i)},
                             {"name", "f"},
                             {"arguments", many}});
    }
    const Json three_calls     = Json{{"model", "qwen"}, {"input", calls}};
    few_values.max_json_values = 120;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(three_calls, few_values);
                      }) == "request_json_too_large",
                      "three calls of 51 values are accepted under a budget of 120");
    few_values.max_json_values = 160;
    failures += check(api_code([&] {
                          (void)parse_openai_responses_create_request(three_calls, few_values);
                      }).empty(),
                      "three calls of 51 values are refused under a budget of 160");
    return failures;
}

// #295: output_text's log probabilities are every entry after the reasoning, the same at the done
// events and in the terminal response; the deltas carry none.
int test_stream_logprobs() {
    OpenAIResponsesCreateRequest request = parse_openai_responses_create_request(
        Json{{"model", "m"},
             {"input", "hello"},
             {"include", Json::array({"message.output_text.logprobs"})},
             {"stream", true}},
        limits());
    const auto entry = [](const char* bytes, float logprob) {
        return ServedLogprob{.bytes = bytes, .logprob = logprob};
    };
    OpenAIResponsesEventStream encoder("resp_logprobs", 123, request, {});
    std::vector<std::string> wire = encoder.start();
    const auto add = [&wire](std::vector<std::string> next) {
        wire.insert(wire.end(), next.begin(), next.end());
    };
    add(encoder.content_delta("answer"));
    // An empty thought (Gemma 4 after a tool result): its two markers lead the output and no
    // reasoning token is counted for them; they are not the output_text's.
    GenerationOutcome outcome     = sample_outcome();
    outcome.reasoning_tokens      = 0;
    outcome.reasoning_span_tokens = 2;
    outcome.logprobs              = std::vector<ServedLogprob>{
        entry("<|channel>", -0.5F), entry("<channel|>", -0.5F), entry("ans", -0.25F),
        entry("wer", -0.125F), entry("<turn|>", -0.0625F)};
    OpenAIResponsesStreamFinish finish = encoder.finish(outcome);
    add(finish.events_before_terminal);
    wire.push_back(encoder.terminal(finish.response));

    int failures = 0;
    std::size_t deltas = 0, done = 0, part = 0, terminal = 0;
    for (const std::string& event : wire) {
        const Json payload     = parse_event(event);
        const std::string type = payload.at("type").get<std::string>();
        if (type == "response.output_text.delta") { deltas += payload.at("logprobs").size(); }
        if (type == "response.output_text.done") { done += payload.at("logprobs").size(); }
        if (type == "response.content_part.done" && payload.at("part").contains("logprobs")) {
            part = payload.at("part").at("logprobs").size();
        }
        if (type == "response.completed") {
            for (const Json& item : payload.at("response").at("output")) {
                if (item.at("type") == "message") {
                    terminal = item.at("content").at(0).at("logprobs").size();
                }
            }
        }
    }
    failures += check(deltas == 0 && done == 3,
                      "the deltas carry none, output_text.done every entry after the reasoning");
    failures += check(part == 3 && terminal == 3,
                      "the message's part holds every entry after the reasoning, streamed or not");
    return failures;
}

int main() {
    int failures = 0;
    failures += test_input_item_limit();
    failures += test_stream_logprobs();
    failures += test_basic_request_and_resolution();
    failures += test_budgets_and_nonsemantic_hints();
    failures += test_reasoning_encrypted_content_request();
    failures += test_reasoning_items_without_text();
    failures += test_typed_items_and_cache_markers();
    failures += test_instructions_shared_head();
    failures += test_automatic_boundary_on_input();
    failures += test_contiguous_assistant_items();
    failures += test_response_output_history_round_trip();
    failures += test_assistant_item_boundaries_and_errors();
    failures += test_empty_function_call_arguments();
    failures += test_tools_and_effective_subset();
    failures += test_custom_tools();
    failures += test_namespace_tools();
    failures += test_additional_tools_items();
    failures += test_codex_items();
    failures += test_explicit_rejections();
    failures += test_previous_response_call_graph();
    failures += test_response_object();
    failures += test_sse_sequence_and_failures();
    failures += test_input_tokens_uses_shared_state_path();
    if (failures == 0) { std::cout << "ok\n"; }
    return failures == 0 ? 0 : 1;
}
