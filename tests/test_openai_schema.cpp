#include "product/speculation/speculation.h"
#include "serve/generation_service.h"
#include "serve/openai_chat.h"
#include "serve/openai_common.h"
#include "serve/openai_responses.h"
#include "serve/translate.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using Json = ninferno::serve::RequestJson;
using namespace ninferno::serve;

int check(bool condition, const std::string& label) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << label << '\n';
    return 1;
}

template <typename Function>
ApiError api_error(Function&& function) {
    try {
        function();
    } catch (const ApiException& exception) { return exception.error(); }
    return ApiError{.status = 0, .message = "no exception"};
}

template <typename Function>
bool throws_logic(Function&& function) {
    try {
        function();
    } catch (const std::logic_error&) { return true; }
    return false;
}

RequestLimits limits() { return RequestLimits{.default_max_tokens = 512}; }

Json base_request() {
    return Json{{"model", "qwen"},
                {"messages", Json::array({Json{{"role", "user"}, {"content", "hello"}}})}};
}

OpenAIChatRequest parse(Json body) { return parse_chat_completion_request(body, limits()); }

ResolvedPromptSemantics semantics(const GenerationRequest& request) {
    ServeOptions server;
    return resolve_prompt_semantics(request, server);
}

ninferno::PromptInput prompt(const GenerationRequest& request) {
    return to_prompt_input(request, semantics(request), {});
}

ninferno::RequestOptions options(const GenerationRequest& request) {
    ServeOptions server;
    return to_request_options(request, server, semantics(request), true);
}

Json parse_sse(const std::string& event) {
    constexpr std::string_view prefix = "data: ";
    if (!event.starts_with(prefix) || !event.ends_with("\n\n")) {
        throw std::runtime_error("invalid SSE framing");
    }
    return Json::parse(event.substr(prefix.size(), event.size() - prefix.size() - 2));
}

// --remote-media at the protocol boundary: every media part of a parsed request reaches the
// acquirer through require_remote_media_allowed, as GenerationService acquires it. "passed" when
// the gate lets the part through (the acquirer is reached), else the ApiError's code (its status
// and message checked here too).
struct GatePassed {};

std::string media_gate(const GenerationRequest& request, const ServeOptions& server) {
    try {
        (void)to_prompt_input(request, resolve_prompt_semantics(request, server),
                              [&](const ContentPart& part) -> ninferno::OwnedMedia {
                                  require_remote_media_allowed(part, server);
                                  throw GatePassed{};
                              });
    } catch (const GatePassed&) { return "passed"; } catch (const ApiException& exception) {
        const ApiError& error = exception.error();
        const bool says_how   = error.status == 400 &&
                              error.message.find("data: URI") != std::string::npos &&
                              error.message.find("--remote-media on") != std::string::npos;
        return error.code + (says_how ? "" : " (without status 400 or the way out)");
    }
    return "no media acquired";
}

// The servers the gate is judged on: off; auto beyond loopback; auto on loopback; on beyond it.
struct GateServers {
    ServeOptions off, open_auto, local_auto, open_on;

    GateServers() {
        off.remote_media     = RemoteMedia::Off;
        open_auto.host       = "0.0.0.0";
        open_on.host         = "0.0.0.0";
        open_on.remote_media = RemoteMedia::On;
    }
};

// A URL part: refused with off and with auto beyond loopback, fetched with auto on loopback and
// with on. An inline part: accepted by every server.
int check_gate(const GenerationRequest& remote, const GenerationRequest& inline_part,
               const std::string& what) {
    const GateServers s;
    int failures = 0;
    failures += check(media_gate(remote, s.off) == "remote_media_disabled",
                      what + " URL with --remote-media off: " + media_gate(remote, s.off));
    failures += check(media_gate(remote, s.open_auto) == "remote_media_disabled",
                      what + " URL with auto beyond loopback: " + media_gate(remote, s.open_auto));
    failures += check(media_gate(remote, s.local_auto) == "passed" &&
                          media_gate(remote, s.open_on) == "passed",
                      what + " URL refused with auto on loopback or with on");
    for (const ServeOptions* server : {&s.off, &s.open_auto, &s.local_auto, &s.open_on}) {
        failures += check(media_gate(inline_part, *server) == "passed",
                          what + " inline data: refused: " + media_gate(inline_part, *server));
    }
    return failures;
}

int test_remote_media_gate() {
    int failures    = 0;
    const auto chat = [](Json part) {
        Json body                      = base_request();
        body["messages"][0]["content"] = Json::array({std::move(part)});
        return parse(body).generation;
    };
    failures += check_gate(chat(Json{{"type", "image_url"},
                                     {"image_url", Json{{"url", "https://example.test/a.png"}}}}),
                           chat(Json{{"type", "image_url"},
                                     {"image_url", Json{{"url", "data:image/png;base64,AA=="}}}}),
                           "Chat image");
    const GenerationRequest pdf = chat(Json{
        {"type", "file"},
        {"file", Json{{"file_data", "data:application/pdf;base64,JVBE"}, {"filename", "a.pdf"}}}});
    const GateServers servers;
    failures += check(media_gate(pdf, servers.off) == "passed" &&
                          media_gate(pdf, servers.open_auto) == "passed",
                      "a Chat inline PDF refused by --remote-media");
    const auto responses = [](Json part) {
        const Json body{
            {"model", "qwen"},
            {"input",
             Json::array({Json{{"role", "user"}, {"content", Json::array({std::move(part)})}}})}};
        // The served conversation is the input's turns (appended to any previous response's).
        const OpenAIResponsesCreateRequest parsed =
            parse_openai_responses_create_request(body, limits());
        GenerationRequest request = parsed.prompt.generation;
        request.messages          = parsed.prompt.input_turns;
        return request;
    };
    failures += check_gate(
        responses(Json{{"type", "input_image"}, {"image_url", "https://example.test/a.png"}}),
        responses(Json{{"type", "input_image"}, {"image_url", "data:image/png;base64,AA=="}}),
        "Responses image");
    failures += check_gate(
        responses(Json{{"type", "input_file"}, {"file_url", "https://example.test/a.pdf"}}),
        responses(Json{{"type", "input_file"}, {"file_data", "data:application/pdf;base64,JVBE"}}),
        "Responses PDF");
    return failures;
}

int test_request_envelope_and_sampling() {
    int failures                  = 0;
    Json body                     = base_request();
    body["stream"]                = true;
    body["stream_options"]        = Json{{"include_usage", true}, {"include_obfuscation", false}};
    body["max_completion_tokens"] = 48;
    body["max_tokens"]            = 9;
    body["temperature"]           = 0.7;
    body["top_p"]                 = 0.8;
    body["presence_penalty"]      = 0.3;
    body["frequency_penalty"]     = -0.2;
    body["seed"]                  = -1;
    body["top_k"]                 = 17;
    body["min_p"]                 = 0.05;
    body["timings_per_token"]     = true;
    body["return_progress"]       = true;

    const OpenAIChatRequest request = parse(body);
    failures += check(request.model == "qwen", "model remains in OpenAI envelope");
    failures += check(request.stream && request.include_usage, "stream metadata parsed");
    failures += check(request.timings_per_token && request.return_progress,
                      "llama.cpp response observations remain in the protocol envelope");
    failures += check(request.output_tokens_explicit && request.generation.max_tokens == 48,
                      "max_completion_tokens wins and explicitness stays in envelope");
    failures += check(!request.generation.sampling.seed,
                      "a negative seed is the server's own (llama.cpp's -1 = random)");
    failures +=
        check(request.generation.sampling.top_k == 17 && request.generation.sampling.min_p == 0.05,
              "compatible sampler extensions parsed");
    const ninferno::RequestOptions translated = options(request.generation);
    failures +=
        check(translated.execution.sampling.top_k == 17, "top_k reaches Engine request options");
    failures +=
        check(translated.execution.sampling.min_p && *translated.execution.sampling.min_p == 0.05F,
              "min_p reaches Engine request options");
    failures += check(translated.execution.sampling.seed.has_value(),
                      "a negative seed reaches the Engine as one the server drew (and logs)");

    const OpenAIChatRequest defaults = parse(base_request());
    failures +=
        check(!defaults.stream && !defaults.include_usage && !defaults.output_tokens_explicit &&
                  !defaults.timings_per_token && !defaults.return_progress &&
                  defaults.generation.max_tokens == limits().default_max_tokens,
              "protocol defaults remain outside GenerationRequest");

    Json malformed              = base_request();
    malformed["stream_options"] = true;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "stream_options",
                      "malformed stream_options rejected");
    malformed                      = base_request();
    malformed["timings_per_token"] = "yes";
    failures += check(api_error([&] { (void)parse(malformed); }).param == "timings_per_token",
                      "non-boolean timings_per_token rejected");
    malformed                    = base_request();
    malformed["return_progress"] = 1;
    failures += check(api_error([&] { (void)parse(malformed); }).param == "return_progress",
                      "non-boolean return_progress rejected");
    return failures;
}

int test_standard_field_policy() {
    int failures  = 0;
    auto rejected = [&](const char* key, Json value, const char* code) {
        Json body            = base_request();
        body[key]            = std::move(value);
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.param == key && error.code == code,
                          std::string(key) + " non-neutral value rejected");
    };

    rejected("n", 2, "n_not_supported");
    rejected("response_format", Json{{"type", "xml"}}, "response_format_not_supported");
    rejected("modalities", Json::array({"text", "audio"}), "modality_not_supported");
    rejected("web_search_options", Json::object(), "web_search_not_supported");
    rejected("moderation", Json::object(), "moderation_not_supported");
    rejected("verbosity", "high", "verbosity_not_supported");
    rejected("store", true, "store_not_supported");
    rejected("functions", Json::array({Json{{"name", "legacy"}}}), "legacy_tools_not_supported");

    {
        // logit_bias (#297): the model's token ids and offsets in [-100,100]; zeros are dropped.
        Json biased          = base_request();
        biased["logit_bias"] = Json{{"12", 5}, {"13", 0}, {"7", -100}};
        const auto& entries  = parse(biased).generation.sampling.logit_bias;
        failures += check(entries.size() == 2 && entries[0].token == 12 &&
                              entries[0].bias == 5.0F && entries[1].token == 7 &&
                              entries[1].bias == -100.0F,
                          "logit_bias entries were not passed to the sampler");
        for (const Json& bad : {Json{{"x", 1}}, Json{{"-1", 1}}, Json{{"12", 101}},
                                Json{{"12", "a"}}, Json{{"1.5", 1}}}) {
            biased["logit_bias"] = bad;
            failures += check(api_error([&] { (void)parse(biased); }).param == "logit_bias",
                              "an invalid logit_bias was accepted: " + bad.dump());
        }
    }
    {
        // logprobs/top_logprobs (#295): top_logprobs in [0,20], only with logprobs:true.
        Json asked              = base_request();
        asked["logprobs"]       = true;
        failures += check(parse(asked).generation.sampling.logprobs == 0U,
                          "logprobs:true did not ask for the sampled token's log probability");
        asked["top_logprobs"]   = 5;
        failures += check(parse(asked).generation.sampling.logprobs == 5U,
                          "top_logprobs was not passed to the sampler");
        asked["top_logprobs"]   = 21;
        failures += check(api_error([&] { (void)parse(asked); }).param == "top_logprobs",
                          "top_logprobs 21 was accepted");
        Json alone              = base_request();
        alone["top_logprobs"]   = 2;
        failures += check(api_error([&] { (void)parse(alone); }).param == "top_logprobs",
                          "top_logprobs without logprobs was accepted");
        Json off                = base_request();
        off["logprobs"]         = false;
        failures += check(!parse(off).generation.sampling.logprobs,
                          "logprobs:false asked for log probabilities");
    }

    Json neutral                      = base_request();
    neutral["n"]                      = 1;
    neutral["logit_bias"]             = Json{{"12", 0}, {"13", 0.0}};
    neutral["logprobs"]               = false;
    neutral["top_logprobs"]           = 0;
    neutral["response_format"]        = Json{{"type", "text"}};
    neutral["modalities"]             = Json::array({"text"});
    neutral["audio"]                  = Json{{"voice", "alloy"}};
    neutral["prediction"]             = Json{{"type", "content"}, {"content", "expected"}};
    neutral["verbosity"]              = "medium";
    neutral["store"]                  = false;
    neutral["functions"]              = Json::array();
    neutral["function_call"]          = "auto";
    neutral["metadata"]               = Json{{"trace", "client"}};
    neutral["user"]                   = "user-1";
    neutral["safety_identifier"]      = "safe-1";
    neutral["prompt_cache_key"]       = "cache-1";
    neutral["prompt_cache_options"]   = Json{{"retention", "24h"}};
    neutral["prompt_cache_retention"] = "24h";
    neutral["service_tier"]           = "priority";
    neutral["future_unknown_field"]   = Json{{"value", 1}};
    failures += check(parse(neutral).generation.messages.size() == 1,
                      "neutral controls and advisory hints are accepted");
    Json empty_format               = base_request();
    empty_format["response_format"] = Json::object();
    failures += check(!parse(empty_format).generation.output_constraint.has_value(),
                      "an empty response_format requests plain text");

    Json zero_limit                     = base_request();
    zero_limit["max_completion_tokens"] = 0;
    const OpenAIChatRequest zero        = parse(zero_limit);
    failures += check(zero.output_tokens_explicit && zero.generation.max_tokens == 0,
                      "an explicit zero output limit reaches Engine's no-generation path");
    return failures;
}

int test_auto_system_shared_prefix() {
    using Evidence = ninferno::SharedCandidateEvidence;
    int failures   = 0;

    Json head             = base_request();
    head["messages"]      = Json::array({Json{{"role", "system"}, {"content", "shared agent head"}},
                                         Json{{"role", "user"}, {"content", "hello"}}});
    const auto system_req = parse(head).generation;
    failures += check(
        system_req.messages.size() == 2 && system_req.messages[0].cache_boundary_after &&
            system_req.messages[0].cache_boundary_after->evidence == Evidence::DefaultAutomatic &&
            !system_req.messages[1].cache_boundary_after &&
            system_req.messages[1].content.back().cache_boundary_after,
        "the leading system turn and the last content are both candidates");
    failures += check(prompt(system_req).context_cache.markers.size() == 2,
                      "the system-head candidate reaches the Engine as its own marker");

    head["messages"]   = Json::array({Json{{"role", "system"}, {"content", "head"}},
                                      Json{{"role", "developer"}, {"content", "config"}},
                                      Json{{"role", "user"}, {"content", "hi"}}});
    const auto dev_req = parse(head).generation;
    failures +=
        check(dev_req.messages.size() == 3 && !dev_req.messages[0].cache_boundary_after &&
                  dev_req.messages[1].cache_boundary_after &&
                  dev_req.messages[1].cache_boundary_after->evidence == Evidence::DefaultAutomatic,
              "a system+developer run is marked at its end");

    head["messages"]    = Json::array({Json{{"role", "user"}, {"content", "no head"}},
                                       Json{{"role", "system"}, {"content", "late"}}});
    const auto late_req = parse(head).generation;
    failures += check(!late_req.messages[0].cache_boundary_after &&
                          !late_req.messages[1].cache_boundary_after,
                      "a system turn after the first user turn is not a shared head");

    // Four explicit breakpoints: with the last-content and system-head candidates the request
    // still carries at most the frontend's four markers.
    Json four = Json::array();
    for (int index = 0; index < 4; ++index) {
        four.push_back(Json{{"type", "text"},
                            {"text", "section " + std::to_string(index)},
                            {"prompt_cache_breakpoint", Json{{"mode", "explicit"}}}});
    }
    Json filled        = base_request();
    filled["messages"] = Json::array(
        {Json{{"role", "system"}, {"content", "head"}}, Json{{"role", "user"}, {"content", four}}});
    const auto capped = prompt(parse(filled).generation);
    failures +=
        check(capped.context_cache.markers.size() <= ninferno::kMaximumExplicitPromptCacheMarkers &&
                  capped.context_cache.markers.front().evidence == Evidence::DefaultAutomatic,
              "four breakpoints and the system head stay within the marker cap");

    Json explicit_mode        = base_request();
    explicit_mode["messages"] = Json::array(
        {Json{{"role", "system"}, {"content", "h"}}, Json{{"role", "user"}, {"content", "hi"}}});
    explicit_mode["prompt_cache_options"] = Json{{"mode", "explicit"}};
    const auto explicit_req               = parse(explicit_mode).generation;
    failures += check(!explicit_req.messages[0].cache_boundary_after,
                      "explicit mode adds no system-head candidate");

    Json switched_off        = base_request();
    switched_off["messages"] = Json::array(
        {Json{{"role", "system"}, {"content", "h"}}, Json{{"role", "user"}, {"content", "hi"}}});
    const auto off = parse_chat_completion_request(switched_off, limits(), false).generation;
    failures += check(!off.messages[0].cache_boundary_after &&
                          off.messages[1].content.back().cache_boundary_after,
                      "--no-auto-system-shared-prefix keeps only the last-content candidate");
    return failures;
}

int test_constrained_decoding_extensions() {
    using Kind   = ninferno::OutputConstraintKind;
    int failures = 0;
    struct Case {
        const char* field;
        Json value;
        Kind kind;
        const char* param;
    };
    const Json schema = Json::parse(R"({"type":"object","properties":{"b":{"type":"string"},
        "a":{"type":"integer"}},"required":["b","a"],"additionalProperties":false})");
    const std::vector<Case> accepted = {
        {"grammar", "root ::= \"yes\" | \"no\"", Kind::Grammar, "grammar"},
        {"structured_outputs", Json{{"json", schema}}, Kind::JsonSchema, "structured_outputs.json"},
        {"structured_outputs", Json{{"json", schema.dump()}}, Kind::JsonSchema,
         "structured_outputs.json"},
        {"structured_outputs", Json{{"regex", "[a-z]+"}}, Kind::Regex, "structured_outputs.regex"},
        {"structured_outputs", Json{{"choice", Json::array({"yes", "no"})}}, Kind::Choice,
         "structured_outputs.choice"},
        {"structured_outputs", Json{{"grammar", "root ::= \"x\""}}, Kind::Grammar,
         "structured_outputs.grammar"},
        {"structured_outputs", Json{{"json_object", true}}, Kind::JsonObject,
         "structured_outputs.json_object"},
        {"guided_json", schema, Kind::JsonSchema, "guided_json"},
        {"guided_regex", "[a-z]+", Kind::Regex, "guided_regex"},
        {"guided_choice", Json::array({"yes", "no"}), Kind::Choice, "guided_choice"},
        {"guided_grammar", "root ::= \"yes\" | \"no\"", Kind::Grammar, "guided_grammar"},
        {"response_format", Json{{"type", "json_object"}}, Kind::JsonObject, "response_format"},
        {"response_format",
         Json{{"type", "json_schema"},
              {"json_schema", Json{{"name", "reply"}, {"schema", schema}, {"strict", true}}}},
         Kind::JsonSchema, "response_format"},
    };
    for (const Case& test_case : accepted) {
        Json body              = base_request();
        body[test_case.field]  = test_case.value;
        const auto constraint  = parse(body).generation.output_constraint;
        const std::string what = std::string(test_case.field) + " " + test_case.value.dump();
        failures += check(constraint.has_value() && constraint->kind == test_case.kind &&
                              constraint->param == test_case.param,
                          what + " is parsed into an enforced constraint");
        if (constraint && test_case.kind == Kind::JsonSchema) {
            failures += check(constraint->definition.find("\"b\"") <
                                  constraint->definition.find("\"a\""),
                              what + " keeps the declared property order");
        }
        if (constraint && test_case.kind == Kind::Choice) {
            failures += check(constraint->choices == std::vector<std::string>{"yes", "no"},
                              what + " keeps its choices");
        }
    }

    Json compact                  = base_request();
    compact["structured_outputs"] = Json{{"json", schema}, {"disable_any_whitespace", true}};
    failures += check(parse(compact).generation.output_constraint->compact_json,
                      "disable_any_whitespace selects compact JSON");

    const auto rejected = [&](Json body, const char* param, const char* code,
                              const std::string& what) {
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.status == 400 && error.param == param && error.code == code,
                          what + " is rejected with 400 on " + param);
    };
    // JSON carried as text gets the depth limit the request body has.
    const auto nested = [](int depth) {
        std::string text;
        for (int i = 0; i < depth; ++i) { text += "{\"a\":"; }
        text += "1";
        text.append(static_cast<std::size_t>(depth), '}');
        return text;
    };
    Json shallow_text           = base_request();
    shallow_text["guided_json"] = nested(100);
    failures += check(parse(shallow_text).generation.output_constraint.has_value(),
                      "a 100-level guided_json text is not accepted");

    struct DeepCase {
        const char* field;
        Json value;
        const char* param;
    };

    for (const DeepCase& deep_case :
         {DeepCase{"guided_json", nested(200), "guided_json"},
          DeepCase{"structured_outputs", Json{{"structural_tag", nested(200)}},
                   "structured_outputs.structural_tag"}}) {
        Json deep             = base_request();
        deep[deep_case.field] = deep_case.value;
        const ApiError error  = api_error([&] { (void)parse(deep); });
        failures += check(error.status == 400 && error.param == deep_case.param &&
                              error.message.find("nests deeper than 128") != std::string::npos,
                          std::string(deep_case.param) + " text nesting 200 levels is not refused");
    }

    // JSON carried as text is also bounded in values (#527): `[0,0,...]` costs as much as a text
    // as it does in the body, and the body's count sees one string.
    std::string many = "[";
    for (int i = 0; i < 50; ++i) { many += i == 0 ? "0" : ",0"; }
    many += "]";
    RequestLimits few_values   = limits();
    few_values.max_json_values = 40;
    for (const DeepCase& wide_case :
         {DeepCase{"guided_json", Json("{\"a\":" + many + "}"), "guided_json"},
          DeepCase{"structured_outputs", Json{{"json", "{\"a\":" + many + "}"}},
                   "structured_outputs.json"},
          DeepCase{"structured_outputs", Json{{"structural_tag", many}},
                   "structured_outputs.structural_tag"}}) {
        Json wide             = base_request();
        wide[wide_case.field] = wide_case.value;
        const ApiError error =
            api_error([&] { (void)parse_chat_completion_request(wide, few_values, false); });
        failures += check(error.status == 400 && error.param == wide_case.param &&
                              error.code == "request_json_too_large",
                          std::string(wide_case.param) + " text with too many values is accepted");
    }

    // The arguments of a replayed tool call are kept as text for the chat template to parse: they
    // are measured at the request (#527).
    for (const char* key : {"tool_calls", "function_call"}) {
        Json history = base_request();
        const Json function{{"name", "f"}, {"arguments", many}};
        Json assistant{{"role", "assistant"}, {"content", nullptr}};
        if (std::string(key) == "tool_calls") {
            assistant[key] =
                Json::array({Json{{"id", "c1"}, {"type", "function"}, {"function", function}}});
        } else {
            assistant[key] = function;
        }
        history["messages"].push_back(assistant);
        const ApiError error =
            api_error([&] { (void)parse_chat_completion_request(history, few_values, false); });
        failures +=
            check(error.status == 400 && error.code == "request_json_too_large",
                  std::string("assistant ") + key + " arguments over the value limit are accepted");
    }

    Json two                = base_request();
    two["response_format"]  = Json{{"type", "json_object"}};
    two["guided_regex"]     = "[a-z]+";
    rejected(two, "guided_regex", "conflicting_constraints", "two constraint sources");
    Json both                  = base_request();
    both["structured_outputs"] = Json{{"json", schema}, {"regex", "x"}};
    rejected(both, "structured_outputs", "conflicting_constraints", "two structured_outputs keys");
    Json pattern                  = base_request();
    pattern["structured_outputs"] = Json{{"json", schema}, {"whitespace_pattern", "[ ]*"}};
    rejected(pattern, "structured_outputs", "structured_output_option_not_supported",
             "whitespace_pattern");
    Json guided_pattern                         = base_request();
    guided_pattern["guided_whitespace_pattern"] = "[ ]*";
    rejected(guided_pattern, "guided_whitespace_pattern", "structured_output_option_not_supported",
             "guided_whitespace_pattern");
    Json nameless               = base_request();
    nameless["response_format"] = Json{{"type", "json_schema"}, {"json_schema", {{"schema", schema}}}};
    failures += check(api_error([&] { (void)parse(nameless); }).param == "response_format",
                      "json_schema without a name is rejected");
    Json with_tools               = base_request();
    with_tools["response_format"] = Json{{"type", "json_object"}};
    with_tools["tools"]           = Json::array(
        {Json{{"type", "function"},
              {"function", Json{{"name", "f"}, {"parameters", Json{{"type", "object"}}}}}}});
    // A JSON format beside tools constrains the text answer: calls, or JSON in the format.
    const auto beside = parse(with_tools).generation.output_constraint;
    failures += check(beside && beside->kind == Kind::ToolCalls &&
                          beside->answer_schema == R"({"type":"object"})" &&
                          beside->tool_requirement == ninferno::ToolCallRequirement::Optional,
                      "response_format with enabled tools is not the text-answer alternative");
    Json schema_tools = with_tools;
    schema_tools["response_format"] =
        Json{{"type", "json_schema"},
             {"json_schema",
              {{"name", "a"}, {"schema", Json{{"type", "object"}, {"required", {"x"}}}}}}};
    const auto schema_beside = parse(schema_tools).generation.output_constraint;
    failures += check(schema_beside && schema_beside->kind == Kind::ToolCalls &&
                          Json::parse(schema_beside->answer_schema).contains("required"),
                      "a json_schema beside tools is not the answer schema");
    Json required_tools           = with_tools;
    required_tools["tool_choice"] = "required";
    const auto calls_only         = parse(required_tools).generation.output_constraint;
    failures += check(calls_only && calls_only->kind == Kind::ToolCalls &&
                          calls_only->answer_schema.empty(),
                      "a required call kept a text-answer format");
    Json regex_tools            = base_request();
    regex_tools["guided_regex"] = "[a-z]+";
    regex_tools["tools"]        = with_tools["tools"];
    rejected(regex_tools, "guided_regex", "constraint_with_tools_not_supported",
             "a regex beside enabled tools");
    with_tools["tool_choice"] = "none";
    failures += check(parse(with_tools).generation.output_constraint.has_value(),
                      "response_format with tool_choice none is accepted");

    Json neutral                  = base_request();
    neutral["grammar"]            = "";
    neutral["structured_outputs"] = nullptr;
    neutral["guided_json"]        = nullptr;
    neutral["guided_regex"]       = nullptr;
    neutral["guided_choice"]      = nullptr;
    neutral["guided_grammar"]     = nullptr;
    neutral["response_format"]    = Json{{"type", "text"}};
    const OpenAIChatRequest plain = parse(neutral);
    failures += check(plain.generation.messages.size() == 1 && !plain.generation.output_constraint,
                      "neutral constrained-decoding values request no constraint");
    Json options_only                  = base_request();
    options_only["structured_outputs"] = Json{{"disable_any_whitespace", true}};
    failures += check(!parse(options_only).generation.output_constraint,
                      "structured_outputs options without a constraint request none");
    return failures;
}

Json function_tool(std::string name = "weather", bool strict = false) {
    return Json{{"type", "function"},
                {"function", Json{{"name", std::move(name)},
                                  {"description", "Get weather"},
                                  {"parameters", Json{{"type", "object"}}},
                                  {"strict", strict}}}};
}

int test_tool_name_diagnostics() {
    int failures = 0;

    Json body                            = base_request();
    body["tools"]                        = Json::array({function_tool("weather")});
    body["tools"][0]["function"]["name"] = "mcp weather";
    const std::string limit_spec =
        "[A-Za-z0-9_.:/-]{1," + std::to_string(kMaximumToolNameLength) + "}";
    const ApiError invalid_name = api_error([&] { (void)parse(body); });
    failures +=
        check(invalid_name.status == 400 && invalid_name.param == "tools[0].function.name" &&
                  invalid_name.message.find("'mcp weather'") != std::string::npos &&
                  invalid_name.message.find("11 bytes") != std::string::npos &&
                  invalid_name.message.find(limit_spec) != std::string::npos,
              "invalid tool name rejection names the value, its length, and its location");

    // MCP and namespaced names (one such name in history refused every later turn).
    for (const char* name : {"github.create_issue", "fs:read", "tools/search"}) {
        body          = base_request();
        body["tools"] = Json::array({function_tool(name)});
        failures += check(api_error([&] { (void)parse(body); }).status == 0,
                          std::string("tool name ") + name + " is accepted");
    }

    body["tools"][0]["function"]["name"] = Json::array({"not", "a", "string"});
    const ApiError non_string            = api_error([&] { (void)parse(body); });
    failures += check(non_string.param == "tools[0].function.name" &&
                          non_string.message.find("must be a string") != std::string::npos &&
                          non_string.message.find("array") != std::string::npos,
                      "non-string tool name rejection reports the actual JSON type");

    body                                 = base_request();
    body["tools"]                        = Json::array({function_tool("weather")});
    body["tools"][0]["function"]["name"] = "bad\nname";
    const ApiError escaped               = api_error([&] { (void)parse(body); });
    failures += check(escaped.message.find("bad\\x0aname") != std::string::npos &&
                          escaped.message.find('\n') == std::string::npos,
                      "control characters in a rejected name are escaped, not embedded raw");

    // Regression for VS Code Copilot agent traffic: MCP activation wrappers are
    // synthesized as "activate_fallback_mcp_<server>_<tool>" and exceed the
    // OpenAI 64-byte limit; the Engine must accept them up to the shared cap.
    const std::string mcp_name =
        "activate_fallback_mcp_pgsql-tools_pgsql_get_dashboard_metric_data";
    body["tools"][0]["function"]["name"] = mcp_name;
    const OpenAIChatRequest mcp_ok       = parse(body);
    failures += check(mcp_name.size() == 65 && mcp_ok.generation.tools.size() == 1 &&
                          mcp_ok.generation.tools[0].name == mcp_name,
                      "MCP wrapper names longer than 64 bytes are accepted");

    Json history        = base_request();
    history["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "hi"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls", Json::array({Json{{"id", "call_1"},
                                               {"type", "function"},
                                               {"function", Json{{"name", "mcp weather"},
                                                                 {"arguments", "{}"}}}}})}}});
    const ApiError history_error = api_error([&] { (void)parse(history); });
    failures += check(history_error.param == "messages[1].tool_calls[0].function.name" &&
                          history_error.message.find("'mcp weather'") != std::string::npos,
                      "invalid historical tool_call name reports its message location");

    Json allowed     = base_request();
    allowed["tools"] = Json::array({function_tool("weather")});
    allowed["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "bad.name"}}})}}}};
    const ApiError allowed_error = api_error([&] { (void)parse(allowed); });
    failures += check(allowed_error.param == "tool_choice.allowed_tools.tools[0].name",
                      "invalid allowed_tools name reports its location");

    return failures;
}

int test_tools() {
    int failures                      = 0;
    Json body                         = base_request();
    body["tools"]                     = Json::array({function_tool()});
    const OpenAIChatRequest automatic = parse(body);
    failures += check(automatic.generation.uses_tools(), "function tools default to auto");
    failures += check(prompt(automatic.generation).options.tool_jsons.size() == 1,
                      "auto tools reach PromptInput");

    // The tools render in the request's order, whatever an earlier request sent (#514); with
    // --tool-order sorted, every order of one set renders sorted by name.
    const auto rendered_names = [&](const Json& request, bool sorted) {
        const OpenAIChatRequest parsed = parse(request);
        ServeOptions server;
        server.sort_tools = sorted;
        std::vector<std::string> names;
        for (const std::string& tool :
             to_prompt_input(parsed.generation, resolve_prompt_semantics(parsed.generation, server),
                             {})
                 .options.tool_jsons) {
            names.push_back(Json::parse(tool).at("function").at("name").get<std::string>());
        }
        return names;
    };
    const std::vector<std::string> sorted_names = {"order_alpha", "order_beta", "order_mid"};
    const std::vector<std::string> sent_names   = {"order_beta", "order_alpha", "order_mid"};
    Json reordered     = base_request();
    reordered["tools"]                          = Json::array(
        {function_tool("order_alpha"), function_tool("order_beta"), function_tool("order_mid")});
    failures += check(rendered_names(reordered, false) == sorted_names,
                      "the first tool set renders in its order");
    reordered["tools"] = Json::array(
        {function_tool("order_beta"), function_tool("order_alpha"), function_tool("order_mid")});
    failures += check(rendered_names(reordered, false) == sent_names,
                      "a reordered tool set renders in its own order, not the one seen first");
    failures += check(rendered_names(reordered, true) == sorted_names,
                      "--tool-order sorted renders every order of a set sorted by name");
    Json duplicate     = base_request();
    duplicate["tools"] = Json::array(
        {function_tool("order_beta"), function_tool("order_alpha"), function_tool("order_beta")});
    failures += check(rendered_names(duplicate, true) ==
                          std::vector<std::string>{"order_beta", "order_alpha", "order_beta"},
                      "a duplicate name keeps the request's order under --tool-order sorted");

    // tool_choice none keeps the declarations and ends the last user turn with one fixed line;
    // --tool-choice-none drop-tools removes the declarations instead; auto adds nothing.
    {
        Json none_request                   = base_request();
        none_request["tools"]               = Json::array({function_tool()});
        none_request["tool_choice"]         = "none";
        const OpenAIChatRequest none_parsed = parse(none_request);
        const auto last_text                = [](const ninferno::PromptInput& input) {
            return input.messages.empty() || input.messages.back().parts.empty()
                                      ? std::string()
                                      : input.messages.back().parts.back().text;
        };
        const std::string kLine = "Tools are unavailable for this reply; answer in plain text.";
        ServeOptions steer;
        const auto steered = to_prompt_input(
            none_parsed.generation, resolve_prompt_semantics(none_parsed.generation, steer), {});
        failures +=
            check(steered.options.tool_jsons.size() == 1 && steered.options.tool_calls_discarded &&
                      last_text(steered) == "\n\n" + kLine,
                  "tool_choice none did not keep the tools and steer the last user turn");
        ServeOptions drop;
        drop.drop_tools_under_none = true;
        const auto dropped         = to_prompt_input(
            none_parsed.generation, resolve_prompt_semantics(none_parsed.generation, drop), {});
        failures +=
            check(dropped.options.tool_jsons.empty() && dropped.options.tool_calls_discarded &&
                      dropped.options.refused_tool_jsons.size() == 1 &&
                      last_text(dropped).find("Tools are unavailable") == std::string::npos,
                  "--tool-choice-none drop-tools kept the tools or the steering line");
        failures += check(last_text(prompt(automatic.generation)).find("Tools are unavailable") ==
                              std::string::npos,
                          "an auto request got the steering line");
        // A tool result as the last message gets the line at the end of its content, not a new
        // user turn after it.
        Json after_tool           = base_request();
        after_tool["tools"]       = Json::array({function_tool()});
        after_tool["tool_choice"] = "none";
        after_tool["messages"]    = Json::array(
            {Json{{"role", "user"}, {"content", "list"}},
                Json{{"role", "assistant"},
                     {"content", nullptr},
                     {"tool_calls", Json::array({Json{{"id", "call_1"},
                                                      {"type", "function"},
                                                      {"function", Json{{"name", "get_weather"},
                                                                        {"arguments", "{}"}}}}})}},
                Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "sunny"}}});
        const auto after_tool_input =
            to_prompt_input(parse(after_tool).generation,
                            resolve_prompt_semantics(parse(after_tool).generation, steer), {});
        failures += check(after_tool_input.messages.size() == 3 &&
                              after_tool_input.messages.back().role == ninferno::ChatRole::Tool &&
                              last_text(after_tool_input) == "\n\n" + kLine,
                          "the steering line after a tool result is not at the end of its content");
        Json no_tools           = base_request();
        no_tools["tool_choice"] = "none";
        failures += check(last_text(prompt(parse(no_tools).generation)).find("unavailable") ==
                              std::string::npos,
                          "tool_choice none without tools got the steering line");
    }

    body["tools"][0]["future_item_field"]                 = "ignored";
    body["tools"][0]["function"]["future_function_field"] = "ignored";
    const std::string normalized_definition = prompt(parse(body).generation).options.tool_jsons[0];
    failures += check(normalized_definition.find("future_item_field") == std::string::npos &&
                          normalized_definition.find("future_function_field") == std::string::npos,
                      "unknown tool fields do not silently alter the model prompt");

    // The template receives the declared fields in the client's order and nothing the
    // client did not send, as transformers' apply_chat_template renders the request's tools.
    const auto rendered_tool = [&](const Json& function) {
        Json request     = base_request();
        request["tools"] = Json::array({Json{{"type", "function"}, {"function", function}}});
        return prompt(parse(request).generation).options.tool_jsons.at(0);
    };
    const Json declared = Json::parse(
        R"({"name":"weather","description":"Get weather","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}})");
    failures += check(rendered_tool(declared) ==
                          R"({"type":"function","function":)" + declared.dump() + "}",
                      "a declared tool reached the template reordered or with added fields");
    const Json unusual_order = Json::parse(
        R"({"parameters":{"type":"object"},"strict":true,"name":"weather","description":"d"})");
    failures += check(rendered_tool(unusual_order) ==
                          R"({"type":"function","function":)" + unusual_order.dump() + "}",
                      "a declared tool's member order or strict flag was not kept");
    const Json name_only = Json::parse(R"({"name":"ping"})");
    failures += check(rendered_tool(name_only) == R"({"type":"function","function":{"name":"ping"}})",
                      "a tool without description or parameters gained fields in the prompt");

    body["tool_choice"]          = "none";
    body["parallel_tool_calls"]  = false;
    const OpenAIChatRequest none = parse(body);
    const ninferno::PromptInput none_prompt = prompt(none.generation);
    failures += check(!none.generation.uses_tools() && !none_prompt.options.tool_calls_enabled &&
                          none_prompt.options.tool_jsons.size() == none.generation.tools.size() &&
                          !none_prompt.options.tool_jsons.empty(),
                      "tool_choice none did not keep the declarations with calls disabled");
    failures +=
        check(!none_prompt.options.tool_calls_forced, "tool_choice none does not force calls");

    using Requirement   = ninferno::ToolCallRequirement;
    const auto tool_constraint = [&](const Json& request_body) {
        return parse(request_body).generation.output_constraint;
    };
    body["tool_choice"]  = "required";
    body["parallel_tool_calls"] = true;
    auto required_calls  = tool_constraint(body);
    failures +=
        check(required_calls && required_calls->kind == ninferno::OutputConstraintKind::ToolCalls &&
                  required_calls->tool_requirement == Requirement::Required &&
                  required_calls->param == "tools",
              "required tool choice is enforced by a tool-call constraint");
    failures += check(prompt(parse(body).generation).options.tool_calls_forced,
                      "required tool choice marks the prompt's calls as forced");
    body["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "weather"}}}};
    auto named_call     = tool_constraint(body);
    failures += check(named_call && named_call->tool_requirement == Requirement::Named &&
                          named_call->named_tool == "weather",
                      "named tool choice is enforced by a tool-call constraint");
    failures += check(prompt(parse(body).generation).options.tool_calls_forced,
                      "a named tool choice marks the prompt's calls as forced");
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "required"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "weather"}}})}}}};
    failures += check(prompt(parse(body).generation).options.tool_calls_forced,
                      "allowed_tools mode required marks the prompt's calls as forced");
    body["tool_choice"]["allowed_tools"]["mode"] = "auto";
    failures += check(!prompt(parse(body).generation).options.tool_calls_forced,
                      "allowed_tools mode auto does not force calls");
    body["tool_choice"] = Json{{"type", "function"}, {"function", Json{{"name", "missing"}}}};
    failures += check(api_error([&] { (void)parse(body); }).param == "tool_choice",
                      "named tool choice must name a declared tool");

    body          = base_request();
    body["tools"] = Json::array({function_tool(), function_tool("search")});
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"}, {"name", "search"}}})}}}};
    const GenerationRequest allowed = parse(body).generation;
    failures += check(allowed.tools.size() == 1 && allowed.tools[0].name == "search" &&
                          prompt(allowed).options.tool_jsons.size() == 1,
                      "allowed_tools auto narrows the executable function set");

    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"mode", "auto"},
             {"tools", Json::array({Json{{"type", "function"}, {"name", "weather"}}})}};
    const GenerationRequest direct_allowed = parse(body).generation;
    failures += check(direct_allowed.tools.size() == 1 && direct_allowed.tools[0].name == "weather",
                      "direct allowed_tools compatibility shape is accepted");
    // A custom tool's call: answered as {"type": "custom", "custom": {"name", "input"}} and read
    // back from history in the same shape.
    {
        Json custom_body                       = base_request();
        custom_body["tools"]                   = Json::array({Json{
                              {"type", "custom"},
                              {"custom", Json{{"name", "apply_patch"},
                                              {"format", Json{{"type", "grammar"},
                                                              {"grammar", Json{{"syntax", "lark"},
                                                                               {"definition", "start: x"}}}}}}}}});
        const GenerationRequest custom_request = parse(custom_body).generation;
        failures += check(custom_request.tools.size() == 1 && custom_request.tools[0].custom &&
                              custom_request.tools[0].input_schema_json.find("start: x") !=
                                  std::string::npos,
                          "a chat custom tool lost its custom flag or its grammar");
        OpenAIChatResponseIdentity identity = make_openai_chat_response_identity("m");
        identity.custom_tools.push_back("apply_patch");
        GenerationOutcome outcome;
        outcome.finish_reason = ninferno::FinishReason::StopToken;
        outcome.tool_calls.push_back(ninferno::GeneratedToolCall{
            .name = "apply_patch", .arguments_json = R"({"input":"x"})"});
        const Json answer =
            Json::parse(make_chat_completion_response(identity, outcome)).at("choices")[0];
        const Json& call = answer.at("message").at("tool_calls")[0];
        failures +=
            check(call.at("type") == "custom" && call.at("custom").at("name") == "apply_patch" &&
                      call.at("custom").at("input") == "x",
                  "a chat custom tool's call was not answered in the custom shape");
        Json replay        = custom_body;
        replay["messages"] = Json::array(
            {Json{{"role", "user"}, {"content", "edit"}},
             Json{{"role", "assistant"},
                  {"content", nullptr},
                  {"tool_calls",
                   Json::array({Json{{"id", "call_1"},
                                     {"type", "custom"},
                                     {"custom", Json{{"name", "apply_patch"}, {"input", "x"}}}}})}},
             Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "ok"}}});
        const GenerationRequest replayed = parse(replay).generation;
        failures +=
            check(replayed.messages.size() == 3 && replayed.messages[1].tool_calls.size() == 1 &&
                      replayed.messages[1].tool_calls[0].arguments_json == R"({"input":"x"})",
                  "a chat custom tool call in history was not read back");
    }
    // The Chat Completions shape nests the name: {"type": "function", "function": {"name": ...}}.
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"allowed_tools",
              Json{{"mode", "auto"},
                   {"tools", Json::array({Json{{"type", "function"},
                                               {"function", Json{{"name", "search"}}}}})}}}};
    const GenerationRequest nested_allowed = parse(body).generation;
    failures += check(nested_allowed.tools.size() == 1 && nested_allowed.tools[0].name == "search",
                      "the nested Chat Completions allowed_tools shape was refused");
    body["tool_choice"]["allowed_tools"]["tools"][0]["function"]["name"] = "missing";
    failures += check(api_error([&] { (void)parse(body); }).param ==
                          "tool_choice.allowed_tools.tools[0].function.name",
                      "an undeclared nested allowed tool does not report its location");
    body["tool_choice"] =
        Json{{"type", "allowed_tools"},
             {"mode", "auto"},
             {"tools", Json::array({Json{{"type", "function"}, {"name", "weather"}}})}};
    body["tool_choice"]["mode"]   = "required";
    const auto required_allowed = parse(body).generation;
    failures += check(required_allowed.output_constraint &&
                          required_allowed.output_constraint->tool_requirement ==
                              ninferno::ToolCallRequirement::Required &&
                          required_allowed.output_constraint->tools.size() == 1,
                      "required allowed_tools is enforced over the allowed set");
    body["tool_choice"]["mode"]             = "auto";
    body["tool_choice"]["tools"][0]["name"] = "missing";
    failures += check(api_error([&] { (void)parse(body); }).param ==
                          "tool_choice.allowed_tools.tools[0].name",
                      "allowed_tools rejects names absent from the declared tool set");

    body          = base_request();
    body["tools"] = Json::array({function_tool("weather", true)});
    {
        const auto strict = parse(body).generation.output_constraint;
        failures += check(strict && strict->tools.size() == 1 && strict->tools[0].strict &&
                              strict->tool_requirement == ninferno::ToolCallRequirement::Optional,
                          "strict tools are enforced by a tool-call constraint");
    }
    body["response_format"] = Json{{"type", "json_object"}};
    {
        const auto answer = parse(body).generation.output_constraint;
        failures += check(answer && answer->tools.size() == 1 &&
                              answer->answer_schema == R"({"type":"object"})",
                          "json_object beside strict tools constrains the answer");
    }
    body.erase("response_format");
    body["tools"]                        = Json::array({Json{
                               {"type", "custom"},
                               {"custom", Json{{"name", "shell"},
                                               {"description", "Run a shell command"},
                                               {"format", Json{{"type", "grammar"}, {"grammar", "start: /.+/"}}}}}}});
    const GenerationRequest custom_tools = parse(body).generation;
    failures +=
        check(custom_tools.tools.size() == 1 && custom_tools.tools[0].name == "shell" &&
                  custom_tools.tools[0].input_schema_json.find("\"input\"") != std::string::npos &&
                  custom_tools.tools[0].input_schema_json.find("start: /.+/") != std::string::npos,
              "custom tools are served as a single-string-input function");

    body                        = base_request();
    body["tools"]               = Json::array({function_tool()});
    body["parallel_tool_calls"] = false;
    {
        const auto single = parse(body).generation.output_constraint;
        failures += check(single && !single->parallel_tool_calls && !single->tools[0].strict,
                          "parallel_tool_calls=false is enforced by a tool-call constraint");
    }
    body.erase("tools");
    failures += check(parse(body).generation.tools.empty(),
                      "parallel_tool_calls=false is neutral without tools");
    body["tool_choice"] = "auto";
    failures +=
        check(parse(body).generation.tools.empty(), "tool_choice auto is neutral without tools");

    Json history = base_request();
    history["messages"] =
        Json::array({Json{{"role", "user"}, {"content", "weather?"}},
                     Json{{"role", "assistant"},
                          {"content", nullptr},
                          {"tool_calls",
                           Json::array({Json{{"id", "call_1"},
                                             {"type", "function"},
                                             {"function", Json{{"name", "weather"},
                                                               {"arguments", "not-json-yet"}}}}})}},
                     Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "sunny"}}});
    failures += check(parse(history).generation.has_tool_history(),
                      "tool-call history follows wire types without inventing JSON validation");

    Json mixed_assistant        = base_request();
    mixed_assistant["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "inspect"}},
         Json{{"role", "assistant"},
              {"content", "I will inspect it"},
              {"tool_calls",
               Json::array({Json{
                   {"id", "call_2"},
                   {"type", "function"},
                   {"function", Json{{"name", "inspect"}, {"arguments", R"({"path":"a"})"}}}}})}}});
    const GenerationRequest mixed_request  = parse(mixed_assistant).generation;
    const ninferno::PromptInput mixed_prompt = prompt(mixed_request);
    failures += check(mixed_request.messages[1].cache_boundary_after &&
                          !mixed_request.messages[1].content[0].cache_boundary_after &&
                          !mixed_prompt.context_cache.markers.empty() &&
                          mixed_prompt.context_cache.markers.back().location ==
                              ninferno::PromptCacheMarkerLocation::MessageBoundary &&
                          mixed_prompt.context_cache.markers.back().after_message_count == 2,
                      "automatic caching stops after a complete assistant text/tool-call turn");

    const Json ordered = Json::parse(
        R"({"model":"qwen","messages":[{"role":"user","content":"probe"}],"tools":[{"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}}]})");
    const ninferno::PromptInput ordered_prompt = prompt(parse(ordered).generation);
    failures += check(
        ordered_prompt.options.tool_jsons.size() == 1 &&
            ordered_prompt.options.tool_jsons.front() ==
                R"({"type":"function","function":{"name":"probe","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"integer"}}}}})",
        "OpenAI Chat changed tool-schema member order before PromptInput");
    return failures;
}

// Results a client returns as its concurrent calls finish are rendered in the calls' order; a run
// naming a call of another turn is left as sent.
int test_tool_result_order() {
    int failures    = 0;
    Json body       = base_request();
    const auto call = [](const char* id, const char* item) {
        return Json{{"id", id},
                    {"type", "function"},
                    {"function", Json{{"name", "read_item"},
                                      {"arguments", std::string("{\"item\": \"") + item + "\"}"}}}};
    };
    const auto result = [](const char* id, const char* text) {
        return Json{{"role", "tool"}, {"tool_call_id", id}, {"content", text}};
    };
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "read a, b and c"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({call("call_a", "a"), call("call_b", "b"), call("call_c", "c")})}},
         result("call_c", "C"), result("call_a", "A"), result("call_b", "B")});
    const GenerationRequest ordered = parse(body).generation;
    failures +=
        check(ordered.messages.size() == 5 && ordered.messages[2].tool_call_id == "call_a" &&
                  ordered.messages[3].tool_call_id == "call_b" &&
                  ordered.messages[4].tool_call_id == "call_c" &&
                  ordered.messages[2].content[0].text == "A",
              "tool results returned out of order are put in the calls' order");
    body["messages"][2]["tool_call_id"] = "call_other";
    const GenerationRequest kept        = parse(body).generation;
    failures += check(kept.messages[2].tool_call_id == "call_other" &&
                          kept.messages[3].tool_call_id == "call_a",
                      "a result run naming an unknown call is left as sent");
    return failures;
}

int test_messages_and_media() {
    int failures                   = 0;
    Json body                      = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "text"}, {"text", "alpha"}}, Json{{"type", "text"}, {"text", "beta"}}});
    const ninferno::PromptInput translated = prompt(parse(body).generation);
    failures += check(translated.messages[0].parts.size() == 2 &&
                          translated.messages[0].parts[0].text == "alpha" &&
                          translated.messages[0].parts[1].text == "beta",
                      "adjacent text parts preserve exact text without inserted newline");

    body                           = base_request();
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "image_url"},
              {"image_url", Json{{"url", "https://example.test/a.png"}, {"detail", "auto"}}}},
         Json{{"type", "video_url"}, {"video_url", "https://example.test/a.mp4"}}});
    const GenerationRequest media = parse(body).generation;
    failures += check(media.media_item_count() == 2 &&
                          media.messages[0].content[0].kind == ContentKind::Image &&
                          media.messages[0].content[1].kind == ContentKind::Video,
                      "image and video compatibility inputs normalize to Engine media");

    for (const char* level : {"low", "high"}) {
        body["messages"][0]["content"][0]["image_url"]["detail"] = level;
        failures += check(parse(body).generation.media_item_count() == 2,
                          "OpenAI low/high image detail takes the fixed Vision profile");
    }
    body["messages"][0]["content"][0]["image_url"]["detail"] = "original";
    failures += check(api_error([&] { (void)parse(body); }).code == "image_detail_not_supported",
                      "unknown image detail level rejected");

    auto content_rejected = [&](const char* role, const char* type) {
        Json invalid                   = base_request();
        invalid["messages"][0]["role"] = role;
        invalid["messages"][0]["content"] =
            Json::array({Json{{"type", type}, {type, "https://example.test/x"}}});
        return api_error([&] { (void)parse(invalid); }).code == "modality_not_supported";
    };
    failures +=
        check(content_rejected("assistant", "image_url"), "assistant media history rejected");
    failures += check(content_rejected("system", "image_url"),
                      "system media rejected at protocol boundary");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "capture it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_capture"},
                                 {"type", "function"},
                                 {"function", Json{{"name", "capture"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"},
              {"tool_call_id", "call_capture"},
              {"content",
               Json::array({Json{{"type", "text"}, {"text", "captured"}},
                            Json{{"type", "image_url"},
                                 {"image_url", Json{{"url", "https://example.test/capture.png"},
                                                    {"detail", "auto"}}}}})}}});
    const GenerationRequest tool_image = parse(body).generation;
    failures += check(tool_image.messages.back().role == ninferno::ChatRole::Tool &&
                          tool_image.messages.back().tool_call_id == "call_capture" &&
                          tool_image.messages.back().content.size() == 2 &&
                          tool_image.messages.back().content[0].kind == ContentKind::Text &&
                          tool_image.messages.back().content[1].kind == ContentKind::Image,
                      "tool result text and image parts normalize to one tool turn");

    body["messages"].back()["content"] = Json::array(
        {Json{{"type", "video_url"}, {"video_url", "https://example.test/capture.mp4"}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "tool result video remains outside the Chat compatibility extension");

    body = base_request();
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "input_audio"}, {"input_audio", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "modality_not_supported",
                      "input audio rejected");
    body["messages"][0]["content"] =
        Json::array({Json{{"type", "file"}, {"file", Json::object()}}});
    failures += check(api_error([&] { (void)parse(body); }).code == "file_inputs_not_supported",
                      "a file part without file_data rejected");
    body["messages"][0]["content"] = Json::array(
        {Json{{"type", "file"},
              {"file", Json{{"file_data", "data:application/pdf;base64,JVBE"}, {"filename", "a.pdf"}}}}});
    {
        const auto file = parse(body).generation;
        failures += check(file.messages[0].content.size() == 1 &&
                              file.messages[0].content[0].kind == ContentKind::Document &&
                              file.messages[0].content[0].document_title == "a.pdf",
                          "an inline file part did not become a Document part");
    }

    body                        = base_request();
    body["messages"][0]["name"] = "speaker";
    failures += check(parse(body).generation.messages.size() == 1,
                      "a user message name is an ignored compatibility hint");

    body                      = base_request();
    body["safety_identifier"] = std::string(128, 's');
    body["prompt_cache_key"]  = std::string(256, 'k');
    failures += check(parse(body).generation.messages.size() == 1,
                      "OpenAI-length safety_identifier and a session-length cache key");
    body["safety_identifier"] = std::string(129, 's');
    failures += check(api_error([&] { (void)parse(body); }).message ==
                          "safety_identifier must be at most 128 characters",
                      "over-long safety_identifier rejected");

    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"},
        {"content", nullptr},
        {"tool_calls",
         Json::array({Json{{"id", "call_1"},
                           {"type", "function"},
                           {"function", Json{{"name", "get_status"}, {"arguments", "{}"}}}}})}});
    body["messages"].push_back(Json{
        {"role", "tool"}, {"name", "get_status"}, {"tool_call_id", "call_1"}, {"content", "ok"}});
    const GenerationRequest named_tool_history = parse(body).generation;
    const ChatTurn& named_tool                 = named_tool_history.messages.back();
    failures += check(named_tool.role == ninferno::ChatRole::Tool &&
                          named_tool.tool_call_id == "call_1" && !named_tool.tool_result_name &&
                          named_tool.content.size() == 1 && named_tool.content[0].text == "ok",
                      "tool message name is an ignored compatibility extension");

    body["messages"].back()["name"] = Json::array();
    failures +=
        check(api_error([&] { (void)parse(body); }).message == "message name must be a string",
              "tool message name remains type checked");

    body                           = base_request();
    body["messages"][0]["name"]    = "";
    body["messages"][0]["content"] = Json::array();
    failures += check(parse(body).generation.messages[0].content.empty(),
                      "empty names and empty content arrays remain neutral");

    body = base_request();
    body["messages"].push_back(
        Json{{"role", "assistant"},
             {"content", Json::array({Json{{"type", "refusal"}, {"refusal", "part"}}})},
             {"refusal", "top-level"}});
    const GenerationRequest refusal_history = parse(body).generation;
    const ChatTurn& refusal                 = refusal_history.messages.back();
    failures += check(refusal.content.size() == 2 && refusal.content[0].text == "part" &&
                          refusal.content[1].text == "top-level",
                      "assistant refusal history is preserved as assistant text");

    body = base_request();
    body["messages"].push_back(Json{{"role", "assistant"}});
    failures += check(parse(body).generation.messages.back().content.empty(),
                      "an empty assistant history turn is representable");

    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "run it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"function_call", Json{{"name", "legacy"}, {"arguments", R"({"value":1})"}}}},
         Json{{"role", "function"}, {"name", "legacy"}, {"content", "done"}}});
    const GenerationRequest legacy = parse(body).generation;
    failures += check(legacy.messages[1].tool_calls.size() == 1 &&
                          legacy.messages[1].tool_calls[0].name == "legacy" &&
                          legacy.messages[2].role == ninferno::ChatRole::Tool,
                      "legacy function-call history lowers to Engine tool history");

    body["messages"] = Json::array(
        {Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", ""},
                                 {"type", "function"},
                                 {"function", Json{{"name", "weather"}, {"arguments", "{}"}}}}})}},
         Json{{"role", "tool"}, {"tool_call_id", ""}, {"content", "done"}}});
    failures += check(parse(body).generation.has_tool_history(),
                      "string tool-call identifiers may be empty without changing history");

    // Some clients replay a call's arguments as the JSON object instead of its text.
    body["messages"] = Json::array(
        {Json{{"role", "user"}, {"content", "run it"}},
         Json{{"role", "assistant"},
              {"content", nullptr},
              {"tool_calls",
               Json::array({Json{{"id", "call_1"},
                                 {"type", "function"},
                                 {"function", Json{{"name", "weather"},
                                                   {"arguments", Json{{"city", "Oslo"}}}}}}})}},
         Json{{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "done"}}});
    const GenerationRequest object_args = parse(body).generation;
    failures += check(object_args.messages[1].tool_calls.size() == 1 &&
                          Json::parse(object_args.messages[1].tool_calls[0].arguments_json) ==
                              Json{{"city", "Oslo"}},
                      "object tool-call arguments in history are taken as their JSON text");
    body["messages"][1]["tool_calls"][0]["function"]["arguments"] = 7;
    const ApiError number_args = api_error([&] { (void)parse(body); });
    failures += check(number_args.param == "messages[1].tool_calls[0].function.arguments",
                      "non-object, non-string tool-call arguments are rejected at their location");
    body["messages"][1] =
        Json{{"role", "assistant"},
             {"content", nullptr},
             {"function_call", Json{{"name", "legacy"}, {"arguments", Json{{"value", 1}}}}}};
    body["messages"][2] = Json{{"role", "function"}, {"name", "legacy"}, {"content", "done"}};
    failures +=
        check(Json::parse(parse(body).generation.messages[1].tool_calls[0].arguments_json) ==
                  Json{{"value", 1}},
              "object legacy function_call arguments are taken as their JSON text");
    return failures;
}

int test_reasoning_and_extensions() {
    int failures = 0;
    Json body    = base_request();
    body["reasoning_effort"] = "default";
    failures += check(!parse(body).generation.reasoning_effort.has_value(),
                      "reasoning_effort default alias resolves to the server-configured level");
    body["reasoning_effort"] = "auto";
    failures += check(!parse(body).generation.reasoning_effort.has_value(),
                      "reasoning_effort auto alias resolves to the server-configured level");
    body["reasoning_effort"] = "xhigh";
    failures += check(parse(body).generation.reasoning_effort == ninferno::ReasoningEffort::XHigh,
                      "explicit reasoning_effort still reaches the Engine");
    body = base_request();
    body["messages"].push_back(Json{{"role", "assistant"},
                                    {"content", "answer"},
                                    {"reasoning_content", "thought"},
                                    {"reasoning", "thought"}});
    failures += check(parse(body).generation.messages.back().reasoning_content == "thought",
                      "assistant reasoning aliases normalize");
    body["messages"].back()["reasoning"] = "different";
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting assistant reasoning aliases rejected");
    body["messages"].back()["reasoning_content"] = "";
    failures += check(parse(body).generation.messages.back().reasoning_content == "different",
                      "an empty reasoning alias does not conflict with a meaningful alias");
    body = base_request();
    body["messages"].push_back(
        Json{{"role", "assistant"}, {"content", "answer"}, {"thinking", "thought"}});
    failures += check(parse(body).generation.messages.back().reasoning_content == "thought",
                      "assistant thinking is an alias of reasoning_content");
    body["messages"].back()["reasoning"] = "different";
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "thinking conflicting with reasoning rejected");
    body = base_request();
    body["messages"].push_back(Json{
        {"role", "assistant"}, {"content", nullptr}, {"reasoning_content", "unfinished thought"}});
    failures +=
        check(parse(body).generation.messages.back().reasoning_content == "unfinished thought",
              "reasoning-only assistant history is preserved");

    body                      = base_request();
    body["enable_thinking"]      = true;
    body["preserve_thinking"]    = false;
    body["chat_template_kwargs"] = Json{{"enable_thinking", true}, {"preserve_thinking", false}};
    const GenerationRequest normalized = parse(body).generation;
    failures += check(normalized.enable_thinking == true && normalized.preserve_thinking == false,
                      "Qwen/vLLM template aliases normalize");
    body["chat_template_kwargs"]["enable_thinking"] = false;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting thinking aliases rejected");
    body                      = base_request();
    body["chat_template_kwargs"] = Json{{"future", 1}};
    failures +=
        check(Json::parse(parse(body).generation.chat_template_kwargs_json).at("future") == 1,
              "custom template keyword did not survive protocol parsing");
    body["chat_template_kwargs"] = Json{{"future", nullptr}};
    failures += check(parse(body).generation.messages.size() == 1,
                      "null unknown template option is neutral");

    // The ninferno extension object: null, absent or empty is neutral; its one member, draft_tokens,
    // takes 0..15; anything else is a 400.
    body           = base_request();
    body["ninferno"] = Json::object();
    failures +=
        check(parse(body).generation.messages.size() == 1, "an empty ninferno object is neutral");
    failures += check(!parse(body).generation.draft_tokens, "an empty ninferno names no depth");
    body["ninferno"] = nullptr;
    failures +=
        check(parse(body).generation.messages.size() == 1, "a null ninferno object is neutral");
    for (const int depth : {0, 3, 15}) {
        body["ninferno"] = Json{{"draft_tokens", depth}};
        failures += check(parse(body).generation.draft_tokens == static_cast<std::uint32_t>(depth),
                          "ninferno.draft_tokens " + std::to_string(depth) + " is the request's depth");
    }
    // The depth a request names is the speculation the server hands the Engine for it
    // (GenerationService::choose_speculation): that depth, capping its drafts in every round, so a
    // wider launch does not draft past it (#1503); an explicit --spec's step-down depths below it.
    {
        ninferno::SpeculativeOptions engine;
        engine.backend          = ninferno::SpeculativeBackend::DFlash;
        engine.draft_tokens     = 7;
        engine.acceptance_floor = 1.5;
        engine.step_down        = {{.draft_tokens = 3, .acceptance_floor = 1.3},
                                   {.draft_tokens = 1, .acceptance_floor = 1.1}};
        for (const int depth : {1, 3, 7}) {
            body["ninferno"]                         = Json{{"draft_tokens", depth}};
            const std::optional<std::uint32_t> named = parse(body).generation.draft_tokens;
            const ninferno::RequestSpeculation speculation =
                ninferno::product::named_request_speculation(nullptr, engine, named.value_or(0));
            const std::string what = "ninferno.draft_tokens " + std::to_string(depth);
            failures += check(speculation.draft_tokens == static_cast<std::uint32_t>(depth),
                              what + " runs at that depth");
            failures += check(speculation.caps_drafts, what + " caps its drafts at that depth");
            failures += check(speculation.acceptance_floor == 1.5, what + " keeps the floor");
            bool below = true;
            for (const ninferno::SpeculationStep& step : speculation.step_down) {
                below = below && step.draft_tokens < static_cast<std::uint32_t>(depth);
            }
            failures += check(below && speculation.step_down.size() == (depth == 7   ? 2U
                                                                        : depth == 3 ? 1U
                                                                                     : 0U),
                              what + " steps down only below its depth");
        }
    }
    body["ninferno"] = Json{{"draft_tokens", nullptr}};
    failures += check(!parse(body).generation.draft_tokens, "a null draft_tokens names no depth");
    for (const Json& bad :
         {Json{{"spec_family", "code"}}, Json{{"family", "code"}}, Json("code"),
          Json{{"draft_tokens", 16}}, Json{{"draft_tokens", -1}}, Json{{"draft_tokens", "3"}},
          Json{{"draft_tokens", 2.5}}, Json{{"draft_tokens", 3}, {"family", "code"}}}) {
        body["ninferno"] = bad;
        const ApiError error = api_error([&] { (void)parse(body); });
        failures += check(error.status == 400, "a bad ninferno extension is a 400: " + bad.dump());
        failures += check(error.param.starts_with("ninferno"),
                          "the 400 names the ninferno member: " + bad.dump() + " -> " + error.param);
    }

    body                        = base_request();
    body["repetition_penalty"]  = 1.0;
    body["mm_processor_kwargs"] = Json{{"max_pixels", nullptr}};
    failures +=
        check(parse(body).generation.messages.size() == 1, "neutral ecosystem defaults accepted");
    body["repetition_penalty"] = 1.1;
    failures += check(parse(body).generation.sampling.repetition_penalty == 1.1,
                      "a repetition penalty was not passed to the sampler (#296)");
    for (const double bad : {0.0, -1.0, 2.5}) {
        body["repetition_penalty"] = bad;
        failures += check(api_error([&] { (void)parse(body); }).param == "repetition_penalty",
                          "a repetition penalty outside (0,2] was accepted");
    }
    body                        = base_request();
    body["mm_processor_kwargs"] = Json{{"max_pixels", 100}};
    failures +=
        check(api_error([&] { (void)parse(body); }).code == "mm_processor_kwargs_not_supported",
              "non-empty media processor kwargs rejected");
    return failures;
}

int test_stops_and_ranges() {
    int failures                            = 0;
    Json body                               = base_request();
    body["stop"]                            = Json::array({"A", "B"});
    const ninferno::RequestOptions translated = options(parse(body).generation);
    failures += check(translated.stop.strings.size() == 2,
                      "each stop string applies to Content only");
    failures += check(translated.stop.strings[0].channel == ninferno::OutputChannel::Content &&
                          translated.stop.strings[1].channel == ninferno::OutputChannel::Content,
                      "a stop string never ends the reasoning");

    body["stop"] = Json::array({"1", "2", "3", "4", "5"});
    failures += check(options(parse(body).generation).stop.strings.size() == 5,
                      "more than four stop strings are accepted");
    Json many = Json::array();
    for (int i = 0; i < 17; ++i) { many.push_back(std::to_string(i)); }
    body["stop"] = many;
    failures += check(api_error([&] { (void)parse(body); }).param == "stop",
                      "more than sixteen stop strings rejected");
    body["stop"] = "";
    failures += check(options(parse(body).generation).stop.strings.empty(),
                      "an empty stop string means none");
    body["stop"] = Json::array({"", "X"});
    failures += check(options(parse(body).generation).stop.strings.size() == 1,
                      "empty entries are dropped");
    body = base_request();
    body["max_tokens"] = -1;
    failures += check(!parse(body).output_tokens_explicit, "max_tokens -1 means the default");
    body              = base_request();
    body["n_predict"] = 7;
    failures += check(parse(body).generation.max_tokens == 7 && parse(body).output_tokens_explicit,
                      "llama.cpp's n_predict sets the limit");
    body["max_tokens"] = 9;
    failures += check(parse(body).generation.max_tokens == 9, "max_tokens wins over n_predict");
    body              = base_request();
    body["n_predict"] = -1;
    failures += check(!parse(body).output_tokens_explicit, "n_predict -1 means the default");
    for (const char* name : {"thinking_token_budget", "thinking_budget", "thinking_budget_tokens",
                             "reasoning_budget_tokens", "thinking", "custom_params"}) {
        const auto with = [&](const Json& value) {
            Json sent  = base_request();
            sent[name] = value;
            if (name == std::string("thinking")) { sent[name] = Json{{"budget_tokens", value}}; }
            if (name == std::string("custom_params")) {
                sent[name] = Json{{"thinking_budget", value}};
            }
            return sent;
        };
        const GenerationRequest capped = parse(with(512)).generation;
        failures += check(capped.thinking_budget == 512U && capped.notes.empty() &&
                              options(capped).execution.thinking.budget == 512U,
                          "a thinking budget reaches the Engine under other servers' names");
        for (const Json& none : {Json(-1), Json(nullptr)}) {
            failures += check(!parse(with(none)).generation.thinking_budget,
                              "a thinking budget of -1 or null is none of the request's own");
        }
        for (const Json& bad : {Json(0), Json(-2), Json(1.5), Json("512"), Json(true),
                                Json(std::uint64_t{1} << 40U)}) {
            failures += check(api_error([&] { (void)parse(with(bad)); }).status == 400,
                              "a thinking budget that is not a positive integer is refused");
        }
        body                          = with(512);
        body["thinking_token_budget"] = 512;
        failures += check(parse(body).generation.thinking_budget == 512U,
                          "equal thinking budgets under two names agree");
        if (name != std::string("thinking_token_budget")) {
            body["thinking_token_budget"] = 256;
            failures +=
                check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting thinking budgets rejected");
        }
    }
    body = base_request();
    body["think"] = false;
    failures += check(parse(body).generation.enable_thinking == std::optional<bool>(false),
                      "Ollama's think switches thinking");
    body = base_request();
    body["thinking"] = Json{{"type", "disabled"}};
    failures += check(parse(body).generation.enable_thinking == std::optional<bool>(false),
                      "thinking.type disabled switches thinking off");
    body["enable_thinking"] = true;
    failures += check(api_error([&] { (void)parse(body); }).code == "conflicting_template_option",
                      "conflicting thinking switches are refused");

    body = base_request();
    failures += check(options(parse(body).generation).stop.include_model_defaults,
                      "an omitted ignore_eos keeps the checkpoint's own stop tokens");
    body["ignore_eos"] = false;
    failures += check(options(parse(body).generation).stop.include_model_defaults,
                      "ignore_eos false keeps the checkpoint's own stop tokens");
    body["ignore_eos"] = true;
    failures += check(parse(body).generation.ignore_eos &&
                          !options(parse(body).generation).stop.include_model_defaults,
                      "ignore_eos suppresses the checkpoint's own stop tokens");
    body["stop"] = Json::array({"A"});
    failures += check(options(parse(body).generation).stop.strings.size() == 1 &&
                          !options(parse(body).generation).stop.include_model_defaults,
                      "ignore_eos leaves caller stop strings in place");
    body.erase("stop");
    body["ignore_eos"] = "true";
    failures += check(api_error([&] { (void)parse(body); }).param == "ignore_eos",
                      "a non-boolean ignore_eos is rejected");

    body                                  = base_request();
    body["top_k"]                         = ninferno::kMaximumTopK + 1;
    const GenerationRequest invalid_top_k = parse(body).generation;
    failures += check(api_error([&] { (void)options(invalid_top_k); }).param == "top_k",
                      "Engine translator owns sampler value range");
    body["top_k"]                         = 5;
    body["min_p"]                         = 1.1;
    const GenerationRequest invalid_min_p = parse(body).generation;
    failures += check(api_error([&] { (void)options(invalid_min_p); }).param == "min_p",
                      "min_p range enforced by common Engine translator");
    return failures;
}

GenerationOutcome sample_outcome() {
    GenerationOutcome outcome;
    outcome.text                                = "answer";
    outcome.reasoning                           = "thought";
    outcome.prompt_tokens                       = 20;
    outcome.completion_tokens                   = 7;
    outcome.reasoning_tokens                    = 3;
    outcome.finish_reason                       = ninferno::FinishReason::StopToken;
    outcome.metrics.prefix_cache_hit_tokens     = 12;
    outcome.metrics.prompt_wall_seconds         = 0.04;
    outcome.metrics.generation_wall_seconds     = 0.03;
    outcome.metrics.speculative_draft_tokens    = 9;
    outcome.metrics.speculative_accepted_tokens = 6;
    return outcome;
}

OpenAIChatResponseIdentity identity() {
    return OpenAIChatResponseIdentity{.id = "chatcmpl-test", .model = "qwen", .created = 42};
}

int test_aggregate_response() {
    int failures              = 0;
    GenerationOutcome outcome = sample_outcome();
    Json response             = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["message"]["content"] == "answer" &&
                          response["choices"][0]["message"]["reasoning_content"] == "thought" &&
                          response["choices"][0]["message"]["refusal"].is_null(),
                      "aggregate response separates reasoning and content");
    failures += check(response["choices"][0]["logprobs"].is_null(),
                      "aggregate choice carries nullable logprobs");
    failures += check(response["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          response["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3,
                      "aggregate usage exposes cache hits and reasoning tokens");
    failures += check(
        response["timings"]["cache_n"] == 12 && response["timings"]["prompt_n"] == 8 &&
            response["timings"]["prompt_ms"] == 40.0 &&
            response["timings"]["prompt_per_second"] == 200.0 &&
            response["timings"]["predicted_n"] == 7 &&
            response["timings"]["predicted_ms"] == 30.0 &&
            response["timings"]["predicted_per_second"] == 200.0 &&
            response["timings"]["draft_n"] == 9 && response["timings"]["draft_n_accepted"] == 6,
        "aggregate timings use exact cache and N-1 generation intervals");

    // The tokens the Engine commits to close the thinking are used, not decoded (#2329).
    GenerationOutcome closed        = sample_outcome();
    closed.thinking.injected_tokens = 3;
    const Json closed_response = Json::parse(make_chat_completion_response(identity(), closed));
    failures += check(closed_response["usage"]["completion_tokens"] == 7 &&
                          closed_response["timings"]["predicted_n"] == 4 &&
                          closed_response["timings"]["injected_n"] == 3 &&
                          closed_response["timings"]["predicted_per_second"] == 100.0 &&
                          !response["timings"].contains("injected_n"),
                      "a rate counts decoded tokens, the usage those injected too");

    failures += check(!response["timings"].contains("speculation"),
                      "a request without a speculation config carries no timings.speculation");
    GenerationOutcome fell             = sample_outcome();
    fell.metrics.speculative_config    = "plain";
    fell.metrics.speculative_selection = "startup";
    fell.metrics.speculative_reason    = "dflash2 K=7 does not fit";
    fell.metrics.speculative_fallback  = "startup_plain";
    const Json startup_plain =
        Json::parse(make_chat_completion_response(identity(), fell))["timings"]["speculation"];
    failures +=
        check(startup_plain["config"] == "plain" && startup_plain["selection"] == "startup" &&
                  startup_plain["reason"] == "dflash2 K=7 does not fit" &&
                  startup_plain["fallback"] == "startup_plain" &&
                  startup_plain["context_plain"] == false && !startup_plain.contains("note"),
              "timings.speculation says why a server is plain since startup");
    fell.metrics.speculative_config        = "dflash:7";
    fell.metrics.speculative_selection     = "fixed";
    fell.metrics.speculative_note          = "fit fallback: x";
    fell.metrics.speculative_context_plain = true;
    fell.metrics.speculative_fallback      = speculation_fallback(fell.metrics, "fit_fallback");
    const Json context_plain =
        Json::parse(make_chat_completion_response(identity(), fell))["timings"]["speculation"];
    failures += check(context_plain["fallback"] == "context_plain" &&
                          context_plain["context_plain"] == true &&
                          context_plain["note"] == "fit fallback: x",
                      "timings.speculation names a request's own fallback and the note");
    // A constrained DFlash request whose steps computed their masks before the round (a client's
    // EBNF grammar) verified those rounds without drafts.
    GenerationOutcome masked                             = sample_outcome();
    masked.metrics.speculative_config                    = "dflash:7";
    masked.metrics.speculative_selection                 = "explicit";
    masked.metrics.speculative_constraint_fallback_steps = 3;
    masked.metrics.speculative_rounds                    = 40;
    masked.metrics.speculative_fallback_steps            = 2;
    const Json masked_speculation =
        Json::parse(make_chat_completion_response(identity(), masked))["timings"]["speculation"];
    failures += check(masked_speculation["constraint_fallback_steps"] == 3,
                      "timings.speculation counts the rounds a constraint ran without drafts");
    failures += check(masked_speculation["rounds"] == 40 && masked_speculation["fallback_steps"] == 2,
                      "timings.speculation counts the request's rounds and fallback steps");

    outcome.text.clear();
    outcome.tool_calls.push_back(ninferno::GeneratedToolCall{
        .name = "Edit",
        .arguments_json =
            R"({"file_path":"/tmp/probe.cpp","old_string":"old","new_string":"new"})"});
    response         = Json::parse(make_chat_completion_response(identity(), outcome));
    const Json& call = response["choices"][0]["message"]["tool_calls"][0];
    failures += check(response["choices"][0]["finish_reason"] == "tool_calls" &&
                          response["choices"][0]["message"]["content"].is_null(),
                      "aggregate tool call has OpenAI terminal shape");
    failures += check(
        call["id"].get<std::string>().starts_with("call_") && call["function"]["name"] == "Edit" &&
            !Json::parse(call["function"]["arguments"].get<std::string>()).contains("replace_all"),
        "OpenAI adapter owns wire tool-call identifiers");

    // A turn the output was cut short in keeps its complete calls but is not a finished one:
    // length, whether the limit, the context or a repetition loop ended it.
    for (const auto cut :
         {ninferno::FinishReason::OutputLimit, ninferno::FinishReason::ContextCapacity,
          ninferno::FinishReason::Repetition, ninferno::FinishReason::DeviceMemory}) {
        outcome.finish_reason = cut;
        response              = Json::parse(make_chat_completion_response(identity(), outcome));
        failures += check(response["choices"][0]["finish_reason"] == "length" &&
                              response["choices"][0]["message"]["tool_calls"].size() == 1,
                          "a cut turn reports length and keeps its complete calls");
        const bool memory = cut == ninferno::FinishReason::DeviceMemory;
        failures += check(response["choices"][0].value("stop_reason", "") ==
                              (memory ? "device_memory" : ""),
                          "only an answer the device's memory cut says so beside length");
    }
    outcome.finish_reason = ninferno::FinishReason::StopString;
    response              = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["finish_reason"] == "tool_calls",
                      "a stop string after complete calls still reports tool_calls");

    // A call dropped as unfinished (a stop string in a forced call) means the turn is not a
    // finished set of calls: the stop is reported, the complete calls stay.
    outcome.finish_reason                     = ninferno::FinishReason::StopString;
    outcome.tool_call_parse.cut_calls_dropped = 1;
    response = Json::parse(make_chat_completion_response(identity(), outcome));
    failures += check(response["choices"][0]["finish_reason"] == "stop" &&
                          response["choices"][0]["message"]["tool_calls"].size() == 1,
                      "a turn that dropped a call reports stop and keeps the complete calls");
    return failures;
}

int test_stream_response() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true);
    failures += check(stream.start().starts_with(":"),
                      "stream opens with an SSE comment, not a chunk a client would time");
    Json reasoning = parse_sse(stream.reasoning_delta("thought"));
    Json content   = parse_sse(stream.content_delta("ans"));
    failures +=
        check(reasoning["choices"][0]["delta"]["role"] == "assistant" &&
                  reasoning["choices"][0]["logprobs"].is_null() && reasoning["usage"].is_null(),
              "the first token's chunk carries the role, nullable logprobs and null usage");
    failures += check(reasoning["choices"][0]["delta"]["reasoning_content"] == "thought" &&
                          content["choices"][0]["delta"]["content"] == "ans" &&
                          !content["choices"][0]["delta"].contains("role"),
                      "stream separates reasoning and content deltas; the role is sent once");

    GenerationOutcome outcome             = sample_outcome();
    const std::vector<std::string> events = stream.finish(outcome);
    failures +=
        check(events.size() == 4, "finish emits buffered suffix, terminal, usage, and done");
    failures += check(parse_sse(events[0])["choices"][0]["delta"]["content"] == "wer",
                      "terminal content suffix is emitted exactly once");
    failures += check(parse_sse(events[1])["choices"][0]["finish_reason"] == "stop",
                      "stream terminal finish reason emitted");
    const Json usage = parse_sse(events[2]);
    failures += check(usage["choices"].empty() &&
                          usage["usage"]["prompt_tokens_details"]["cached_tokens"] == 12 &&
                          usage["usage"]["completion_tokens_details"]["reasoning_tokens"] == 3 &&
                          usage["timings"]["predicted_n"] == 7,
                      "dedicated stream usage carries token accounting and terminal timings");
    failures += check(events.back() == "data: [DONE]\n\n", "stream ends with DONE sentinel");

    OpenAIChatStream choiced_stream(identity(), true, false, false, true);
    (void)choiced_stream.start();
    (void)choiced_stream.reasoning_delta("thought");
    (void)choiced_stream.content_delta("ans");
    const std::vector<std::string> choiced_events = choiced_stream.finish(outcome);
    const Json choiced_usage                      = parse_sse(choiced_events[2]);
    failures += check(
        choiced_usage["choices"].size() == 1 && choiced_usage["choices"][0]["delta"].empty() &&
            choiced_usage["choices"][0]["finish_reason"].is_null() &&
            choiced_usage["usage"]["completion_tokens"] == usage["usage"]["completion_tokens"],
        "usage-chunk-choice keeps usage accounting with a zero-delta choice");

    OpenAIChatStream mismatch(identity(), false);
    (void)mismatch.start();
    (void)mismatch.content_delta("different");
    failures += check(throws_logic([&] { (void)mismatch.finish(outcome); }),
                      "stream encoder rejects terminal/content divergence");

    OpenAIChatStream tool_stream(identity(), false);
    (void)tool_stream.start();
    GenerationOutcome tool_outcome;
    tool_outcome.tool_calls.push_back(ninferno::GeneratedToolCall{
        .name = "Edit", .arguments_json = R"({"file_path":"/tmp/probe.cpp"})"});
    tool_outcome.finish_reason                 = ninferno::FinishReason::StopToken;
    const std::vector<std::string> tool_events = tool_stream.finish(tool_outcome);
    const Json tool_delta                      = parse_sse(tool_events[0]);
    failures += check(
        tool_delta["choices"][0]["delta"]["tool_calls"][0]["id"].get<std::string>().starts_with(
            "call_") &&
            tool_delta["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == "Edit" &&
            tool_delta["choices"][0]["delta"]["role"] == "assistant" &&
            parse_sse(tool_events[1])["choices"][0]["finish_reason"] == "tool_calls" &&
            !parse_sse(tool_events[1])["choices"][0]["delta"].contains("role"),
        "stream encoder owns stable OpenAI tool-call shape; a call-only turn carries the role");

    // A call that was sent in parts while the model wrote it: one id, and the rest at the end. One
    // the output limit cut off stays unfinished, as the length says.
    for (const bool cut : {false, true}) {
        OpenAIChatStream written(identity(), false);
        (void)written.start();
        std::vector<std::string> events =
            written.tool_call_delta({"Edit", R"({"file_path":"/tmp)"});
        for (std::string& event : written.tool_call_delta({"", "/pro"})) {
            events.push_back(std::move(event));
        }
        GenerationOutcome end = tool_outcome;
        if (cut) {
            end.tool_calls.clear();
            end.finish_reason = ninferno::FinishReason::OutputLimit;
        }
        for (std::string& event : written.finish(end)) { events.push_back(std::move(event)); }
        std::string ids, arguments, reason;
        for (const std::string& event : events) {
            if (event.starts_with("data: [DONE]")) { continue; }
            const Json choice = parse_sse(event)["choices"][0];
            if (choice["finish_reason"].is_string()) { reason = choice["finish_reason"]; }
            if (!choice["delta"].contains("tool_calls")) { continue; }
            const Json& call = choice["delta"]["tool_calls"][0];
            failures += check(call["index"] == 0, "a written call changed its index");
            ids += call.contains("id") ? "id " : "";
            arguments += call["function"]["arguments"].get<std::string>();
        }
        failures += check(ids == "id " && reason == (cut ? "length" : "tool_calls") &&
                              arguments == (cut ? R"({"file_path":"/tmp/pro)"
                                                : tool_outcome.tool_calls[0].arguments_json),
                          "a call sent in parts: " + arguments + ", " + reason);
    }

    OpenAIChatStream cut_stream(identity(), false);
    (void)cut_stream.start();
    tool_outcome.finish_reason                = ninferno::FinishReason::OutputLimit;
    const std::vector<std::string> cut_events = cut_stream.finish(tool_outcome);
    failures += check(!parse_sse(cut_events[0])["choices"][0]["delta"]["tool_calls"].empty() &&
                          parse_sse(cut_events[1])["choices"][0]["finish_reason"] == "length",
                      "a streamed turn cut by the output limit keeps its calls and reports length");
    return failures;
}

int test_stream_observations() {
    int failures = 0;
    OpenAIChatStream stream(identity(), true, true, true);
    failures +=
        check(stream.start().starts_with(":"), "the opening comment precedes Engine observations");

    stream.note_start(
        ninferno::GenerationStart{.prompt = {.prompt_tokens = 32}, .reused_prompt_tokens = 12});
    const Json initial = parse_sse(stream.initial_prompt_progress());
    failures += check(initial["choices"][0]["delta"] == Json{{"role", "assistant"}} &&
                          initial["prompt_progress"]["total"] == 32 &&
                          initial["prompt_progress"]["cache"] == 12 &&
                          initial["prompt_progress"]["processed"] == 12 &&
                          initial["prompt_progress"]["time_ms"] == 0,
                      "initial prompt progress begins at the admitted cache frontier");
    failures += check(initial["timings"]["prompt_n"] == 20 && initial["timings"]["prompt_ms"] == 0.0 &&
                          initial["timings"]["prompt_per_second"] == 0.0 &&
                          initial["timings"]["predicted_n"] == 0,
                      "initial prompt progress carries a zero prompt-only timing snapshot");

    const Json middle = parse_sse(stream.prompt_progress(ninferno::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 20,
        .elapsed_ns              = 57000000,
    }));
    failures += check(middle["prompt_progress"]["processed"] == 20 &&
                          middle["prompt_progress"]["time_ms"] == 57,
                      "prompt progress exposes a cumulative completed frontier");
    failures += check(middle["timings"]["prompt_ms"] == 57.0 &&
                          middle["timings"]["prompt_per_token_ms"] == 7.125 &&
                          middle["timings"]["prompt_per_second"] == 1000.0 * 8.0 / 57.0 &&
                          middle["timings"]["predicted_n"] == 0,
                      "prompt progress timings observe the processed suffix so far");
    const Json complete = parse_sse(stream.prompt_progress(ninferno::PromptProgress{
        .total_prompt_tokens     = 32,
        .reused_prompt_tokens    = 12,
        .processed_prompt_tokens = 32,
        .elapsed_ns              = 100000000,
    }));
    failures +=
        check(complete["prompt_progress"]["processed"] == complete["prompt_progress"]["total"],
              "final prompt progress reaches the complete prompt");
    failures += check(complete["timings"]["prompt_per_token_ms"] == 5.0 &&
                          complete["timings"]["prompt_per_second"] == 200.0,
                      "final prompt progress timings span the complete prompt suffix");

    OpenAIChatStream plain(identity(), false, false, true);
    (void)plain.start();
    plain.note_start(
        ninferno::GenerationStart{.prompt = {.prompt_tokens = 8}, .reused_prompt_tokens = 0});
    const Json plain_progress = parse_sse(plain.initial_prompt_progress());
    failures += check(!plain_progress.contains("timings"),
                      "prompt progress omits timings without timings_per_token");

    stream.note_timing(ninferno::GenerationTimingObservation{
        .generated_tokens = 1, .prompt_elapsed_ns = 110000000, .generation_elapsed_ns = 0});
    stream.note_timing(ninferno::GenerationTimingObservation{
        .generated_tokens      = 3,
        .prompt_elapsed_ns     = 110000000,
        .generation_elapsed_ns = 20000000,
    });
    const Json content = parse_sse(stream.content_delta("answer"));
    failures +=
        check(content["timings"]["prompt_n"] == 20 && content["timings"]["predicted_n"] == 3 &&
                  content["timings"]["predicted_per_second"] == 100.0,
              "visible output uses the latest independent commit observation");

    GenerationOutcome outcome = sample_outcome();
    outcome.reasoning.clear();
    const std::vector<std::string> terminal = stream.finish(outcome);
    failures += check(parse_sse(terminal[1])["timings"]["predicted_n"] == 7,
                      "terminal usage replaces live timing with exact final accounting");
    return failures;
}

int test_common_objects() {
    int failures      = 0;
    const ninferno::ModelMetadata metadata{
        .model_id       = "qwen3.6-27b",
        .weights_id     = "groupwise-int",
        .vocab_size     = 248077,
        .embedding_size = 5120,
        .native_context = 262144,
        .parameters     = 27000000000ULL,
        .weight_bytes   = 17000000000ULL,
    };
    const Json models = Json::parse(make_models_list("qwen", 7, 240000, metadata));
    failures +=
        check(models["data"][0]["id"] == "qwen" && models["data"][0]["max_model_len"] == 240000,
              "models list advertises the configured context limit");
    failures += check(models["models"].is_array() && models["models"].empty(),
                      "models list carries the empty Codex catalog array");
    const Json list_meta = models["data"][0]["meta"];
    failures +=
        check(list_meta["n_vocab"] == 248077 && list_meta["n_ctx"] == 240000 &&
                  list_meta["n_ctx_train"] == 262144 && list_meta["n_embd"] == 5120 &&
                  list_meta["n_params"] == 27000000000ULL && list_meta["size"] == 17000000000ULL &&
                  list_meta["ftype"] == "groupwise-int",
              "models list exposes the llama.cpp-compatible model meta");
    const Json model = Json::parse(make_model_object("qwen", 7, 240000, metadata));
    failures += check(model["max_model_len"] == 240000,
                      "model lookup advertises the configured context limit");
    failures += check(model["meta"]["n_embd"] == 5120 && model["meta"]["n_ctx_train"] == 262144 &&
                          model["meta"]["ftype"] == "groupwise-int",
                      "model lookup exposes the llama.cpp-compatible model meta");
    failures += check(!list_meta.contains("speculation"),
                      "models list without a service says nothing of speculation");
    const StartupSpeculation startup{.config    = "plain",
                                     .selection = "startup",
                                     .reason    = "nothing fits",
                                     .fallback  = "startup_plain"};
    const Json listed_speculation = Json::parse(
        make_models_list("qwen", 7, 240000, metadata, &startup))["data"][0]["meta"]["speculation"];
    const Json model_speculation = Json::parse(
        make_model_object("qwen", 7, 240000, metadata, &startup))["meta"]["speculation"];
    failures += check(listed_speculation["config"] == "plain" &&
                          listed_speculation["selection"] == "startup" &&
                          listed_speculation["reason"] == "nothing fits" &&
                          listed_speculation["fallback"] == "startup_plain" &&
                          model_speculation == listed_speculation,
                      "/v1/models meta.speculation shows the startup speculation and fallback");
    failures += check(!list_meta.contains("published_activations"),
                      "models list says nothing of activations a checkpoint does not describe");
    auto described                  = metadata;
    described.published_activations = {{16, 31000}, {8, 60}, {0, 2}};
    const Json described_meta =
        Json::parse(make_model_object("qwen", 7, 240000, described))["meta"]["published_activations"];
    failures += check(described_meta == Json{{"16", 31000}, {"8", 60}, {"unknown", 2}},
                      "model lookup gives the publisher's activation widths per matrix count");
    const Json error = Json::parse(make_error_body(
        ApiError{.status = 400, .message = "bad", .param = "messages", .code = "invalid"}));
    failures += check(error["error"]["param"] == "messages" && error["error"]["code"] == "invalid",
                      "OpenAI common error shape remains stable");
    return failures;
}

} // namespace

// A field the parser neither reads nor knows as neutral is accepted, and one request note lists
// such fields (the response carries it as X-NInferno-Warning); known fields add no note.
int test_unknown_fields_note() {
    Json known             = base_request();
    known["user"]          = "u";
    known["metadata"]      = Json{{"k", "v"}};
    known["service_tier"]  = "auto";
    known["prediction"]    = Json{{"type", "content"}, {"content", ""}};
    int failures           = check(parse(known).generation.notes.empty(),
                                   "standard neutral fields drew an unknown-field note");
    Json misspelt          = base_request();
    misspelt["max_token"]  = 16;
    misspelt["min_tokens"] = 4;
    misspelt["bad\nname"]  = 1;
    const auto notes       = parse(misspelt).generation.notes;
    failures += check(notes.size() == 1 && notes[0].starts_with("unknown fields ignored: ") &&
                          notes[0].find("max_token") != std::string::npos &&
                          notes[0].find("min_tokens") != std::string::npos &&
                          notes[0].find("bad\\x0aname") != std::string::npos &&
                          notes[0].find('\n') == std::string::npos,
                      "unknown fields were not listed, or a name was not escaped");
    return failures;
}

int test_message_count_limit() {
    int failures = 0;
    Json body    = base_request();
    body["messages"].push_back(Json{{"role", "assistant"}, {"content", "hi"}});
    body["messages"].push_back(Json{{"role", "user"}, {"content", "again"}});
    RequestLimits narrow = limits();
    narrow.max_messages  = 3;
    failures += check(parse_chat_completion_request(body, narrow).generation.messages.size() == 3,
                      "a request at the message limit is accepted");
    narrow.max_messages  = 2;
    const ApiError error = api_error([&] { (void)parse_chat_completion_request(body, narrow); });
    failures += check(error.status == 400 && error.code == "too_many_messages" &&
                          error.param == "messages" &&
                          error.message.find("--max-request-messages") != std::string::npos,
                      "a request over the message limit is a 400 naming the flag");
    return failures;
}

// Where a raw prompt's next one is expected to part from it.
int test_raw_prompt_history() {
    int failures = 0;
    RawPromptHistory history;
    std::vector<ninferno::TokenId> file(1000);
    std::iota(file.begin(), file.end(), 0);
    const auto typed = [&](std::size_t at, int more) {
        std::vector<ninferno::TokenId> out(file.begin(), file.begin() + static_cast<long>(at));
        for (int i = 0; i < more; ++i) { out.push_back(5000 + i); }
        out.insert(out.end(), {7, 8, 9}); // the text after the gap
        return out;
    };
    failures += check(history.parts_at(typed(800, 0)) == ninferno::kPartsAtGap,
                      "the first prompt has no neighbour");
    failures += check(history.parts_at(typed(800, 2)) == 800, "where two in a row part");
    failures += check(history.parts_at(typed(800, 5)) == 802, "and on, as more is typed");
    std::vector<ninferno::TokenId> other(900, 3);
    failures += check(history.parts_at(other) == ninferno::kPartsAtGap, "another file");
    failures += check(history.parts_at(typed(800, 6)) == 805, "the first file is still known");
    failures += check(history.parts_at(typed(100, 1)) == ninferno::kPartsNowhere,
                      "a short prompt is read in one pass");
    for (int i = 0; i < 8; ++i) {
        failures += check(history.parts_at(std::vector<ninferno::TokenId>(300, 100 + i)) ==
                              ninferno::kPartsAtGap,
                          "a file never seen");
    }
    failures += check(history.parts_at(typed(800, 7)) == ninferno::kPartsAtGap,
                      "the oldest prompts are forgotten");
    return failures;
}

// POST /v1/completions: the prompt as written, the fields it shares with Chat, its own answer.
int test_text_completions() {
    int failures          = 0;
    const auto parse_text = [](Json body) {
        body["model"] = "m";
        return parse_completion_request(body, limits());
    };
    const auto refused = [&](Json body, std::string_view param) {
        const ApiError error = api_error([&] { (void)parse_text(std::move(body)); });
        return error.status == 400 && error.param == param;
    };
    const Json text{{"prompt", "def add(a, b):"}};
    const OpenAIChatRequest plain = parse_text(text);
    failures +=
        check(plain.text_completion && plain.generation.messages.empty() &&
                  plain.generation.raw_prompt->text == "def add(a, b):" &&
                  plain.generation.raw_prompt->tokens.empty() && plain.generation.notes.empty(),
              "a text prompt is kept as written");
    failures += check(plain.generation.max_tokens == 16 && !plain.output_tokens_explicit,
                      "sixteen tokens where the request names no limit");
    const Json one = Json::array({"one"});
    failures += check(parse_text(Json{{"prompt", one}}).generation.raw_prompt->text == "one",
                      "a list of one text");
    for (const Json& ids : {Json::array({5, 7}), Json::array({Json::array({5, 7})})}) {
        const RawPrompt raw = *parse_text(Json{{"prompt", ids}}).generation.raw_prompt;
        failures += check(raw.text.empty() && raw.tokens == std::vector<ninferno::TokenId>{5, 7},
                          "token ids, alone or in a list of one");
    }
    failures += check(refused(Json::object(), "prompt") &&
                          refused(Json{{"prompt", Json::array({"a", "b"})}}, "prompt") &&
                          refused(Json{{"prompt", Json::array({1, -2})}}, "prompt") &&
                          refused(Json{{"prompt", 3}}, "prompt"),
                      "no prompt, two prompts, a bad id and a number are refused");
    for (const auto& [key, value] : {std::pair<const char*, Json>{"suffix", "return"},
                                     {"echo", true},
                                     {"best_of", 2},
                                     {"n", 2},
                                     {"logprobs", 21}}) {
        Json body = text;
        body[key] = value;
        failures += check(refused(body, key), std::string("refused: ") + key);
    }
    Json full                     = text;
    full["max_tokens"]            = 64;
    full["logprobs"]              = 2;
    full["stop"]                  = "\n\n";
    full["temperature"]           = 0;
    full["suffix"]                = nullptr;
    full["best_of"]               = 1;
    full["stream"]                = true;
    const OpenAIChatRequest asked = parse_text(full);
    failures += check(asked.stream && asked.generation.max_tokens == 64 &&
                          asked.generation.sampling.logprobs == 2U &&
                          asked.generation.stop_strings == std::vector<std::string>{"\n\n"},
                      "the fields shared with Chat");
    const ServeOptions server;
    const auto penalty = [&](const GenerationRequest& request) {
        return to_request_options(request, server, resolve_prompt_semantics(request, server), true)
            .execution.sampling.presence_penalty;
    };
    Json penalized                = text;
    penalized["presence_penalty"] = 0.5;
    failures += check(penalty(plain.generation) == 0.0F &&
                          penalty(parse_text(penalized).generation) == 0.5F &&
                          !penalty(parse(base_request()).generation),
                      "a model card's presence penalty is for chats alone");

    const OpenAIChatResponseIdentity shape = make_openai_chat_response_identity("m", true);
    GenerationOutcome outcome;
    outcome.text              = "h\u00e9y";
    outcome.completion_tokens = 2;
    outcome.finish_reason     = ninferno::FinishReason::StopToken;
    outcome.logprobs          = std::vector<ServedLogprob>{
        {.bytes = "h\u00e9", .logprob = -0.5F, .top = {{.bytes = "h\u00e9", .logprob = -0.5F}}},
        {.bytes = "y", .logprob = -1.0F, .top = {{.bytes = "z", .logprob = -0.25F}}}};
    const Json whole  = Json::parse(make_chat_completion_response(shape, outcome));
    const Json choice = whole["choices"][0];
    failures +=
        check(whole["object"] == "text_completion" &&
                  whole["id"].get<std::string>().starts_with("cmpl-") &&
                  choice["text"] == "h\u00e9y" && !choice.contains("message") &&
                  choice["finish_reason"] == "stop" && whole["usage"]["completion_tokens"] == 2,
              "the answer is a text");
    failures += check(choice["logprobs"]["tokens"] == Json::array({"h\u00e9", "y"}) &&
                          choice["logprobs"]["token_logprobs"] == Json::array({-0.5, -1.0}) &&
                          choice["logprobs"]["text_offset"] == Json::array({0, 2}) &&
                          choice["logprobs"]["top_logprobs"][1]["z"] == -0.25,
                      "log probabilities as four lists, places in characters");

    OpenAIChatStream stream(shape, true);
    (void)stream.start();
    stream.note_logprobs({outcome.logprobs->begin(), outcome.logprobs->begin() + 1});
    const Json first = parse_sse(stream.content_delta("h\u00e9"));
    stream.note_logprobs({outcome.logprobs->begin() + 1, outcome.logprobs->end()});
    const std::vector<std::string> events = stream.finish(outcome);
    const Json rest                       = parse_sse(events[0]);
    const Json last                       = parse_sse(events[1]);
    failures += check(
        first["object"] == "text_completion" && first["choices"][0]["text"] == "h\u00e9" &&
            !first["choices"][0].contains("delta") && rest["choices"][0]["text"] == "y" &&
            rest["choices"][0]["logprobs"]["text_offset"] == Json::array({2}) &&
            last["choices"][0]["text"] == "" && last["choices"][0]["finish_reason"] == "stop" &&
            parse_sse(events[2])["choices"].empty() && events.back() == "data: [DONE]\n\n",
        "the stream carries texts, and its places go on");
    return failures;
}

int main() {
    int failures = 0;
    failures += test_message_count_limit();
    failures += test_text_completions();
    failures += test_raw_prompt_history();
    failures += test_request_envelope_and_sampling();
    failures += test_standard_field_policy();
    failures += test_auto_system_shared_prefix();
    failures += test_constrained_decoding_extensions();
    failures += test_unknown_fields_note();
    failures += test_tools();
    failures += test_tool_name_diagnostics();
    failures += test_messages_and_media();
    failures += test_remote_media_gate();
    failures += test_tool_result_order();
    failures += test_reasoning_and_extensions();
    failures += test_stops_and_ranges();
    failures += test_aggregate_response();
    failures += test_stream_response();
    failures += test_stream_observations();
    failures += test_common_objects();
    if (failures == 0) { std::cout << "OpenAI Chat protocol tests passed\n"; }
    return failures == 0 ? 0 : 1;
}
