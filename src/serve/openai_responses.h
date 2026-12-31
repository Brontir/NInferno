#pragma once

// OpenAI Responses protocol adapter. Request parsing, state normalization, response encoding and
// HTTP transport live in separate translation units; only wire-independent GenerationRequest is
// passed to GenerationService.

#include "serve/openai_common.h"
#include "serve/openai_responses_store.h"
#include "serve/request.h"
#include "serve/request_json.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ninferno::serve {


struct GenerationOutcome;

struct OpenAIResponsesFunctionIdentity {
    std::string name;
    std::optional<std::string> wire_namespace;
    // A custom tool (free-form input, served as a single-string-input function): its calls are
    // custom_tool_call Items carrying that string, not function_call Items. Not part of the
    // identity: a history Item or tool_choice that names the tool either way is the same tool.
    bool custom = false;
    // The client's own tool search: its calls are tool_search_call Items. Not part of the identity.
    bool tool_search = false;

    bool operator==(const OpenAIResponsesFunctionIdentity& other) const {
        return name == other.name && wire_namespace == other.wire_namespace;
    }
};

struct OpenAIResponsesPromptRequest {
    std::string model;
    GenerationRequest generation;
    std::vector<ChatTurn> input_turns;
    std::vector<nlohmann::json> input_items;
    std::optional<std::string> instructions;
    std::optional<std::string> previous_response_id;
    std::optional<std::string> reasoning_summary;
    // The input ends in a compaction_trigger: the answer is a summary, returned as a compaction
    // Item too, which replaces the conversation in the client's next requests.
    bool compaction = false;
    // The request's prompt-cache policy, applied when the conversation is resolved: the
    // instructions, a parent's turns and the input join it only then, and the automatic boundary
    // (the end of the last input) and the system-head candidate are theirs (#313). None for a
    // request that writes no cache (input_tokens).
    std::optional<OpenAIPromptCachePolicy> cache_policy;
};

struct OpenAIResponsesCreateRequest {
    OpenAIResponsesPromptRequest prompt;
    nlohmann::json metadata    = nlohmann::json::object();
    nlohmann::json tools       = nlohmann::json::array();
    nlohmann::json tool_choice = "auto";
    // The accepted text.format, echoed in the Response object.
    nlohmann::json text_format = nlohmann::json{{"type", "text"}};
    // Responses beta namespace tools are flattened for the Engine and restored only at the wire
    // boundary. Never infer a namespace by splitting an Engine function name.
    std::unordered_map<std::string, OpenAIResponsesFunctionIdentity> tool_identities;
    std::optional<int> requested_max_output_tokens;
    std::optional<int> max_tool_calls;
    bool parallel_tool_calls                 = true;
    bool store                               = true;
    bool stream                              = false;
    bool include_reasoning_encrypted_content = false;
    // include "message.output_text.logprobs", and top_logprobs (echoed in the response).
    bool include_logprobs                    = false;
    int top_logprobs                         = 0;
};

struct OpenAIResponsesResolvedPrompt {
    GenerationRequest generation;
    OpenAIResponseContext parent;
    std::optional<std::string> session_key;
    ContextCacheHints cache_hints;
    bool preserve_thinking_semantic_change = false;
};

struct OpenAIResponsesRuntimeValues {
    float temperature       = 1.0F;
    float top_p             = 1.0F;
    int cached_input_tokens = 0;
};

struct BuiltOpenAIResponse {
    nlohmann::json body;
    std::vector<nlohmann::json> output_items;
    std::vector<ChatTurn> output_history;
};

OpenAIResponsesCreateRequest
parse_openai_responses_create_request(const RequestJson& body, const RequestLimits& limits,
                                      bool auto_system_shared_prefix = true);

OpenAIResponsesPromptRequest
parse_openai_responses_input_tokens_request(const RequestJson& body, const RequestLimits& limits);

OpenAIResponsesResolvedPrompt
resolve_openai_responses_prompt(const OpenAIResponsesPromptRequest& request,
                                OpenAIResponsesStore& store, std::optional<std::string> response_id,
                                bool store_response);

BuiltOpenAIResponse make_openai_response_object(const std::string& id, std::int64_t created_at,
                                                const OpenAIResponsesCreateRequest& request,
                                                const OpenAIResponsesRuntimeValues& runtime,
                                                const GenerationOutcome& outcome);

std::string make_openai_response_input_tokens_body(int input_tokens);

// A compaction Item's encrypted_content. Clients pass it back unread; it is this server's text, not
// encrypted, behind a mark that tells it from another server's.
std::string openai_compaction_content(std::string_view summary);
std::optional<std::string> openai_compaction_summary(std::string_view encrypted_content);

struct OpenAIResponsesStreamFinish {
    BuiltOpenAIResponse response;
    std::vector<std::string> events_before_terminal;
};

class OpenAIResponsesEventStream {
public:
    OpenAIResponsesEventStream(std::string response_id, std::int64_t created_at,
                               OpenAIResponsesCreateRequest request,
                               OpenAIResponsesRuntimeValues runtime);
    ~OpenAIResponsesEventStream();
    OpenAIResponsesEventStream(OpenAIResponsesEventStream&&) noexcept;
    OpenAIResponsesEventStream& operator=(OpenAIResponsesEventStream&&) noexcept;

    OpenAIResponsesEventStream(const OpenAIResponsesEventStream&)            = delete;
    OpenAIResponsesEventStream& operator=(const OpenAIResponsesEventStream&) = delete;

    std::vector<std::string> start();
    std::vector<std::string> reasoning_delta(const std::string& text);
    std::vector<std::string> content_delta(const std::string& text);
    OpenAIResponsesStreamFinish finish(const GenerationOutcome& outcome);
    std::string terminal(const BuiltOpenAIResponse& response);
    std::string failed(const ApiError& error);

private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace ninferno::serve
