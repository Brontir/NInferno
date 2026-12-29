// The shared chat layer: conventions resolved from template markers, every tool-call syntax
// (parser, streaming decoder and structural tag agree on one language) and the generic
// tokenizer's boundary encoding and per-token bytes.

#include "chat/conventions.h"
#include "chat/tool_calls.h"
#include "structured/constraint.h"
#include "structured/request_constraint.h"
#include "text/hf_token_codec.h"
#include "text/tokenizer.h"

#include "support/tiny_hf_tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using Json = nlohmann::json;
using ninferno::ChatRole;
using ninferno::ToolCallConstraintTool;
using ninferno::ToolCallRequirement;
using ninferno::chat::ToolCallFormat;

int check(bool condition, const std::string& message) {
    if (condition) { return 0; }
    std::cerr << "FAIL: " << message << '\n';
    return 1;
}

std::string tool_definition(const std::string& name, const Json& parameters) {
    return Json{{"type", "function"},
                {"function", Json{{"name", name}, {"parameters", parameters}}}}
        .dump();
}

const Json kWeatherSchema = Json::parse(R"({"type":"object","properties":{
    "city":{"type":"string"},"days":{"type":"integer"}},"required":["city","days"],
    "additionalProperties":false})");

std::shared_ptr<const ninferno::chat::ToolCallOutputContract> contract(ToolCallFormat format) {
    const std::vector<std::string> tools = {tool_definition("weather", kWeatherSchema),
                                            tool_definition("note", Json{{"type", "object"}})};
    return ninferno::chat::build_tool_call_output_contract(tools, true, format);
}

// #578: gpt-oss under tool_choice none addresses tools of its own ("to=tool file"). Under a
// discarded contract that message is a call the turn refuses, cut and never shown; under an
// ordinary contract it is no call of a declared function, and stays text.
int test_harmony_any_recipient_under_none() {
    int failures                         = 0;
    const std::vector<std::string> tools = {tool_definition("weather", kWeatherSchema)};
    const std::string invented           = "<|start|>assistant<|channel|>commentary to=tool file "
                                           "<|constrain|>json<|message|>{\"action\": \"read\"}<|call|>";
    const auto run                       = [&](bool discarded, const std::string& text) {
        ninferno::chat::ToolCallOutputDecoder decoder(
            ninferno::chat::build_tool_call_output_contract(tools, true, ToolCallFormat::Harmony,
                                                                                  discarded),
            64);
        std::string visible = decoder.feed(text);
        auto end            = decoder.finish();
        end.content         = visible + end.content;
        return end;
    };
    const auto refused = run(true, invented);
    failures += check(refused.content.empty() && refused.tool_calls.size() == 1 &&
                          refused.tool_calls[0].name == "tool",
                      "an invented recipient under none was shown: " + refused.content);
    const auto python = run(true, "<|start|>assistant to=python<|channel|>commentary "
                                  "<|message|>{\"code\": \"1\"}<|call|>");
    failures += check(python.content.empty() && python.tool_calls.size() == 1,
                      "a role recipient under none was shown: " + python.content);
    // Built-in tools as gpt-oss writes them: code on the analysis channel, not JSON.
    for (const std::string& builtin :
         {std::string("<|start|>assistant<|channel|>analysis to=python code<|message|>print(1)"
                      "<|call|>"),
          std::string("<|start|>assistant to=python<|channel|>commentary code<|message|>"
                      "import os\nprint(os.getcwd())")}) {
        const auto cut = run(true, builtin);
        failures += check(cut.content.empty() && cut.tool_calls.size() == 1 &&
                              cut.tool_calls[0].name == "python",
                          "a built-in tool's code under none was shown: " + cut.content);
    }
    // The answer after a refused call's <|end|> is the answer; code that opens with { is code.
    const auto answered =
        run(true, "<|start|>assistant<|channel|>analysis to=python code<|message|>print(1)<|end|>"
                  "<|start|>assistant<|channel|>final<|message|>The answer.");
    failures += check(answered.content == "The answer." && answered.tool_calls.size() == 1,
                      "the answer after a refused call was lost: " + answered.content);
    // Only a final message ending the output is the answer: one followed by another call, or an
    // output ending in analysis or a cut header, leaves none of the markup as text.
    for (const std::string& tail :
         {std::string("<|start|>assistant<|channel|>final<|message|>Answer.<|end|>"
                      "<|start|>assistant<|channel|>commentary to=x <|constrain|>json"
                      "<|message|>{\"a\": 1}<|call|>"),
          std::string("<|start|>assistant<|channel|>analysis<|message|>thinking"),
          std::string("<|start|>assistant<|channel|>fin")}) {
        const auto ended = run(true, "<|start|>assistant<|channel|>analysis to=python code"
                                     "<|message|>print(1)<|end|>" +
                                         tail);
        failures += check(ended.content.empty() && !ended.tool_calls.empty(),
                          "markup after a refused call was shown: " + ended.content);
    }
    const auto braces = run(true, "<|start|>assistant to=python<|channel|>commentary code"
                                  "<|message|>{1, 2}<|call|>");
    failures += check(braces.content.empty() && braces.tool_calls.size() == 1,
                      "code opening with a brace under none was shown: " + braces.content);
    const auto kept = run(false, invented);
    failures += check(kept.content == invented && kept.tool_calls.empty(),
                      "an invented recipient became a call of an ordinary turn");
    const auto declared = run(true, "<|start|>assistant<|channel|>commentary to=functions.weather "
                                    "<|constrain|>json<|message|>{\"city\": \"Oslo\"}<|call|>");
    failures += check(declared.content.empty() && declared.tool_calls.size() == 1 &&
                          declared.tool_calls[0].name == "weather",
                      "a declared call under none changed");
    return failures;
}

int test_conventions() {
    int failures = 0;
    using ninferno::chat::resolve_conventions;
    const auto qwen = resolve_conventions(
        "<|im_start|>{{ m }}<|im_end|><think></think><tool_call>\n<function=x>");
    failures += check(qwen.turns && qwen.turns->name == "chatml", "chatml turns");
    failures += check(qwen.reasoning && qwen.reasoning->close == "</think>", "think reasoning");
    failures += check(qwen.tools.format == ToolCallFormat::QwenXml, "qwen xml tools");
    failures += check(qwen.tools.response_boundary == "\n</tool_response>", "qwen boundary");

    const auto hermes =
        resolve_conventions("<|im_start|>x<|im_end|><think></think><tool_call>{json}</tool_call>");
    failures += check(hermes.tools.format == ToolCallFormat::HermesJson, "hermes tools");

    const auto gemma = resolve_conventions(
        "<|turn>model\n<|channel>thought\n<channel|><turn|><|tool_call>call:<tool_call|>");
    failures += check(gemma.turns && gemma.turns->role("model") == ChatRole::Assistant,
                      "gemma model role");
    failures += check(gemma.reasoning && gemma.reasoning->open == "<|channel>thought" &&
                          gemma.reasoning->close == "<channel|>",
                      "gemma channel reasoning");
    failures += check(gemma.tools.format == ToolCallFormat::Gemma4, "gemma tools");
    // The markers a refused call turn must not write: the call and tool-result markers, and the
    // reasoning markers apart (none for a template whose answer opens with a header).
    failures += check(gemma.non_answer_markers() ==
                              std::vector<std::string>{"<|tool_call>", "<tool_call|>",
                                                       "<|tool_response>", "<tool_response|>"} &&
                          gemma.reasoning_markers() ==
                              std::vector<std::string>{"<|channel>thought", "<channel|>"},
                      "gemma non-answer markers");
    failures += check(hermes.non_answer_markers() ==
                          std::vector<std::string>{"<tool_call>", "</tool_call>", "<tool_response>",
                                                   "</tool_response>"},
                      "hermes non-answer markers");

    const auto llama = resolve_conventions(
        "<|start_header_id|>user<|end_header_id|>\n\nhi<|eot_id|>");
    failures += check(llama.turns && llama.turns->header_end == "<|end_header_id|>\n\n" &&
                          !llama.reasoning && llama.tools.format == ToolCallFormat::None,
                      "llama3 turns only");

    // Llama 3.1's own template writes a call as the reply: '{"name": "' + name + '", ' and
    // '"parameters": ' + arguments.
    const auto llama_tools = resolve_conventions(
        "<|start_header_id|>assistant<|end_header_id|>\n\n{{- '{\"name\": \"' + name + '\", ' "
        "}}{{- '\"parameters\": ' }}<|eot_id|>");
    failures += check(llama_tools.turns && llama_tools.turns->name == "llama3" &&
                          llama_tools.tools.format == ToolCallFormat::Llama3Json,
                      "llama3 json tools");
    // Qwen3 writes '<tool_call>\n{"name": "' too: the first matching format wins.
    const auto qwen3 = resolve_conventions(
        "<|im_start|>x<|im_end|><tool_call>\n{\"name\": \"x\", \"arguments\": ");
    failures += check(qwen3.tools.format == ToolCallFormat::HermesJson, "qwen3 stays hermes");

    // gpt-oss (harmony): role headers carry the channel, reasoning is the analysis channel and
    // the answer's final-channel header is dropped from the content.
    const auto harmony = resolve_conventions(
        "<|start|>system<|message|>x<|end|><|start|>assistant<|channel|>analysis<|message|>t"
        "<|end|><|start|>assistant<|channel|>final<|message|>a<|end|><|start|>assistant to="
        "{{ name }}<|channel|>commentary json<|message|>{}<|call|><|start|>functions.f to="
        "assistant<|channel|>commentary<|message|>r<|end|>");
    failures += check(harmony.turns && harmony.turns->name == "harmony" &&
                          harmony.turns->role("assistant<|channel|>final") == ChatRole::Assistant,
                      "harmony turns");
    failures += check(harmony.reasoning && harmony.reasoning->close == "<|end|>" &&
                          harmony.reasoning->content_open.size() == 2,
                      "harmony analysis reasoning");
    failures += check(harmony.tools.format == ToolCallFormat::Harmony, "harmony tools");
    failures += check(harmony.reasoning_markers().empty() && harmony.non_answer_markers().empty(),
                      "harmony answer header shares the reasoning markers' tokens");

    // Generation stops come from the matched turn markup, the tool hand-off among them. A close
    // that ends one message of a reply (harmony's <|end|>) and the reasoning markers are inside a
    // reply, never stops.
    using Stops = std::vector<std::string>;
    failures +=
        check(harmony.generation_stops() == Stops{"<|return|>", "<|call|>", "<|endoftext|>"},
              "harmony stops");
    failures += check(harmony.within_reply("<|end|>") && !harmony.within_reply("<|return|>"),
                      "harmony <|end|> is within a reply");
    failures += check(gemma.generation_stops() == Stops{"<turn|>", "<|tool_response>", "<eos>"},
                      "gemma stops");
    failures += check(!gemma.within_reply("<turn|>") && gemma.within_reply("<channel|>"),
                      "gemma turn close ends the reply, the channel close does not");
    failures += check(qwen.generation_stops() == Stops{"<|im_end|>", "<|endoftext|>"} &&
                          qwen.within_reply("</think>") && !qwen.within_reply("<|im_end|>"),
                      "chatml stops");
    const auto unknown = resolve_conventions("{{ messages }}");
    failures += check(unknown.generation_stops().empty() && !unknown.within_reply("<|end|>") &&
                          !ninferno::chat::generic_generation_stops().empty(),
                      "an unknown template has no stops of its own");

    // OLMo 3: chatml turns (tool results as "environment"), Python-style calls.
    const auto olmo = resolve_conventions(
        "<|im_start|>environment\nr<|im_end|><function_calls>f(a=1)</function_calls>");
    failures += check(olmo.turns && olmo.turns->role("environment") == ChatRole::Tool &&
                          olmo.tools.format == ToolCallFormat::Pythonic,
                      "olmo pythonic tools");

    // Granite 3.x: <|tool_call|> then a JSON list (not Gemma 4's <|tool_call>).
    const auto granite = resolve_conventions(
        "<|start_of_role|>available_tools<|end_of_role|>respond only with <|tool_call|> followed "
        "by a JSON list");
    failures += check(granite.tools.format == ToolCallFormat::GraniteJson, "granite tools");

    const auto mistral = resolve_conventions("[INST]x[/INST][TOOL_CALLS]");
    failures += check(!mistral.turns && mistral.tools.format == ToolCallFormat::MistralJson,
                      "mistral tools without turn markup");
    // Mistral's reasoning models (Ministral 3 Reasoning, Mistral 5 Nano): the reasoning between
    // [THINK] and [/THINK], both special tokens, and the answer right behind.
    const auto thinker =
        resolve_conventions("[INST]x[/INST][THINK]{{ r }}[/THINK]{{ c }}[TOOL_CALLS]f[ARGS]{}");
    failures += check(thinker.reasoning && thinker.reasoning->name == "mistral_think" &&
                          thinker.tools.format == ToolCallFormat::MistralJson,
                      "mistral reasoning");
    if (thinker.reasoning) {
        const auto split = ninferno::chat::split_reasoning(
            "[THINK]Two sentences.[/THINK]Air scatters blue light.", *thinker.reasoning);
        failures += check(split.opened && split.closed && split.reasoning == "Two sentences." &&
                              split.content == "Air scatters blue light.",
                          "mistral reasoning split");
    }

    // A start/message template whose assistant reasons in a message to itself (Muse Glimmer:
    // generation prompt "<|start|>assistant"; the model writes " to=self<|message|>", reasons,
    // ends that message with <|eom|> and answers in "<|start|>assistant to=user<|message|>").
    const auto muse = resolve_conventions(
        "<|start|>system<|message|>x<|eot|>{%- if r -%}<|start|>assistant to=self<|message|>"
        "{{ r }}<|eom|>{%- endif -%}<|start|>assistant to={{ recipient }}<|message|>{{ c }}<|eot|>");
    failures += check(muse.turns && muse.turns->name == "start_message" &&
                          muse.turns->header_end == "<|message|>" &&
                          muse.turns->close == "<|eot|>",
                      "start/message turns");
    failures += check(muse.reasoning && muse.reasoning->name == "self_recipient" &&
                          muse.reasoning->close == muse.reasoning->canonical_close,
                      "self-recipient reasoning");
    if (muse.reasoning) {
        const auto split = ninferno::chat::split_reasoning(
            " to=self<|message|>Two sentences. Rayleigh.<|eom|><|start|>assistant to=user"
            "<|message|>Air scatters blue light more.",
            *muse.reasoning);
        failures += check(split.opened && split.closed &&
                              split.reasoning == "Two sentences. Rayleigh." &&
                              split.content == "Air scatters blue light more.",
                          "self-recipient split");
        const auto open_only =
            ninferno::chat::split_reasoning(" to=self<|message|>Still thinking", *muse.reasoning);
        failures += check(open_only.opened && !open_only.closed &&
                              open_only.reasoning == "Still thinking" && open_only.content.empty(),
                          "unclosed reasoning keeps no answer");
        // An answer without reasoning continues the generation prompt's header.
        const auto direct =
            ninferno::chat::split_reasoning(" to=user<|message|>Blue light.", *muse.reasoning);
        failures += check(!direct.opened && direct.content == "Blue light.",
                          "self-recipient answer without reasoning drops its header");
        // A budget that ends inside the answer's header leaves no answer; plain text stays.
        const auto cut = ninferno::chat::split_reasoning(
            " to=self<|message|>R.<|eom|><|start|>assistant to=user", *muse.reasoning);
        failures += check(cut.closed && cut.reasoning == "R." && cut.content.empty(),
                          "answer header cut by the budget became content");
        const auto cut_direct = ninferno::chat::split_reasoning(" to=user", *muse.reasoning);
        failures += check(cut_direct.content.empty(), "direct answer header cut became content");
        failures +=
            check(!ninferno::chat::is_cut_content_header(" to", muse.reasoning->content_open),
                  "a plain-text header prefix was dropped");
        // Reasoning ends at <|eom|> whatever message follows: a call is addressed to its function.
        const auto then_call = ninferno::chat::split_reasoning(
            " to=self<|message|>Need weather.<|eom|><|start|>assistant to=weather<|message|>"
            "<atem:function_calls>",
            *muse.reasoning);
        failures += check(then_call.closed && then_call.reasoning == "Need weather." &&
                              then_call.content ==
                                  "<|start|>assistant to=weather<|message|><atem:function_calls>",
                          "self-recipient reasoning before a call");
    }
    // Muse Glimmer's ATEM tool calls: its template writes <atem:function_calls> blocks.
    const auto atem = resolve_conventions(
        "<|start|>assistant to=self<|message|>r<|eom|><|start|>assistant to={{ name }}<|message|>"
        "<atem:function_calls>\n<atem:invoke name=\"{{ name }}\">\n</atem:invoke>\n"
        "</atem:function_calls><|eot|>");
    failures += check(atem.tools.format == ToolCallFormat::Atem, "atem tools");
    if (qwen.reasoning) {
        const auto split =
            ninferno::chat::split_reasoning("<think>\nplan\n</think>\n\nanswer", *qwen.reasoning);
        failures += check(split.closed && split.reasoning == "plan\n" &&
                              split.content == "\n\nanswer",
                          "think split");
        const auto plain = ninferno::chat::split_reasoning("just an answer", *qwen.reasoning);
        failures += check(!plain.opened && plain.content == "just an answer", "no reasoning");
    }

    const auto markers = gemma.structural_markers();
    failures += check(std::find(markers.begin(), markers.end(), "<|\"|>") != markers.end(),
                      "gemma string quote is structural");
    return failures;
}

struct ParseCase {
    ToolCallFormat format;
    std::string text;
    bool structured;
    std::string content;
    std::vector<std::pair<std::string, Json>> calls;
};

int test_parsers() {
    int failures = 0;
    const std::vector<ParseCase> cases = {
        {ToolCallFormat::HermesJson,
         "Checking.\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Kyiv\", "
         "\"days\": 3}}\n</tool_call>",
         true,
         "Checking.",
         {{"weather", Json{{"city", "Kyiv"}, {"days", 3}}}}},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"note\", \"arguments\": \"{\\\"a\\\": 1}\"}\n</tool_call>\n"
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Lviv\", \"days\": 1}}"
         "\n</tool_call>",
         true,
         "",
         {{"note", Json{{"a", 1}}}, {"weather", Json{{"city", "Lviv"}, {"days", 1}}}}},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {",
         false,
         "",
         {}},
        // An undeclared name is still a call: the client answers an unknown tool.
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"launch\", \"arguments\": {}}\n</tool_call>",
         true,
         "",
         {{"launch", Json::object()}}},
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:weather{city:<|\"|>Kyiv, UA<|\"|>,days:3}<tool_call|>",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv, UA"}, {"days", 3}}}}},
        {ToolCallFormat::Gemma4,
         "Let me note.<|tool_call>call:note{tags:[<|\"|>a<|\"|>,<|\"|>b<|\"|>],deep:{on:true,"
         "n:null},x:1.5}<tool_call|><|tool_call>call:weather{city:<|\"|>Rome<|\"|>,days:2}"
         "<tool_call|>",
         true,
         "Let me note.",
         {{"note", Json::parse(R"({"tags":["a","b"],"deep":{"on":true,"n":null},"x":1.5})")},
          {"weather", Json{{"city", "Rome"}, {"days", 2}}}}},
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:weather{city:<|\"|>Kyiv}<tool_call|>",
         false,
         "",
         {}},
        // 4-bit Gemma 4 drops the call keyword and keeps its colon.
        {ToolCallFormat::Gemma4,
         "<|tool_call>:weather{city:<|\"|>Kyiv<|\"|>,days:3}<tool_call|>",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv"}, {"days", 3}}}}},
        // JSON written into Gemma's syntax: quoted keys and a quoted string are JSON's (vLLM
        // #71397); a bare value closed with an unpaired <|"|> is the value (vLLM #70354).
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:read_file{\"path\": \"a.py\", \"start_line\": 400,"
         "status:pending<|\"|>}<tool_call|>",
         true,
         "",
         {{"read_file", Json{{"path", "a.py"}, {"start_line", 400}, {"status", "pending"}}}}},
        // A JSON string keeps its commas, brackets and escaped quotes.
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:search{\"query\": \"Paris, France\", \"q2\": \"a}]b \\\"x\\\"\"}"
         "<tool_call|>",
         true,
         "",
         {{"search", Json{{"query", "Paris, France"}, {"q2", "a}]b \"x\""}}}}},
        // A JSON key keeps its colons and escapes.
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:f{\"urn:id\": 1, \"a\\\"b\": 2}<tool_call|>",
         true,
         "",
         {{"f", Json{{"urn:id", 1}, {"a\"b", 2}}}}},
        // A quote left open, or closed by an unescaped last backslash, reads as before.
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:f{q:\"abc, n:1}<tool_call|>",
         true,
         "",
         {{"f", Json{{"q", "\"abc"}, {"n", 1}}}}},
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:f{path:\"C:\\dir\\\", n:1}<tool_call|>",
         true,
         "",
         {{"f", Json{{"path", "\"C:\\dir\\\""}, {"n", 1}}}}},
        {ToolCallFormat::Gemma4,
         "<|tool_call>weather{city:<|\"|>Kyiv<|\"|>}<tool_call|>",
         false,
         "",
         {}},
        // A complete call whose turn ended in or before its closer is kept (Hermes, Gemma 4).
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Kyiv\", \"days\": 3}}"
         "\n</tool",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv"}, {"days", 3}}}}},
        {ToolCallFormat::HermesJson,
         "Checking.\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Kyiv\", "
         "\"days\": 3}}\n",
         true,
         "Checking.",
         {{"weather", Json{{"city", "Kyiv"}, {"days", 3}}}}},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Kyiv\", \"days\": 3}}"
         "\nok",
         false,
         "",
         {}},
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:weather{city:<|\"|>Kyiv<|\"|>,days:3}",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv"}, {"days", 3}}}}},
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:weather{city:<|\"|>Kyiv<|\"|>,days:3} done",
         false,
         "",
         {}},
        {ToolCallFormat::MistralJson,
         "[TOOL_CALLS]weather[ARGS]{\"city\": \"Oslo\", \"days\": 5}",
         true,
         "",
         {{"weather", Json{{"city", "Oslo"}, {"days", 5}}}}},
        {ToolCallFormat::MistralJson,
         "[TOOL_CALLS][{\"name\": \"note\", \"arguments\": {\"t\": \"x\"}}]",
         true,
         "",
         {{"note", Json{{"t", "x"}}}}},
        // Mistral 5 Nano leaves out a list's ']' now and then: put back where it can only stand
        // there, with the calls after it kept.
        {ToolCallFormat::MistralJson,
         "[TOOL_CALLS]note[ARGS]{\"ops\": [{\"op\": \"init\", \"items\": [\"a ]\", \"b\"}]}"
         "[TOOL_CALLS]weather[ARGS]{\"city\": \"Oslo\"}",
         true,
         "",
         {{"note", Json::parse(R"({"ops":[{"op":"init","items":["a ]","b"]}]})")},
          {"weather", Json{{"city", "Oslo"}}}}},
        {ToolCallFormat::MistralJson,
         "[TOOL_CALLS]note[ARGS]{\"list\": [{\"a\": 1}}",
         true,
         "",
         {{"note", Json::parse(R"({"list":[{"a":1}]})")}}},
        {ToolCallFormat::MistralJson,
         "[TOOL_CALLS]note[ARGS]{\"list\": [\"a\"}, \"op\": \"init\"}",
         false,
         "",
         {}},
        {ToolCallFormat::MistralJson, "[TOOL_CALLS]note[ARGS]{\"l\": [[1, 2]}", false, "", {}},
        {ToolCallFormat::MistralJson, "[TOOL_CALLS]note[ARGS]{\"l\": [\"a\", \"b", false, "", {}},
        // A remark between two calls keeps both; one that leads to no whole call keeps the text.
        {ToolCallFormat::MistralJson,
         "[TOOL_CALLS]weather[ARGS]{\"city\": \"Oslo\"}\nAnd a note:\n[TOOL_CALLS]note[ARGS]{}",
         true,
         "And a note:",
         {{"weather", Json{{"city", "Oslo"}}}, {"note", Json::object()}}},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"note\", \"arguments\": {}}\n</tool_call>\nThen:\n"
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\"}}\n</tool_call>",
         true,
         "Then:",
         {{"note", Json::object()}, {"weather", Json{{"city", "Oslo"}}}}},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"note\", \"arguments\": {}}\n</tool_call>\nThen:\n<tool_call>x",
         false,
         "",
         {}},
        {ToolCallFormat::Llama3Json,
         "{\"name\": \"weather\", \"parameters\": {\"city\": \"Kyiv\", \"days\": 3}}",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv"}, {"days", 3}}}}},
        {ToolCallFormat::Llama3Json,
         "Sure.\n{\"name\": \"note\", \"parameters\": {\"t\": \"}\"}}; {\"name\": \"weather\", "
         "\"parameters\": {\"city\": \"Rome\", \"days\": 2}}",
         true,
         "Sure.",
         {{"note", Json{{"t", "}"}}}, {"weather", Json{{"city", "Rome"}, {"days", 2}}}}},
        {ToolCallFormat::Llama3Json,
         "<|python_tag|>{\"name\": \"weather\", \"parameters\": {\"city\": \"Kyiv\"}}",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv"}}}}},
        {ToolCallFormat::Llama3Json,
         "{\"name\": \"weather\", \"parameters\": {\"city\": ",
         false,
         "",
         {}},
        // Llama 3's call opens like any JSON answer: only a declared name makes it a call.
        {ToolCallFormat::Llama3Json, "{\"name\": \"launch\", \"parameters\": {}}", false, "", {}},
        {ToolCallFormat::Harmony,
         "<|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json"
         "<|message|>{\"city\": \"Kyiv\", \"days\": 3}",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv"}, {"days", 3}}}}},
        {ToolCallFormat::Harmony,
         "<|start|>assistant to=functions.note<|channel|>commentary json<|message|>{\"t\": \"x\"}"
         "<|call|>",
         true,
         "",
         {{"note", Json{{"t", "x"}}}}},
        {ToolCallFormat::Harmony,
         "<|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json"
         "<|message|>{\"city\": ",
         false,
         "",
         {}},
        {ToolCallFormat::Harmony,
         "<|start|>assistant<|channel|>final<|message|>{\"city\": \"Kyiv\"}",
         false,
         "",
         {}},
        {ToolCallFormat::Pythonic,
         "Let me check.<function_calls>weather(city=\"Kyiv, UA\", days=3)\nnote(t='x y', "
         "deep={\"on\": true}, flag=True, none=None)</function_calls>",
         true,
         "Let me check.",
         {{"weather", Json{{"city", "Kyiv, UA"}, {"days", 3}}},
          {"note", Json::parse(R"({"t":"x y","deep":{"on":true},"flag":true,"none":null})")}}},
        {ToolCallFormat::Pythonic,
         "<function_calls>weather(city=\"Rome\", days=2)",
         true,
         "",
         {{"weather", Json{{"city", "Rome"}, {"days", 2}}}}},
        {ToolCallFormat::Pythonic,
         "<function_calls>weather(city=\"Rome\", days=)</function_calls>",
         false,
         "",
         {}},
        // A positional argument has no name to give it: not a call (was the key "\"Paris\",
        // units").
        {ToolCallFormat::Pythonic,
         "<function_calls>weather(\"Paris\", units=\"c\")</function_calls>",
         false,
         "",
         {}},
        // The close marker and a parenthesis inside string arguments stay in them.
        {ToolCallFormat::Pythonic,
         "<function_calls>note(t=\"see </function_calls> (x)\")\nnote(t='a b',)</function_calls>",
         true,
         "",
         {{"note", Json{{"t", "see </function_calls> (x)"}}}, {"note", Json{{"t", "a b"}}}}},
        {ToolCallFormat::Pythonic,
         "<function_calls>note()</function_calls>",
         true,
         "",
         {{"note", Json::object()}}},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"note\", \"arguments\": {\"t\": \"ends with </tool_call> "
         "here\"}}"
         "\n</tool_call>",
         true,
         "",
         {{"note", Json{{"t", "ends with </tool_call> here"}}}}},
        {ToolCallFormat::GraniteJson,
         "<|tool_call|>[{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 5}}, "
         "{\"name\": \"note\", \"arguments\": {\"t\": \"]\"}}]",
         true,
         "",
         {{"weather", Json{{"city", "Oslo"}, {"days", 5}}}, {"note", Json{{"t", "]"}}}}},
        {ToolCallFormat::GraniteJson,
         "Checking.<|tool_call|>[{\"name\": \"weather\", \"arguments\": {\"city\": \"Kyiv\"}}]"
         "<|tool_call|>[{\"name\": \"note\", \"arguments\": {}}]",
         true,
         "Checking.",
         {{"weather", Json{{"city", "Kyiv"}}}, {"note", Json::object()}}},
        {ToolCallFormat::GraniteJson,
         "<|tool_call|>{\"name\": \"weather\", \"arguments\": {}}",
         false,
         "",
         {}},
        {ToolCallFormat::GraniteJson,
         "<|tool_call|>[{\"name\": \"weather\", \"arguments\": {",
         false,
         "",
         {}},
        // ATEM: a call right after the generation prompt continues its header.
        {ToolCallFormat::Atem,
         " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n"
         "<atem:parameter name=\"city\">Kyiv, UA</atem:parameter>\n"
         "<atem:parameter name=\"days\">3</atem:parameter>\n</atem:invoke>\n"
         "</atem:function_calls>",
         true,
         "",
         {{"weather", Json{{"city", "Kyiv, UA"}, {"days", 3}}}}},
        // Two calls, one message each; strings as is, objects as JSON.
        {ToolCallFormat::Atem,
         "Checking.<|start|>assistant to=note<|message|><atem:function_calls>\n"
         "<atem:invoke name=\"note\">\n<atem:parameter name=\"t\"> x y \n</atem:parameter>\n"
         "<atem:parameter name=\"deep\">{\"on\": true}</atem:parameter>\n</atem:invoke>\n"
         "</atem:function_calls><|eom|><|start|>assistant to=weather<|message|>"
         "<atem:function_calls>\n<atem:invoke name=\"weather\">\n"
         "<atem:parameter name=\"city\"> Rome </atem:parameter>\n"
         "<atem:parameter name=\"days\"> 2 </atem:parameter>\n</atem:invoke>\n"
         "</atem:function_calls>",
         true,
         "Checking.",
         {{"note", Json::parse(R"({"t":" x y \n","deep":{"on":true}})")},
          {"weather", Json{{"city", " Rome "}, {"days", 2}}}}},
        // A parameter named "" (a schema may declare that key) is kept.
        {ToolCallFormat::Atem,
         " to=note<|message|><atem:function_calls>\n<atem:invoke name=\"note\">\n"
         "<atem:parameter name=\"\">x</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
         true,
         "",
         {{"note", Json{{"", "x"}}}}},
        // The recipient must be the invoked function.
        {ToolCallFormat::Atem,
         " to=note<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n"
         "</atem:invoke>\n</atem:function_calls>",
         false,
         "",
         {}},
        // Cut off before the block closes.
        {ToolCallFormat::Atem,
         " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n"
         "<atem:parameter name=\"city\">Ky",
         false,
         "",
         {}},
        // A block without its message header.
        {ToolCallFormat::Atem,
         "<atem:function_calls>\n<atem:invoke name=\"weather\">\n</atem:invoke>\n"
         "</atem:function_calls>",
         false,
         "",
         {}},
    };
    for (std::size_t index = 0; index < cases.size(); ++index) {
        const ParseCase& item = cases[index];
        const std::string label =
            std::string(ninferno::chat::tool_call_format_name(item.format)) + " case " +
            std::to_string(index);
        const auto parsed = ninferno::chat::tool_call_syntax(item.format)
                                .parse(item.text, 64, *contract(item.format));
        failures += check(parsed.is_tool_call_response == item.structured, label + " structured");
        if (!item.structured) {
            failures += check(parsed.content == item.text, label + " restores the text");
            continue;
        }
        failures += check(parsed.content == item.content, label + " content");
        failures += check(parsed.tool_calls.size() == item.calls.size(), label + " call count");
        for (std::size_t call = 0; call < std::min(parsed.tool_calls.size(), item.calls.size());
             ++call) {
            failures += check(parsed.tool_calls[call].name == item.calls[call].first,
                              label + " name");
            failures += check(Json::parse(parsed.tool_calls[call].arguments_json) ==
                                  item.calls[call].second,
                              label + " arguments " + parsed.tool_calls[call].arguments_json);
        }
    }
    return failures;
}

// The streaming decoder publishes the text before the call and keeps the call structural, one
// byte at a time.
int test_streaming_decoder() {
    int failures = 0;
    ninferno::chat::ToolCallOutputDecoder decoder(contract(ToolCallFormat::Gemma4), 64);
    const std::string text =
        "Sure.\n<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,days:1}<tool_call|>";
    std::string visible;
    for (const char byte : text) { visible += decoder.feed(std::string_view(&byte, 1)); }
    auto terminal = decoder.finish();
    failures += check(visible == "Sure.", "gemma decoder visible text: " + visible);
    failures += check(terminal.content.empty() && terminal.tool_calls.size() == 1 &&
                          terminal.tool_calls[0].name == "weather",
                      "gemma decoder structured call");

    // The output limit cut the second Gemma call off: the first is kept, the cut one dropped.
    ninferno::chat::ToolCallOutputDecoder cut(contract(ToolCallFormat::Gemma4), 64);
    (void)cut.feed("<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,days:1}<tool_call|>"
                   "<|tool_call>call:weather{city:<|\"|>Ber");
    const auto cut_end = cut.finish(true);
    failures += check(cut_end.tool_calls.size() == 1 && cut_end.content.empty() &&
                          cut_end.diagnostics.cut_calls_dropped == 1,
                      "gemma decoder lost the call before a cut-off call");
    // A lone Gemma call the limit cut off is dropped, not shown as markup (#291), also while
    // the name itself was cut; prose after the marker that names no declared tool stays text.
    for (const std::string lone : {std::string("<|tool_call>call:weather{city:<|\"|>Os"),
                                   std::string("<|tool_call>call:wea"),
                                   std::string("<|tool_call>:weather{city:<|\"|>Os")}) {
        ninferno::chat::ToolCallOutputDecoder decoder_lone(contract(ToolCallFormat::Gemma4), 64);
        const std::string shown_lone = decoder_lone.feed(lone);
        const auto lone_end          = decoder_lone.finish(true);
        failures += check(shown_lone.empty() && lone_end.content.empty() &&
                              lone_end.tool_calls.empty() &&
                              lone_end.diagnostics.cut_calls_dropped == 1,
                          "a lone cut-off gemma call reached the content: " + lone);
    }
    ninferno::chat::ToolCallOutputDecoder undeclared(contract(ToolCallFormat::Gemma4), 64);
    const std::string other     = "<|tool_call>call:search{q:";
    const std::string shown_other = undeclared.feed(other);
    const auto other_end          = undeclared.finish(true);
    failures += check(shown_other + other_end.content == other && other_end.tool_calls.empty() &&
                          other_end.diagnostics.cut_calls_dropped == 0,
                      "a cut-off gemma region naming no declared tool was dropped");

    ninferno::chat::ToolCallOutputDecoder plain(contract(ToolCallFormat::Gemma4), 64);
    const std::string prose = "a <|tool b";
    std::string shown;
    for (const char byte : prose) { shown += plain.feed(std::string_view(&byte, 1)); }
    auto end = plain.finish();
    failures += check(shown + end.content == prose && end.tool_calls.empty(),
                      "gemma decoder restores a broken marker");

    // Llama 3.1: <|python_tag|> before the JSON call belongs to the call; without a call after it
    // it is content, restored verbatim.
    for (const auto& [feed_text, want_visible, want_calls] :
         std::vector<std::tuple<std::string, std::string, std::size_t>>{
             {"Sure.\n<|python_tag|>{\"name\": \"weather\", \"parameters\": {\"city\": \"Oslo\"}}",
              "Sure.", 1},
             {"<|python_tag|> {\"name\": \"weather\", \"parameters\": {}}", "", 1},
             {"a <|python_tag|>b <|pyt{\"name\": \"weather\", \"parameters\": {}}", "a <|python_tag|>b <|pyt", 1},
             {"tag <|python_tag|>", "tag", 0},
         }) {
        ninferno::chat::ToolCallOutputDecoder llama(contract(ToolCallFormat::Llama3Json), 64);
        std::string seen;
        for (const char byte : feed_text) { seen += llama.feed(std::string_view(&byte, 1)); }
        auto done = llama.finish();
        failures += check(seen == want_visible && done.tool_calls.size() == want_calls &&
                              (want_calls != 0 || seen + done.content == feed_text) &&
                              (want_calls == 0 || done.content.empty()),
                          "llama decoder on " + feed_text + ": visible " + seen + " | " +
                              done.content);
    }
    // ATEM: the call region begins at its message header, which names the function; prose that
    // merely contains "to=" is published.
    const std::string atem_call =
        "<atem:function_calls>\n<atem:invoke name=\"weather\">\n"
        "<atem:parameter name=\"city\">Oslo</atem:parameter>\n</atem:invoke>\n"
        "</atem:function_calls>";
    for (const auto& [feed_text, want_visible, want_calls] :
         std::vector<std::tuple<std::string, std::string, std::size_t>>{
             {" to=weather<|message|>" + atem_call, "", 1},
             {"Set x to=5.\n<|start|>assistant to=weather<|message|>" + atem_call, "Set x to=5.",
              1},
             {"Go to=town<|message|>no call", "Go to=town<|message|>no call", 0},
         }) {
        ninferno::chat::ToolCallOutputDecoder atem(contract(ToolCallFormat::Atem), 64);
        std::string seen;
        for (const char byte : feed_text) { seen += atem.feed(std::string_view(&byte, 1)); }
        auto done = atem.finish();
        const std::string shown = want_calls == 0 ? seen + done.content : seen;
        failures += check(shown == want_visible && done.tool_calls.size() == want_calls &&
                              (want_calls == 0 || done.content.empty()),
                          "atem decoder on " + feed_text + ": visible " + seen + " | " +
                              done.content);
    }
    return failures;
}

// Muse Glimmer leaves ATEM tags out. A message whose header names the tool and whose arguments are
// whole is its call; a value that may be cut, or whose end is uncertain, leaves the output text.
int test_atem_missing_tags() {
    const Json object_of = Json{{"type", "object"}};
    Json edit            = object_of;
    edit["properties"]   = Json::parse(R"({"path":{"type":"string"},"edits":{"type":"array"},
        "note":{"anyOf":[{"type":"string"},{"type":"null"}]}})");
    edit["required"]     = Json::array({"path", "edits"});
    Json run             = object_of;
    run["properties"]    = Json{{"command", Json{{"type", "string"}}}};
    run["required"]      = Json::array({"command"});
    Json games           = object_of;
    games["properties"]  = Json{{"limit", Json{{"type", "integer"}}}};

    const std::vector<std::string> definitions = {tool_definition("edit", edit),
                                                  tool_definition("run", run),
                                                  tool_definition("get_games", games)};
    const auto contract =
        ninferno::chat::build_tool_call_output_contract(definitions, true, ToolCallFormat::Atem);

    const auto header = [](const std::string& name) {
        return "<|start|>assistant to=" + name + "<|message|>";
    };
    const auto open = [](const std::string& name) {
        return "<atem:function_calls>\n<atem:invoke name=\"" + name + "\">\n";
    };
    const auto param = [](const std::string& name, const std::string& value) {
        return "<atem:parameter name=\"" + name + "\">" + value;
    };
    const std::string end_param = "</atem:parameter>";
    const std::string end_call  = "\n</atem:invoke>\n</atem:function_calls>";
    const std::string edits_a   = R"([{"oldText": "a", "newText": "b </x>"}])";
    const std::string edits_b   = R"([{"oldText": "c", "newText": "d"}])";
    const std::string edit_a    = " to=edit<|message|>" + open("edit") +
                               param("path", "a.py" + end_param) + "\n" + param("edits", edits_a);
    const std::string edit_b = header("edit") + open("edit") + param("path", "b.py" + end_param) +
                               "\n" + param("edits", edits_b);
    const std::string closed = end_param + end_call;
    const Json call_a{{"path", "a.py"}, {"edits", Json::parse(edits_a)}};
    const Json call_b{{"path", "b.py"}, {"edits", Json::parse(edits_b)}};
    using Calls = std::vector<std::pair<std::string, Json>>;

    struct Case {
        std::string label;
        std::string text;
        Calls calls; // none: the text comes back
        std::string content = {};
    };

    const std::string run_open    = " to=run<|message|>" + open("run");
    const std::vector<Case> cases = {
        {"first unclosed",
         edit_a + "<|eom|>" + edit_b + closed,
         {{"edit", call_a}, {"edit", call_b}}},
        {"both unclosed", edit_a + "<|eom|>" + edit_b, {{"edit", call_a}, {"edit", call_b}}},
        {"no eom between", edit_a + edit_b + closed, {{"edit", call_a}, {"edit", call_b}}},
        {"parameter closed only",
         edit_a + end_param + "<|eom|>" + edit_b + end_param,
         {{"edit", call_a}, {"edit", call_b}}},
        {"function_calls not closed", edit_a + end_param + "\n</atem:invoke>", {{"edit", call_a}}},
        // A string may be unfinished, and a list may too.
        {"string unclosed",
         run_open + param("command", "rm -rf build") + "<|eom|>" + edit_b + closed,
         {}},
        {"string unclosed at the end", run_open + param("command", "rm -rf /tmp"), {}},
        {"list cut",
         " to=edit<|message|>" + open("edit") + param("path", "a.py" + end_param) +
             param("edits", R"([{"oldText": "a")") + "<|eom|>" + edit_b + closed,
         {}},
        {"a string before the next parameter",
         " to=edit<|message|>" + open("edit") + param("path", "a.py\n") + param("edits", edits_a) +
             closed,
         {}},
        // The tool's name written twice.
        {"doubled invoke",
         " to=run<|message|>" + open("run.run") + param("command", "ls") + closed,
         {{"run", Json{{"command", "ls"}}}}},
        {"doubled header",
         " to=run.run<|message|>" + open("run") + param("command", "ls") + closed,
         {{"run", Json{{"command", "ls"}}}}},
        {"another tool's prefix",
         " to=run<|message|>" + open("x.run") + param("command", "ls") + closed,
         {}},
        // The opening tags left out: the header names the tool.
        {"no opening tags",
         " to=run<|message|>" + param("command", "dir \"D:\\a\" & dir") + closed,
         {{"run", Json{{"command", "dir \"D:\\a\" & dir"}}}}},
        {"no function_calls",
         " to=run<|message|><atem:invoke name=\"run\">\n" + param("command", "ls") + closed,
         {{"run", Json{{"command", "ls"}}}}},
        // An empty message calls a tool that needs no argument.
        {"empty", " to=get_games<|message|>", {{"get_games", Json::object()}}},
        {"empty before a call",
         " to=get_games<|message|><|eom|>" + edit_b + closed,
         {{"get_games", Json::object()}, {"edit", call_b}}},
        {"empty for a tool with a required argument", " to=run<|message|>", {}},
        {"empty for no tool", " to=town<|message|>", {}},
        // A value that holds the closing tags of a call.
        {"quoted closers",
         run_open + param("command", "x" + closed + "\ny") + closed,
         {{"run", Json{{"command", "x" + closed + "\ny"}}}}},
        // A remark between calls.
        {"remark",
         edit_a + closed + "\n\nNow the other.<|eom|>" + edit_b + closed,
         {{"edit", call_a}, {"edit", call_b}},
         "Now the other."},
        {"null",
         " to=edit<|message|>" + open("edit") + param("note", "null") + closed,
         {{"edit", Json{{"note", nullptr}}}}},
    };
    int failures = 0;
    for (const Case& item : cases) {
        for (const std::string& before : {std::string(), std::string("Checking.")}) {
            // Behind text the message opens with its own header.
            const std::string text =
                before.empty() ? item.text : before + "<|eom|><|start|>assistant" + item.text;
            ninferno::chat::ToolCallOutputDecoder decoder(contract, 64);
            std::string seen;
            for (const char byte : text) { seen += decoder.feed(std::string_view(&byte, 1)); }
            const auto done = decoder.finish();
            Calls got;
            for (const auto& call : done.tool_calls) {
                got.emplace_back(call.name, Json::parse(call.arguments_json));
            }
            const std::string shown = seen + done.content;
            const std::string gap   = before.empty() || item.content.empty() ? "" : "\n";
            failures += check(got == item.calls, "atem calls: " + item.label);
            failures += check(shown == (item.calls.empty() ? text : before + gap + item.content),
                              "atem content: " + item.label + ": " + shown);
        }
    }
    // What the output limit cut is not completed.
    for (const std::string& text : {edit_a, std::string(" to=get_games<|message|>")}) {
        ninferno::chat::ToolCallOutputDecoder decoder(contract, 64);
        (void)decoder.feed(text);
        failures += check(decoder.finish(true).tool_calls.empty(), "a cut atem call was completed");
    }
    return failures;
}

ninferno::structured::GrammarVocabulary byte_vocabulary() {
    ninferno::structured::GrammarVocabulary out;
    out.token_domain = 257;
    out.token_bytes.resize(out.token_domain);
    out.special.assign(out.token_domain, false);
    for (int byte = 0; byte < 256; ++byte) {
        out.token_bytes[static_cast<std::size_t>(byte)] = std::string(1, static_cast<char>(byte));
    }
    out.token_bytes[256] = "<eos>";
    out.special[256]     = true;
    out.stop_token_ids   = {256};
    return out;
}

bool grammar_accepts(
    const std::shared_ptr<const ninferno::structured::CompiledConstraint>& compiled,
    std::string_view text) {
    ninferno::structured::RequestConstraint request(compiled, false);
    std::vector<ninferno::TokenId> tokens;
    for (const char c : text) { tokens.push_back(static_cast<unsigned char>(c)); }
    request.commit(tokens);
    if (request.violated()) { return false; }
    std::vector<std::uint32_t> row(request.mask_words());
    request.fill_round({}, row.data(), row.size());
    if (((row[256U >> 5U] >> (256U & 31U)) & 1U) == 0U) { return false; }
    const ninferno::TokenId stop[] = {256};
    request.commit(stop);
    return request.stats().complete;
}

std::string trim_ws(std::string text) {
    const auto space = [](char byte) { return byte == ' ' || byte == '\n' || byte == '\t'; };
    while (!text.empty() && space(text.back())) { text.pop_back(); }
    std::size_t begin = 0;
    while (begin < text.size() && space(text[begin])) { ++begin; }
    return text.substr(begin);
}

// tool_choice none (a discarded contract): a model kept from the call opener may write its call as
// bare JSON with a declared tool's name; that is cut out like the opener's call, not shown.
int test_bare_json_call_dropped() {
    int failures                         = 0;
    const std::vector<std::string> tools = {tool_definition("weather", kWeatherSchema),
                                            tool_definition("note", Json{{"type", "object"}})};
    for (const ToolCallFormat format : {ToolCallFormat::HermesJson}) {
        const auto discarded =
            ninferno::chat::build_tool_call_output_contract(tools, true, format, true);
        const std::size_t expected_calls = 1U;
        const std::string call =
            "{\n  \"name\": \"weather\",\n  \"arguments\": {\"city\": \"Oslo\", \"days\": 1}\n}";
        for (const bool bytewise : {false, true}) {
            ninferno::chat::ToolCallOutputDecoder decoder(discarded, 64);
            const std::string text = "\n\n" + call;
            std::string visible;
            if (bytewise) {
                for (const char byte : text) {
                    visible += decoder.feed(std::string_view(&byte, 1));
                }
            } else {
                visible = decoder.feed(text);
            }
            const auto end = decoder.finish();
            failures += check(trim_ws(visible).empty() && trim_ws(end.content).empty() &&
                                  end.tool_calls.size() == expected_calls &&
                                  (expected_calls == 0 || end.tool_calls[0].name == "weather"),
                              "a bare JSON call under none was shown or lost");
        }
        // Prose before it stays; the call is the same.
        ninferno::chat::ToolCallOutputDecoder prose(discarded, 64);
        const std::string shown = prose.feed("It is sunny.\n" + call);
        const auto prose_end    = prose.finish();
        failures += check(shown + prose_end.content == "It is sunny.\n" + call &&
                              prose_end.tool_calls.empty(),
                          "a bare JSON call after prose was cut");
        // The output limit cut the call off: dropped, not shown as markup.
        ninferno::chat::ToolCallOutputDecoder cut(discarded, 64);
        const std::string cut_shown = cut.feed(call.substr(0, call.size() - 20));
        const auto cut_end          = cut.finish(true);
        failures += check(trim_ws(cut_shown).empty() && trim_ws(cut_end.content).empty() &&
                              cut_end.tool_calls.empty(),
                          "a cut-off bare JSON call was shown");
        // JSON that is not a declared tool's call, and JSON in a request that keeps its calls
        // (the contract not discarded), is text.
        for (const auto& [contract_used, body] :
             {std::pair{discarded, std::string(R"({"name": "other", "arguments": {}})")},
              std::pair{discarded, std::string(R"({"name": "weatherx", "arguments": {}})")},
              std::pair{discarded, std::string(R"({"id": 1, "name": "weather"})")},
              std::pair{ninferno::chat::build_tool_call_output_contract(tools, true, format),
                        call}}) {
            ninferno::chat::ToolCallOutputDecoder text_only(contract_used, 64);
            const std::string shown_text = text_only.feed(body);
            const auto text_end          = text_only.finish();
            failures += check(shown_text + text_end.content == body && text_end.tool_calls.empty(),
                              "JSON that is no discarded call was cut: " + body);
        }
    }
    {
        // Only a call that begins the answer is cut; the text after it stays; an object that is no
        // call is text; a cut-off partial call is dropped.
        const auto discarded = ninferno::chat::build_tool_call_output_contract(
            tools, true, ToolCallFormat::HermesJson, true);
        const std::string call = R"({"name": "weather", "arguments": {"city": "Oslo", "days": 1}})";
        const auto run         = [&](const std::string& text, bool cut_off) {
            ninferno::chat::ToolCallOutputDecoder decoder(discarded, 64);
            std::string visible;
            for (const char byte : text) { visible += decoder.feed(std::string_view(&byte, 1)); }
            auto end = decoder.finish(cut_off);
            return std::pair{visible + end.content, end.tool_calls.size()};
        };
        const auto after = run(call + "\nThat is the call I would make.", false);
        failures += check(after.first == "\nThat is the call I would make." && after.second == 1,
                          "the text after a bare call was lost: " + after.first);
        const std::string summary = "Earlier I ran " + call + " and it returned.";
        const auto mid            = run(summary, false);
        failures += check(mid.first == summary && mid.second == 0,
                          "a call quoted inside a summary was cut: " + mid.first);
        const std::string router = R"({"name": "weather", "reason": "the user asked about rain"})";
        const auto routed        = run(router, false);
        failures += check(routed.first == router && routed.second == 0,
                          "an object that is no call was cut: " + routed.first);
        // The keys a call object may carry before its name (#585): still a call, and dropped;
        // an object whose type is not followed by a call's name is text.
        const auto keyed =
            run(R"({"id": "c1", "type": "function", "name": "weather", "arguments": {}})", false);
        failures += check(keyed.first.empty() && keyed.second == 1,
                          "a bare call with id and type before its name was shown: " + keyed.first);
        const auto keyed_cut = run(R"({"id": "c1", "name": "weat)", false);
        failures += check(keyed_cut.first.empty() && keyed_cut.second == 0,
                          "a cut bare call with id before its name was shown: " + keyed_cut.first);
        const std::string long_id =
            R"({"id": ")" + std::string(400, 'x') + R"(", "name": "weather", "arguments": {}})";
        const auto held_long = run(long_id, false);
        failures += check(held_long.first == long_id && held_long.second == 0,
                          "a 400-byte id was held as a call's");
        const std::string schema = R"({"type": "object", "properties": {}})";
        const auto typed         = run(schema, false);
        failures += check(typed.first == schema && typed.second == 0,
                          "an object with a type and no call was cut: " + typed.first);
        const auto partial = run(R"({"name": "weat)", true);
        failures += check(partial.first.empty() && partial.second == 0,
                          "a partial bare call at the output limit was shown: " + partial.first);
        const auto partial_end = run(R"({"name": "weat)", false);
        failures +=
            check(partial_end.first.empty() && partial_end.second == 0,
                  "a partial bare call at the end of the turn was shown: " + partial_end.first);
        // Only name plus exactly one of arguments/parameters is a call: a tool definition, a
        // lookup result and a router object followed by text that says "arguments" are text.
        const std::string definition =
            R"({"name": "weather", "description": "City weather.", "parameters": {"type": "object"}})";
        const auto defined = run(definition, false);
        failures += check(defined.first == definition && defined.second == 0,
                          "a tool definition was cut: " + defined.first);
        const std::string lookup = R"({"name": "weather", "result": {"arguments": 1}})";
        const auto looked        = run(lookup, false);
        failures += check(looked.first == lookup && looked.second == 0,
                          "an object with a nested arguments key was cut: " + looked.first);
        const std::string routed_text = router + "\nThe arguments of the call are above.";
        const auto routed_more        = run(routed_text, false);
        failures += check(routed_more.first == routed_text && routed_more.second == 0,
                          "a router object followed by text was cut: " + routed_more.first);
        // A call cut off inside its arguments is dropped; a router object cut off is text.
        const auto cut_call = run(call.substr(0, call.size() - 12), true);
        failures += check(cut_call.first.empty() && cut_call.second == 0,
                          "a bare call cut inside its arguments was shown: " + cut_call.first);
        const auto cut_router = run(router.substr(0, router.size() - 8), true);
        failures +=
            check(cut_router.first == router.substr(0, router.size() - 8) && cut_router.second == 0,
                  "a router object cut at the limit was dropped: " + cut_router.first);
        // The text after a call streams as it comes, not at the end.
        ninferno::chat::ToolCallOutputDecoder streaming(discarded, 64);
        std::string live = streaming.feed(call);
        live += streaming.feed("\nAfter the call.");
        failures += check(live == "\nAfter the call.",
                          "the text after a bare call waited for the end: " + live);
        (void)streaming.finish();
        // An unclosed call ended by EOS (not cut) is dropped as well, and a cut inside the key
        // "arguments" itself is a call that had begun.
        const auto unclosed = run(call.substr(0, call.size() - 12), false);
        failures += check(unclosed.first.empty() && unclosed.second == 0,
                          "an unclosed bare call ended by EOS was shown: " + unclosed.first);
        const auto in_key = run(R"({"name": "weather", "argu)", true);
        failures += check(in_key.first.empty() && in_key.second == 0,
                          "a bare call cut inside its arguments key was shown: " + in_key.first);
        // An object whose keys so far already rule a call out stays text when cut, as complete:
        // another key before the arguments, both argument keys, or another key being written.
        for (const std::string cut :
             {std::string(R"({"name": "weather", "reason": "rain", "arguments": {)"),
              std::string(R"({"name": "weather", "arguments": {}, "parameters": {)"),
              std::string(R"({"name": "weather", "arguments": {}, "rea)")}) {
            for (const bool limit : {true, false}) {
                const auto kept = run(cut, limit);
                failures += check(kept.first == cut && kept.second == 0,
                                  "a cut object proven not a call was dropped: " + kept.first);
            }
        }
        // A cut right after the opening quote of the next key is a call that has begun; a value
        // string at the end (an "id" being written) is not a key.
        const auto empty_key = run(R"({"name": "weather", ")", true);
        failures += check(empty_key.first.empty() && empty_key.second == 0,
                          "a cut at an empty key position was shown: " + empty_key.first);
        const std::string value_cut = R"({"name": "weather", "id": "a)";
        const auto in_value         = run(value_cut, true);
        failures += check(in_value.first == value_cut && in_value.second == 0,
                          "a cut inside a string value was dropped: " + in_value.first);
        // A second bare call after the first stays text.
        const auto twice = run(call + "\n" + call, false);
        failures += check(twice.first == "\n" + call && twice.second == 1,
                          "a second bare call was cut: " + twice.first);
    }
    {
        // "call:NAME" with no brace after the name is prose, released once the byte after the name
        // shows it, not held for the whole stream.
        const auto discarded = ninferno::chat::build_tool_call_output_contract(
            tools, true, ToolCallFormat::Gemma4, true);
        ninferno::chat::ToolCallOutputDecoder decoder(discarded, 64);
        std::string visible = decoder.feed("call:weather is the function to use");
        failures += check(visible == "call:weather is the function to use",
                          "prose after call:NAME was held: " + visible);
        (void)decoder.finish();
    }
    // Gemma 4's bare call, "call:NAME{...}" with no opener, under none: nothing of it is shown.
    {
        const auto discarded = ninferno::chat::build_tool_call_output_contract(
            tools, true, ToolCallFormat::Gemma4, true);
        ninferno::chat::ToolCallOutputDecoder decoder(discarded, 64);
        const std::string visible =
            decoder.feed("call:weather{city:<|\"|>Oslo}<|\"|>,days:1} and then prose.");
        const auto end = decoder.finish();
        failures += check(visible + end.content == " and then prose." && end.tool_calls.size() == 1,
                          "a bare Gemma 4 call under none was shown or lost its text: " + visible +
                              end.content);
    }
    return failures;
}

// What a syntax's grammar admits, its parser turns into calls.
// A caller's stop string ends a forced call's output (finish with the stop text): what is no
// complete call is dropped and counted, never returned as text, in every call syntax; a call that
// the stop left complete except for its closing markup is closed and kept; a stop that can match
// between a call's parts closes nothing.
int test_forced_stop_cut() {
    int failures = 0;

    struct Sample {
        ToolCallFormat format;
        std::string call; // one complete call
    };

    const Sample samples[] = {
        {ToolCallFormat::QwenXml,
         "<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n"
         "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>"},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}\n"
         "</tool_call>"},
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,days:2}<tool_call|>"},
        {ToolCallFormat::MistralJson, "[TOOL_CALLS]weather[ARGS]{\"city\": \"Oslo\", \"days\": 2}"},
        {ToolCallFormat::Llama3Json,
         "{\"name\": \"weather\", \"parameters\": {\"city\": \"Oslo\", \"days\": 2}}"},
        {ToolCallFormat::Harmony,
         "<|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json"
         "<|message|>{\"city\": \"Oslo\", \"days\": 2}<|call|>"},
        {ToolCallFormat::Pythonic,
         "<function_calls>weather(city=\"Oslo\", days=2)</function_calls>"},
        {ToolCallFormat::GraniteJson, "<|tool_call|>[{\"name\": \"weather\", \"arguments\": "
                                      "{\"city\": \"Oslo\", \"days\": 2}}]"},
        {ToolCallFormat::Atem,
         " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n"
         "<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
         "<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n"
         "</atem:function_calls>"},
    };
    const auto decode = [&](ToolCallFormat format, const std::string& text, std::string_view stop) {
        ninferno::chat::ToolCallOutputDecoder decoder(contract(format), 64);
        std::string visible = decoder.feed(text);
        auto terminal       = decoder.finish(true, stop);
        terminal.content    = visible + terminal.content;
        return terminal;
    };
    for (const Sample& sample : samples) {
        const std::string name(ninferno::chat::tool_call_format_name(sample.format));
        // The stop cut the call in its arguments: nothing of it reaches the client as text.
        const std::string cut = sample.call.substr(0, sample.call.find("Oslo") + 2);
        const auto dropped    = decode(sample.format, cut, "Observation");
        failures += check(dropped.content.empty() && dropped.tool_calls.empty() &&
                              dropped.diagnostics.cut_calls_dropped == 1,
                          name + ": a call cut by a stop string reached the content");
    }

    const auto qwen = [&](const std::string& text, std::string_view stop) {
        return decode(ToolCallFormat::QwenXml, text, stop);
    };
    const std::string open =
        "<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n"
        "<parameter=days>\n2\n</parameter>\n";
    // The stop matched the closing markup alone: the call is complete and kept.
    for (const std::string_view stop : {"</function>", "\n</function>", "</fun"}) {
        const auto closed = qwen(open, stop);
        failures +=
            check(closed.tool_calls.size() == 1 && closed.content.empty() &&
                      closed.diagnostics.cut_calls_dropped == 0,
                  "a stop in the closing markup lost a complete Qwen call: " + std::string(stop));
    }
    const auto tool_close = qwen(open + "</function>\n", "</tool_call>");
    failures += check(tool_close.tool_calls.size() == 1 && tool_close.content.empty() &&
                          tool_close.diagnostics.cut_calls_dropped == 0,
                      "a stop on </tool_call> lost a complete Qwen call");
    // A stop that ends at the start of the closer it did not reach begins no call.
    const auto short_close = qwen(open, "</function>\n<");
    failures +=
        check(short_close.tool_calls.size() == 1 && short_close.diagnostics.cut_calls_dropped == 0,
              "a stop ending at the start of </tool_call> counted a cut call");
    // A stop that also swallowed the next call's opener cut that call: the closed call is kept,
    // the next one counted as cut (the turn is no complete call set), also when the stop runs
    // past the opener into the next call.
    for (const auto& [text, stop] :
         {std::pair<std::string, std::string_view>{open + "</function>\n",
                                                   "</tool_call>\n<tool_call>"},
          {open, "</function>\n</tool_call>\n<tool_call>"},
          {open + "</function>\n</tool_call>", "\n<tool_call>"},
          {open + "</function>\n", "</tool_call>\n<tool_call>\n"},
          {open, "</function>\n</tool_call>\n<tool_call>\n<function=w"}}) {
        const auto next = qwen(text, stop);
        failures += check(next.tool_calls.size() == 1 && next.content.empty() &&
                              next.diagnostics.cut_calls_dropped == 1,
                          "a stop that began the next call was not counted: " + std::string(stop));
    }
    // A stop that is the whole opener at the output's start leaves nothing held: the call it cut
    // is counted all the same.
    for (const std::string_view stop : {"<tool_call>", "\n<tool_call>"}) {
        const auto whole = qwen("", stop);
        failures += check(whole.tool_calls.empty() && whole.content.empty() &&
                              whole.diagnostics.cut_calls_dropped == 1,
                          "a stop that was the whole opener was not counted: " + std::string(stop));
    }
    const auto hermes_next = decode(
        ToolCallFormat::HermesJson,
        "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}\n",
        "</tool_call>\n<tool_call>");
    failures += check(hermes_next.tool_calls.size() == 1 && hermes_next.content.empty() &&
                          hermes_next.diagnostics.cut_calls_dropped == 1,
                      "a Hermes stop that began the next call was not counted");
    // A stop that also matches between parameters must not close a call with parameters missing.
    for (const std::string_view stop : {"<parameter", "\n<", "<", "Oslo"}) {
        const auto between = qwen("<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n"
                                  "</parameter>\n",
                                  stop);
        failures += check(between.tool_calls.empty() && between.content.empty() &&
                              between.diagnostics.cut_calls_dropped == 1,
                          "a stop between parameters closed a Qwen call: " + std::string(stop));
    }
    // The other syntaxes with a close marker close the same way.
    const auto hermes = decode(
        ToolCallFormat::HermesJson,
        "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}\n",
        "</tool_call>");
    failures += check(hermes.tool_calls.size() == 1 && hermes.content.empty(),
                      "a stop on </tool_call> lost a complete Hermes call");
    const auto gemma =
        decode(ToolCallFormat::Gemma4, "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,days:2}",
               "<tool_call|>");
    failures += check(gemma.tool_calls.size() == 1 && gemma.content.empty() &&
                          gemma.diagnostics.cut_calls_dropped == 0,
                      "a stop on <tool_call|> lost a complete Gemma call");
    // A stop of fewer than three closer bytes matched before the closer: these parsers would close
    // the complete body at the end of the output, but such a stop also matches inside a call, so
    // the call is dropped.
    const auto hermes_short = decode(
        ToolCallFormat::HermesJson,
        "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}",
        "\n<");
    failures += check(hermes_short.tool_calls.empty() && hermes_short.content.empty() &&
                          hermes_short.diagnostics.cut_calls_dropped == 1,
                      "a short stop before </tool_call> kept a Hermes call");
    const auto gemma_short = decode(ToolCallFormat::Gemma4,
                                    "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,days:2}", "<t");
    failures += check(gemma_short.tool_calls.empty() && gemma_short.content.empty() &&
                          gemma_short.diagnostics.cut_calls_dropped == 1,
                      "a short stop before <tool_call|> kept a Gemma call");
    // The closer quoted inside the arguments is no close: the call the stop ended is still dropped,
    // not published, nor returned as text.
    const auto quoted = decode(ToolCallFormat::HermesJson,
                               "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": "
                               "\"</tool_call>\", \"days\": 2}}",
                               "\n<");
    failures += check(quoted.tool_calls.empty() && quoted.content.empty() &&
                          quoted.diagnostics.cut_calls_dropped == 1,
                      "a closer quoted in the arguments closed a stopped Hermes call");
    // An open marker quoted in the unfinished call's arguments is not where that call starts: the
    // complete call before it is kept, the cut one dropped.
    const auto quoted_open = decode(
        ToolCallFormat::HermesJson,
        "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}\n"
        "</tool_call>\n<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": "
        "\"<tool_call>",
        "Observation");
    failures +=
        check(quoted_open.tool_calls.size() == 1 && quoted_open.content.empty() &&
                  quoted_open.diagnostics.cut_calls_dropped == 1,
              "an opener quoted in a cut call's arguments lost the complete call before it");
    // A stop inside the call's open marker: its start is dropped, not the answer.
    const auto in_opener = qwen("<tool", "_call>");
    failures += check(in_opener.tool_calls.empty() && in_opener.content.empty() &&
                          in_opener.diagnostics.cut_calls_dropped == 1,
                      "a stop inside <tool_call> returned the marker's start as text");
    return failures;
}

int test_structural_tags() {
    int failures = 0;
    const std::vector<ToolCallConstraintTool> tools = {
        {.name = "weather", .parameters_json = kWeatherSchema.dump(), .strict = true},
        {.name = "note", .parameters_json = R"({"type":"object"})", .strict = false},
    };
    const ninferno::structured::ConstraintCompiler compiler(byte_vocabulary());
    struct Sample {
        ToolCallFormat format;
        std::string call;     // a weather call the grammar must admit
        std::string invalid;  // a weather call the strict schema must refuse
    };

    const std::vector<Sample> samples = {
        {ToolCallFormat::QwenXml,
         "<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n"
         "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>",
         "<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n"
         "<parameter=days>\ntwo\n</parameter>\n</function>\n</tool_call>"},
        {ToolCallFormat::HermesJson,
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}\n"
         "</tool_call>",
         "<tool_call>\n{\"name\": \"weather\", \"arguments\": {\"city\": 2, \"days\": 2}}\n"
         "</tool_call>"},
        {ToolCallFormat::QwenXml,
         "<tool_call>\n<function=weather>\n<parameter=city>\nOslo\n</parameter>\n"
         "<parameter=days>\n2\n</parameter>\n</function>\n</tool_call>",
         ""},
        {ToolCallFormat::Gemma4,
         "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,days:2}<tool_call|>",
         "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,days:<|\"|>two<|\"|>}<tool_call|>"},
        {ToolCallFormat::MistralJson, "[TOOL_CALLS]weather[ARGS]{\"city\": \"Oslo\", \"days\": 2}",
         "[TOOL_CALLS]weather[ARGS]{\"city\": 2, \"days\": 2}"},
        {ToolCallFormat::Llama3Json,
         "{\"name\": \"weather\", \"parameters\": {\"city\": \"Oslo\", \"days\": 2}}",
         "{\"name\": \"weather\", \"parameters\": {\"city\": 2, \"days\": 2}}"},
        {ToolCallFormat::Harmony,
         "<|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json"
         "<|message|>{\"city\": \"Oslo\", \"days\": 2}<|call|>",
         "<|start|>assistant<|channel|>commentary to=functions.weather <|constrain|>json"
         "<|message|>{\"city\": 2, \"days\": 2}<|call|>"},
        {ToolCallFormat::Pythonic,
         "<function_calls>weather(city=\"Oslo\", days=2)</function_calls>",
         "<function_calls>weather(city=\"Oslo\", days=\"two\")</function_calls>"},
        {ToolCallFormat::GraniteJson,
         "<|tool_call|>[{\"name\": \"weather\", \"arguments\": {\"city\": \"Oslo\", \"days\": 2}}]",
         "<|tool_call|>[{\"name\": \"weather\", \"arguments\": {\"city\": 2, \"days\": 2}}]"},
        {ToolCallFormat::Atem,
         " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n"
         "<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
         "<atem:parameter name=\"days\">2</atem:parameter>\n</atem:invoke>\n"
         "</atem:function_calls>",
         " to=weather<|message|><atem:function_calls>\n<atem:invoke name=\"weather\">\n"
         "<atem:parameter name=\"city\">Oslo</atem:parameter>\n"
         "<atem:parameter name=\"days\">two</atem:parameter>\n</atem:invoke>\n"
         "</atem:function_calls>"},
    };
    for (const Sample& sample : samples) {
        const std::string name(ninferno::chat::tool_call_format_name(sample.format));
        const auto& syntax = ninferno::chat::tool_call_syntax(sample.format);
        for (const ToolCallRequirement requirement :
             {ToolCallRequirement::Optional, ToolCallRequirement::Required,
              ToolCallRequirement::Named}) {
            ninferno::OutputConstraintSpec spec;
            spec.kind                   = ninferno::OutputConstraintKind::StructuralTag;
            spec.special_tokens_visible = true;
            spec.definition = syntax.structural_tag(tools, requirement, "weather", true);
            std::shared_ptr<const ninferno::structured::CompiledConstraint> compiled;
            try {
                compiled = compiler.compile(spec);
            } catch (const std::exception& error) {
                failures += check(false, name + " structural tag compiles: " + error.what());
                continue;
            }
            const std::string text =
                requirement == ToolCallRequirement::Optional ? "Hi. " + sample.call : sample.call;
            failures += check(grammar_accepts(compiled, text), name + " grammar admits a call");
            if (requirement == ToolCallRequirement::Required) {
                failures += check(!grammar_accepts(compiled, "Hi. " + sample.call),
                                  name + " required grammar rejects text before the call");
            }
            if (!sample.invalid.empty()) {
                failures += check(!grammar_accepts(compiled, sample.invalid),
                                  name + " grammar enforces the strict schema");
            }
            const auto parsed = syntax.parse(text, 64, *contract(sample.format));
            failures += check(parsed.is_tool_call_response && parsed.tool_calls.size() == 1,
                              name + " parser reads what the grammar admits");
            if (requirement != ToolCallRequirement::Named) {
                // A newline after the last call ends the output; it does not open another call.
                failures += check(grammar_accepts(compiled, text + "\n"),
                                  name + " grammar ends on whitespace after the calls");
                // A few bytes of it, no more: past them only the stop token remains.
                failures += check(!grammar_accepts(compiled, text + std::string(5, '\n')),
                                  name + " grammar bounds the whitespace after the calls");
            }
            if (sample.format == ToolCallFormat::Gemma4) {
                // Strict arguments refuse an undeclared key; the checks below are of a non-strict
                // tool's free arguments.
                failures += check(!grammar_accepts(compiled,
                                                   "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,"
                                                   "days:2,tags:[3]}<tool_call|>"),
                                  name + " strict grammar refuses an undeclared argument");
                const std::vector<ToolCallConstraintTool> free_tools = {
                    {.name = "weather", .parameters_json = kWeatherSchema.dump(), .strict = false}};
                spec.definition = syntax.structural_tag(free_tools, requirement, "weather", true);
                compiled        = compiler.compile(spec);
                // Gemma's free-text arguments never hold a turn or channel marker.
                failures += check(!grammar_accepts(compiled,
                                                   "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>}"
                                                   "<|channel>thought\n<channel|>Hi}<tool_call|>"),
                                  name + " grammar rejects a channel inside the arguments");
                // Nor text past the arguments' brace (the same model wrote "<|thought" there).
                failures += check(!grammar_accepts(compiled,
                                                   "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>}"
                                                   "<|thought}<tool_call|>"),
                                  name + " grammar rejects text after the arguments");
                failures += check(grammar_accepts(compiled,
                                                  "<|tool_call>call:weather{city:<|\"|>Oslo<|\"|>,"
                                                  "days:2,tags:[<|\"|>a<|\"|>,3],"
                                                  "at:{lat:1.5,ok:true}}<tool_call|>"),
                                  name + " grammar admits nested arguments");
                // Whitespace runs inside the arguments are bounded like JSON's.
                const auto spaced = [](std::size_t run) {
                    return "<|tool_call>call:weather{" + std::string(run, ' ') +
                           "city:<|\"|>Oslo<|\"|>,days:2}<tool_call|>";
                };
                failures += check(grammar_accepts(compiled, spaced(64)) &&
                                      !grammar_accepts(compiled, spaced(65)),
                                  name + " grammar bounds whitespace inside the arguments");
            }
        }
    }
    // A forced call of a non-strict Qwen tool keeps the parameter syntax: declared names of any
    // spelling, in any order, with any value (lines, markup, JSON) or none, and other names are
    // admitted; a body the parser cannot read (JSON in place of parameters) is not.
    const Json search_schema = Json::parse(R"({"type":"object","properties":{
        "max-results":{"type":"integer"},"запрос":{"type":"string"}},"required":["запрос"]})");
    const std::vector<ToolCallConstraintTool> loose_tools = {
        {.name = "search", .parameters_json = search_schema.dump(), .strict = false}};
    const std::vector<std::string> loose_definitions = {tool_definition("search", search_schema)};
    const auto loose_contract = ninferno::chat::build_tool_call_output_contract(
        loose_definitions, true, ToolCallFormat::QwenXml);
    const auto& qwen = ninferno::chat::tool_call_syntax(ToolCallFormat::QwenXml);
    ninferno::OutputConstraintSpec loose;
    loose.kind                   = ninferno::OutputConstraintKind::StructuralTag;
    loose.special_tokens_visible = true;
    loose.definition  = qwen.structural_tag(loose_tools, ToolCallRequirement::Required, "", true);
    const auto search = compiler.compile(loose);
    const auto call   = [](std::string_view body) {
        return "<tool_call>\n<function=search>\n" + std::string(body) +
               "\n</function>\n</tool_call>";
    };
    for (const std::string& admitted :
         {call("<parameter=запрос>\ntwo lines,\n<b>markup</b> and {code}\n</parameter>\n"
               "<parameter=max-results>\n5\n</parameter>"),
          call("<parameter=max-results>\n[1, 2]\n</parameter>\n<parameter=extra_key>\nx\n"
               "</parameter>"),
          call("")}) {
        failures +=
            check(grammar_accepts(search, admitted), "qwen non-strict call admits: " + admitted);
        failures += check(qwen.parse(admitted, 64, *loose_contract).tool_calls.size() == 1,
                          "qwen parser reads the non-strict call: " + admitted);
    }
    failures += check(!grammar_accepts(search, call("{\"запрос\": \"x\"}")),
                      "qwen non-strict call refuses a body the parser cannot read");
    // A strict tool declaring a name <parameter=NAME> cannot carry is refused up front.
    for (const char* name : {"", "a>b", "two\nlines"}) {
        Json schema = Json::parse(R"({"type":"object","properties":{}})");
        schema["properties"][name] = Json{{"type", "string"}};
        const std::vector<ToolCallConstraintTool> strict_tools = {
            {.name = "search", .parameters_json = schema.dump(), .strict = true}};
        bool refused = false;
        try {
            (void)qwen.structural_tag(strict_tools, ToolCallRequirement::Required, "", true);
        } catch (const std::invalid_argument&) { refused = true; }
        failures += check(refused, std::string("qwen strict tool with parameter name '") + name +
                                       "' is refused");
    }
    return failures;
}

// Optional arguments in the order the prompt asks for them, not the schema's (the "schema-order"
// bug class: a grammar that compiles optional properties in schema order with each skippable
// makes every earlier optional key unwritable once a later one is written, so the call stays valid
// JSON while fields silently vanish). Every syntax, strict or not, forced or named, admits the
// five keys in any order, and its parser reads all five back. A strict tool's arguments hold each
// key at most once and no undeclared key.
int test_argument_key_order() {
    int failures = 0;
    const Json schema = Json::parse(R"({"type":"object","properties":{
        "A":{"type":"string"},"B":{"type":"string"},"C":{"type":"string"},
        "D":{"type":"string"},"E":{"type":"string"}},"additionalProperties":false})");
    const std::vector<std::string> order = {"C", "A", "E", "B", "D"};
    const auto json_args = [](const std::vector<std::string>& keys) {
        std::string out = "{";
        for (std::size_t i = 0; i < keys.size(); ++i) {
            out += (i == 0 ? "\"" : ", \"") + keys[i] + "\": \"v" + keys[i] + "\"";
        }
        return out + "}";
    };
    using Render = std::function<std::string(const std::vector<std::string>&)>;
    struct Case {
        ToolCallFormat format;
        Render call;
        bool shaped; // the syntax holds a strict tool's arguments to its schema
    };
    const std::vector<Case> cases = {
        {ToolCallFormat::QwenXml,
         [](const std::vector<std::string>& keys) {
             std::string body;
             for (const std::string& key : keys) {
                 body += "<parameter=" + key + ">\nv" + key + "\n</parameter>\n";
             }
             return "<tool_call>\n<function=fill>\n" + body + "</function>\n</tool_call>";
         },
         true},
        {ToolCallFormat::HermesJson,
         [&](const std::vector<std::string>& keys) {
             return "<tool_call>\n{\"name\": \"fill\", \"arguments\": " + json_args(keys) +
                    "}\n</tool_call>";
         },
         true},
        {ToolCallFormat::MistralJson,
         [&](const std::vector<std::string>& keys) {
             return "[TOOL_CALLS]fill[ARGS]" + json_args(keys);
         },
         true},
        {ToolCallFormat::Llama3Json,
         [&](const std::vector<std::string>& keys) {
             return "{\"name\": \"fill\", \"parameters\": " + json_args(keys) + "}";
         },
         true},
        {ToolCallFormat::Harmony,
         [&](const std::vector<std::string>& keys) {
             return "<|start|>assistant<|channel|>commentary to=functions.fill <|constrain|>json"
                    "<|message|>" +
                    json_args(keys) + "<|call|>";
         },
         true},
        {ToolCallFormat::GraniteJson,
         [&](const std::vector<std::string>& keys) {
             return "<|tool_call|>[{\"name\": \"fill\", \"arguments\": " + json_args(keys) + "}]";
         },
         true},
        {ToolCallFormat::Gemma4,
         [](const std::vector<std::string>& keys) {
             std::string body;
             for (std::size_t i = 0; i < keys.size(); ++i) {
                 body += (i == 0 ? "" : ",") + keys[i] + ":<|\"|>v" + keys[i] + "<|\"|>";
             }
             return "<|tool_call>call:fill{" + body + "}<tool_call|>";
         },
         true},
        {ToolCallFormat::Pythonic,
         [](const std::vector<std::string>& keys) {
             std::string body;
             for (std::size_t i = 0; i < keys.size(); ++i) {
                 body += (i == 0 ? "" : ", ") + keys[i] + "=\"v" + keys[i] + "\"";
             }
             return "<function_calls>fill(" + body + ")</function_calls>";
         },
         true},
        {ToolCallFormat::Atem,
         [](const std::vector<std::string>& keys) {
             std::string body;
             for (const std::string& key : keys) {
                 body += "<atem:parameter name=\"" + key + "\">v" + key + "</atem:parameter>\n";
             }
             return " to=fill<|message|><atem:function_calls>\n<atem:invoke name=\"fill\">\n" +
                    body + "</atem:invoke>\n</atem:function_calls>";
         },
         true},
    };
    const ninferno::structured::ConstraintCompiler compiler(byte_vocabulary());
    const std::vector<std::string> definitions = {tool_definition("fill", schema)};
    for (const Case& c : cases) {
        const std::string name(ninferno::chat::tool_call_format_name(c.format));
        const auto& syntax = ninferno::chat::tool_call_syntax(c.format);
        const auto parse_contract =
            ninferno::chat::build_tool_call_output_contract(definitions, true, c.format);
        for (const bool strict : {true, false}) {
            const std::vector<ToolCallConstraintTool> tools = {
                {.name = "fill", .parameters_json = schema.dump(), .strict = strict}};
            for (const ToolCallRequirement requirement :
                 {ToolCallRequirement::Required, ToolCallRequirement::Named}) {
                ninferno::OutputConstraintSpec spec;
                spec.kind                   = ninferno::OutputConstraintKind::StructuralTag;
                spec.special_tokens_visible = true;
                spec.definition     = syntax.structural_tag(tools, requirement, "fill", true);
                const auto compiled = compiler.compile(spec);
                const std::string label =
                    name + (strict ? " strict" : " non-strict") +
                    (requirement == ToolCallRequirement::Named ? " named" : " required");
                const std::string text = c.call(order);
                failures += check(grammar_accepts(compiled, text),
                                  label + " admits keys C,A,E,B,D: " + text);
                failures += check(grammar_accepts(compiled, c.call({"E", "D", "C", "B", "A"})),
                                  label + " admits keys in reverse schema order");
                failures += check(grammar_accepts(compiled, c.call({"D"})),
                                  label + " admits one late key alone");
                failures += check(grammar_accepts(compiled, c.call({"A", "B", "C", "D", "E"})),
                                  label + " admits keys in schema order");
                if (strict && c.shaped) {
                    failures += check(!grammar_accepts(compiled, c.call({"C", "A", "C"})),
                                      label + " refuses a key written twice");
                    failures += check(!grammar_accepts(compiled, c.call({"C", "F"})),
                                      label + " refuses an undeclared key");
                }
                const auto parsed = syntax.parse(text, 64, *parse_contract);
                bool all          = parsed.tool_calls.size() == 1;
                if (all) {
                    const Json arguments = Json::parse(parsed.tool_calls[0].arguments_json);
                    for (const std::string& key : order) {
                        all = all && arguments.value(key, std::string()) == "v" + key;
                    }
                }
                failures += check(all, label + " parser reads all five keys back");
                if (!strict || !c.shaped) { continue; }
                // Required A and D keep their order; the optional keys go anywhere around them.
                Json mixed        = schema;
                mixed["required"] = Json::array({"A", "D"});
                const std::vector<ToolCallConstraintTool> spined = {
                    {.name = "fill", .parameters_json = mixed.dump(), .strict = true}};
                spec.definition    = syntax.structural_tag(spined, requirement, "fill", true);
                const auto ordered = compiler.compile(spec);
                failures += check(grammar_accepts(ordered, text), label + " mixed: C,A,E,B,D");
                failures += check(grammar_accepts(ordered, c.call({"A", "D"})),
                                  label + " mixed: the required keys only");
                failures += check(!grammar_accepts(ordered, c.call({"D", "A"})),
                                  label + " mixed: required keys keep their order");
                failures += check(!grammar_accepts(ordered, c.call({"C", "A", "E"})),
                                  label + " mixed: a required key cannot be skipped");
            }
        }
    }
    // A strict schema a syntax cannot write is refused, not silently left unenforced.
    const auto named = [](const std::string& property) {
        Json schema                     = Json::parse(R"({"type":"object","properties":{}})");
        schema["properties"][property] = Json{{"type", "string"}};
        return schema;
    };
    const Json recursive = Json::parse(R"({"type":"object","properties":{
        "name":{"type":"string"},"children":{"type":"array","items":{"$ref":"#"}}}})");
    const Json patterned = Json::parse(
        R"({"type":"object","patternProperties":{"^x":{"type":"string"}}})");
    for (const auto& [format, refused] : std::vector<std::pair<ToolCallFormat, Json>>{
             {ToolCallFormat::Pythonic, named("max-results")},
             {ToolCallFormat::Atem, named("say \"hi\"")},
             {ToolCallFormat::Pythonic, recursive},
             {ToolCallFormat::Atem, recursive},
             {ToolCallFormat::Pythonic, patterned},
             {ToolCallFormat::Gemma4, Json::parse(R"({"anyOf":[{"type":"object"},{"type":"null"}]})")},
             {ToolCallFormat::Gemma4, named("a<|\"|>b")},
             {ToolCallFormat::Gemma4, named("")},
             {ToolCallFormat::Gemma4, Json::parse(
                  R"({"type":"object","properties":{"v":{"type":"string","pattern":"^.+$"}}})")},
             {ToolCallFormat::Atem, Json::parse(
                  R"({"type":"object","properties":{"v":{"type":"string","pattern":"^[^x]+$"}}})")},
             {ToolCallFormat::Gemma4, Json::parse(
                  R"({"type":"object","properties":{"v":{"type":"string","pattern":"^\\x3c$"}}})")},
             {ToolCallFormat::Gemma4, Json::parse(
                  R"({"type":"object","properties":{"v":{"type":"string","pattern":"^[ -~]+$"}}})")},
             {ToolCallFormat::Atem,
              Json::parse(R"({"type":"object","properties":{"v":{"enum":["a</atem:parameter>b"]}}})")},
         }) {
        const std::vector<ToolCallConstraintTool> tools = {
            {.name = "fill", .parameters_json = refused.dump(), .strict = true}};
        ninferno::OutputConstraintSpec spec;
        spec.kind                   = ninferno::OutputConstraintKind::StructuralTag;
        spec.special_tokens_visible = true;
        spec.definition             = ninferno::chat::tool_call_syntax(format).structural_tag(
            tools, ToolCallRequirement::Required, "", true);
        std::string code = "accepted";
        try {
            (void)compiler.compile(spec);
        } catch (const ninferno::OutputConstraintError& error) { code = error.code(); }
        failures += check(code == "unsupported_schema",
                          std::string(ninferno::chat::tool_call_format_name(format)) +
                              " strict schema refused: " + refused.dump() + ": " + code);
    }
    // A root typed ["object"] is the same object root.
    for (const ToolCallFormat format :
         {ToolCallFormat::Gemma4, ToolCallFormat::Pythonic, ToolCallFormat::Atem}) {
        const std::vector<ToolCallConstraintTool> tools = {
            {.name            = "fill",
             .parameters_json = R"({"type":["object"],"properties":{"a":{"type":"integer"}}})",
             .strict          = true}};
        ninferno::OutputConstraintSpec spec;
        spec.kind                   = ninferno::OutputConstraintKind::StructuralTag;
        spec.special_tokens_visible = true;
        spec.definition             = ninferno::chat::tool_call_syntax(format).structural_tag(
            tools, ToolCallRequirement::Required, "", true);
        bool compiled = true;
        try {
            (void)compiler.compile(spec);
        } catch (const std::exception&) { compiled = false; }
        failures += check(compiled, std::string(ninferno::chat::tool_call_format_name(format)) +
                                        " accepts a root typed [\"object\"]");
    }
    // ATEM: a constrained string is the text between the tags, read back as written; an additional
    // key never spells a declared one.
    {
        const Json unit = Json::parse(R"({"type":"object","properties":{
            "unit":{"enum":["celsius","fahrenheit"]},"days":{"type":"integer"}},
            "required":["unit"],"additionalProperties":{"type":"string"}})");
        const std::vector<ToolCallConstraintTool> tools = {
            {.name = "fill", .parameters_json = unit.dump(), .strict = true}};
        const auto& atem = ninferno::chat::tool_call_syntax(ToolCallFormat::Atem);
        ninferno::OutputConstraintSpec spec;
        spec.kind                   = ninferno::OutputConstraintKind::StructuralTag;
        spec.special_tokens_visible = true;
        spec.definition = atem.structural_tag(tools, ToolCallRequirement::Named, "fill", true);
        const auto compiled = compiler.compile(spec);
        const auto call     = [](const std::string& body) {
            return " to=fill<|message|><atem:function_calls>\n<atem:invoke name=\"fill\">\n" + body +
                   "</atem:invoke>\n</atem:function_calls>";
        };
        const std::string good = call("<atem:parameter name=\"unit\">celsius</atem:parameter>\n"
                                      "<atem:parameter name=\"note\">x</atem:parameter>\n");
        failures += check(grammar_accepts(compiled, good), "atem strict enum and additional key");
        failures += check(
            !grammar_accepts(compiled, call("<atem:parameter name=\"unit\">\ncelsius\n"
                                            "</atem:parameter>\n")),
            "atem strict enum refuses whitespace around the value");
        failures += check(
            !grammar_accepts(compiled, call("<atem:parameter name=\"unit\">celsius</atem:parameter>\n"
                                            "<atem:parameter name=\"days\">1</atem:parameter>\n"
                                            "<atem:parameter name=\"days\">x</atem:parameter>\n")),
            "atem additional key cannot spell a declared one");
        const std::vector<std::string> unit_definitions = {tool_definition("fill", unit)};
        const auto parsed = atem.parse(
            good, 64, *ninferno::chat::build_tool_call_output_contract(unit_definitions, true,
                                                                       ToolCallFormat::Atem));
        failures += check(parsed.tool_calls.size() == 1 &&
                              Json::parse(parsed.tool_calls[0].arguments_json).value("unit", "") ==
                                  "celsius",
                          "atem parser reads the enum value back");
    }
    // Gemma 4 and Pythonic read a repeated key as its last value (a key past the tracked ones may
    // repeat under the grammar), as the JSON and XML parsers do.
    {
        const auto gemma = ninferno::chat::tool_call_syntax(ToolCallFormat::Gemma4)
                               .parse("<|tool_call>call:fill{A:1,A:2}<tool_call|>", 64,
                                      *ninferno::chat::build_tool_call_output_contract(
                                          definitions, true, ToolCallFormat::Gemma4));
        failures += check(gemma.tool_calls.size() == 1 &&
                              Json::parse(gemma.tool_calls[0].arguments_json).value("A", 0) == 2,
                          "gemma4 parser keeps the last of a repeated key");
        const auto python = ninferno::chat::tool_call_syntax(ToolCallFormat::Pythonic)
                                .parse("<function_calls>fill(A=1, A=2)</function_calls>", 64,
                                       *ninferno::chat::build_tool_call_output_contract(
                                           definitions, true, ToolCallFormat::Pythonic));
        failures += check(python.tool_calls.size() == 1 &&
                              Json::parse(python.tool_calls[0].arguments_json).value("A", 0) == 2,
                          "pythonic parser keeps the last of a repeated key");
    }
    // Gemma 4 writes a key of other characters quoted, and its parser reads it back.
    {
        const Json spaced = Json::parse(
            R"({"type":"object","properties":{"two words":{"type":"integer"}},"required":["two words"],"additionalProperties":false})");
        const std::vector<ToolCallConstraintTool> tools = {
            {.name = "fill", .parameters_json = spaced.dump(), .strict = true}};
        ninferno::OutputConstraintSpec spec;
        spec.kind                   = ninferno::OutputConstraintKind::StructuralTag;
        spec.special_tokens_visible = true;
        spec.definition = ninferno::chat::tool_call_syntax(ToolCallFormat::Gemma4)
                              .structural_tag(tools, ToolCallRequirement::Named, "fill", true);
        const auto compiled = compiler.compile(spec);
        failures += check(
            grammar_accepts(compiled, "<|tool_call>call:fill{<|\"|>two words<|\"|>:3}<tool_call|>"),
            "gemma4 strict quoted key");
        failures += check(
            !grammar_accepts(compiled, "<|tool_call>call:fill{two words:3}<tool_call|>"),
            "gemma4 strict refuses a bare key with a space");
    }
    return failures;
}

// The tiny BPE of support/tiny_hf_tokenizer.h: "a"+"b" merge, one special added token,
// byte-fallback decoding.
int test_codec() {
    int failures = 0;
    const ninferno::text::HfTokenCodec codec(kTinyHfTokenizer, "", R"({"eos_token_id": 9})");
    const std::string text = "ab<T>ab a";
    const std::vector<std::size_t> boundaries = {0, 1, 2, 5, 8, 9};
    const auto encoded = codec.encode_with_boundaries(text, boundaries);
    failures += check(encoded.input_ids == std::vector<int>({2, 9, 2, 3, 0}), "tiny encode");
    const auto exact = [&](std::size_t index) { return encoded.boundaries[index].exact_frontier; };
    failures += check(exact(0) == 0U, "boundary at start");
    failures += check(!exact(1) && encoded.boundaries[1].stable_frontier == 0U,
                      "boundary inside a merged pair is not exact");
    failures += check(exact(2) == 1U, "boundary before an added token");
    failures += check(exact(3) == 2U, "boundary after an added token");
    failures += check(exact(4) == 4U, "exact boundary inside an ordinary run");
    failures += check(exact(5) == 5U, "boundary at the end");

    const std::vector<ninferno::text::ByteSpan> literal = {{2, 5}};
    const auto guarded = codec.encode_with_boundaries(text, {}, {}, literal);
    failures += check(guarded.input_ids == std::vector<int>({2, 4, 5, 6, 2, 3, 0}),
                      "literal span suppresses the added token");

    failures += check(codec.decoded_token(7).bytes == "A", "byte-fallback token bytes");
    failures += check(codec.decoded_token(8).bytes == "\xE2", "partial UTF-8 token bytes");
    failures += check(codec.decoded_token(9).special && codec.decoded_token(9).bytes == "<T>",
                      "special token bytes");
    failures += check(codec.default_stop_token_ids() == std::vector<int>({9}),
                      "generation config stops");
    failures += check(codec.token_id("<T>") == 9 && codec.token_id("ab") == 2, "token ids");
    return failures;
}

// The harmony conventions a gpt-oss output is presented under (conventions.json): the analysis
// channel's markers and the final channel's headers, as Frontend::grammar_vocabulary sets them.
ninferno::chat::ReasoningMarkup harmony_reasoning() {
    const auto harmony = ninferno::chat::resolve_conventions(
        "<|start|>system<|message|>x<|end|><|start|>assistant<|channel|>analysis<|message|>t"
        "<|end|><|start|>assistant<|channel|>final<|message|>a<|end|><|start|>assistant to="
        "{{ name }}<|channel|>commentary json<|message|>{}<|call|>");
    return harmony.reasoning.value_or(ninferno::chat::ReasoningMarkup{});
}

// The tool_choice none steer compiled as the serve layer compiles it (reads_answer_header).
std::shared_ptr<const ninferno::structured::CompiledConstraint>
compile_refusal_tag(const ninferno::structured::ConstraintCompiler& compiler, bool visible) {
    ninferno::OutputConstraintSpec spec;
    spec.kind                   = ninferno::OutputConstraintKind::StructuralTag;
    spec.special_tokens_visible = visible;
    spec.reads_answer_header    = true;
    spec.definition =
        ninferno::chat::tool_call_syntax(ToolCallFormat::Harmony).refusal_structural_tag();
    return compiler.compile(spec);
}

// The request constraint as the Engine builds it for a gpt-oss prompt that ends at
// "<|start|>assistant": the model may open its analysis at the first token, the output is
// presented (not raw).
ninferno::structured::RequestConstraint
steered_request(const std::shared_ptr<const ninferno::structured::CompiledConstraint>& compiled) {
    return ninferno::structured::RequestConstraint(compiled, false, true, true);
}

// tool_choice none steer (#578): harmony spells the headers of an output that is at most one
// analysis and then the final message; the other syntaxes need no header constraint (their tags
// stay empty, so their requests are not constrained). Fed byte by byte here; the real tokens are
// test_refusal_tag_gpt_oss_tokens'.
int test_refusal_structural_tag() {
    int failures = 0;
    for (const auto format :
         {ToolCallFormat::QwenXml, ToolCallFormat::HermesJson, ToolCallFormat::Gemma4,
          ToolCallFormat::MistralJson, ToolCallFormat::Llama3Json, ToolCallFormat::Pythonic,
          ToolCallFormat::GraniteJson, ToolCallFormat::Atem}) {
        failures += check(ninferno::chat::tool_call_syntax(format).refusal_structural_tag().empty(),
                          "no refusal tag outside harmony");
    }
    const ninferno::chat::ReasoningMarkup reasoning = harmony_reasoning();
    failures += check(reasoning.open == "<|channel|>analysis<|message|>" &&
                          reasoning.close == "<|end|>" && reasoning.content_open.size() == 2,
                      "harmony conventions for the refusal tag");
    ninferno::structured::GrammarVocabulary vocabulary = byte_vocabulary();
    vocabulary.reasoning_open                          = reasoning.open;
    vocabulary.reasoning_close                         = reasoning.close;
    vocabulary.content_open                            = reasoning.content_open;
    const ninferno::structured::ConstraintCompiler compiler(vocabulary);
    const auto compiled = compile_refusal_tag(compiler, true);
    failures += check(ninferno::structured::reads_answer_header(*compiled),
                      "the steer is compiled to read the answer header");
    const auto feed = [&](ninferno::structured::RequestConstraint& request, std::string_view text) {
        std::vector<ninferno::TokenId> tokens;
        for (const char c : text) { tokens.push_back(static_cast<unsigned char>(c)); }
        request.commit(tokens);
    };
    // The prompt ends at "<|start|>assistant": the output begins with the channel. A sequence
    // the constraint admits (prefixes of an output included) or refuses before its end.
    const auto admits = [&](std::string_view text) {
        auto request = steered_request(compiled);
        feed(request, text);
        return !request.violated();
    };
    const std::string analysis     = "<|channel|>analysis<|message|>a<|end|>";
    const std::string final_header = "<|start|>assistant<|channel|>final<|message|>";
    for (const std::string& ok : {
             // The analysis is free: markup in it is its own text.
             "<|channel|>analysis<|message|>think to=x <|channel|>commentary to=python<|end|>" +
                 final_header + "It is sunny; set x to=3, a commentary.",
             std::string("<|channel|>final<|message|>It is sunny; set x to=3, a commentary."),
             std::string("<|channel|>final<|message|>to=functions.x is prose here"),
             std::string("<|channel|>final<|message|>"),
             analysis + final_header + "b",
             analysis + "\n" + final_header + "b",
             // Prefixes of an output: the constraint has not refused them yet.
             std::string(""),
             std::string("<|channel|>"),
             std::string("<|channel|>analysis"),
             std::string("<|channel|>analysis<|message|>still thinking"),
             analysis,
             analysis + "<|start|>assistant",
         }) {
        failures += check(admits(ok), "refusal tag admits: " + ok);
    }
    for (const std::string& bad : {
             // Before any header: no prose, no recipient, no role, no second channel.
             std::string("Hello there"),
             std::string("t"),
             std::string(" to=functions.x<|channel|>commentary"),
             std::string(" to"),
             std::string("\n<|channel|>final<|message|>b"),
             std::string("<|start|>assistant<|channel|>final<|message|>b"),
             std::string("<tool_call> as text"),
             // The channel: analysis or final, then <|message|> at once.
             std::string("<|channel|>commentary to=functions.x"),
             std::string("<|channel|>analysis to=python<|message|>"),
             std::string("<|channel|>analysis<|constrain|>json"),
             std::string("<|channel|>final <|constrain|>json<|message|>{}"),
             std::string("<|channel|>final<|constrain|>json"),
             std::string("<|channel|>final to=functions.x<|message|>"),
             std::string("<|channel|>analysisx<|message|>"),
             // After the analysis: only the final message, behind its exact header.
             analysis + "Hello",
             analysis + "<|channel|>final<|message|>b",
             analysis + "<|start|>assistant to=functions.x<|channel|>commentary",
             analysis + "<|start|>assistant<|channel|>commentary to=functions.x",
             analysis + "<|start|>assistant<|channel|>analysis<|message|>more thought",
             analysis + "<|start|>assistantx to=python<|channel|>analysis<|message|>",
             analysis + "<|start|>assistant<|message|> to=python",
             analysis + "<|start|>assistant<|channel|>final<|constrain|>json",
             // The final text holds no markup: the final message ends the output.
             std::string("<|channel|>final<|message|>b<|end|>"),
             std::string("<|channel|>final<|message|>b<|start|>assistant<|channel|>commentary"),
             std::string("<|channel|>final<|message|>b to=python<|channel|>analysis<|message|>c"),
             std::string("<|channel|>final<|message|>b<|message|>"),
             std::string("<|channel|>final<|message|>b<|constrain|>json"),
             // #665: a recipient in prose before an analysis header.
             std::string("x to=python<|channel|>analysis<|message|>code"),
         }) {
        failures += check(!admits(bad), "refusal tag refuses: " + bad);
    }
    // Where the output may end (the stop token, 256, is admitted) and where it may not.
    const auto may_stop = [&](std::string_view text) {
        auto request = steered_request(compiled);
        feed(request, text);
        std::vector<std::uint32_t> row(request.mask_words());
        request.fill_round({}, row.data(), row.size());
        return !request.violated() && ((row[256U >> 5U] >> (256U & 31U)) & 1U) != 0U;
    };
    for (const std::string& whole :
         {std::string("<|channel|>final<|message|>"),
          std::string("<|channel|>final<|message|>It is 3."), analysis + final_header + "b"}) {
        failures += check(may_stop(whole), "refusal tag may stop after: " + whole);
    }
    for (const std::string& partial :
         {std::string(""), std::string("<|channel|>"), std::string("<|channel|>final"),
          std::string("<|channel|>analysis<|message|>a"), analysis, analysis + "<|start|>",
          analysis + "<|start|>assistant<|channel|>final"}) {
        failures += check(!may_stop(partial), "refusal tag may not stop after: " + partial);
    }
    return failures;
}

// gpt-oss-20b's own token ids (openai/gpt-oss-20b at the revision
// tests/chat/hf_chat_template_parity.py pins, read from its tokenizer.json with a byte-level BPE
// over the o200k split; nothing guessed). The harmony special tokens are added tokens; the words
// are what the tokenizer makes of them ("commentary" is "comment" "ary", "
// to=functions.get_weather" is " to" "=" "functions" ".get" "_weather"). o200k's 256 byte tokens
// are its first ids, in GPT-2's byte order ('!' is 0, '=' 28, '\n' 198, ' ' 220).
namespace oss {
using ninferno::TokenId;
constexpr TokenId kEndOfText       = 199999; // <|endoftext|>, a stop
constexpr TokenId kReturn          = 200002; // <|return|>, the eos
constexpr TokenId kConstrain       = 200003; // <|constrain|>
constexpr TokenId kChannel         = 200005; // <|channel|>
constexpr TokenId kStart           = 200006; // <|start|>
constexpr TokenId kEnd             = 200007; // <|end|>
constexpr TokenId kMessage         = 200008; // <|message|>
constexpr TokenId kCall            = 200012; // <|call|>, a stop
constexpr TokenId kAssistant       = 173781;
constexpr TokenId kAnalysis        = 35644;
constexpr TokenId kFinal           = 17196;
constexpr TokenId kComment         = 12606; // "comment" (of "commentary")
constexpr TokenId kAry             = 815;   // "ary"
constexpr TokenId kSpaceCommentary = 49159; // " commentary"
constexpr TokenId kTo              = 316;   // " to"
constexpr TokenId kFunctions       = 44580;
constexpr TokenId kDotGet          = 775;    // ".get"
constexpr TokenId kWeather         = 170154; // "_weather"
constexpr TokenId kJson            = 4108;
constexpr TokenId kPython          = 29010;
constexpr TokenId kIt              = 3206;  // "It"
constexpr TokenId kIs              = 382;   // " is"
constexpr TokenId kSunny           = 46726; // " sunny"
constexpr TokenId kNo              = 3160;  // "No"
constexpr TokenId kTool            = 4584;  // " tool"
constexpr TokenId kGtNewline       = 523;   // ">\n" ('>' and a newline, one token)
// Ids 0..200018: the last added token is 200018.
constexpr std::uint32_t kDomain = 200019;

// A byte's token: GPT-2's bytes_to_unicode order, the printable bytes first.
constexpr TokenId byte(unsigned char value) {
    if (value >= '!' && value <= '~') { return value - '!'; }
    if (value >= 0xA1 && value <= 0xAC) { return 94 + (value - 0xA1); }
    if (value >= 0xAE) { return 106 + (value - 0xAE); }
    if (value <= ' ') { return 188 + value; }
    if (value <= 0xA0) { return 221 + (value - 0x7F); }
    return 255; // 0xAD
}

static_assert(byte('=') == 28 && byte('.') == 13 && byte('x') == 87 && byte(' ') == 220 &&
              byte('\n') == 198 && byte('\t') == 197);

} // namespace oss

// The grammar vocabulary a gpt-oss Frontend builds, restricted to the tokens the sequences below
// use: every byte, the header and call words, a few words of prose. The harmony markers are
// structural, so not special (the grammar reads them); <|return|> and <|endoftext|> are special.
// The ids no fixture word takes are left out (empty, never admitted).
ninferno::structured::GrammarVocabulary gpt_oss_vocabulary() {
    ninferno::structured::GrammarVocabulary out;
    out.token_domain = oss::kDomain;
    out.token_bytes.resize(out.token_domain);
    out.special.assign(out.token_domain, true);
    const auto set = [&](ninferno::TokenId id, std::string bytes, bool special) {
        out.token_bytes[static_cast<std::size_t>(id)] = std::move(bytes);
        out.special[static_cast<std::size_t>(id)]     = special;
    };
    for (int value = 0; value < 256; ++value) {
        set(oss::byte(static_cast<unsigned char>(value)), std::string(1, static_cast<char>(value)),
            false);
    }
    const std::vector<std::pair<ninferno::TokenId, std::string>> words = {
        {oss::kAssistant, "assistant"},
        {oss::kAnalysis, "analysis"},
        {oss::kFinal, "final"},
        {oss::kComment, "comment"},
        {oss::kAry, "ary"},
        {oss::kSpaceCommentary, " commentary"},
        {oss::kTo, " to"},
        {oss::kFunctions, "functions"},
        {oss::kDotGet, ".get"},
        {oss::kWeather, "_weather"},
        {oss::kJson, "json"},
        {oss::kPython, "python"},
        {oss::kIt, "It"},
        {oss::kIs, " is"},
        {oss::kSunny, " sunny"},
        {oss::kNo, "No"},
        {oss::kTool, " tool"},
        {oss::kGtNewline, ">\n"},
        {oss::kConstrain, "<|constrain|>"},
        {oss::kChannel, "<|channel|>"},
        {oss::kStart, "<|start|>"},
        {oss::kEnd, "<|end|>"},
        {oss::kMessage, "<|message|>"},
        {oss::kCall, "<|call|>"},
    };
    for (const auto& [id, bytes] : words) { set(id, bytes, false); }
    set(oss::kReturn, "<|return|>", true);
    set(oss::kEndOfText, "<|endoftext|>", true);
    out.stop_token_ids                              = {oss::kReturn, oss::kCall, oss::kEndOfText};
    const ninferno::chat::ReasoningMarkup reasoning = harmony_reasoning();
    out.reasoning_open                              = reasoning.open;
    out.reasoning_close                             = reasoning.close;
    out.content_open                                = reasoning.content_open;
    return out;
}

// The tokens one mask row admits, as a sorted list.
std::vector<ninferno::TokenId> admitted(const std::vector<std::uint32_t>& row,
                                        std::size_t offset = 0, std::size_t words = 0) {
    if (words == 0) { words = row.size() - offset; }
    std::vector<ninferno::TokenId> out;
    for (std::size_t word = 0; word < words; ++word) {
        for (std::uint32_t bit = 0; bit < 32U; ++bit) {
            if (((row[offset + word] >> bit) & 1U) != 0U) {
                out.push_back(static_cast<ninferno::TokenId>(word * 32U + bit));
            }
        }
    }
    return out;
}

// tool_choice none on gpt-oss (#578), token by token with the model's own ids: the rows the
// Engine applies at each position of recorded outputs (the channel form without an analysis,
// an analysis and then the final message, the thinking-budget control injected into the
// analysis, refused headers), and speculative rounds with DFlash drafts the mask refuses. Both
// special-token visibilities: the harmony markers are structural, so the rows are the same.
int test_refusal_tag_gpt_oss_tokens() {
    using ninferno::TokenId;
    using Tokens = std::vector<TokenId>;
    int failures = 0;
    const ninferno::structured::ConstraintCompiler compiler(gpt_oss_vocabulary());
    const auto sorted = [](Tokens tokens) {
        std::sort(tokens.begin(), tokens.end());
        return tokens;
    };
    // The rows past a header's first bytes: the special token and the byte that begins it.
    const Tokens channel    = sorted({oss::kChannel, oss::byte('<')});
    const Tokens message    = sorted({oss::kMessage, oss::byte('<')});
    const Tokens a_channel  = sorted({oss::kAnalysis, oss::kFinal, oss::byte('a'), oss::byte('f')});
    const Tokens role       = sorted({oss::kAssistant, oss::byte('a')});
    const Tokens final_only = sorted({oss::kFinal, oss::byte('f')});
    // After the analysis's <|end|>: the next message's <|start|>, or a short blank run first.
    const Tokens after_end = sorted({oss::kStart, oss::byte('<'), oss::byte(' '), oss::byte('\t'),
                                     oss::byte('\n'), oss::byte('\r')});
    const Tokens stops     = {oss::kEndOfText, oss::kReturn, oss::kCall};
    const Tokens sunny     = {oss::kIt, oss::kIs, oss::kSunny, oss::byte('.')};
    for (const bool visible : {false, true}) {
        const std::string label = visible ? " (special tokens visible)" : "";
        const auto compiled     = compile_refusal_tag(compiler, visible);
        const std::size_t words = ninferno::structured::vocabulary_view(*compiled).mask_words;
        std::vector<std::uint32_t> row(words);
        const auto next = [&](ninferno::structured::RequestConstraint& request) {
            std::fill(row.begin(), row.end(), 0U);
            request.fill_round({}, row.data(), words);
            return admitted(row);
        };
        const auto has = [&](TokenId token) {
            return ((row[static_cast<std::size_t>(token) >> 5U] >> (token & 31)) & 1U) != 0U;
        };
        // Inside the analysis the row is every token but the stops (the output cannot end there).
        const auto reasoning_row = [&] {
            return std::all_of(stops.begin(), stops.end(), [&](TokenId t) { return !has(t); }) &&
                   admitted(row).size() == oss::kDomain - stops.size();
        };
        const auto commit = [](ninferno::structured::RequestConstraint& request, Tokens tokens) {
            request.commit(tokens);
            return !request.violated();
        };

        // 1. The channel form, no analysis: <|channel|>final<|message|>It is sunny.<|return|>
        {
            auto request = steered_request(compiled);
            failures += check(next(request) == channel,
                              "position 0 admits only <|channel|> (not ' to', <|start|>, prose, a "
                              "stop)" +
                                  label);
            failures += check(commit(request, {oss::kChannel}) && next(request) == a_channel,
                              "after <|channel|> only analysis or final (not commentary)" + label);
            failures += check(commit(request, {oss::kFinal}) && next(request) == message,
                              "after final only <|message|> (not <|constrain|>, ' ')" + label);
            failures += check(commit(request, {oss::kMessage}), "the final header" + label);
            next(request);
            failures +=
                check(has(oss::kIt) && has(oss::kTo) && has(oss::kComment) && has(oss::kReturn) &&
                          !has(oss::kEnd) && !has(oss::kStart) && !has(oss::kChannel) &&
                          !has(oss::kMessage) && !has(oss::kConstrain),
                      "the final text: prose and the end, no harmony markup" + label);
            failures += check(commit(request, sunny), "the final text" + label);
            next(request);
            failures += check(has(oss::kReturn) && has(oss::byte(' ')) && !has(oss::kEnd),
                              "after the final text: more prose or <|return|>" + label);
            failures += check(commit(request, {oss::kReturn}) && request.stats().complete,
                              "the channel form completes at <|return|>" + label);
        }
        // 2. An analysis, then the final message.
        {
            auto request = steered_request(compiled);
            failures += check(commit(request, {oss::kChannel, oss::kAnalysis, oss::kMessage}),
                              "the analysis header" + label);
            next(request);
            failures += check(reasoning_row(), "inside the analysis: free, no stop" + label);
            // A call the model only thinks about, markup and all, is the analysis's text.
            failures += check(commit(request, {oss::kIt, oss::kTo, oss::byte('='), oss::kPython,
                                               oss::byte(' '), oss::kConstrain, oss::kJson,
                                               oss::kChannel, oss::kComment, oss::kAry}),
                              "the analysis takes markup as its text" + label);
            next(request);
            failures += check(reasoning_row(), "the analysis stays free" + label);
            failures += check(commit(request, {oss::kEnd}) && next(request) == after_end,
                              "after <|end|> only <|start|> (or blanks)" + label);
            failures += check(commit(request, {oss::kStart}) && next(request) == role,
                              "after <|start|> only assistant" + label);
            failures += check(commit(request, {oss::kAssistant}) && next(request) == channel,
                              "after the role only <|channel|> (not ' to')" + label);
            failures += check(commit(request, {oss::kChannel}) && next(request) == final_only,
                              "after the analysis only final (not analysis, commentary)" + label);
            failures += check(commit(request, {oss::kFinal}) && next(request) == message,
                              "after final only <|message|>" + label);
            failures += check(commit(request, {oss::kMessage, oss::kNo, oss::kTool, oss::byte('.'),
                                               oss::kReturn}) &&
                                  request.stats().complete,
                              "analysis then final completes at <|return|>" + label);
        }
        // 3. Refused, each at its last token.
        const Tokens analysis = {oss::kChannel, oss::kAnalysis, oss::kMessage, oss::kIt, oss::kEnd};
        const auto then       = [&](Tokens head, Tokens tail) {
            head.insert(head.end(), tail.begin(), tail.end());
            return head;
        };
        for (const Tokens& refused : std::vector<Tokens>{
                 {oss::kTo},
                 {oss::kStart},
                 {oss::kIt},
                 {oss::kChannel, oss::kComment},
                 {oss::kChannel, oss::kSpaceCommentary},
                 {oss::kChannel, oss::kAnalysis, oss::kTo},
                 {oss::kChannel, oss::kAnalysis, oss::byte(' ')},
                 {oss::kChannel, oss::kAnalysis, oss::kConstrain},
                 {oss::kChannel, oss::kFinal, oss::kConstrain},
                 {oss::kChannel, oss::kFinal, oss::byte(' ')},
                 then(analysis, {oss::kIt}),
                 then(analysis, {oss::kChannel}),
                 then(analysis, {oss::kStart, oss::kAssistant, oss::kTo}),
                 then(analysis, {oss::kStart, oss::kAssistant, oss::kChannel, oss::kAnalysis}),
                 then(analysis, {oss::kStart, oss::kAssistant, oss::kChannel, oss::kComment}),
                 {oss::kChannel, oss::kFinal, oss::kMessage, oss::kIt, oss::kEnd},
                 {oss::kChannel, oss::kFinal, oss::kMessage, oss::kIt, oss::kStart},
                 {oss::kChannel, oss::kFinal, oss::kMessage, oss::kIt, oss::kChannel},
             }) {
            auto request = steered_request(compiled);
            const Tokens head(refused.begin(), refused.end() - 1);
            const bool taken   = commit(request, head);
            const bool refuses = !commit(request, {refused.back()});
            failures +=
                check(taken && refuses, "refused at token " + std::to_string(refused.back()) +
                                            " after " + std::to_string(head.size()) + label);
        }
        // 4. The thinking-budget control injected into the analysis (committed like a sampled
        // token): the analysis closes, the final header follows, the answer is open.
        {
            auto request = steered_request(compiled);
            failures += check(commit(request, {oss::kChannel, oss::kAnalysis, oss::kMessage,
                                               oss::kIt, oss::kEnd, oss::kStart, oss::kAssistant,
                                               oss::kChannel, oss::kFinal, oss::kMessage}) &&
                                  request.stats().complete,
                              "the injected close and final header" + label);
            next(request);
            failures += check(has(oss::kNo) && has(oss::kReturn) && !has(oss::kEnd),
                              "the answer is open after the injected header" + label);
        }
        // 5. Speculative rounds (DFlash drafts): row j follows drafts[0..j); a draft the mask
        // refuses ends what acceptance can take, the rows after it repeat the last valid one, and
        // the committed state is left as it was.
        {
            auto request        = steered_request(compiled);
            const Tokens drafts = {oss::kChannel, oss::kAnalysis, oss::kMessage, oss::kIt};
            std::vector<std::uint32_t> rows((drafts.size() + 1) * words);
            request.fill_round(drafts, rows.data(), words);
            const auto at = [&](std::size_t index) { return admitted(rows, index * words, words); };
            failures += check(at(0) == channel && at(1) == a_channel && at(2) == message,
                              "draft rows through the analysis header" + label);
            const auto free_row = [&](std::size_t index) {
                const Tokens tokens = at(index);
                return tokens.size() == oss::kDomain - stops.size() &&
                       !std::binary_search(tokens.begin(), tokens.end(), oss::kReturn);
            };
            failures += check(free_row(3) && free_row(4), "draft rows inside the analysis" + label);
            failures += check(next(request) == channel, "the round left the start" + label);

            const Tokens refused = {oss::kChannel, oss::kComment, oss::kAry};
            std::vector<std::uint32_t> refused_rows((refused.size() + 1) * words);
            request.fill_round(refused, refused_rows.data(), words);
            const auto refused_at = [&](std::size_t index) {
                return admitted(refused_rows, index * words, words);
            };
            failures += check(refused_at(1) == a_channel && refused_at(2) == a_channel &&
                                  refused_at(3) == a_channel,
                              "a refused draft (commentary): its row and the next repeat the last "
                              "valid one" +
                                  label);
            failures += check(!request.violated() && commit(request, {oss::kChannel}) &&
                                  next(request) == a_channel,
                              "the accepted prefix commits after a refused draft" + label);

            // Through the analysis's end: <|end|> <|start|> assistant, then a recipient.
            auto thought = steered_request(compiled);
            failures +=
                check(commit(thought, {oss::kChannel, oss::kAnalysis, oss::kMessage, oss::kIt}),
                      "the analysis before the window" + label);
            const Tokens window = {oss::kEnd, oss::kStart, oss::kAssistant, oss::kTo,
                                   oss::byte('=')};
            std::vector<std::uint32_t> window_rows((window.size() + 1) * words);
            thought.fill_round(window, window_rows.data(), words);
            const auto window_at = [&](std::size_t index) {
                return admitted(window_rows, index * words, words);
            };
            failures += check(window_at(1) == after_end && window_at(2) == role &&
                                  window_at(3) == channel && window_at(4) == channel &&
                                  window_at(5) == channel,
                              "a window through <|end|><|start|>assistant: ' to' refused" + label);
            failures += check(commit(thought, {oss::kEnd, oss::kStart, oss::kAssistant}) &&
                                  next(thought) == channel,
                              "the accepted prefix of the window commits" + label);
        }
        // 6. The open marker spelled in bytes up to "<|message|", then ">\n" completes it and
        // goes on: the grammar reads the marker's bytes only (the newline is the analysis's) and,
        // after <|end|>, goes on from the marker, committed and through one speculative window.
        {
            Tokens spelled = {oss::kChannel, oss::kAnalysis};
            for (const char c : std::string_view("<|message|")) {
                spelled.push_back(oss::byte(static_cast<unsigned char>(c)));
            }
            const Tokens last_byte = sorted({oss::byte('>'), oss::kGtNewline});
            auto request           = steered_request(compiled);
            failures += check(commit(request, spelled) && next(request) == last_byte,
                              "the marker's last byte: '>' or '>\\n'" + label);
            failures += check(commit(request, {oss::kGtNewline}),
                              "'>\\n' completes the marker and opens the analysis" + label);
            next(request);
            failures += check(reasoning_row(), "after '>\\n': the analysis, free" + label);
            failures += check(commit(request, {oss::kIt, oss::kEnd}) && next(request) == after_end,
                              "after a spelled marker and <|end|>: only <|start|>" + label);
            failures +=
                check(commit(request, {oss::kStart, oss::kAssistant, oss::kChannel, oss::kFinal,
                                       oss::kMessage, oss::kNo, oss::kReturn}) &&
                          request.stats().complete,
                      "the final message completes after a spelled marker" + label);

            auto fresh    = steered_request(compiled);
            Tokens window = spelled;
            window.insert(window.end(), {oss::kGtNewline, oss::kIt, oss::kEnd, oss::kStart});
            std::vector<std::uint32_t> rows((window.size() + 1) * words);
            fresh.fill_round(window, rows.data(), words);
            const auto at = [&](std::size_t index) { return admitted(rows, index * words, words); };
            const std::size_t gt = spelled.size(); // the row ">\n" is drafted at
            const auto free_row  = [&](std::size_t index) {
                const Tokens tokens = at(index);
                return tokens.size() == oss::kDomain - stops.size() &&
                       !std::binary_search(tokens.begin(), tokens.end(), oss::kReturn);
            };
            failures += check(at(gt) == last_byte && free_row(gt + 1) && free_row(gt + 2) &&
                                  at(gt + 3) == after_end && at(gt + 4) == role,
                              "a window through a spelled marker and <|end|>" + label);
            failures += check(!fresh.violated() && next(fresh) == channel,
                              "the window left the committed state at the start" + label);
        }
    }
    return failures;
}

} // namespace

int main() {
    int failures = 0;
    failures += test_conventions();
    failures += test_bare_json_call_dropped();
    failures += test_harmony_any_recipient_under_none();
    failures += test_refusal_structural_tag();
    failures += test_refusal_tag_gpt_oss_tokens();
    failures += test_parsers();
    failures += test_atem_missing_tags();
    failures += test_streaming_decoder();
    failures += test_forced_stop_cut();
    failures += test_structural_tags();
    failures += test_argument_key_order();
    failures += test_codec();
    if (failures != 0) {
        std::cerr << failures << " failure(s)\n";
        return 1;
    }
    std::cout << "chat: all checks passed\n";
    return 0;
}
