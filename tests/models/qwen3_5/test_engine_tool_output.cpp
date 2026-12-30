// The bytes a model writes are nobody's promise, and the tool-call decoder reads them on the
// engine's thread. For every syntax: its markup torn and mixed with random bytes, beside requests
// without tools; then the same with a decoder that throws at the call's opening, halfway through
// it and at its end (NINFERNO_DEBUG_OUTPUT_ERROR_FILE). The request with the tools ends with an
// error, streamed or not; the others answer byte for byte as they do alone, and the Engine is not
// reset. The whole engine over a model that is nothing but its state (state_only_engine.h): a GPU,
// no artifact.

#include "chat/tool_calls.h"
#include "state_only_engine.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace ninferno::test::state_only;
using ninferno::TokenId;
using ninferno::chat::ToolCallFormat;

int failures = 0;

void check(bool condition, const std::string& what) {
    if (condition) { return; }
    std::cerr << "FAIL: " << what << '\n';
    ++failures;
}

struct Syntax {
    const char* name;
    ToolCallFormat format;
    const char* call; // one whole call
};

constexpr Syntax kSyntaxes[] = {
    {"Qwen XML", ToolCallFormat::QwenXml,
     "<tool_call>\n<function=write>\n<parameter=text>\nhello\n</parameter>\n<parameter=n>\n3\n"
     "</parameter>\n</function>\n</tool_call>"},
    {"Hermes JSON", ToolCallFormat::HermesJson,
     "<tool_call>\n{\"name\": \"write\", \"arguments\": {\"text\": \"hello\", \"n\": 3}}\n"
     "</tool_call>"},
    {"Gemma 4", ToolCallFormat::Gemma4,
     "<|tool_call>call:write{text:<|\"|>hello<|\"|>,n:3}<tool_call|>"},
    {"Mistral JSON", ToolCallFormat::MistralJson,
     "[TOOL_CALLS]write[ARGS]{\"text\": \"hello\", \"n\": 3}"},
    {"Llama 3 JSON", ToolCallFormat::Llama3Json,
     "{\"name\": \"write\", \"parameters\": {\"text\": \"hello\", \"n\": 3}}"},
    {"Harmony", ToolCallFormat::Harmony,
     "<|start|>assistant<|channel|>commentary to=functions.write <|constrain|>json<|message|>"
     "{\"text\": \"hello\", \"n\": 3}<|call|>"},
    {"Pythonic", ToolCallFormat::Pythonic,
     "<function_calls>write(text=\"hello\", n=3)</function_calls>"},
    {"Granite JSON", ToolCallFormat::GraniteJson,
     "<|tool_call|>[{\"name\": \"write\", \"arguments\": {\"text\": \"hello\", \"n\": 3}}]"},
    {"Atem", ToolCallFormat::Atem,
     "<|start|>assistant to=write<|message|><atem:function_calls><atem:invoke name=\"write\">"
     "<atem:parameter name=\"text\">hello</atem:parameter></atem:invoke></atem:function_calls>"},
};
static_assert(std::size(kSyntaxes) == static_cast<std::size_t>(ToolCallFormat::Atem));

const std::vector<std::string> kTools = {
    R"({"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{"text":{"type":"string"},"n":{"type":"integer"}}}}})"};

// Pieces of the call in any order, some of them torn, between bytes of any value: broken UTF-8,
// brackets nested deep, quotes that never close.
std::string torn(const Syntax& syntax, std::mt19937& random) {
    const std::string call = syntax.call;
    const auto below       = [&](std::size_t n) { return random() % n; };
    std::string out        = below(2) == 0 ? call.substr(0, call.size() / 2) : std::string();
    while (out.size() < 280) {
        switch (below(6)) {
        case 0:
            out += call;
            break;
        case 1:
        case 2: {
            const std::size_t at = below(call.size());
            out += call.substr(at, 1 + below(call.size() - at));
            break;
        }
        case 3:
            out.append(1 + below(40), "[{\"(<"[below(5)]);
            break;
        case 4:
            for (std::size_t n = 1 + below(12); n != 0; --n) {
                out += static_cast<char>(below(256));
            }
            break;
        default:
            out += "\xF0\x9F";
            break; // half of a character
        }
    }
    return out;
}

// Makes the model answer `prompt` with `bytes`, then with its stop token.
void write_answer(const std::vector<TokenId>& prompt, const std::string& bytes) {
    Texts texts;
    Text text = 0;
    for (const TokenId token : prompt) { text = texts.after(text, token); }
    for (const char byte : bytes) {
        const auto token = static_cast<TokenId>(static_cast<unsigned char>(byte));
        written[text]    = token;
        text             = texts.after(text, token);
    }
    written[text] = kStop;
}

struct Case {
    const Syntax* syntax = nullptr;
    std::string bytes;
    std::optional<std::uint32_t> throws_at; // of the answer's tokens
    bool streamed      = false;
    std::uint32_t seed = 0; // of its prompt
};

constexpr std::uint32_t kPrompt = 900; // of a request with tools: no other text gets as long

struct Silent final : ninferno::OutputSink {
    void start(ninferno::GenerationStart) override {}

    void progress(ninferno::PromptProgress) override {}

    void timing(ninferno::GenerationTimingObservation) override {}

    void publish(ninferno::OutputDelta) override {}
};

} // namespace

int main() {
    try {
        int devices = 0;
        if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
            std::cout << "SKIP: no CUDA device\n";
            return 77;
        }
        const std::filesystem::path file =
            std::filesystem::temp_directory_path() /
            ("ninferno_output_error_" + std::to_string(std::random_device{}()));
#ifdef _WIN32
        _putenv_s("NINFERNO_DEBUG_OUTPUT_ERROR_FILE", file.string().c_str());
#else
        setenv("NINFERNO_DEBUG_OUTPUT_ERROR_FILE", file.c_str(), 1);
#endif
        std::mt19937 random(312);
        std::vector<Case> cases;
        for (const Syntax& syntax : kSyntaxes) {
            for (int i = 0; i < 12; ++i) {
                cases.push_back({.syntax = &syntax, .bytes = torn(syntax, random)});
            }
            const std::string call = syntax.call;
            const auto last        = static_cast<std::uint32_t>(call.size());
            for (const std::uint32_t at : {3U, last / 2U, last}) {
                for (const bool streamed : {false, true}) {
                    cases.push_back(
                        {.syntax = &syntax, .bytes = call, .throws_at = at, .streamed = streamed});
                }
            }
        }
        for (std::size_t i = 0; i < cases.size(); ++i) {
            cases[i].seed = 9000U + static_cast<std::uint32_t>(i);
            write_answer(prompt(cases[i].seed, kPrompt).token_ids, cases[i].bytes);
        }

        Served engine(engine_options(3, 8));
        constexpr std::uint32_t kBeside = 400;
        const auto left = prompt(1, 300), right = prompt(2, 420);
        const auto left_alone  = engine.run(left, kBeside, false);
        const auto right_alone = engine.run(right, kBeside, false);
        std::atomic<std::uint32_t> throw_behind{0}; // the read tokens of the request with tools
        engine.model().after_row = [&](std::uint32_t end) {
            const std::uint32_t at = throw_behind.load();
            if (at != 0 && end >= at && throw_behind.exchange(0) != 0) { std::ofstream{file}; }
        };
        std::uint32_t calls = 0, errors = 0;
        for (const Case& asked : cases) {
            const std::string where =
                std::string(asked.syntax->name) +
                (asked.throws_at ? ", throws at " + std::to_string(*asked.throws_at) : ", torn") +
                (asked.streamed ? ", streamed" : "");
            auto first                    = engine.submit(left, kBeside, false);
            auto second                   = engine.submit(right, kBeside, false);
            throw_behind                  = asked.throws_at ? kPrompt + *asked.throws_at : 0;
            qwen::PreparedPromptData text = prompt(asked.seed, kPrompt);
            text.tool_call_output =
                ninferno::chat::build_tool_call_output_contract(kTools, true, asked.syntax->format);
            bool failed = false;
            try {
                Silent sink;
                auto request      = engine.submit(std::move(text), 600, false, {}, asked.streamed);
                const auto result = request.wait(asked.streamed ? &sink : nullptr, {});
                calls += static_cast<std::uint32_t>(result.tool_calls.size());
                check(result.generated_token_ids.size() >= asked.bytes.size(),
                      where + ": the answer is cut short");
            } catch (const std::runtime_error& error) {
                failed = std::string(error.what()).find("could not be read") != std::string::npos;
                check(failed, where + ": " + error.what());
            } catch (const std::exception& error) { check(false, where + ": " + error.what()); }
            errors += failed;
            check(failed == asked.throws_at.has_value(),
                  where + (failed ? ": it failed" : ": it did not fail"));
            check(first.wait(nullptr, {}).generated_token_ids == left_alone.generated_token_ids &&
                      second.wait(nullptr, {}).generated_token_ids ==
                          right_alone.generated_token_ids,
                  where + ": another answer beside it");
            check(engine.stats().engine_resets == 0, where + ": the Engine was reset");
            for (const std::string& fault : engine.model().texts.take_faults()) {
                check(false, where + ": " + fault);
            }
            std::filesystem::remove(file);
        }
        check(calls != 0, "no torn answer held a call");
        std::cout << cases.size() << " answers in " << std::size(kSyntaxes) << " syntaxes, "
                  << calls << " calls read, " << errors << " failed as they should\n";
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
    std::cout << (failures == 0 ? "OK tool output\n" : "FAIL tool output\n");
    return failures == 0 ? 0 : 1;
}
