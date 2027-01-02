// Host-side structured-output contracts: JSON Schema support policy, grammar compilation, the
// per-request mask rows used by speculative verification, the reasoning gate, violation handling,
// and the declared mask-row class with the step rule it feeds (runtime/contract/token_mask.h).
// CPU only; uses a synthetic byte-level vocabulary.
#include "runtime/contract/token_mask.h"
#include "structured/constraint.h"
#include "structured/request_constraint.h"
#include "structured/schema_support.h"

#include <nlohmann/json.hpp>

#if defined(__GLIBC__)
#    include <pthread.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <mutex>
#include <condition_variable>
#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <span>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace ninferno;
using namespace ninferno::structured;
using Json = nlohmann::ordered_json;

int failures = 0;

void check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}

// Tokens 0..255 are single bytes; the rest are multi-byte and control tokens.
constexpr TokenId kObjectOpenQuote = 256; // {"
constexpr TokenId kQuoteColon      = 257; // ":
constexpr TokenId kThinkClose      = 258; // </think>
constexpr TokenId kDoubleNewline   = 259; // \n\n
constexpr TokenId kImEnd           = 260; // <|im_end|> (special, stop)
constexpr TokenId kToolCall        = 261; // <tool_call> (special)
constexpr TokenId kTrue            = 262; // true
constexpr TokenId kCloseThenText   = 263; // </think>{  (marker completes mid-token)
constexpr TokenId kThinkOpen       = 264; // <think> (a vocabulary whose model opens reasoning)
constexpr std::uint32_t kDomain    = 300;

GrammarVocabulary vocabulary() {
    GrammarVocabulary out;
    out.token_domain = kDomain;
    out.token_bytes.resize(kDomain);
    out.special.assign(kDomain, false);
    for (int byte = 0; byte < 256; ++byte) {
        out.token_bytes[static_cast<std::size_t>(byte)] = std::string(1, static_cast<char>(byte));
    }
    out.token_bytes[kObjectOpenQuote] = "{\"";
    out.token_bytes[kQuoteColon]      = "\":";
    out.token_bytes[kThinkClose]      = "</think>";
    out.token_bytes[kDoubleNewline]   = "\n\n";
    out.token_bytes[kImEnd]           = "<|im_end|>";
    out.special[kImEnd]               = true;
    out.token_bytes[kToolCall]        = "<tool_call>";
    out.special[kToolCall]            = true;
    out.token_bytes[kTrue]            = "true";
    out.token_bytes[kCloseThenText]   = "</think>{";
    out.stop_token_ids                = {kImEnd};
    out.reasoning_close               = "</think>";
    return out;
}

bool allowed(const std::uint32_t* row, TokenId token) {
    return ((row[static_cast<std::uint32_t>(token) >> 5U] >> (static_cast<std::uint32_t>(token) & 31U)) &
            1U) != 0U;
}

std::vector<TokenId> bytes_of(std::string_view text) {
    std::vector<TokenId> out;
    for (const char c : text) { out.push_back(static_cast<TokenId>(static_cast<unsigned char>(c))); }
    return out;
}

OutputConstraintSpec schema_spec(const Json& schema, bool compact = true) {
    OutputConstraintSpec spec;
    spec.kind         = OutputConstraintKind::JsonSchema;
    spec.definition   = schema.dump();
    spec.compact_json = compact;
    return spec;
}

std::string expect_error(const ConstraintCompiler& compiler, const OutputConstraintSpec& spec) {
    try {
        (void)compiler.compile(spec);
    } catch (const OutputConstraintError& error) { return error.code(); }
    return "accepted";
}

// Drives one request through `text` one byte token at a time: each byte must be admitted by the
// row computed for it and the final row must admit the stop token. `closed`: no proper prefix is
// complete and nothing but whitespace may follow the text.
void walk_text(RequestConstraint& request, std::string_view text, const std::string& label,
               bool closed = true) {
    const std::size_t words = request.mask_words();
    std::vector<std::uint32_t> row(words);
    for (const TokenId token : bytes_of(text)) {
        request.fill_round({}, row.data(), words);
        check(allowed(row.data(), token), label + ": byte token " + std::to_string(token) +
                                              " rejected");
        check(!closed || !allowed(row.data(), kImEnd),
              label + ": stop admitted before completion");
        const TokenId one[] = {token};
        request.commit(one);
    }
    request.fill_round({}, row.data(), words);
    check(allowed(row.data(), kImEnd), label + ": stop not admitted at completion");
    for (TokenId token = 0; closed && token < 256; ++token) {
        check(!allowed(row.data(), token) || token == ' ' || token == '\n' || token == '\t' ||
                  token == '\r',
              label + ": completed grammar admits content token " + std::to_string(token));
    }
    const TokenId stop[] = {kImEnd};
    request.commit(stop);
    const OutputConstraintStats stats = request.stats();
    check(stats.complete && !stats.violated, label + ": not complete after stop");
}

void schema_policy_contract() {
    const auto code = [](const Json& schema) -> std::string {
        try {
            (void)normalize_supported_json_schema(schema);
        } catch (const OutputConstraintError& error) { return error.code(); }
        return "ok";
    };
    check(code(Json::parse(R"({"type":"object","properties":{"a":{"type":"string"}},
        "required":["a"],"additionalProperties":false})")) == "ok",
          "plain object schema");
    check(code(Json::parse(R"({"anyOf":[{"type":"string"},{"type":"null"}],"default":null,
        "title":"x"})")) == "ok",
          "pydantic optional with annotations");
    check(code(Json::parse(R"({"$defs":{"P":{"type":"integer","minimum":0}},
        "type":"object","properties":{"p":{"$ref":"#/$defs/P","description":"d"}}})")) == "ok",
          "$ref with an annotation sibling");
    check(code(Json::parse(R"({"type":"string","enum":["a","b"]})")) == "ok", "typed enum");
    check(code(Json::parse(R"({"type":"object","x-order":1})")) == "ok", "x- extension");
    check(code(Json::parse(R"({"not":{"type":"string"}})")) == "unsupported_schema", "not");
    check(code(Json::parse(R"({"type":"array","uniqueItems":true})")) == "unsupported_schema",
          "uniqueItems");
    check(code(Json::parse(R"({"type":"string","pattern":"^a+$","maxLength":3})")) ==
              "unsupported_schema",
          "pattern with maxLength");
    check(code(Json::parse(R"({"type":"string","format":"ipv4"})")) == "unsupported_schema",
          "unknown format");
    check(code(Json::parse(R"({"$ref":"#/$defs/P","type":"integer"})")) == "unsupported_schema",
          "$ref with an assertion sibling");
    check(code(Json::parse(R"({"type":"object","anyOf":[{"required":["a"]}]})")) ==
              "unsupported_schema",
          "anyOf next to type");
    check(code(Json::parse(R"({"type":"number","multipleOf":0.5})")) == "unsupported_schema",
          "number multipleOf");
    check(code(Json::parse(R"({"allOf":[{"type":"object"},{"required":["a"]}]})")) ==
              "unsupported_schema",
          "allOf with two schemas");
    check(code(Json::parse(R"({"minimum":1})")) == "unsupported_schema", "minimum without type");
    check(code(Json::parse(R"({"type":"object","required":["a"]})")) == "unsupported_schema",
          "required without a property");
    check(code(Json::parse(R"({"type":"string","nullable":true})")) == "ok",
          "non-vocabulary keyword is ignored");
    check(code(Json::parse(R"({"type":"number","divisibleBy":2})")) == "unsupported_schema",
          "draft-03 assertion");
    check(code(Json::parse(R"({"type":"array","items":{"type":"string"},
        "additionalItems":false})")) == "ok",
          "additionalItems without tuple items has no effect");
    check(code(Json::parse(R"({"type":"array","items":[{"type":"string"}],
        "additionalItems":false})")) == "unsupported_schema",
          "additionalItems with tuple items");
    check(code(Json::parse(R"({"type":"object","properties":{"a":{"$ref":"#/components/A"}},
        "components":{"A":{"type":"string"}}})")) == "unsupported_schema",
          "$ref into a dropped keyword");
    check(code(Json::parse(R"({"type":"object","properties":{"a":{"id":"http://x/a",
        "type":"object","properties":{"b":{"$ref":"#/definitions/B"}}}},
        "definitions":{"B":{"type":"string"}}})")) == "unsupported_schema",
          "$ref below a nested base URI");
    check(code(Json::parse(R"({"type":"object","properties":{"a":{"id":"#/properties/a",
        "type":"object","properties":{"b":{"$ref":"#/definitions/B"}}}},
        "definitions":{"B":{"type":"string"}}})")) == "ok",
          "fragment-only nested id keeps the base URI");
    check(code(Json::parse(R"({"type":"integer","exclusiveMinimum":true})")) == "invalid_schema",
          "draft-04 exclusive bound without a bound");
    check(code(Json::parse(R"({"$ref":"http://example.com/s"})")) == "unsupported_schema",
          "remote $ref");
    check(code(Json::parse(R"({"type":"strin"})")) == "invalid_schema", "unknown type name");
    check(code(Json::parse(R"({"type":"integer","enum":["a"]})")) == "invalid_schema",
          "enum outside type");

    const Json normalized =
        normalize_supported_json_schema(Json::parse(R"({"type":"object","properties":{
            "tags":{"type":"array"},"meta":{"type":"object"}}})"));
    check(normalized["properties"]["tags"]["items"] == true, "array without items is opened");
    check(normalized["properties"]["meta"]["additionalProperties"] == true,
          "object without property space is opened");
    check(!normalized.contains("additionalProperties"), "declared object stays strict");

    const Json dialects = normalize_supported_json_schema(Json::parse(R"({"type":"object",
        "javaName":"X","properties":{
        "n":{"type":"integer","format":"int32"},
        "m":{"type":"integer","format":"int64","minimum":0},
        "f":{"type":"number","format":"float"},
        "s":{"type":"string","format":"password","maxLength":8},
        "e":{"type":"number","minimum":1,"exclusiveMinimum":true,"maximum":5,
             "exclusiveMaximum":false}}})"));
    const Json& props = dialects["properties"];
    check(!dialects.contains("javaName"), "non-vocabulary keyword is dropped");
    check(props["n"]["minimum"] == -2147483648LL && props["n"]["maximum"] == 2147483647LL &&
              !props["n"].contains("format"),
          "int32 becomes range bounds");
    check(props["m"]["minimum"] == 0 && props["m"].contains("maximum"),
          "int64 keeps the declared lower bound");
    check(!props["f"].contains("format"), "number format is an annotation");
    check(!props["s"].contains("format") && props["s"]["maxLength"] == 8,
          "vendor string format is an annotation");
    check(props["e"]["exclusiveMinimum"] == 1 && !props["e"].contains("minimum") &&
              props["e"]["maximum"] == 5 && !props["e"].contains("exclusiveMaximum"),
          "draft-04 boolean exclusive bounds");

    const Json composite = normalize_supported_json_schema(Json::parse(R"({"$defs":{
        "P":{"type":"integer"}},"type":"object","properties":{
        "o":{"type":"object","oneOf":[{"properties":{"a":{"type":"string"}},"required":["a"]},
             {"type":"string"},{"type":["object","null"],"properties":{"b":{"type":"null"}}}]},
        "k":{"type":["integer","string"],"anyOf":[{"type":"number"},true]},
        "e":{"type":"string","enum":["a",1,"b"]},
        "r":{"type":"number","$ref":"#/$defs/P"},
        "big":{"type":"integer","maximum":9223372036854775807,"minimum":-1e30}}})"));
    const Json& cp = composite["properties"];
    check(!cp["o"].contains("type") && cp["o"]["oneOf"].size() == 2 &&
              cp["o"]["oneOf"][0]["type"] == "object" && cp["o"]["oneOf"][1]["type"] == "object",
          "type is distributed into oneOf branches and a string branch is dropped");
    check(cp["k"]["anyOf"][0]["type"] == "integer" &&
              cp["k"]["anyOf"][1]["type"] == Json::parse(R"(["integer","string"])"),
          "type intersection keeps integer inside number");
    check(cp["e"]["enum"] == Json::parse(R"(["a","b"])"), "enum values outside the type");
    check(!cp["r"].contains("type") && cp["r"]["$ref"] == "#/$defs/P",
          "type implied by the $ref target");
    check(cp["big"]["maximum"] == 9007199254740991LL &&
              cp["big"]["minimum"] == -9007199254740991LL,
          "integer bounds narrowed to the I-JSON range");
    check(code(Json::parse(R"({"type":"integer","minimum":1e30})")) == "unsupported_schema",
          "integer lower bound past the I-JSON range");
    check(code(Json::parse(R"({"$defs":{"P":{"type":"number"}},"type":"integer",
        "$ref":"#/$defs/P"})")) == "unsupported_schema",
          "type next to a wider $ref target");
    check(code(Json::parse(R"({"type":"string","anyOf":[{"type":"integer"}]})")) ==
              "invalid_schema",
          "no branch admits the declared type");
}

void compile_error_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec bad_json;
    bad_json.kind       = OutputConstraintKind::JsonSchema;
    bad_json.definition = "{not json";
    check(expect_error(compiler, bad_json) == "invalid_schema", "schema that is not JSON");

    OutputConstraintSpec bad_regex;
    bad_regex.kind       = OutputConstraintKind::Regex;
    bad_regex.definition = "(unclosed";
    check(expect_error(compiler, bad_regex) == "invalid_regex", "unbalanced regex");

    OutputConstraintSpec lookahead;
    lookahead.kind       = OutputConstraintKind::Regex;
    lookahead.definition = "a(?=b)b";
    check(expect_error(compiler, lookahead) == "invalid_regex", "lookahead is rejected");

    // An unrecognized escape is a converter warning (the character would be matched literally);
    // the warning capture turns it into an error instead of a silently different language.
    OutputConstraintSpec escape;
    escape.kind       = OutputConstraintKind::Regex;
    escape.definition = "a\\qb";
    check(expect_error(compiler, escape) == "unsupported_regex",
          "a degrading converter warning is reported instead of ignored");

    OutputConstraintSpec bad_grammar;
    bad_grammar.kind       = OutputConstraintKind::Grammar;
    bad_grammar.definition = "root ::= missing_rule";
    check(expect_error(compiler, bad_grammar) == "invalid_grammar", "undefined EBNF rule");

    OutputConstraintSpec empty_choice;
    empty_choice.kind = OutputConstraintKind::Choice;
    check(expect_error(compiler, empty_choice) == "invalid_choice", "empty choice list");

    OutputConstraintSpec overlapping_one_of = schema_spec(
        Json::parse(R"({"oneOf":[{"type":"object","properties":{"a":{"type":"string"}}},
                     {"type":"object","properties":{"b":{"type":"string"}}}]})"));
    check(expect_error(compiler, overlapping_one_of) == "unsupported_schema",
          "oneOf the compiler would weaken to anyOf");

    OutputConstraintSpec huge;
    huge.kind       = OutputConstraintKind::Regex;
    huge.definition = std::string(300U * 1024U, 'a');
    check(expect_error(compiler, huge) == "constraint_too_large", "oversized definition");
}

void busy_contract() {
    CompilerOptions options;
    options.max_concurrent  = 0;
    options.compile_timeout = std::chrono::milliseconds(20);
    const ConstraintCompiler busy(vocabulary(), options);
    OutputConstraintSpec spec;
    spec.kind = OutputConstraintKind::JsonObject;
    check(expect_error(busy, spec) == "constraint_compiler_busy", "no free compiler slot");
}

// The test vocabulary plus every three-letter lowercase word: a compile does per-state work over
// the whole vocabulary, so a larger one makes an expensive pattern slow, as a real vocabulary does.
GrammarVocabulary large_vocabulary() {
    GrammarVocabulary out = vocabulary();
    for (char a = 'a'; a <= 'z'; ++a) {
        for (char b = 'a'; b <= 'z'; ++b) {
            for (char c = 'a'; c <= 'z'; ++c) { out.token_bytes.push_back(std::string{a, b, c}); }
        }
    }
    out.token_domain = static_cast<std::uint32_t>(out.token_bytes.size());
    out.special.resize(out.token_bytes.size(), false);
    return out;
}

OutputConstraintSpec pattern_spec(const std::string& pattern) {
    OutputConstraintSpec spec;
    spec.kind       = OutputConstraintKind::JsonSchema;
    spec.definition = Json{{"type", "string"}, {"pattern", pattern}}.dump();
    return spec;
}

// Holds a compile at its first checkpoint until the test lets it go, so a "slow" compile is slow by
// construction and the tests depend on no wall-clock race.
class Gate {
public:
    void wait() {
        std::unique_lock lock(mutex_);
        cv_.wait_for(lock, std::chrono::seconds(60), [&] { return open_; });
    }

    void release() {
        {
            std::lock_guard lock(mutex_);
            open_ = true;
        }
        cv_.notify_all();
    }

private:
    std::mutex mutex_;
    std::condition_variable cv_;
    bool open_ = false;
};

CompilerOptions gated_options(Gate& gate) {
    CompilerOptions options;
    options.max_concurrent  = 1;
    options.compile_threads = 2;
    options.compile_timeout = std::chrono::milliseconds(100);
    options.checkpoint_hook = [&gate] { gate.wait(); };
    return options;
}

const char* const kSlowPattern = "^[a-z]{1,20}$";

// A compile that times out keeps running while nobody needs its slot, and is cancelled once
// another request does.
void cancel_contract() {
    CompilerOptions invalid;
    invalid.compile_runtime_multiple = 0;
    bool refused                     = false;
    try {
        const ConstraintCompiler refusing(vocabulary(), invalid);
    } catch (const std::invalid_argument&) { refused = true; }
    check(refused, "a run-time cap of zero timeouts is refused");

    Gate gate;
    const ConstraintCompiler compiler(large_vocabulary(), gated_options(gate));
    const std::string first = expect_error(compiler, pattern_spec(kSlowPattern));
    check(first == "constraint_compile_timeout", "gated compile times out: " + first);

    // An ordinary schema needs the only slot: the orphan is cancelled on its behalf. Its worker is
    // held at the gate, so this request itself finds the slot still taken.
    OutputConstraintSpec simple;
    simple.kind = OutputConstraintKind::JsonObject;
    check(expect_error(compiler, simple) == "constraint_compiler_busy",
          "the slot stays taken while the orphan is held");
    gate.release();
    bool freed = false;
    for (int attempt = 0; attempt < 100 && !freed; ++attempt) {
        const std::string code = expect_error(compiler, simple);
        freed                  = code == "accepted";
        if (!freed && code != "constraint_compiler_busy") { check(false, "unexpected: " + code); }
    }
    check(freed, "the cancelled orphan released its slot to the waiting request");
}

// A request given up while its grammar compiles, or while it waits for a slot, stops waiting at
// once and not at the time limit (#1769).
void given_up_contract() {
    Gate gate;
    CompilerOptions options = gated_options(gate);
    options.compile_timeout = std::chrono::seconds(20);
    const ConstraintCompiler compiler(large_vocabulary(), options);
    const auto given_up = [&](const OutputConstraintSpec& spec) {
        const auto started = std::chrono::steady_clock::now();
        const auto waited  = [&] { return std::chrono::steady_clock::now() - started; };
        try {
            (void)compiler.compile(spec, [&] { return waited() > std::chrono::milliseconds(100); });
        } catch (const ninferno::RequestError& error) {
            return error.kind() == ninferno::RequestErrorKind::Cancelled &&
                   waited() < std::chrono::seconds(5);
        }
        return false;
    };
    check(given_up(pattern_spec(kSlowPattern)), "a request given up waits for its grammar");
    OutputConstraintSpec simple;
    simple.kind = OutputConstraintKind::JsonObject;
    check(given_up(simple), "a request given up waits for a compiler slot");
    gate.release();
    check(expect_error(compiler, simple) == "accepted", "the next request finds a slot");
}

// A compile that overruns the timeout is not thrown away: it finishes in the background and the
// client's retry finds it.
void orphan_result_contract() {
    Gate gate;
    const ConstraintCompiler compiler(large_vocabulary(), gated_options(gate));
    const OutputConstraintSpec spec = pattern_spec(kSlowPattern);
    check(expect_error(compiler, spec) == "constraint_compile_timeout", "gated compile times out");
    gate.release();
    std::string last = "constraint_compile_timeout";
    for (int attempt = 0; attempt < 100 && last != "accepted"; ++attempt) {
        last = expect_error(compiler, spec);
    }
    check(last == "accepted", "the retry of an overrunning compile succeeds");
}

// A compile that ran past its total run-time cap is cancelled however often it is asked for, caches
// nothing, and the next request compiles the constraint whole.
void runtime_cap_contract() {
    Gate gate;
    std::atomic<std::int64_t> clock{1};
    CompilerOptions options = gated_options(gate);
    options.clock_ns        = [&clock] { return clock.load(); };
    const ConstraintCompiler compiler(large_vocabulary(), options);
    const OutputConstraintSpec spec = pattern_spec(kSlowPattern);
    check(expect_error(compiler, spec) == "constraint_compile_timeout", "gated compile times out");
    // Time passes beyond the cap (five timeouts) while the worker is held; it then stops without
    // finishing the masks.
    clock += 60LL * 1000 * 1000 * 1000;
    // The cancelled compile is still running (held at the gate), so a retry waits for it instead of
    // starting a second copy: it times out, it does not even find a free slot.
    check(expect_error(compiler, spec) == "constraint_compile_timeout",
          "a retry waits for the cancelled compile");
    gate.release();
    std::string last = "constraint_compile_timeout";
    for (int attempt = 0; attempt < 100 && last != "accepted"; ++attempt) {
        last = expect_error(compiler, spec);
    }
    check(last == "accepted", "a request after the cap compiles afresh");
    // The cached constraint is complete: a matching text walks through it.
    RequestConstraint request(compiler.compile(spec), false);
    walk_text(request, "\"abc\"", "constraint compiled after a capped one");
}

void json_walk_contract(const ConstraintCompiler& compiler) {
    const Json schema = Json::parse(R"({"type":"object","properties":{
        "name":{"type":"string"},"n":{"type":"integer","minimum":0},"ok":{"type":"boolean"}},
        "required":["name","n"],"additionalProperties":false})");
    auto compiled = compiler.compile(schema_spec(schema));
    check(compiler.compile(schema_spec(schema)) == compiled, "identical spec is cached");
    {
        RequestConstraint request(compiled, false);
        walk_text(request, R"({"name":"a\"b","n":12,"ok":true})", "strict object");
    }
    {
        RequestConstraint request(compiled, false);
        std::vector<std::uint32_t> row(request.mask_words());
        request.fill_round({}, row.data(), row.size());
        check(allowed(row.data(), '{') && allowed(row.data(), kObjectOpenQuote),
              "object start and {\" admitted");
        check(!allowed(row.data(), ' ') && !allowed(row.data(), '['),
              "compact schema rejects whitespace and arrays at the root");
        check(!allowed(row.data(), kToolCall) && !allowed(row.data(), kImEnd),
              "hidden special and stop tokens rejected");
    }
    {
        // Required property missing: the grammar cannot end.
        RequestConstraint request(compiled, false);
        std::vector<std::uint32_t> row(request.mask_words());
        const auto tokens = bytes_of(R"({"name":"x")");
        request.commit(tokens);
        request.fill_round({}, row.data(), row.size());
        check(!allowed(row.data(), '}'), "required property cannot be skipped");
        check(allowed(row.data(), ','), "required property continues");
    }

    OutputConstraintSpec spaced = schema_spec(schema, false);
    RequestConstraint spaced_request(compiler.compile(spaced), false);
    walk_text(spaced_request, "{ \"name\": \"x\",\n  \"n\": 0 }", "whitespace object");
}

void other_kinds_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec choice;
    choice.kind    = OutputConstraintKind::Choice;
    choice.choices = {"yes", "no", "a \"quoted\"\nline"};
    for (const std::string& value : choice.choices) {
        RequestConstraint request(compiler.compile(choice), false);
        walk_text(request, value, "choice " + value);
    }

    OutputConstraintSpec regex;
    regex.kind       = OutputConstraintKind::Regex;
    regex.definition = "[0-9]{3}-[a-z]+";
    RequestConstraint regex_request(compiler.compile(regex), false);
    walk_text(regex_request, "123-abc", "regex", false);

    OutputConstraintSpec grammar;
    grammar.kind       = OutputConstraintKind::Grammar;
    grammar.definition = R"EBNF(root ::= "call(" arg ("," arg)* ")"
arg ::= [0-9]+)EBNF";
    RequestConstraint grammar_request(compiler.compile(grammar), false);
    walk_text(grammar_request, "call(1,22,333)", "ebnf");

    OutputConstraintSpec object;
    object.kind = OutputConstraintKind::JsonObject;
    RequestConstraint object_request(compiler.compile(object), false);
    walk_text(object_request, R"({"free":[1,{"x":null}],"y":"z"})", "json_object");
}

// Speculative rows: row j masks the position after drafts[0..j).
void speculative_rows_contract(const ConstraintCompiler& compiler) {
    const Json schema = Json::parse(R"({"type":"object","properties":{"k":{"type":"boolean"}},
        "required":["k"],"additionalProperties":false})");
    auto compiled     = compiler.compile(schema_spec(schema));
    RequestConstraint request(compiled, false);
    const std::size_t words = request.mask_words();

    const std::vector<TokenId> drafts = {kObjectOpenQuote, 'k', kQuoteColon, kTrue};
    std::vector<std::uint32_t> rows((drafts.size() + 1) * words);
    request.fill_round(drafts, rows.data(), words);
    const auto row = [&](std::size_t index) { return rows.data() + index * words; };
    check(allowed(row(0), kObjectOpenQuote), "row 0 admits {\"");
    check(allowed(row(1), 'k') && !allowed(row(1), 'x'), "row 1 admits only the property name");
    check(allowed(row(2), kQuoteColon), "row 2 admits \":");
    check(allowed(row(3), kTrue) && !allowed(row(3), '"'), "row 3 admits a boolean only");
    check(allowed(row(4), '}') && !allowed(row(4), ','), "row 4 closes the object");

    // Rows are recomputed from the restored matcher: a second call is identical.
    std::vector<std::uint32_t> again(rows.size());
    request.fill_round(drafts, again.data(), words);
    check(again == rows, "fill_round restores the matcher");

    // A draft the grammar rejects: later rows repeat the last consumable row.
    const std::vector<TokenId> bad = {kObjectOpenQuote, 'x', 'y'};
    std::vector<std::uint32_t> bad_rows((bad.size() + 1) * words);
    request.fill_round(bad, bad_rows.data(), words);
    check(std::equal(bad_rows.begin() + static_cast<std::ptrdiff_t>(words),
                     bad_rows.begin() + static_cast<std::ptrdiff_t>(2 * words),
                     bad_rows.begin() + static_cast<std::ptrdiff_t>(2 * words)),
          "row after a rejected draft repeats the previous row");
    check(!allowed(bad_rows.data() + words, 'x'), "rejected draft is disallowed in its row");

    // Commit a prefix the verifier accepted, then the next round starts from it.
    const TokenId accepted[] = {kObjectOpenQuote, 'k'};
    request.commit(accepted);
    std::vector<std::uint32_t> next(words);
    request.fill_round({}, next.data(), words);
    check(std::equal(next.begin(), next.end(), rows.begin() + static_cast<std::ptrdiff_t>(2 * words)),
          "committed prefix continues where the draft row predicted");

    // A stop token accepted mid-window ends consumable rows.
    RequestConstraint done(compiled, false);
    done.commit(bytes_of(R"({"k":true})"));
    const std::vector<TokenId> stop_first = {kImEnd, 'a'};
    std::vector<std::uint32_t> stop_rows(3 * words);
    done.fill_round(stop_first, stop_rows.data(), words);
    check(allowed(stop_rows.data(), kImEnd), "completed grammar admits stop");
    check(std::equal(stop_rows.begin() + static_cast<std::ptrdiff_t>(words),
                     stop_rows.begin() + static_cast<std::ptrdiff_t>(2 * words),
                     stop_rows.begin() + static_cast<std::ptrdiff_t>(2 * words)),
          "rows after an accepted stop repeat");
    const TokenId stop[] = {kImEnd};
    done.commit(stop);
    check(done.stats().complete, "stop completes the constraint");
}

// The constraint starts after the reasoning terminator, also inside one speculative window.
void reasoning_gate_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec spec = schema_spec(Json::parse(R"({"type":"object","properties":{
        "a":{"type":"integer"}},"required":["a"],"additionalProperties":false})"));
    spec.follows_reasoning    = true;
    auto compiled             = compiler.compile(spec);
    RequestConstraint request(compiled, true);
    const std::size_t words = request.mask_words();

    std::vector<std::uint32_t> row(words);
    request.fill_round({}, row.data(), words);
    check(allowed(row.data(), 'x') && allowed(row.data(), kThinkClose) &&
              allowed(row.data(), kToolCall),
          "reasoning is unconstrained");
    check(!allowed(row.data(), kImEnd), "reasoning cannot end the request");

    // One window: reasoning byte, the terminator, blank line, object start.
    const std::vector<TokenId> drafts = {'x', kThinkClose, kDoubleNewline, '{'};
    std::vector<std::uint32_t> rows((drafts.size() + 1) * words);
    request.fill_round(drafts, rows.data(), words);
    const auto at = [&](std::size_t index) { return rows.data() + index * words; };
    check(allowed(at(1), kThinkClose) && !allowed(at(1), kImEnd), "row 1 still in reasoning");
    check(allowed(at(2), kDoubleNewline) && allowed(at(2), '{') && !allowed(at(2), 'x'),
          "row 2 follows the terminator: blank run or the object");
    check(allowed(at(3), '{') && !allowed(at(3), 'x'), "row 3 after the blank line");
    check(allowed(at(4), '"') && !allowed(at(4), '}'), "row 4 inside the object");

    const TokenId committed[] = {'x', kThinkClose, kDoubleNewline};
    request.commit(committed);
    walk_text(request, R"({"a":7})", "after reasoning");

    // The terminator completes inside a token whose tail is content.
    RequestConstraint mid(compiled, true);
    const TokenId close_then_text[] = {kCloseThenText};
    mid.commit(close_then_text);
    check(!mid.violated(), "tail after the terminator is matched");
    std::vector<std::uint32_t> tail_row(words);
    mid.fill_round({}, tail_row.data(), words);
    check(allowed(tail_row.data(), '"') && !allowed(tail_row.data(), '{'),
          "tail bytes advanced the grammar");
}

// A model that opens its reasoning itself (Gemma 4, gpt-oss, Qwen3 with thinking): before its
// first token a row admits the open marker beside the grammar; a token on both keeps both; the
// marker completed rolls the grammar back to the start, which resumes after the terminator and a
// short whitespace run. Speculative rounds leave the committed matcher as they found it.
void self_opened_reasoning_contract() {
    GrammarVocabulary words_with_open       = vocabulary();
    words_with_open.token_bytes[kThinkOpen] = "<think>";
    words_with_open.reasoning_open          = "<think>";
    const ConstraintCompiler compiler(words_with_open);
    OutputConstraintSpec choice;
    choice.kind         = OutputConstraintKind::Choice;
    choice.choices      = {"<tag>", "yes"};
    const auto compiled = compiler.compile(choice);

    RequestConstraint fresh(compiled, false, true);
    const std::size_t words = fresh.mask_words();
    std::vector<std::uint32_t> row(words);
    fresh.fill_round({}, row.data(), words);
    check(allowed(row.data(), kThinkOpen) && allowed(row.data(), '<') && allowed(row.data(), 'y'),
          "before the first token: the open marker and the grammar");
    check(!allowed(row.data(), 'x') && !allowed(row.data(), kImEnd),
          "before the first token: nothing else, no stop");

    RequestConstraint direct(compiled, false, true);
    walk_text(direct, "yes", "no reasoning");
    RequestConstraint shared_prefix(compiled, false, true);
    walk_text(shared_prefix, "<tag>", "text sharing the marker's first bytes");

    RequestConstraint reasoned(compiled, false, true);
    const TokenId open[] = {kThinkOpen, 'x', kThinkClose, '\n'};
    reasoned.commit(open);
    check(!reasoned.violated(), "a reasoning section the model opened is admitted");
    reasoned.fill_round({}, row.data(), words);
    check(allowed(row.data(), 'y') && allowed(row.data(), ' ') && !allowed(row.data(), 'x'),
          "after the terminator: the grammar or a short blank run");
    walk_text(reasoned, "yes", "after self-opened reasoning");

    // The marker spelled byte by byte: the grammar took '<' and 't', then gave way; it starts
    // over after the terminator.
    RequestConstraint spelled(compiled, false, true);
    const TokenId bytes[] = {'<', 't', 'h', 'i', 'n', 'k', '>', 'x', kThinkClose};
    spelled.commit(bytes);
    check(!spelled.violated(), "a marker spelled in bytes opens the reasoning");
    walk_text(spelled, "<tag>", "grammar from its start after a spelled marker");

    // One speculative window through the marker and the terminator.
    RequestConstraint window(compiled, false, true);
    const TokenId first[] = {'<'};
    window.commit(first);
    const std::vector<TokenId> drafts = {'t', 'h', 'i', 'n', 'k', '>', 'x', kThinkClose, 'y'};
    std::vector<std::uint32_t> rows((drafts.size() + 1) * words);
    window.fill_round(drafts, rows.data(), words);
    const auto at = [&](std::size_t index) { return rows.data() + index * words; };
    check(allowed(at(0), 't') && !allowed(at(0), 'y'), "after '<': marker or grammar 't'");
    check(allowed(at(2), 'i') && !allowed(at(2), 'a'), "after '<th': the marker only");
    check(allowed(at(6), 'x') && !allowed(at(6), kImEnd), "inside the reasoning");
    check(allowed(at(8), 'y') && allowed(at(8), '<') && !allowed(at(8), 'x') &&
              !allowed(at(8), kImEnd),
          "after the terminator in the same window: the grammar from its start");
    check(allowed(at(9), 'e') && !allowed(at(9), 'y'), "the grammar advances in the window");
    window.fill_round({}, row.data(), words);
    check(allowed(row.data(), 't') && !allowed(row.data(), 'y'),
          "a speculative round leaves the committed state");
    const TokenId rest[] = {'t', 'h', 'i', 'n', 'k', '>', 'x', kThinkClose};
    window.commit(rest);
    walk_text(window, "yes", "after a window through the marker");

    // A prompt that already holds its reasoning (thinking off) or a raw output: no marker.
    RequestConstraint closed(compiled, false, false);
    closed.fill_round({}, row.data(), words);
    check(!allowed(row.data(), kThinkOpen) && allowed(row.data(), 'y'),
          "no open marker where the model may not open reasoning");
}

// A model whose answer begins with a header (Muse Glimmer, #387): "<|start|>assistant
// to=user<|message|>" after its reasoning's "<|eom|>", or " to=user<|message|>" in place of the
// reasoning it opens with " to=self<|message|>". The constraint steps through a whole header, as
// the output presentation drops it, and the grammar starts after it; without one it starts as
// before.
void answer_header_contract() {
    constexpr TokenId kStart = 265, kAssistant = 266, kTo = 267, kUser = 268, kSelf = 269,
                      kMessage = 270, kEom = 271;
    GrammarVocabulary muse       = vocabulary();
    muse.token_bytes[kStart]     = "<|start|>";
    muse.token_bytes[kAssistant] = "assistant";
    muse.token_bytes[kTo]        = " to";
    muse.token_bytes[kUser]      = "=user";
    muse.token_bytes[kSelf]      = "=self";
    muse.token_bytes[kMessage]   = "<|message|>";
    muse.token_bytes[kEom]       = "<|eom|>";
    constexpr TokenId kMessageY = 272, kMessageX = 273; // a header's end and the answer's start
    muse.token_bytes[kMessageY] = "<|message|>y";
    muse.token_bytes[kMessageX] = "<|message|>x";
    muse.reasoning_open          = " to=self<|message|>";
    muse.reasoning_close         = "<|eom|>";
    muse.content_open = {"<|start|>assistant to=user<|message|>", " to=user<|message|>"};
    const ConstraintCompiler compiler(muse);
    OutputConstraintSpec choice;
    choice.kind         = OutputConstraintKind::Choice;
    choice.choices      = {"yes", "<b>"};
    const auto compiled = compiler.compile(choice);
    const TokenId after_header[] = {kStart, kAssistant, kTo, kUser, kMessage};
    const TokenId reasoning[]    = {kTo, kSelf, kMessage, 'x', kEom};

    // The issue's failure: the model opens its reasoning, closes it, writes the header.
    RequestConstraint self_opened(compiled, false, true);
    self_opened.commit(reasoning);
    self_opened.commit(after_header);
    check(!self_opened.violated(), "a header after a reasoning section the model opened");
    walk_text(self_opened, "yes", "the grammar after the header");

    // The reasoning the prompt opened (thinking on), with the header and without one.
    RequestConstraint prompt_opened(compiled, true);
    const TokenId closed[] = {'x', kEom};
    prompt_opened.commit(closed);
    const std::size_t words = prompt_opened.mask_words();
    std::vector<std::uint32_t> row(words);
    prompt_opened.fill_round({}, row.data(), words);
    check(allowed(row.data(), kStart) && allowed(row.data(), 'y') && allowed(row.data(), kTo) &&
              !allowed(row.data(), kAssistant) && !allowed(row.data(), kImEnd),
          "after the terminator: a header or the grammar");
    prompt_opened.commit(after_header);
    check(!prompt_opened.violated(), "a header after a reasoning section the prompt opened");
    walk_text(prompt_opened, "yes", "the grammar after the header, prompt reasoning");
    RequestConstraint no_header(compiled, true);
    no_header.commit(closed);
    walk_text(no_header, "yes", "no header after the terminator");
    RequestConstraint text_on_header(compiled, true);
    text_on_header.commit(closed);
    walk_text(text_on_header, "<b>", "text sharing a header's first byte");

    // The answer's header in place of the reasoning, at the first token (thinking allowed or
    // not), and spelled in bytes.
    RequestConstraint at_start(compiled, false, true);
    at_start.fill_round({}, row.data(), words);
    check(allowed(row.data(), kTo) && allowed(row.data(), kStart) && allowed(row.data(), 'y') &&
              !allowed(row.data(), kImEnd),
          "before the first token: the open marker, a header or the grammar");
    const TokenId to_user[] = {kTo, kUser};
    at_start.commit(to_user);
    at_start.fill_round({}, row.data(), words);
    check(allowed(row.data(), kMessage) && !allowed(row.data(), 'y'),
          "inside the header: its rest only");
    const TokenId message[] = {kMessage};
    at_start.commit(message);
    check(!at_start.violated(), "a header in place of the reasoning");
    walk_text(at_start, "yes", "the grammar after a header at the start");
    RequestConstraint thinking_off(compiled, false, false);
    thinking_off.commit(to_user);
    thinking_off.commit(message);
    check(!thinking_off.violated(), "a header where the model may not open reasoning");
    walk_text(thinking_off, "yes", "the grammar after a header, thinking off");
    RequestConstraint plain(compiled, false, false);
    walk_text(plain, "yes", "no header, thinking off");
    RequestConstraint spelled(compiled, true);
    spelled.commit(closed);
    for (const TokenId token : bytes_of(" to=user<|message|>")) {
        const TokenId one[] = {token};
        spelled.commit(one);
    }
    check(!spelled.violated(), "a header spelled in bytes");
    walk_text(spelled, "yes", "the grammar after a spelled header");

    // One speculative window through the terminator and the header.
    RequestConstraint window(compiled, true);
    const TokenId x[] = {'x'};
    window.commit(x);
    const std::vector<TokenId> drafts = {kEom, kStart, kAssistant, kTo, kUser, kMessage, 'y'};
    std::vector<std::uint32_t> rows((drafts.size() + 1) * words);
    window.fill_round(drafts, rows.data(), words);
    const auto at = [&](std::size_t index) { return rows.data() + index * words; };
    check(allowed(at(2), kAssistant) && !allowed(at(2), 'y'), "after <|start|>: the header");
    check(allowed(at(6), 'y') && !allowed(at(6), kTo), "after the header: the grammar");
    check(allowed(at(7), 'e') && !allowed(at(7), 'y'), "the grammar advances in the window");
    window.fill_round({}, row.data(), words);
    check(allowed(row.data(), kEom) && allowed(row.data(), 'x'),
          "a speculative round leaves the committed reasoning");
    const TokenId rest[] = {kEom, kStart, kAssistant, kTo, kUser, kMessage};
    window.commit(rest);
    walk_text(window, "yes", "after a window through the header");

    // A speculative window through a header at the first token: the grammar starts after it in
    // the window, and the committed state is left as it was.
    RequestConstraint start_window(compiled, false, true);
    const std::vector<TokenId> start_drafts = {kTo, kUser, kMessage, 'y'};
    std::vector<std::uint32_t> start_rows((start_drafts.size() + 1) * words);
    start_window.fill_round(start_drafts, start_rows.data(), words);
    const auto start_at = [&](std::size_t index) { return start_rows.data() + index * words; };
    check(allowed(start_at(1), kUser) && allowed(start_at(1), kSelf), "after ' to': either name");
    check(allowed(start_at(3), 'y') && !allowed(start_at(3), kTo),
          "after a header at the start: the grammar");
    check(allowed(start_at(4), 'e'), "the grammar advances after a header in the window");
    start_window.fill_round({}, row.data(), words);
    check(allowed(row.data(), kTo) && allowed(row.data(), 'y'),
          "a speculative round leaves the committed start");
    start_window.commit(start_drafts);
    walk_text(start_window, "es", "after a window through a header at the start", true);

    // After a reasoning section the model opened: the header, then the Gap's whitespace run.
    RequestConstraint gap(compiled, false, true);
    gap.commit(reasoning);
    gap.commit(after_header);
    const TokenId newline[] = {'\n'};
    gap.commit(newline);
    check(!gap.violated(), "whitespace after the header, before the grammar");
    walk_text(gap, "yes", "the grammar after the header and a newline");

    // Bytes held that begin a header: plain ones (" ") the presentation publishes when the output
    // ends on them, so a grammar they complete may stop there; header markup ("<|start|>", " to=")
    // it drops, so no stop inside it, even where the grammar would take the bytes as an answer.
    OutputConstraintSpec blank_choice;
    blank_choice.kind    = OutputConstraintKind::Choice;
    blank_choice.choices = {" ", " to=x", "yes"};
    const auto blank_compiled = compiler.compile(blank_choice);
    // At the first token too, where the open marker shares the header's " to=": the grammar's
    // whole answer " to=" ends nothing, the presentation would drop it.
    OutputConstraintSpec markup_choice;
    markup_choice.kind    = OutputConstraintKind::Choice;
    markup_choice.choices = {" to=", "yes"};
    RequestConstraint pending_markup(compiler.compile(markup_choice), false, true);
    const TokenId to_eq[] = {kTo, '='};
    pending_markup.commit(to_eq);
    check(!pending_markup.violated(), "the marker's and a header's ' to=' at the first token");
    pending_markup.fill_round({}, row.data(), words);
    check(!allowed(row.data(), kImEnd) && allowed(row.data(), 'u') && allowed(row.data(), 's'),
          "inside the shared ' to=': the marker or the header, no stop");
    const TokenId eos[] = {kImEnd};
    pending_markup.commit(eos);
    check(pending_markup.violated(), "a stop inside the shared ' to=' is refused");
    RequestConstraint plain_held(blank_compiled, false, false);
    const TokenId space[] = {' '};
    plain_held.commit(space);
    plain_held.fill_round({}, row.data(), words);
    check(allowed(row.data(), kImEnd) && allowed(row.data(), 't'),
          "plain bytes held: the header's rest, or a stop where they complete the answer");
    const TokenId stop[] = {kImEnd};
    plain_held.commit(stop);
    check(!plain_held.violated() && plain_held.stats().complete,
          "an answer of the plain bytes held ends");
    RequestConstraint markup_held(blank_compiled, false, false);
    markup_held.commit(to_user);
    markup_held.fill_round({}, row.data(), words);
    check(!allowed(row.data(), kImEnd) && allowed(row.data(), kMessage),
          "inside header markup: its rest, no stop");
    RequestConstraint cut(compiled, true);
    cut.commit(closed);
    const TokenId half[] = {kStart};
    cut.commit(half);
    cut.fill_round({}, row.data(), words);
    check(!allowed(row.data(), kImEnd), "no stop inside <|start|>");

    // A token that completes the header and goes on into the answer: admitted where the answer
    // admits what lies past the header.
    RequestConstraint crossing(compiled, true);
    crossing.commit(closed);
    const TokenId header_head[] = {kStart, kAssistant, kTo, kUser};
    crossing.commit(header_head);
    crossing.fill_round({}, row.data(), words);
    check(allowed(row.data(), kMessage) && allowed(row.data(), kMessageY) &&
              !allowed(row.data(), kMessageX),
          "a token past the header's end: admitted where the answer takes its rest");
    const TokenId message_y[] = {kMessageY};
    crossing.commit(message_y);
    check(!crossing.violated(), "a token past the header's end is taken");
    walk_text(crossing, "es", "the grammar after a token past the header");

    // A raw output keeps the header (the presentation does not drop it): the grammar reads it.
    RequestConstraint raw(compiled, true, false, false);
    raw.commit(closed);
    raw.fill_round({}, row.data(), words);
    check(!allowed(row.data(), kStart) && allowed(row.data(), 'y'),
          "raw output: no header, the grammar from the terminator");
}

// A grammar that spells the answer header and the reasoning open marker itself
// (OutputConstraintSpec::reads_answer_header, the tool_choice none steer of #578): its own cache
// entry; the request reads the header instead of dropping it, and goes on after a reasoning
// section from the marker it read instead of restarting. Without the flag the same grammar keeps
// today's gate: the header is dropped, the grammar restarts after the reasoning.
void reads_answer_header_contract() {
    constexpr TokenId kStart = 265, kAssistant = 266, kTo = 267, kUser = 268, kSelf = 269,
                      kMessage = 270, kEom = 271;
    GrammarVocabulary muse       = vocabulary();
    muse.token_bytes[kStart]     = "<|start|>";
    muse.token_bytes[kAssistant] = "assistant";
    muse.token_bytes[kTo]        = " to";
    muse.token_bytes[kUser]      = "=user";
    muse.token_bytes[kSelf]      = "=self";
    muse.token_bytes[kMessage]   = "<|message|>";
    muse.token_bytes[kEom]       = "<|eom|>";
    muse.reasoning_open          = " to=self<|message|>";
    muse.reasoning_close         = "<|eom|>";
    muse.content_open            = {"<|start|>assistant to=user<|message|>", " to=user<|message|>"};
    const ConstraintCompiler compiler(muse);
    // After the reasoning only the long header, at the start only the short one.
    OutputConstraintSpec spec;
    spec.kind                = OutputConstraintKind::Choice;
    spec.choices             = {" to=self<|message|><|start|>assistant to=user<|message|>yes",
                                " to=user<|message|>yes"};
    const auto plain         = compiler.compile(spec);
    spec.reads_answer_header = true;
    const auto reading       = compiler.compile(spec);
    check(reading != plain && reads_answer_header(*reading) && !reads_answer_header(*plain),
          "reads_answer_header is part of the compiled constraint and of its cache key");
    check(compiler.compile(spec) == reading, "a reads_answer_header spec is cached");

    const std::vector<TokenId> reasoning    = {kTo, kSelf, kMessage, 'x', kEom};
    const std::vector<TokenId> after_header = {kStart,   kAssistant, kTo, kUser,
                                               kMessage, 'y',        'e', 's'};
    const std::vector<TokenId> short_header = {kTo, kUser, kMessage, 'y', 'e', 's'};
    const auto runs = [](const std::shared_ptr<const CompiledConstraint>& compiled,
                         std::initializer_list<std::vector<TokenId>> parts) {
        RequestConstraint request(compiled, false, true);
        for (const auto& part : parts) { request.commit(part); }
        return !request.violated() && request.stats().complete;
    };
    check(runs(reading, {reasoning, after_header}),
          "reading the header: the grammar goes on after the reasoning from the marker it read");
    check(runs(reading, {short_header}), "reading the header: the header at the start is read");
    check(!runs(plain, {reasoning, after_header}) && !runs(plain, {short_header}),
          "without the flag the header is dropped and the grammar restarts after the reasoning");
    // The rows: after the reasoning's terminator the grammar's header continues (the long one
    // only), never the short header nor the grammar's start.
    RequestConstraint request(reading, false, true);
    request.commit(reasoning);
    const std::size_t words = request.mask_words();
    std::vector<std::uint32_t> row(words);
    request.fill_round({}, row.data(), words);
    check(allowed(row.data(), kStart) && !allowed(row.data(), kTo) && !allowed(row.data(), 'y'),
          "reading the header: after the terminator only the header the grammar spells");
}

void violation_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec spec;
    spec.kind = OutputConstraintKind::JsonObject;
    RequestConstraint request(compiler.compile(spec), false);
    const TokenId bad[] = {'x'};
    request.commit(bad);
    check(request.violated() && !request.stats().complete, "disallowed commit is a violation");
    std::vector<std::uint32_t> rows(2 * request.mask_words());
    const TokenId draft[] = {'{'};
    request.fill_round(draft, rows.data(), request.mask_words());
    for (TokenId token = 0; token < static_cast<TokenId>(kDomain); ++token) {
        check(allowed(rows.data(), token) == (token == kImEnd),
              "violated request admits only stop, token " + std::to_string(token));
    }

    RequestConstraint faulted(compiler.compile(spec), false);
    faulted.record_device_fault();
    check(faulted.violated() && !faulted.stats().violation.empty(), "device fault is reported");
}

// A round's masks that take too long end the request: every row admits stop tokens alone, at once
// and ever after, and the answer says that the constraint is at fault.
void mask_time_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec spec;
    spec.kind       = OutputConstraintKind::Regex;
    spec.definition = "([a-z]+|,| ){2,40}";
    RequestConstraint request(compiler.compile(spec), false);
    std::vector<std::uint32_t> rows(3 * request.mask_words());
    const TokenId drafts[] = {'a', 'b'};
    request.fill_round(drafts, rows.data(), request.mask_words());
    check(!request.violated() && allowed(rows.data(), 'z') && !allowed(rows.data(), 'A'),
          "masks within the limit");
    request.limit_round_masks(std::chrono::nanoseconds(0));
    for (int round = 0; round < 2; ++round) {
        request.fill_round(drafts, rows.data(), request.mask_words());
        check(request.violated() && request.stats().too_slow,
              "masks past the limit end the request");
        for (TokenId token = 0; token < static_cast<TokenId>(kDomain); ++token) {
            check(allowed(rows.data(), token) == (token == kImEnd),
                  "a request past the limit admits only stop, token " + std::to_string(token));
        }
        request.commit(drafts);
    }
}

// A step's mask time is declared, never measured. A client's EBNF grammar, as a grammar or as a
// format of its structural tag, declares free-grammar rows (runtime::MaskRowClass::FreeGrammar)
// outside a reasoning section; every other constraint, the Engine's own tool-call markup among
// them, and a free grammar inside its reasoning declare shaped ones. The class follows the spec
// and the committed tokens only: no round a request computes moves it. The step rule the Program
// applies (runtime::plan_step_masks): a step of shaped rows overlaps its masks with its launch
// even at the widest shape, so its constrained DFlash rows draft; one free-grammar row, also
// beside shaped ones, fills the step's masks before its launch and stops their DFlash drafts.
void mask_row_class_contract(const ConstraintCompiler& compiler) {
    using runtime::MaskRowClass;
    using runtime::StepMaskRow;
    const auto class_of = [](const RequestConstraint& request) {
        return runtime::mask_row_class(request.free_grammar_rows());
    };

    OutputConstraintSpec grammar;
    grammar.kind       = OutputConstraintKind::Grammar;
    grammar.definition = R"EBNF(root ::= "call(" arg ("," arg)* ")"
arg ::= [0-9]+)EBNF";
    check(declares_free_grammar(grammar) && declares_free_grammar(*compiler.compile(grammar)),
          "an EBNF grammar declares shaped mask rows");

    // A client's structural tag around an EBNF format holds a free grammar; the same tag rendered
    // by the Engine (Gemma 4's tool-call markup holds its argument grammar) does not, and the
    // compile cache keeps the two apart.
    OutputConstraintSpec client_tag;
    client_tag.kind       = OutputConstraintKind::StructuralTag;
    client_tag.definition = R"({"type":"structural_tag","format":{"type":"tag","begin":"<t>",
        "content":{"type":"grammar","grammar":"root ::= [0-9]+"},"end":"</t>"}})";
    OutputConstraintSpec engine_tag = client_tag;
    engine_tag.engine_rendered      = true;
    check(declares_free_grammar(client_tag) && declares_free_grammar(*compiler.compile(client_tag)),
          "a client's structural tag around an EBNF format declares shaped mask rows");
    check(!declares_free_grammar(engine_tag) &&
              !declares_free_grammar(*compiler.compile(engine_tag)) &&
              declares_free_grammar(*compiler.compile(client_tag)),
          "the Engine's tool-call markup declares free-grammar mask rows, or shares the client's "
          "compiled tag");

    OutputConstraintSpec object;
    object.kind = OutputConstraintKind::JsonObject;
    OutputConstraintSpec choice;
    choice.kind    = OutputConstraintKind::Choice;
    choice.choices = {"yes", "no"};
    OutputConstraintSpec regex;
    regex.kind       = OutputConstraintKind::Regex;
    regex.definition = "[0-9]{3}-[a-z]+";
    // A structural tag of other formats is shaped, also where a value in its JSON Schema reads
    // like a grammar format.
    OutputConstraintSpec schema_tag;
    schema_tag.kind       = OutputConstraintKind::StructuralTag;
    schema_tag.definition = R"({"type":"structural_tag","format":{"type":"tag","begin":"<t>",
        "content":{"type":"json_schema","json_schema":{"type":"object","properties":{"k":{
        "type":"object","default":{"type":"grammar","grammar":"root ::= [0-9]+"}}}}},
        "end":"</t>"}})";
    check(!declares_free_grammar(schema_tag),
          "a JSON Schema value in a structural tag declares free-grammar mask rows");

    OutputConstraintSpec schema = schema_spec(Json::parse(R"({"type":"object",
        "properties":{"k":{"type":"boolean"}},"required":["k"],"additionalProperties":false})"));
    for (const OutputConstraintSpec* spec : {&object, &choice, &regex, &schema}) {
        check(!declares_free_grammar(*spec) && !declares_free_grammar(*compiler.compile(*spec)),
              "kind " + std::to_string(static_cast<int>(spec->kind)) +
                  " declares free-grammar mask rows");
    }

    // No round a request computes moves its class, nor does a commit outside a reasoning section.
    RequestConstraint free_request(compiler.compile(grammar), false);
    RequestConstraint shaped_request(compiler.compile(schema), false);
    const std::size_t words = free_request.mask_words();
    std::vector<std::uint32_t> rows(4 * words);
    const std::vector<TokenId> drafts = {'c', 'a', 'l'};
    for (int round = 0; round < 3; ++round) {
        free_request.fill_round(drafts, rows.data(), words);
        shaped_request.fill_round({}, rows.data(), words);
        check(class_of(free_request) == MaskRowClass::FreeGrammar &&
                  class_of(shaped_request) == MaskRowClass::Shaped,
              "a request's mask row class moved after round " + std::to_string(round));
    }
    free_request.commit(bytes_of("call(1"));
    check(class_of(free_request) == MaskRowClass::FreeGrammar, "a commit moved the class");

    // Inside a reasoning section a free grammar's rows copy the no-stop mask: shaped, also over a
    // round whose drafts cross the terminator, until a committed token passes it.
    RequestConstraint reasoning(compiler.compile(grammar), true);
    std::vector<std::uint32_t> crossing(4 * words);
    const std::vector<TokenId> across = {'x', kThinkClose, 'c'};
    reasoning.fill_round(across, crossing.data(), words);
    check(class_of(reasoning) == MaskRowClass::Shaped,
          "a free grammar inside its reasoning declares free-grammar mask rows");
    const TokenId thought[] = {'x'};
    reasoning.commit(thought);
    check(class_of(reasoning) == MaskRowClass::Shaped, "a reasoning token moved the class");
    const TokenId terminator[] = {kThinkClose};
    reasoning.commit(terminator);
    check(class_of(reasoning) == MaskRowClass::FreeGrammar,
          "a free grammar past its reasoning terminator declares shaped mask rows");

    // A model that opens its reasoning itself: the grammar's rows before its first token, none in
    // the reasoning it opened, the grammar's again from the gap after its terminator.
    GrammarVocabulary words_with_open       = vocabulary();
    words_with_open.token_bytes[kThinkOpen] = "<think>";
    words_with_open.reasoning_open          = "<think>";
    const ConstraintCompiler opening(words_with_open);
    RequestConstraint self_opened(opening.compile(grammar), false, true);
    check(class_of(self_opened) == MaskRowClass::FreeGrammar,
          "a free grammar before its first token declares shaped mask rows");
    const TokenId opener[] = {kThinkOpen};
    self_opened.commit(opener);
    check(class_of(self_opened) == MaskRowClass::Shaped,
          "a free grammar in the reasoning it opened declares free-grammar mask rows");
    self_opened.commit(terminator);
    check(!self_opened.violated() && class_of(self_opened) == MaskRowClass::FreeGrammar,
          "a free grammar in the gap after its reasoning declares shaped mask rows");

    // The step rule. The Program's widest launch verifies 15 drafts a row
    // (kDFlashDecodeMaximumDrafts and kMtpDecodeMaximumDrafts; decode.cpp asserts the same at
    // kMaximumConcurrency rows).
    constexpr std::uint32_t kWidestDrafts = 15;
    const StepMaskRow shaped_row{.row_class = class_of(shaped_request), .speculative = true};
    std::vector<StepMaskRow> step(kMaximumConcurrency, shaped_row);
    const runtime::StepMaskPlan dflash = runtime::plan_step_masks(step, false, true, kWidestDrafts);
    check(dflash.mask_ns == kMaximumConcurrency * runtime::kShapedMaskRowNs &&
              dflash.drafted_ns == kMaximumConcurrency * 16U * runtime::kShapedMaskRowNs &&
              !dflash.masks_first && dflash.dflash_masks_follow_drafts,
          "a DFlash step of shaped rows at the widest launch fills its masks first or does not "
          "draft");
    const runtime::StepMaskPlan mtp = runtime::plan_step_masks(step, true, true, kWidestDrafts);
    check(mtp.mask_ns == kMaximumConcurrency * 16U * runtime::kShapedMaskRowNs &&
              !mtp.masks_first && !mtp.dflash_masks_follow_drafts,
          "an MTP step of shaped rows at the widest launch fills its masks first");

    // A plain free-grammar row beside drafting shaped rows: the step's masks come first and its
    // DFlash rows verify without drafts. Inside its reasoning the same request lets them draft.
    step.back() = StepMaskRow{.row_class = class_of(free_request), .speculative = false};
    const runtime::StepMaskPlan beside = runtime::plan_step_masks(step, false, true, kWidestDrafts);
    check(beside.masks_first && !beside.dflash_masks_follow_drafts,
          "a free-grammar row beside drafting shaped rows overlaps the step's masks");
    RequestConstraint thinking(compiler.compile(grammar), true);
    step.back().row_class = class_of(thinking);
    const runtime::StepMaskPlan reasoning_step =
        runtime::plan_step_masks(step, false, true, kWidestDrafts);
    check(!reasoning_step.masks_first && reasoning_step.dflash_masks_follow_drafts,
          "a free grammar inside its reasoning stops its step's DFlash drafts");

    // Nothing drafts without a speculative row, and a step without a constrained row has no masks.
    const std::vector<StepMaskRow> plain_only = {
        StepMaskRow{.row_class = MaskRowClass::Shaped, .speculative = false}};
    check(!runtime::plan_step_masks(plain_only, false, false, kWidestDrafts)
               .dflash_masks_follow_drafts,
          "a step without a speculative row drafts its constrained rows");
    const runtime::StepMaskPlan none = runtime::plan_step_masks({}, false, true, kWidestDrafts);
    check(none.mask_ns == 0 && !none.masks_first && !none.dflash_masks_follow_drafts,
          "a step without a constrained row plans masks");
    check(runtime::masks_overlap_launch(runtime::kLaunchMaskOverlapNs) &&
              !runtime::masks_overlap_launch(runtime::kLaunchMaskOverlapNs + 1),
          "the overlap bound is not inclusive");
}

void visible_special_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec spec;
    spec.kind                   = OutputConstraintKind::Regex;
    spec.definition             = "<tool_call>[a-z]+";
    spec.special_tokens_visible = true;
    RequestConstraint visible(compiler.compile(spec), false);
    std::vector<std::uint32_t> row(visible.mask_words());
    visible.fill_round({}, row.data(), row.size());
    check(allowed(row.data(), kToolCall), "visible special token matches its bytes");
    spec.special_tokens_visible = false;
    RequestConstraint hidden(compiler.compile(spec), false);
    hidden.fill_round({}, row.data(), row.size());
    check(!allowed(row.data(), kToolCall) && allowed(row.data(), '<'),
          "hidden special token is never admitted");
}

} // namespace

// An integer without a declared bound (on either side) must not admit an endless digit run: the
// open side closes at the I-JSON limit 2^53-1, so the grammar ends after 16 digits and every
// exactly representable value stays admitted. multipleOf keeps its open sides.
void integer_digit_bound_contract(const ConstraintCompiler& compiler) {
    const Json normalized =
        normalize_supported_json_schema(Json::parse(R"({"type":"object","properties":{
        "free":{"type":"integer"},"low":{"type":"integer","minimum":0},
        "high":{"type":"integer","exclusiveMaximum":10},"nullable":{"type":["integer","null"]},
        "step":{"type":"integer","multipleOf":3},"num":{"type":"number"}}})"));
    const Json& p = normalized["properties"];
    check(p["free"]["minimum"] == -9007199254740991LL && p["free"]["maximum"] == 9007199254740991LL,
          "an unbounded integer is closed at +-(2^53-1)");
    check(p["low"]["minimum"] == 0 && p["low"]["maximum"] == 9007199254740991LL,
          "a declared lower bound is kept and the open upper side closed");
    check(p["high"]["exclusiveMaximum"] == 10 && !p["high"].contains("maximum") &&
              p["high"]["minimum"] == -9007199254740991LL,
          "a declared exclusive upper bound is kept and the open lower side closed");
    check(p["nullable"]["maximum"] == 9007199254740991LL, "integer-or-null is bounded too");
    check(!p["step"].contains("minimum") && !p["step"].contains("maximum"),
          "multipleOf keeps its open sides");
    check(!p["num"].contains("minimum"), "number is not given integer bounds");

    for (const char* schema : {R"({"type":"integer"})", R"({"type":"integer","minimum":0})"}) {
        const auto compiled = compiler.compile(schema_spec(Json::parse(schema)));
        // The limit itself and sixteen digits below it are admitted and complete; no further
        // digit is admitted after either.
        for (const char* digits : {"9007199254740991", "1234567890123456"}) {
            RequestConstraint request(compiled, false);
            walk_text(request, digits, std::string(schema) + " " + digits, false);
            RequestConstraint again(compiled, false);
            again.commit(bytes_of(digits));
            std::vector<std::uint32_t> row(again.mask_words());
            again.fill_round({}, row.data(), row.size());
            bool digit = false;
            for (char c = '0'; c <= '9'; ++c) { digit = digit || allowed(row.data(), c); }
            check(!digit, std::string(schema) + ": a digit is admitted after " + digits);
        }
    }
    {
        RequestConstraint request(compiler.compile(schema_spec(Json::parse(R"({"type":"integer"})"))),
                                  false);
        walk_text(request, "-9007199254740991", "negative I-JSON limit", false);
    }
}

// JSON inside a structural tag (tool-call arguments) has its whitespace runs bounded like a JSON
// response format (CompilerOptions::json_whitespace_run, 64 by default).
void structural_tag_whitespace_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec spec;
    spec.kind           = OutputConstraintKind::StructuralTag;
    spec.definition     = R"({"type":"structural_tag","format":{"type":"tag","begin":"<t>",
        "content":{"type":"json_schema","json_schema":{"type":"object"}},"end":"</t>"}})";
    const auto compiled = compiler.compile(spec);
    for (const int run : {63, 64}) {
        RequestConstraint request(compiled, false);
        request.commit(bytes_of("<t>{" + std::string(static_cast<std::size_t>(run), ' ')));
        std::vector<std::uint32_t> row(request.mask_words());
        request.fill_round({}, row.data(), row.size());
        check(allowed(row.data(), ' ') == (run < 64) && allowed(row.data(), '}'),
              "structural tag JSON whitespace run of " + std::to_string(run));
    }
}

// response_format beside tools: the output is the call markup or a JSON answer in the format, and
// nothing else; the answer schema enters the cache key.
void answer_schema_contract(const ConstraintCompiler& compiler) {
    OutputConstraintSpec spec;
    spec.kind           = OutputConstraintKind::StructuralTag;
    spec.definition     = R"({"type":"structural_tag","format":{"type":"tag","begin":"<t>",
        "content":{"type":"json_schema","json_schema":{"type":"object"}},"end":"</t>"}})";
    spec.compact_json   = true;
    spec.answer_schema  = R"({"type":"object","properties":{"x":{"type":"integer"}},
        "required":["x"],"additionalProperties":false})";
    const auto compiled = compiler.compile(spec);
    {
        RequestConstraint request(compiled, false);
        walk_text(request, "<t>{}</t>", "answer schema: the call markup");
    }
    {
        RequestConstraint request(compiled, false);
        walk_text(request, R"({"x":7})", "answer schema: the JSON answer");
    }
    {
        RequestConstraint request(compiled, false);
        std::vector<std::uint32_t> row(request.mask_words());
        request.fill_round({}, row.data(), row.size());
        check(!allowed(row.data(), 'h') && allowed(row.data(), '{') && allowed(row.data(), '<'),
              "answer schema: free text admitted beside the markup and the JSON answer");
        request.commit(bytes_of(R"({"y")"));
        request.fill_round({}, row.data(), row.size());
        check(request.stats().violated || !allowed(row.data(), ':'),
              "answer schema: an answer outside the schema admitted");
    }
    OutputConstraintSpec plain = spec;
    plain.answer_schema.clear();
    check(compiler.compile(plain) != compiled, "the answer schema is not part of the cache key");
    OutputConstraintSpec misplaced = schema_spec(Json::parse(R"({"type":"object"})"));
    misplaced.answer_schema        = R"({"type":"object"})";
    check(expect_error(compiler, misplaced) == "invalid_tool_constraint",
          "an answer schema outside tool-call markup was accepted");
}

// Whether the whole of `text` is admitted and completes the grammar (the stop token is admitted).
bool admits(const std::shared_ptr<const CompiledConstraint>& compiled, std::string_view text,
            bool reasoning = false) {
    RequestConstraint request(compiled, reasoning);
    request.commit(bytes_of(text));
    if (request.violated()) { return false; }
    std::vector<std::uint32_t> row(request.mask_words());
    request.fill_round({}, row.data(), row.size());
    if (!allowed(row.data(), kImEnd)) { return false; }
    const TokenId stop[] = {kImEnd};
    request.commit(stop);
    return request.stats().complete && !request.stats().violated;
}

std::string object_of(std::initializer_list<const char*> keys, bool spaced = false) {
    std::string out = "{";
    bool first      = true;
    for (const char* key : keys) {
        out += first ? "" : (spaced ? ",\n  " : ",");
        out += std::string("\"") + key + "\":" + (spaced ? " " : "") + "\"v" + key + "\"";
        first = false;
    }
    return out + "}";
}

// Key order of JSON objects (the "schema-order" bug class): optional properties compiled in schema
// order, each skippable, make every earlier optional key unwritable once a later one is written;
// the output stays valid JSON and fields silently vanish. An object with optional properties takes
// them in any order, each at most once; its required ones keep their schema order (an object whose
// properties are all required, as OpenAI strict mode demands, keeps the documented schema order).
void key_order_contract(const ConstraintCompiler& compiler) {
    const Json five = Json::parse(R"({"type":"object","properties":{
        "A":{"type":"string"},"B":{"type":"string"},"C":{"type":"string"},
        "D":{"type":"string"},"E":{"type":"string"}},"additionalProperties":false})");
    for (const bool compact : {true, false}) {
        const auto compiled   = compiler.compile(schema_spec(five, compact));
        const std::string tag = compact ? "compact" : "spaced";
        check(admits(compiled, object_of({"C", "A", "E", "B", "D"}, !compact)),
              tag + ": optional keys C,A,E,B,D");
        check(admits(compiled, object_of({"E", "D", "C", "B", "A"}, !compact)),
              tag + ": optional keys in reverse order");
        check(admits(compiled, object_of({"D", "A"}, !compact)), tag + ": D then A");
        check(admits(compiled, object_of({"A", "B", "C", "D", "E"}, !compact)),
              tag + ": schema order");
        check(admits(compiled, "{}"), tag + ": empty object");
        check(!admits(compiled, object_of({"C", "A", "C"}, !compact)), tag + ": duplicate key");
        check(!admits(compiled, object_of({"C", "F"}, !compact)), tag + ": undeclared key");
    }
    {
        RequestConstraint request(compiler.compile(schema_spec(five)), false);
        walk_text(request, object_of({"C", "A", "E", "B", "D"}), "walk C,A,E,B,D");
    }
    // All required: the schema order is the contract.
    Json all        = five;
    all["required"] = Json::array({"A", "B", "C", "D", "E"});
    const auto ordered = compiler.compile(schema_spec(all));
    check(admits(ordered, object_of({"A", "B", "C", "D", "E"})), "all required: schema order");
    check(!admits(ordered, object_of({"C", "A", "E", "B", "D"})),
          "all required: another order is refused");
    // Mixed: required A and D in that order, optional B, C, E anywhere.
    Json mixed        = five;
    mixed["required"] = Json::array({"A", "D"});
    const auto spine  = compiler.compile(schema_spec(mixed));
    check(admits(spine, object_of({"C", "A", "E", "B", "D"})), "mixed: C,A,E,B,D");
    check(admits(spine, object_of({"A", "D", "E", "C", "B"})), "mixed: optional keys after");
    check(admits(spine, object_of({"A", "D"})), "mixed: required only");
    check(!admits(spine, object_of({"D", "A"})), "mixed: required keys keep their order");
    check(!admits(spine, object_of({"C", "A", "E"})), "mixed: a required key cannot be skipped");
    check(!admits(spine, object_of({"A", "C", "D", "C"})), "mixed: duplicate optional key");
    // Additional properties may sit anywhere among the declared ones.
    Json open                    = five;
    open["additionalProperties"] = true;
    const auto extra             = compiler.compile(schema_spec(open));
    check(admits(extra, object_of({"C", "Z", "A", "Y"})), "additional keys between declared ones");
    check(!admits(extra, object_of({"C", "A", "C"})), "additional pattern excludes declared keys");
    // An all-required object that admits other keys keeps its order; the others may sit anywhere.
    Json strict_open        = all;
    strict_open["additionalProperties"] = true;
    const auto spine_open   = compiler.compile(schema_spec(strict_open));
    check(admits(spine_open, object_of({"Z", "A", "B", "Y", "C", "D", "E"})),
          "all required: additional keys between required ones");
    check(!admits(spine_open, object_of({"B", "A", "C", "D", "E"})),
          "all required with additional keys: schema order kept");
    // Pattern properties may match declared names: any order, no set tracked.
    Json patterned                 = five;
    patterned["patternProperties"] = Json{{"^x[0-9]$", Json{{"type", "string"}}}};
    const auto pattern             = compiler.compile(schema_spec(patterned));
    check(admits(pattern, object_of({"C", "x1", "A", "E"})), "pattern properties: any order");
    // Nested objects, arrays of objects and $ref targets hold the same rule.
    const Json nested = Json{{"type", "object"},
                             {"$defs", Json{{"five", five}}},
                             {"properties", Json{{"inner", five},
                                                 {"list", Json{{"type", "array"}, {"items", five}}},
                                                 {"ref", Json{{"$ref", "#/$defs/five"}}}}},
                             {"required", Json::array({"inner"})},
                             {"additionalProperties", false}};
    const auto deep         = compiler.compile(schema_spec(nested));
    const std::string cae   = object_of({"C", "A", "E"});
    check(admits(deep, "{\"list\":[" + cae + "," + object_of({"D", "B"}) + "],\"inner\":" + cae +
                           ",\"ref\":" + object_of({"E", "A"}) + "}"),
          "nested objects, array items and $ref take optional keys in any order");
    check(!admits(deep, "{\"list\":[" + cae + "]}"), "nested: required inner cannot be skipped");
    // Wide objects keep any order (past the tracked width a key may repeat; see serving.md).
    Json wide = Json::parse(R"({"type":"object","properties":{},"additionalProperties":false})");
    std::vector<std::string> names;
    for (char c = 'a'; c <= 'x'; ++c) {
        names.emplace_back(1, c);
        wide["properties"][names.back()] = Json{{"type", "integer"}};
    }
    const auto start   = std::chrono::steady_clock::now();
    const auto broad   = compiler.compile(schema_spec(wide));
    const auto elapsed = std::chrono::steady_clock::now() - start;
    check(elapsed < std::chrono::seconds(5), "24 optional properties compile in time");
    std::string reverse = "{";
    for (auto it = names.rbegin(); it != names.rend(); ++it) {
        reverse += (it == names.rbegin() ? "\"" : ",\"") + *it + "\":1";
    }
    check(admits(broad, reverse + "}"), "24 optional properties in reverse order");
    check(!admits(broad, "{\"a\":1,\"zz\":1}"), "wide: undeclared key");
    // The constraint opens only after the reasoning ends.
    OutputConstraintSpec gated = schema_spec(five);
    gated.follows_reasoning    = true;
    {
        RequestConstraint request(compiler.compile(gated), true);
        request.commit(bytes_of("thinking {\"A\":"));
        const TokenId close[] = {kThinkClose, kDoubleNewline};
        request.commit(close);
        walk_text(request, cae, "after reasoning: C,A,E");
    }
    // response_format beside tools: the answer schema takes the same rule.
    OutputConstraintSpec beside;
    beside.kind          = OutputConstraintKind::StructuralTag;
    beside.definition    = R"({"type":"structural_tag","format":{"type":"tag","begin":"<t>",
        "content":{"type":"json_schema","json_schema":{"type":"object"}},"end":"</t>"}})";
    beside.compact_json  = true;
    beside.answer_schema = five.dump();
    check(admits(compiler.compile(beside), object_of({"C", "A", "E", "B", "D"})),
          "answer schema beside tools: C,A,E,B,D");
    // A large nested object pretty-printed with four-space indents fits the whitespace bound to
    // depth 15 (a run of a newline and 60 spaces); nothing bounds the depth itself.
    const Json node =
        Json::parse(R"({"type":"object","properties":{"v":{"type":"integer"},
            "child":{"$ref":"#"}},"additionalProperties":false})");
    Json value = Json{{"v", 0}};
    for (int depth = 1; depth <= 14; ++depth) { value = Json{{"v", depth}, {"child", value}}; }
    check(admits(compiler.compile(schema_spec(node, false)), value.dump(4)),
          "a 15-level object indented by four spaces");
    OutputConstraintSpec any;
    any.kind = OutputConstraintKind::JsonObject;
    check(admits(compiler.compile(any), value.dump(4)), "json_object: 15 levels indented by four");
    // Counted objects (minProperties/maxProperties) take the same any-order rule, the count exact.
    Json at_most_two             = five;
    at_most_two["maxProperties"] = 2;
    const auto two               = compiler.compile(schema_spec(at_most_two));
    check(admits(two, object_of({"C", "A"})), "maxProperties 2: C,A");
    check(admits(two, "{}"), "maxProperties 2: empty");
    check(!admits(two, object_of({"C", "A", "E"})), "maxProperties 2: a third key");
    Json at_least_two             = five;
    at_least_two["minProperties"] = 2;
    const auto least              = compiler.compile(schema_spec(at_least_two));
    check(admits(least, object_of({"E", "B"})), "minProperties 2: E,B");
    check(admits(least, object_of({"C", "A", "E", "B", "D"})), "minProperties 2: all five");
    check(!admits(least, object_of({"C"})), "minProperties 2: one key");
    check(!admits(least, "{}"), "minProperties 2: empty");
    check(!admits(least, object_of({"C", "A", "C"})), "minProperties 2: duplicate key");
    // With additional keys (which may repeat) a counted object keeps the fixed order; it counts.
    Json open_one                    = five;
    open_one["additionalProperties"] = true;
    open_one["minProperties"]        = 1;
    open_one["maxProperties"]        = 3;
    const auto loose_count           = compiler.compile(schema_spec(open_one));
    check(admits(loose_count, object_of({"Z"})), "min 1 max 3: one additional key");
    check(admits(loose_count, object_of({"C", "Z", "Y"})), "min 1 max 3: three mixed keys");
    check(!admits(loose_count, object_of({"C", "Z", "Y", "X"})), "min 1 max 3: four keys");
    check(!admits(loose_count, "{}"), "min 1 max 3: empty");
    // Required A and D with at most three keys: one optional key fits, and it may come first; two
    // optional keys first would leave no room for both required ones, so the second is refused.
    Json spine_count             = mixed;
    spine_count["maxProperties"] = 3;
    const auto tight             = compiler.compile(schema_spec(spine_count));
    check(admits(tight, object_of({"C", "A", "D"})), "required A, D, max 3: C,A,D");
    check(admits(tight, object_of({"A", "D", "E"})), "required A, D, max 3: A,D,E");
    check(!admits(tight, object_of({"C", "E", "A", "D"})), "required A, D, max 3: C,E,A,D");
    {
        RequestConstraint request(tight, false);
        request.commit(bytes_of(R"({"C":"vC",)"));
        std::vector<std::uint32_t> row(request.mask_words());
        request.fill_round({}, row.data(), row.size());
        request.commit(bytes_of(R"(")"));
        request.fill_round({}, row.data(), row.size());
        check(allowed(row.data(), 'A') && !allowed(row.data(), 'E') && !allowed(row.data(), 'B'),
              "required A, D, max 3: after C only a required key may follow");
    }
}

// A strict tool's arguments are one JSON object in every tool-call syntax: the root is held to
// one (an untyped plain root becomes an object, a combinator root is left to its branches) and
// another declared type is refused.
void tool_parameters_contract() {
    const auto code = [](const Json& schema) -> std::string {
        try {
            (void)normalize_tool_parameters_schema(schema);
        } catch (const OutputConstraintError& error) { return error.code(); }
        return "ok";
    };
    check(code(Json::parse(R"({"type":"string"})")) == "invalid_schema", "string-rooted tool");
    check(code(Json::parse(R"({"type":["object","null"]})")) == "invalid_schema",
          "nullable-rooted tool");
    check(code(Json::parse(R"({"type":["object"]})")) == "ok", "object type list");
    check(normalize_tool_parameters_schema(Json::object()).value("type", "") == "object",
          "an empty tool schema describes an object");
    check(normalize_tool_parameters_schema(Json::parse(R"({"properties":{"a":{}}})"))
                  .value("type", "") == "object",
          "an untyped tool schema with properties describes an object");
    check(!normalize_tool_parameters_schema(
               Json::parse(R"({"anyOf":[{"type":"object","properties":{"a":{"type":"string"}}},
                 {"type":"object","properties":{"b":{"type":"string"}}}]})"))
               .contains("type"),
          "a combinator root is left to its branches");
}

// Vendored xgrammar fixes. An optional regex group admits its tail only after its head
// (xgrammar #1032). The token trie keeps a token under another only when that one is its prefix:
// a vocabulary sorted "ab", "cab" with nothing between had "cab" masked with the rejected "ab"
// (xgrammar #1006).
void xgrammar_fixes_contract(const ConstraintCompiler& compiler) {
    const auto version = compiler.compile(
        schema_spec(Json::parse(R"({"type":"string","pattern":"^[0-9]+\\.[0-9]+(-[a-z]+)?$"})")));
    check(admits(version, "\"1.2\""), "optional group: absent");
    check(admits(version, "\"1.2-rc\""), "optional group: present");
    check(!admits(version, "\"1.2rc\""), "optional group: its tail without its head");
    // Groups whose head loops back to their start (upstream #1032's cases).
    const auto pattern = [&](const char* regex) {
        return compiler.compile(schema_spec(Json{{"type", "string"}, {"pattern", regex}}));
    };
    const auto plus = pattern("^(a+b)?$");
    check(admits(plus, "\"\"") && admits(plus, "\"aab\""), "(a+b)?: empty and whole");
    check(!admits(plus, "\"a\"") && !admits(plus, "\"aa\"") && !admits(plus, "\"b\""),
          "(a+b)?: a partial group");
    const auto star = pattern("^(a*b)?$");
    check(admits(star, "\"b\"") && !admits(star, "\"a\""), "(a*b)?: a without b");
    const auto scheme = pattern("^([a-z]+://)?example\\.com$");
    check(admits(scheme, "\"https://example.com\"") && !admits(scheme, "\"httpexample.com\""),
          "an optional scheme without its separator");
    const auto suffix = pattern("^[A-Z]+(_[0-9]+)?$");
    check(!admits(suffix, "\"ABC1\"") && !admits(suffix, "\"ABC_\"") && admits(suffix, "\"ABC_1\""),
          "an optional numbered suffix");
    // A counted repeat past xgrammar's unroll threshold (128) inside a JSON string keeps the
    // string's filter of '"', '\' and control bytes in its subrule (xgrammar #949).
    const auto bounded = pattern("^- [^\\r\\n]{1,200}$");
    check(admits(bounded, "\"- ok\""), "large repeat: a plain line");
    check(!admits(bounded, "\"- a\"b\""), "large repeat: a raw quote inside the string");
    check(!admits(bounded, std::string("\"- a") + std::string(1, char(1)) + "b\""),
          "large repeat: a raw control byte inside the string");

    GrammarVocabulary contained;
    contained.token_domain   = 3;
    contained.token_bytes    = {"ab", "cab", "<|im_end|>"};
    contained.special        = {false, false, true};
    contained.stop_token_ids = {2};
    const ConstraintCompiler trie(contained);
    OutputConstraintSpec grammar;
    grammar.kind       = OutputConstraintKind::Grammar;
    // "ab" is visited (its 'a' may start "ac") and rejected at 'b': its subtree is skipped.
    grammar.definition = R"EBNF(root ::= "ac" | "cab")EBNF";
    RequestConstraint request(trie.compile(grammar), false);
    std::vector<std::uint32_t> row(request.mask_words());
    request.fill_round({}, row.data(), row.size());
    check(allowed(row.data(), 1) && !allowed(row.data(), 0),
          "a token containing a rejected token (not as its prefix) is admitted");

    // A token that ends in a UTF-8 lead no character of the following class can have: the mask
    // must not admit what the matcher refuses (xgrammar #1207).
    GrammarVocabulary overlong;
    overlong.token_domain   = 5;
    overlong.token_bytes    = {"<", "a\xE0", "a\n", "a>", "<|im_end|>"};
    overlong.special        = {false, false, false, false, true};
    overlong.stop_token_ids = {4};
    const ConstraintCompiler leads(overlong);
    grammar.definition = "root ::= \"<\" r [ \\n]* \">\"\nr ::= \"a\"";
    RequestConstraint led(leads.compile(grammar), false);
    const TokenId open[] = {0};
    led.commit(open);
    row.assign(led.mask_words(), 0U);
    led.fill_round({}, row.data(), row.size());
    check(!allowed(row.data(), 1) && allowed(row.data(), 2) && allowed(row.data(), 3),
          "a token ending in an overlong UTF-8 lead is not admitted");
}

// The rules a counted string expands to end one another, and one closing quote follows them all:
// they get it as their lookahead, so the tokens that reach past the end of the string are settled
// at compile time and not listed, per state, for a check at run time.
void counted_string_lookahead_contract() {
    // The words eight times over: 24 letters, more than the last 23 states have room for.
    GrammarVocabulary words = large_vocabulary();
    for (std::size_t token = kDomain; token < words.token_bytes.size(); ++token) {
        const std::string word = words.token_bytes[token];
        for (int copy = 0; copy < 7; ++copy) { words.token_bytes[token] += word; }
    }
    const ConstraintCompiler compiler(std::move(words));
    const auto compiled =
        compiler.compile(schema_spec(Json{{"type", "string"}, {"maxLength", 100}}));
    // A state that lists the 17,576 words costs 70 KB, one with a mask 2 KB.
    const std::size_t bytes = ninferno::structured::memory_bytes(*compiled);
    check(bytes < 100U * 8192U, "a counted string's states list the tokens to check: " +
                                    std::to_string(bytes) + " bytes");
}

// Strings of different length bounds share the states of their expansion: a schema of twenty costs
// about the token masks of one (each mask is a walk over the vocabulary, and twenty times the masks
// ran past the compile timeout on a real one). The bounds hold all the same.
void length_bounds_contract() {
    using Bounds = std::vector<std::pair<int, int>>; // the least and the most; most -1: none
    std::atomic<int> checkpoints{0};
    CompilerOptions options;
    options.checkpoint_hook = [&checkpoints] { ++checkpoints; };
    const ConstraintCompiler compiler(vocabulary(), options);
    const auto compile = [&](const Bounds& bounds) {
        Json schema = Json::parse(
            R"({"type":"object","properties":{},"required":[],"additionalProperties":false})");
        for (std::size_t index = 0; index < bounds.size(); ++index) {
            Json property = {{"type", "string"}, {"minLength", bounds[index].first}};
            if (bounds[index].second != -1) { property["maxLength"] = bounds[index].second; }
            schema["properties"]["p" + std::to_string(index)] = std::move(property);
            schema["required"].push_back("p" + std::to_string(index));
        }
        return compiler.compile(schema_spec(schema));
    };
    // A checkpoint is one token mask or one rule.
    const auto cost = [&](const Bounds& bounds) {
        const int before = checkpoints;
        (void)compile(bounds);
        return checkpoints - before;
    };
    const int one = cost({{0, 1000}});
    Bounds longer, shorter;
    for (int index = 0; index < 20; ++index) {
        longer.emplace_back(0, 200 + 37 * index);
        shorter.emplace_back(0, 40 + 3 * index);
    }
    for (const Bounds& twenty : {longer, shorter}) {
        const int spent = cost(twenty);
        check(spent < one * 3 / 2, "twenty length bounds take " + std::to_string(spent) +
                                       " checkpoints, one takes " + std::to_string(one));
    }

    const Bounds bounds = {{0, 1},     {0, 127},   {0, 128},   {0, 129},   {0, 300},   {1, 127},
                           {1, 200},   {5, 9},     {5, 5},     {100, 130}, {127, 128}, {128, 128},
                           {128, 129}, {129, 400}, {200, 200}, {3, -1},    {140, -1}};
    const auto compiled = compile(bounds);
    const auto admitted = [&](std::size_t property, int length) {
        std::string text = "{";
        for (std::size_t index = 0; index < bounds.size(); ++index) {
            const int count = index == property ? length : bounds[index].first;
            text += (index == 0 ? "\"p" : ",\"p") + std::to_string(index) + "\":\"" +
                    std::string(static_cast<std::size_t>(count), 'x') + "\"";
        }
        return admits(compiled, text + "}");
    };
    for (std::size_t index = 0; index < bounds.size(); ++index) {
        const auto [least, most] = bounds[index];
        const std::string label =
            "length bounds " + std::to_string(least) + ".." + std::to_string(most) + ": ";
        check(admitted(index, least), label + "the least");
        check(least == 0 || !admitted(index, least - 1), label + "one less");
        check(admitted(index, most == -1 ? least + 400 : most), label + "the most");
        check(most == -1 || !admitted(index, most + 1), label + "one more");
    }
}

// A reference is a URI: Pydantic writes the one to a generic's definition "Id<string>"
// percent-encoded.
void encoded_reference_contract(const ConstraintCompiler& compiler) {
    const Json schema = Json::parse(R"({"$defs":{"Id<string>":{"type":"string","maxLength":3},
        "50%":{"type":"integer"}},"type":"object","properties":{
        "a":{"$ref":"#/$defs/Id%3Cstring%3E"},"b":{"$ref":"#/$defs/Id<string>"},
        "c":{"type":"string","$ref":"#/$defs/Id%3cstring%3e"},"d":{"$ref":"#/$defs/50%25"}},
        "required":["a","b","c","d"],"additionalProperties":false})");
    const std::string code = expect_error(compiler, schema_spec(schema));
    check(code == "accepted", "a percent-encoded $ref: " + code);
    if (code != "accepted") { return; }
    const auto compiled = compiler.compile(schema_spec(schema));
    check(admits(compiled, R"({"a":"abc","b":"x","c":"y","d":5})") &&
              !admits(compiled, R"({"a":"abcd","b":"x","c":"y","d":5})") &&
              !admits(compiled, R"({"a":1,"b":"x","c":"y","d":5})"),
          "a percent-encoded $ref holds the output to its target");
    // A strict tool's schema is normalized more than once.
    const Json once = normalize_supported_json_schema(schema);
    check(normalize_supported_json_schema(once) == once,
          "decoded references are not decoded again");
    for (const char* dangling : {"#/$defs/Id%3Cint%3E", "#/$defs/Id%3Cstring%3", "#/$defs/50%zz"}) {
        Json broken                       = schema;
        broken["properties"]["a"]["$ref"] = dangling;
        check(expect_error(compiler, schema_spec(broken)) == "unsupported_schema",
              std::string("dangling $ref ") + dangling);
    }
}

// Definitions that nest as deep as their bytes allow, on the 1 MiB of stack a thread has on
// Windows: each is compiled or refused, and the process goes on. References and allOf nest nothing
// in the JSON, so no limit on the document's own depth meets them.
void deep_definitions_contract() {
#if defined(__GLIBC__)
    constexpr std::size_t kStackBytes = std::size_t{1} << 20U;
    pthread_attr_t before;
    pthread_getattr_default_np(&before);
    pthread_attr_t small = before;
    std::size_t bytes    = 0;
    pthread_attr_getstacksize(&before, &bytes);
    pthread_attr_setstacksize(&small, std::min(bytes, kStackBytes));
    pthread_setattr_default_np(&small);
#endif
    const ConstraintCompiler compiler(vocabulary()); // its threads have that stack too
    // `count` definitions, each `link` of the next one.
    const auto chain = [](std::size_t count, const auto& link) {
        Json schema = {{"$ref", "#/$defs/0"}, {"$defs", Json::object()}};
        for (std::size_t i = 0; i < count; ++i) {
            schema["$defs"][std::to_string(i)] =
                link(Json{{"$ref", "#/$defs/" + std::to_string(i + 1)}});
        }
        schema["$defs"][std::to_string(count)] = {{"type", "null"}};
        return schema_spec(schema);
    };
    const auto same  = [](Json next) { return next; };
    const auto all   = [](Json next) { return Json{{"allOf", Json::array({std::move(next)})}}; };
    const auto any   = [](Json next) { return Json{{"anyOf", Json::array({std::move(next)})}}; };
    const auto array = [](Json next) {
        return Json{{"type", "array"}, {"items", std::move(next)}};
    };
    const auto object = [](Json next) {
        return Json{{"type", "object"}, {"properties", {{"a", std::move(next)}}}};
    };
    const auto chains = [&](std::size_t shallow, std::size_t deep, const auto& link,
                            const std::string& name) {
        check(expect_error(compiler, chain(shallow, link)) == "accepted",
              std::to_string(shallow) + " chained references of " + name);
        check(expect_error(compiler, chain(deep, link)) == "invalid_schema",
              std::to_string(deep) + " chained references of " + name);
    };
    chains(200, 7000, same, "nothing else");
    chains(100, 5000, all, "allOf");
    chains(100, 4500, any, "anyOf");
    chains(100, 4000, array, "arrays");
    chains(100, 3000, object, "objects");
    // One type that holds itself is a single level.
    check(expect_error(compiler, schema_spec(Json::parse(
                                     R"({"$defs":{"T":{"type":"object","properties":{"left":
        {"$ref":"#/$defs/T"},"right":{"$ref":"#/$defs/T"}}}},"$ref":"#/$defs/T"})"))) == "accepted",
          "a recursive type");

    // The other keys an object admits are spelled around the names it has, byte by byte.
    const auto named = [&](std::size_t bytes, bool open) {
        return expect_error(
            compiler, schema_spec({{"type", "object"},
                                   {"properties", {{std::string(bytes, 'n'), {{"type", "null"}}}}},
                                   {"additionalProperties", open}}));
    };
    check(named(250, true) == "accepted", "a property name of 250 bytes");
    check(named(1000, true) == "invalid_schema", "one of 1,000 bytes beside other keys");
    check(named(200000, true) == "invalid_schema", "one of 200,000 bytes beside other keys");
    check(named(4000, false) == "accepted", "one of 4,000 bytes alone");

    const auto repeated = [](std::string_view text, std::size_t count) {
        std::string out;
        for (std::size_t i = 0; i < count; ++i) { out += text; }
        return out;
    };

    // A pattern too deep for an automaton is written out as rules, as far as those nest.
    struct Pattern {
        std::string text;
        bool accepted;
    };

    for (const auto& [text, accepted] :
         {Pattern{repeated("(", 150) + "a" + repeated(")", 150), true},
          Pattern{repeated("(", 900) + "a" + repeated(")", 900), true},
          Pattern{repeated("(", 60000) + "a" + repeated(")", 60000), false},
          Pattern{repeated("(b|", 60000) + "a" + repeated(")", 60000), false},
          Pattern{repeated("(", 40000) + "a" + repeated(")*", 40000), false}}) {
        const std::string label =
            "a pattern of " + std::to_string(text.size()) + " bytes, " + text.substr(0, 6) + "...";
        OutputConstraintSpec regex;
        regex.kind       = OutputConstraintKind::Regex;
        regex.definition = text;
        check((expect_error(compiler, regex) == "accepted") == accepted, "regex: " + label);
        check((expect_error(compiler, schema_spec({{"type", "string"}, {"pattern", text}})) ==
               "accepted") == accepted,
              "string: " + label);
        check((expect_error(compiler,
                            schema_spec({{"type", "object"},
                                         {"patternProperties", {{text, {{"type", "null"}}}}}})) ==
               "accepted") == accepted,
              "key: " + label);
    }
    // Quantifiers of a quantifier nest too, without a bracket.
    for (const char* quantifier : {"*", "{1}"}) {
        (void)expect_error(compiler, schema_spec({{"type", "string"},
                                                  {"pattern", "a" + repeated(quantifier, 5000)}}));
    }
    // A client's grammar whose rules name one another in a row nests nothing.
    OutputConstraintSpec rules;
    rules.kind       = OutputConstraintKind::Grammar;
    rules.definition = "root ::= r0\n";
    for (int i = 0; i < 13000; ++i) {
        rules.definition += "r" + std::to_string(i) + "::=r" + std::to_string(i + 1) + "\n";
    }
    rules.definition += "r13000::=\"a\"\n";
    check(expect_error(compiler, rules) == "accepted", "13,000 rules in a row");
#if defined(__GLIBC__)
    pthread_setattr_default_np(&before);
    pthread_attr_destroy(&before);
#endif
}

// A choice of single characters and classes is one class (MergeCharacters of the bundled xgrammar):
// it admits what its alternatives do, counted or not, in the mask as in the matcher.
void character_choices_contract(const ConstraintCompiler& compiler) {
    struct Case {
        std::string regex;
        std::vector<std::string> admitted, refused;
    };

    const std::vector<Case> cases = {
        {"(.|\\n){2,4}", {"ab", "a\nb", "\n\n\n\n", "\u0436\n\u20ac"}, {"a", "abcde", ""}},
        {"(a|b|[0-9]|-){1,3}", {"a", "b7-", "000"}, {"c", "a a", "abab"}},
        {"([^a-y]|x){2}", {"zx", "x!", "\u0436x"}, {"ay", "zb", "z"}},
        {"([^a]|a|b)+", {"a", "ba\n", "\u0436"}, {""}},
        {"x(\u0436|\u044f|\u20ac){1,2}y",
         {"x\u0436y", "x\u20ac\u044fy"},
         {"xy", "x\u0431y", "xay"}},
        {"(ab|c){2}", {"abc", "cc", "abab"}, {"ac", "b", "c"}}};
    for (const Case& one : cases) {
        OutputConstraintSpec spec;
        spec.kind           = OutputConstraintKind::Regex;
        spec.definition     = one.regex;
        const auto compiled = compiler.compile(spec);
        std::vector<std::uint32_t> row(vocabulary_view(*compiled).mask_words);
        const auto walk = [&](const std::string& text) {
            ConstraintMatcher matcher(compiled);
            for (std::size_t at = 0; at <= text.size(); ++at) {
                matcher.fill_mask(row.data());
                for (TokenId token = 0; token <= kCloseThenText; ++token) {
                    if (token == kImEnd || token == kToolCall) { continue; }
                    const bool accepted = matcher.accept_token(token);
                    if (accepted) { matcher.rollback(1); }
                    check(allowed(row.data(), token) == accepted,
                          "character choices: " + one.regex + ", token " + std::to_string(token) +
                              " at byte " + std::to_string(at));
                }
                if (at < text.size() && !matcher.accept_bytes(text.substr(at, 1))) { return false; }
            }
            return matcher.completed();
        };
        for (const std::string& text : one.admitted) {
            check(walk(text), "character choices: " + one.regex + " admits " + text);
        }
        for (const std::string& text : one.refused) {
            check(!walk(text), "character choices: " + one.regex + " refuses " + text);
        }
    }
}

// A round's drafts with what the grammar dictates in them (RequestConstraint::dictate).
void dictated_drafts_contract() {
    GrammarVocabulary words = vocabulary();
    words.encode            = [](std::string_view text) { return bytes_of(text); };
    const ConstraintCompiler compiler(words);
    const Json schema  = {{"type", "object"},
                          {"properties",
                           {{"company", {{"type", "string"}}},
                            {"paid", {{"type", "boolean"}}},
                            {"town", {{"type", "string"}}}}},
                          {"required", {"company", "paid", "town"}},
                          {"additionalProperties", false}};
    const auto spelled = [](std::span<const TokenId> tokens) {
        std::string out;
        for (const TokenId token : tokens) { out.push_back(static_cast<char>(token)); }
        return out;
    };
    const auto after = [&](std::string_view written, std::string_view drafts, std::size_t room,
                           bool compact = false) {
        RequestConstraint request(compiler.compile(schema_spec(schema, compact)), false);
        request.commit(bytes_of(written));
        check(!request.violated(), "dictated drafts: the text is admitted");
        std::vector<TokenId> chain(room);
        const auto given         = bytes_of(drafts);
        const DictatedChain made = request.dictate(given, chain);
        const std::size_t count  = made.length;
        check(count == 0 ||
                  (made.from < count && made.from <= given.size() &&
                   std::equal(given.begin(), given.begin() + static_cast<std::ptrdiff_t>(made.from),
                              chain.begin())),
              "dictated drafts: the drafts come first");
        // The matcher is where it was: the same call again says the same.
        std::vector<TokenId> again(room);
        check(request.dictate(given, again).length == count && again == chain,
              "dictated drafts: the request stays where it was");
        return spelled(std::span<const TokenId>(chain.data(), count));
    };
    check(after("{\"", "", 20) == "company\"", "dictated drafts: a name from its first letter");
    check(after("{\"com", "", 20) == "pany\"", "dictated drafts: the rest of a name");
    check(after("{\"company\": \"\", \"paid\": true, \"to", "", 20) == "wn\": \"",
          "dictated drafts: the last name and its joint");
    check(after("{\n  \"company\": \"Otto\",\n  \"paid\":", "", 30) == " ",
          "dictated drafts: one joint before a value, not a row of spaces");
    check(after("{\"com", "", 3) == "pan", "dictated drafts: as far as the chain has room");
    check(after("{\"", "customer", 20) == "company\"",
          "dictated drafts: the drafter's wrong name gives way");
    check(after("{\"", "co", 20) == "company\"", "dictated drafts: its right letters go on");
    check(after("{\"company\": \"Ott", "o", 20).empty(),
          "dictated drafts: nothing to add inside a value");
    check(after("{\"company\": \"Ott", "o\", \"", 30) == "o\", \"paid\": ",
          "dictated drafts: past the drafts, and the joint as it was written before");
    check(after("{\"company\": \"Otto\", \"paid\": t", "", 30) == "rue, \"town\": \"",
          "dictated drafts: joints and names in turn");
    check(after("{\"company\":\"Otto\",\"paid\":t", "", 30, true) == "rue,\"town\":\"",
          "dictated drafts: compact text is dictated whole");
    // Names in another script, two of which begin with the same byte: whole characters alone.
    const Json choice = {{"type", "string"}, {"enum", {"\u0434\u0430", "\u043d\u0435\u0442"}}};
    const Json named  = {{"type", "object"},
                         {"properties", {{"\u0433\u043e\u0440\u043e\u0434", choice}}},
                         {"required", {"\u0433\u043e\u0440\u043e\u0434"}},
                         {"additionalProperties", false}};
    std::vector<TokenId> chain32(32);
    for (const auto& [written, expected] :
         {std::pair<std::string, std::string>{"{\"", "\u0433\u043e\u0440\u043e\u0434\":\""},
          {"{\"\u0433\u043e\u0440\u043e\u0434\":\"", ""},
          {"{\"\u0433\u043e\u0440\u043e\u0434\":\"\u043d", "\u0435\u0442\"}"},
          {"{\"\xD0", ""}}) {
        RequestConstraint request(compiler.compile(schema_spec(named)), false);
        request.commit(bytes_of(written));
        const std::size_t count = request.dictate({}, chain32).length;
        check(spelled(std::span<const TokenId>(chain32.data(), count)) == expected,
              "dictated drafts: whole characters after " + written);
        check(!request.violated(), "dictated drafts: the request goes on");
    }
    RequestConstraint silent(ConstraintCompiler(vocabulary()).compile(schema_spec(schema)), false);
    silent.commit(bytes_of("{\""));
    std::array<TokenId, 4> chain{};
    check(silent.dictate({}, chain).length == 0, "dictated drafts: none without a tokenizer");
}

// The rest of an answer behind which the grammar leaves no choice
// (RequestConstraint::dictated_end).
void dictated_end_contract() {
    GrammarVocabulary words = vocabulary();
    words.encode            = [](std::string_view text) { return bytes_of(text); };
    const ConstraintCompiler compiler(words);
    // `text` and the stop token, as the grammar ends the answer behind `written` and the round's
    // `sampled`; "-" where it leaves a choice.
    const auto ending = [&](const OutputConstraintSpec& spec, std::string_view written,
                            std::string_view sampled, std::size_t most = 64) {
        RequestConstraint request(compiler.compile(spec), false);
        request.commit(bytes_of(written));
        const auto round                = bytes_of(sampled);
        const std::vector<TokenId> tail = request.dictated_end(round, most);
        check(request.dictated_end(round, most) == tail && !request.violated(),
              "dictated end: the request stays where it was");
        request.commit(round);
        if (tail.empty()) { return std::string("-"); }
        check(tail.back() == kImEnd, "dictated end: the stop token is the last");
        check(request.dictated_end({}, most) == tail, "dictated end: the same after the commit");
        request.commit(tail);
        check(!request.violated() && request.stats().complete,
              "dictated end: the grammar admits it and is complete");
        std::string text;
        for (const TokenId token : std::span(tail).first(tail.size() - 1)) {
            text.push_back(static_cast<char>(token));
        }
        return text;
    };
    OutputConstraintSpec choice;
    choice.kind    = OutputConstraintKind::Choice;
    choice.choices = {"billing", "bill", "network", "sales"};
    check(ending(choice, "", "n") == "etwork", "dictated end: one choice is left");
    check(ending(choice, "net", "work").empty(), "dictated end: nothing but the stop token");
    check(ending(choice, "", "b") == "-", "dictated end: two choices are left");
    check(ending(choice, "", "bill") == "-", "dictated end: a choice that could go on");
    check(ending(choice, "bill", "i") == "ng", "dictated end: the longer of the two");
    check(ending(choice, "", "") == "-", "dictated end: before the first token");
    check(ending(choice, "", "n", 7) == "etwork", "dictated end: just room enough");
    check(ending(choice, "", "n", 6) == "-", "dictated end: no room for the stop token");
    OutputConstraintSpec regex;
    regex.kind       = OutputConstraintKind::Regex;
    regex.definition = "[0-9]{1,3}";
    check(ending(regex, "1", "2") == "-", "dictated end: one more digit may come");
    check(ending(regex, "12", "3").empty(), "dictated end: no more digits");
    const Json schema = {{"type", "object"},
                         {"properties",
                          {{"group", {{"type", "string"}, {"enum", {"sales", "network"}}}},
                           {"note", {{"type", "string"}}}}},
                         {"required", {"group", "note"}},
                         {"additionalProperties", false}};
    check(ending(schema_spec(schema, true), "{\"group\":\"sales\",\"note\":\"ok", "\"") == "}",
          "dictated end: the last brace");
    check(ending(schema_spec(schema, true), "{\"group\":\"", "s") == "-",
          "dictated end: a text of the model's own follows");
    RequestConstraint silent(ConstraintCompiler(vocabulary()).compile(choice), false);
    check(silent.dictated_end(bytes_of("n"), 64).empty(), "dictated end: none without a tokenizer");
}

// A mask kept from an earlier place (TokenMaskMemo of the bundled xgrammar) is the one that place
// would compute: at every step of a second walk, by another request, each token of the vocabulary
// is in the mask exactly where the matcher accepts it.
void kept_masks_contract() {
    const ConstraintCompiler compiler(vocabulary());
    const Json any  = {{"type", "object"}};
    const Json tree = Json::parse(
        R"({"$defs":{"n":{"type":"object","properties":{"v":{"type":"integer"},"c":{"type":"array",
        "items":{"$ref":"#/$defs/n"}}},"required":["v","c"],"additionalProperties":false}},
        "$ref":"#/$defs/n"})");
    const Json rows = Json::parse(
        R"({"type":"object","properties":{"r":{"type":"array","items":{"type":"object","properties":{
        "a":{"type":"string","maxLength":4},"b":{"type":["number","null"]},"o":{"type":"object"}},
        "required":["a","b"]}}},"required":["r"]})");
    OutputConstraintSpec choice;
    choice.kind    = OutputConstraintKind::Choice;
    choice.choices = {"abab", "aba", "b"};
    OutputConstraintSpec regex;
    regex.kind       = OutputConstraintKind::Regex;
    regex.definition = "(ab?|c[0-9]{2,3}){1,6}";
    const std::vector<std::pair<OutputConstraintSpec, std::string>> cases = {
        {schema_spec(any, false),
         R"({"a": {"b": [1, {"b": "x"}, [[true]]], "a": {}}, "b": -1.5e3})"},
        {schema_spec(any), R"({"a":{"b":[[{"c":"\n"}]]}})"},
        {schema_spec(tree), R"({"v":1,"c":[{"v":2,"c":[]},{"v":3,"c":[{"v":4,"c":[]}]}]})"},
        {schema_spec(rows),
         R"({"r":[{"a":"xy","b":1},{"a":"wxyz","b":null,"o":{"k":[]}},{"a":"","b":2}]})"},
        {choice, "abab"},
        {regex, "abc12ac345ab"}};
    for (const auto& [spec, text] : cases) {
        const auto compiled     = compiler.compile(spec);
        const std::size_t words = vocabulary_view(*compiled).mask_words;
        std::vector<std::uint32_t> row(words);
        for (const int walk : {0, 1, 2}) {
            ConstraintMatcher matcher(compiled);
            for (std::size_t at = 0; at <= text.size(); ++at) {
                matcher.fill_mask(row.data());
                for (TokenId token = 0; token <= kCloseThenText; ++token) {
                    if (token == kImEnd || token == kToolCall) { continue; }
                    const bool accepted = matcher.accept_token(token);
                    if (accepted) { matcher.rollback(1); }
                    check(allowed(row.data(), token) == accepted,
                          "kept masks: walk " + std::to_string(walk) + ", token " +
                              std::to_string(token) + " after " + text.substr(0, at));
                }
                check(allowed(row.data(), kImEnd) == matcher.completed(),
                      "kept masks: the end after " + text.substr(0, at));
                if (at < text.size()) {
                    check(matcher.accept_bytes(text.substr(at, 1)),
                          "kept masks: the text goes on after " + text.substr(0, at));
                }
            }
        }
    }
}

int main() {
    const ConstraintCompiler compiler(vocabulary());
    xgrammar_fixes_contract(compiler);
    counted_string_lookahead_contract();
    length_bounds_contract();
    deep_definitions_contract();
    encoded_reference_contract(compiler);
    tool_parameters_contract();
    integer_digit_bound_contract(compiler);
    schema_policy_contract();
    compile_error_contract(compiler);
    busy_contract();
    cancel_contract();
    given_up_contract();
    orphan_result_contract();
    runtime_cap_contract();
    json_walk_contract(compiler);
    other_kinds_contract(compiler);
    structural_tag_whitespace_contract(compiler);
    answer_schema_contract(compiler);
    key_order_contract(compiler);
    speculative_rows_contract(compiler);
    character_choices_contract(compiler);
    dictated_drafts_contract();
    dictated_end_contract();
    kept_masks_contract();
    reasoning_gate_contract(compiler);
    self_opened_reasoning_contract();
    answer_header_contract();
    reads_answer_header_contract();
    violation_contract(compiler);
    mask_time_contract(compiler);
    mask_row_class_contract(compiler);
    visible_special_contract(compiler);
    std::cout << (failures == 0 ? "OK" : "FAIL") << " structured output (" << failures
              << " failures)\n";
    return failures == 0 ? 0 : 1;
}
