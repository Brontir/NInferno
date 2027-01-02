#pragma once

#include "chat/conventions.h"
#include "ninferno/types.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <span>
#include <string>
#include <optional>
#include <string_view>
#include <vector>

namespace ninferno::chat {

// Tool calls in model output, one parser per ToolCallFormat behind one decoder.
//
// Qwen's tool syntax carries each argument as untyped text. This terminal contract records only
// the supported top-level JSON Schema types needed to normalize that text. A type mismatch remains
// a structured call for consumer validation; recursive validation is outside this non-strict
// contract.
struct ToolCallOutputContract {
    enum class SchemaType : std::uint8_t {
        Null    = 1U << 0U,
        Boolean = 1U << 1U,
        Integer = 1U << 2U,
        Number  = 1U << 3U,
        String  = 1U << 4U,
        Object  = 1U << 5U,
        Array   = 1U << 6U,
    };

    struct TypeSet {
        std::uint8_t bits = 0;
    };

    enum class NormalizationPolicy : std::uint8_t {
        Legacy,
        DeclaredTypes,
    };

    struct Parameter {
        std::string name;
        NormalizationPolicy policy = NormalizationPolicy::Legacy;
        TypeSet types;
    };

    struct Tool {
        std::string name;
        std::vector<Parameter> parameters;
        bool unambiguous        = true;
        bool requires_arguments = false; // the schema names a required parameter
    };

    std::vector<Tool> tools;
    bool enforce_declared_names = false;
    ToolCallFormat format       = ToolCallFormat::QwenXml;
    // The calls are read only to be dropped (tool_choice none). A model kept from the call opener
    // may write its call as bare JSON, {"name": NAME, ...}, with no opener before it: for a
    // syntax that has a call header (ToolCallSyntax::bare_call_header), that header and a declared
    // tool's name open the call region as the opener would, and only where the call begins the
    // answer (nothing but whitespace before it): the same JSON later in a summary, a code sample
    // or a router object is text.
    bool discarded = false;
    // tool_choice required or named: the answer is the calls alone. A call that a stop string cut
    // off is then dropped, as one the output limit cut off is, not returned as text.
    bool forced_calls = false;

    [[nodiscard]] bool declares(std::string_view name) const noexcept;
};

struct ParsedToolCallOutput {
    bool is_tool_call_response = false;
    std::string content;
    bool content_follows_calls = false; // no text stands before the first call
    std::vector<GeneratedToolCall> tool_calls;
    ToolCallParseDiagnostics diagnostics;
};

[[nodiscard]] std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled,
                                ToolCallFormat format = ToolCallFormat::QwenXml,
                                bool discarded = false, bool forced_calls = false);

// Whether held output bytes begin a tool-call region: not at all, possibly (a prefix of one), or
// for certain (the region starts at the held bytes).
enum class ToolCallStart : std::uint8_t { No, Partial, Complete };

struct CallTags; // the tags of an XML call syntax

// One tool-call language: the marker that opens its region of the output, the parser of that
// region and the XGrammar structural tag that constrains a model to it.
class ToolCallSyntax {
public:
    virtual ~ToolCallSyntax() = default;
    [[nodiscard]] virtual std::string_view open() const noexcept = 0;
    // A marker the model may write right before the open marker (whitespace between them
    // allowed) that belongs to the call, not to the content: Llama 3.1's <|python_tag|>.
    // Empty for syntaxes that have none.
    [[nodiscard]] virtual std::string_view lead() const noexcept { return {}; }

    // The marker that ends one call; empty for a syntax that has none (then a call the output
    // limit cut off cannot be told from a malformed one, and ToolCallOutputDecoder::finish keeps
    // its all-or-nothing reading).
    [[nodiscard]] virtual std::string_view close() const noexcept { return {}; }
    // Whether `held` (bytes the streaming decoder has not published) begins this syntax's call
    // region. The default: whitespace, an optional lead() and whitespace, then open(). A syntax
    // whose region opens with a header that names the function overrides it.
    [[nodiscard]] virtual ToolCallStart match_start(std::string_view held,
                                                    const ToolCallOutputContract& contract) const;

    // The region (or the held start of one) completed where the model ended its turn before the
    // last call's closing tags, for parse() to judge; nothing when it ends elsewhere.
    [[nodiscard]] virtual std::optional<std::string>
    ended_region(std::string_view /*region*/) const {
        return std::nullopt;
    }

    // The header a call of this syntax begins with right after its open marker ({"name": " for
    // JSON calls, call: for Gemma 4's), followed by a declared tool's name. A model kept from the
    // open marker may write the call without it: under ToolCallOutputContract::discarded, that
    // header and a declared name open the call region as the marker would. Empty: none.
    [[nodiscard]] virtual std::span<const std::string_view> bare_call_header() const noexcept {
        return {};
    }
    // The name a call cut off by the output limit had begun to write: `body` follows open().
    // nullopt when the body does not begin this syntax's call header (then the region is not a
    // call, e.g. prose quoting the marker); else the name bytes written so far (empty while the
    // header itself was cut) and whether a byte after them ended the name.
    struct CutCallName {
        std::string_view name;
        bool complete = false;
    };
    [[nodiscard]] virtual std::optional<CutCallName> cut_call_name(std::string_view body) const {
        (void)body;
        return std::nullopt;
    }
    // Where the region's last call begins (`start`, npos for none), where its body begins after
    // its open marker, and the marker that would end it. The default: the last open(), ended by
    // close(). A syntax whose calls may also stand bare (Qwen's <function=NAME> blocks) overrides.
    struct LastCall {
        std::size_t start = std::string_view::npos;
        std::size_t body  = std::string_view::npos;
        std::string_view close;
    };
    [[nodiscard]] virtual LastCall last_call(std::string_view region) const {
        const std::size_t at = region.rfind(open());
        return at == std::string_view::npos ? LastCall{}
                                            : LastCall{at, at + open().size(), close()};
    }

    // The region's first call while the model writes it, where its arguments are one object that
    // WrittenObject reads or stand in tags: nullopt while its header may still come, no name where
    // the call is read whole.
    struct WrittenHead {
        std::string_view name;
        std::size_t arguments = 0; // in the region: the object's '{', or behind the header's tags
        bool gemma4           = false;
        const CallTags* tags  = nullptr; // set where every argument stands in tags of its own
    };

    [[nodiscard]] virtual std::optional<WrittenHead>
    written_head(std::string_view /*region*/) const {
        return WrittenHead{};
    }
    // Text before the first open marker is content; the region from it must be calls only.
    [[nodiscard]] virtual ParsedToolCallOutput
    parse(const std::string& text, std::size_t max_tool_name_length,
          const ToolCallOutputContract& contract) const = 0;
    [[nodiscard]] virtual std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                                     ToolCallRequirement requirement,
                                                     std::string_view named_tool,
                                                     bool parallel_tool_calls) const = 0;

    // tool_choice none: a structural tag that keeps the model from the header of a call, where
    // the syntax has one that plain-text bans cannot reach (a call that is a message of its own,
    // harmony). It spells the output's headers from its first token, so it is compiled with
    // OutputConstraintSpec::reads_answer_header. Empty: the syntax needs none.
    [[nodiscard]] virtual std::string refusal_structural_tag() const { return {}; }
};

// Throws std::invalid_argument for ToolCallFormat::None.
[[nodiscard]] const ToolCallSyntax& tool_call_syntax(ToolCallFormat format);

// A tool name's bytes, in a request and in generated calls alike: ASCII letters, digits, and
// `_ - . : /`, so MCP and namespaced names ("github.create_issue", "fs:read") are names. None of
// them is markup in a supported call syntax.
inline constexpr std::string_view kToolNameBytes = "[A-Za-z0-9_.:/-]";
[[nodiscard]] bool valid_tool_name(std::string_view name, std::size_t max_length) noexcept;

[[nodiscard]] ParsedToolCallOutput
parse_qwen_tool_call_output(const std::string& text, std::size_t max_tool_name_length,
                            const ToolCallOutputContract& contract);

// XGrammar structural tag for Qwen XML tool calls, accepting exactly the language
// parse_qwen_tool_call_output turns into structured calls: optional text without a tool-call
// marker, then calls separated by one newline and nothing after them. A strict tool's arguments
// follow its JSON Schema (already normalized by the structured-output schema policy); other tools'
// arguments are free text. Named emits only the named tool's call.
[[nodiscard]] std::string
build_tool_call_structural_tag(std::span<const ToolCallConstraintTool> tools,
                               ToolCallRequirement requirement, std::string_view named_tool,
                               bool parallel_tool_calls);

// Reads an arguments object while the model writes it, as JSON or in Gemma 4's value syntax, and
// gives out the bytes the parser's dump of it will have: a string piece by piece, any other value
// once it is closed. The object's own '}' is left to the parser, so what was given out is never a
// whole object. It stops at a key written twice, of which the last value counts, and at whatever
// the parser would refuse or repair.
class WrittenObject {
public:
    void begin(std::size_t at, bool gemma4);
    // Appends to `out` what `region` has made certain since the last call; it only grows.
    void advance(std::string_view region, std::string& out);

private:
    enum class At : std::uint8_t { Key, Value, String, Next, End };

    struct Level {
        bool object = false;
        bool any    = false;           // it has an item
        std::vector<std::string> keys; // of an object
    };

    // Each reads on from pos_; false when it waits for more of the region.
    bool read_key(std::string_view region, std::string& out);
    bool read_value(std::string_view region, std::string& out);
    bool read_string(std::string_view region, std::string& out);
    bool read_next(std::string_view region, std::string& out);
    bool open(bool object, std::string& out);
    bool close(bool object, std::string& out);
    bool stop();

    At at_ = At::End;
    std::vector<Level> levels_;
    std::size_t pos_ = 0;
    bool gemma4_     = false;
};

// Reads the first call of a region while the model writes it, and gives out the bytes of its
// arguments_json that hold however the region ends, provided it ends as a call. Of Qwen XML and
// ATEM: an argument up to the first tag that might end it, and that tag only where the next
// parameter follows. Of a syntax that writes the arguments as an object: what WrittenObject reads.
// What comes after waits for the parser, which reads the region whole.
class WrittenToolCall {
public:
    // `region` is the call region so far; it only grows from one call to the next.
    [[nodiscard]] std::optional<ToolCallDelta> advance(std::string_view region,
                                                       const ToolCallOutputContract& contract,
                                                       const ToolCallSyntax& syntax);

private:
    enum class At : std::uint8_t { Header, Parameter, Value, Object, End };

    // Each reads on from pos_; false when it waits for more of the region.
    bool read_header(std::string_view region, const ToolCallOutputContract& contract);
    bool read_head(std::string_view region, const ToolCallOutputContract& contract,
                   const ToolCallSyntax& syntax);
    bool read_parameter(std::string_view region);
    bool read_value(std::string_view region);
    void write_value(std::string_view value, bool closed);
    void write_name();

    At at_                                         = At::Header;
    const CallTags* tags_                          = nullptr; // where each argument has its own
    const ToolCallOutputContract::Tool* tool_      = nullptr;
    const ToolCallOutputContract::Parameter* type_ = nullptr; // of the parameter being read
    std::vector<std::string> names_;                          // of the parameters, it the last
    std::size_t pos_   = 0;     // the value's begin, while one is read
    std::size_t scan_  = 0;     // no tag of the value's stands before it
    std::size_t given_ = 0;     // bytes of the value written
    bool open_         = false; // the value's string is
    bool any_          = false; // a parameter was written
    bool named_        = false; // the call's name was given out
    WrittenObject object_;
    std::string ready_;
};

// Incrementally publishes bytes that are provably outside a possible terminal tool-call suffix
// (in the contract's format). At terminal time, valid calls are retained structurally; malformed output is restored
// verbatim.
class ToolCallOutputDecoder {
public:
    struct Terminal {
        std::string content;
        std::vector<GeneratedToolCall> tool_calls;
        ToolCallParseDiagnostics diagnostics;
    };

    ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                          std::size_t max_tool_name_length);

    [[nodiscard]] std::string feed(std::string_view text);
    // What feed() has made certain of a call that is long in the writing (WrittenToolCall).
    [[nodiscard]] std::optional<ToolCallDelta> take_written();
    // `cut_off`: the output limit, the context capacity or (for a forced call) a stop string ended
    // the output. When the call region does not parse, the
    // complete calls before its last open marker are then the turn's calls, and that last,
    // unfinished call's markup is dropped (diagnostics.cut_calls_dropped).
    //
    // `stop_text`: a caller's stop string ended the output of a forced call (the answer is calls
    // only). The stop may have swallowed only the end of a call, so a call that is complete up to
    // it is closed and kept; everything else of the region that is not a complete call is dropped
    // and counted (diagnostics.cut_calls_dropped), never returned as text. For a syntax without a
    // close marker the complete calls of the region go with it.
    [[nodiscard]] Terminal finish(bool cut_off                              = false,
                                  std::optional<std::string_view> stop_text = std::nullopt);

private:
    // After a forced call's stop: the last call's open marker, the last one that follows complete
    // calls (an open marker quoted inside a call's arguments is none).
    [[nodiscard]] ToolCallSyntax::LastCall stopped_last_call() const;

    std::shared_ptr<const ToolCallOutputContract> contract_;
    const ToolCallSyntax* syntax_ = nullptr;  // the contract format's syntax
    // The region began as a bare call (ToolCallOutputContract::discarded): when the syntax
    // cannot read it back, the region is dropped instead of shown.
    bool bare_region_ = false;
    // Non-whitespace text has been published: a bare call is cut only where it begins the answer.
    bool emitted_text_ = false;
    // Calls read out of closed bare regions, and bare regions dropped unreadable.
    std::vector<GeneratedToolCall> bare_calls_;
    std::uint32_t bare_dropped_ = 0;
    std::string settle_bare();

    // finish's region, read once: its parse and its last call, with how the output ended.
    struct RegionParse {
        ParsedToolCallOutput parsed;
        ToolCallSyntax::LastCall last_open;
        std::optional<std::string_view> stop_text;
        bool cut_off = false;
    };
    Terminal finish_region(bool cut_off, std::optional<std::string_view> stop_text);
    // The terminal stages, in finish_region's order: each returns the turn it recognizes, or
    // nothing for the next stage.
    std::optional<Terminal> finish_bare_region();
    std::optional<Terminal> finish_bare_name_cut();
    std::optional<Terminal> finish_parsed_calls(RegionParse& region);
    std::optional<Terminal> finish_ended_call(RegionParse& region);
    std::optional<Terminal> finish_stop_swallowed_close(RegionParse& region);
    std::optional<Terminal> finish_cut_last_call(RegionParse& region);
    std::optional<Terminal> finish_forced_stop(RegionParse& region);
    // The calls of `parsed` are the turn (the region and what is held are consumed).
    Terminal take_calls(ParsedToolCallOutput parsed);
    // A call was cut and dropped: no content, no calls, one cut call counted.
    Terminal drop_cut_call(ToolCallParseDiagnostics diagnostics);
    [[nodiscard]] std::uint32_t
    next_call_cut(std::optional<std::string_view> stop_text,
                  std::initializer_list<std::string_view> swallowed) const;
    // Bytes that may still begin the call region (ToolCallSyntax::match_start).
    std::string held_;
    std::string tool_region_;
    WrittenToolCall written_;
    std::size_t max_tool_name_length_ = 0;
    bool saw_tool_marker_             = false;
    bool finished_                    = false;
};

} // namespace ninferno::chat
