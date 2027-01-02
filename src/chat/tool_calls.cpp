#include "chat/tool_calls.h"

#include "text/uri_fragment.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace ninferno::chat {

// How a syntax writes an argument's text: Qwen XML frames it in newlines; ATEM writes a string
// as is (its template: "spaces for string values are not stripped").
enum class ValueFraming : std::uint8_t { NewlineFramed, AsIs };

namespace {

using Json                = nlohmann::json;
using Contract            = ToolCallOutputContract;
using FallbackReason      = ToolCallParseFallbackReason;
using NormalizationPolicy = Contract::NormalizationPolicy;
using SchemaType          = Contract::SchemaType;
using TypeSet             = Contract::TypeSet;

constexpr std::string_view kToolOpen      = "<tool_call>";
constexpr std::string_view kToolClose     = "</tool_call>";
constexpr std::string_view kFunctionOpen  = "<function=";
constexpr std::string_view kFunctionClose = "</function>";
constexpr std::string_view kParamOpen     = "<parameter=";
constexpr std::string_view kParamClose    = "</parameter>";

struct RawParameter {
    std::string_view name;
    std::string_view value;
};

struct RawToolCall {
    std::string_view name;
    std::vector<RawParameter> parameters;
    std::uint32_t repeated_parameters = 0; // repeats set_parameter folded into an earlier one
    bool closed = false; // the model left out a closer that what follows makes certain
    // The arguments when the function element holds one JSON object instead of parameters.
    std::optional<std::string> json_arguments;
};

// A region's calls and, when complete calls are followed by text (TrailingContent), where that
// text starts in the region.
struct RawCalls : std::vector<RawToolCall> {
    std::size_t trailing = 0;
    // A failed parse: from where on the text may be a value of a declared tool's broken call.
    std::size_t unclosed_value = std::string_view::npos;
};

// A repeated parameter keeps its last value, as a repeated key does in a JSON object, rather than
// dropping an otherwise well-formed call: models do repeat one, with a changed value.
void set_parameter(RawToolCall& call, std::string_view name, std::string_view value) {
    const auto existing = std::find_if(call.parameters.begin(), call.parameters.end(),
                                       [&](const RawParameter& p) { return p.name == name; });
    if (existing == call.parameters.end()) {
        call.parameters.push_back(RawParameter{.name = name, .value = value});
        return;
    }
    existing->value = value;
    ++call.repeated_parameters;
}

enum class JsonValueKind : std::uint8_t {
    Null,
    Boolean,
    Integer,
    Number,
    String,
    Object,
    Array,
};

enum class ParameterNormalization : std::uint8_t {
    Emitted,
    Omitted,
    SchemaMismatch,
};

struct NormalizedParameter {
    ParameterNormalization disposition = ParameterNormalization::Emitted;
    std::string json_value;
};

constexpr bool is_format_whitespace(char byte) {
    return byte == ' ' || byte == '\t' || byte == '\r' || byte == '\n';
}

constexpr bool is_ascii_digit(char byte) { return byte >= '0' && byte <= '9'; }

constexpr bool is_ascii_alphanumeric(char byte) {
    return (byte >= 'a' && byte <= 'z') || (byte >= 'A' && byte <= 'Z') || is_ascii_digit(byte);
}

std::string_view trim_format_whitespace(std::string_view text) {
    std::size_t begin = 0;
    while (begin < text.size() && is_format_whitespace(text[begin])) { ++begin; }
    std::size_t end = text.size();
    while (end > begin && is_format_whitespace(text[end - 1])) { --end; }
    return text.substr(begin, end - begin);
}

std::string rtrim_format_whitespace(std::string_view text) {
    std::size_t end = text.size();
    while (end != 0 && is_format_whitespace(text[end - 1])) { --end; }
    return std::string(text.substr(0, end));
}

void skip_format_whitespace(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && is_format_whitespace(text[pos])) { ++pos; }
}

bool starts_with_at(std::string_view text, std::size_t pos, std::string_view prefix) {
    return pos <= text.size() && text.substr(pos, prefix.size()) == prefix;
}

constexpr bool tool_name_byte(char byte) {
    return is_ascii_alphanumeric(byte) || byte == '_' || byte == '-' || byte == '.' ||
           byte == ':' || byte == '/';
}

bool valid_function_name(std::string_view name, std::size_t max_name_length) {
    return valid_tool_name(name, max_name_length);
}

constexpr std::uint8_t type_bit(SchemaType type) { return static_cast<std::uint8_t>(type); }

constexpr bool admits_type(TypeSet types, SchemaType type) {
    return (types.bits & type_bit(type)) != 0;
}

bool schema_type(std::string_view name, SchemaType& type) {
    if (name == "null") {
        type = SchemaType::Null;
    } else if (name == "boolean") {
        type = SchemaType::Boolean;
    } else if (name == "integer") {
        type = SchemaType::Integer;
    } else if (name == "number") {
        type = SchemaType::Number;
    } else if (name == "string") {
        type = SchemaType::String;
    } else if (name == "object") {
        type = SchemaType::Object;
    } else if (name == "array") {
        type = SchemaType::Array;
    } else {
        return false;
    }
    return true;
}

bool compile_direct_types(const Json& type_definition, TypeSet& types) {
    types = {};
    if (type_definition.is_string()) {
        SchemaType type;
        if (!schema_type(type_definition.get_ref<const std::string&>(), type)) { return false; }
        types.bits = type_bit(type);
        return true;
    }
    if (!type_definition.is_array() || type_definition.empty()) { return false; }
    for (const Json& member : type_definition) {
        if (!member.is_string()) { return false; }
        SchemaType type;
        if (!schema_type(member.get_ref<const std::string&>(), type)) { return false; }
        types.bits |= type_bit(type);
    }
    return types.bits != 0;
}

// A local reference ("#/$defs/Name", "#/definitions/Name" or any JSON Pointer into the tool's
// parameters schema) resolves within that schema; remote, dangling and cyclic references do not.
constexpr int kMaximumReferenceDepth = 16;

const Json* resolve_local_reference(const Json& root, const Json& reference) {
    if (!reference.is_string()) { return nullptr; }
    const std::string& text = reference.get_ref<const std::string&>();
    if (text.empty() || text.front() != '#') { return nullptr; }
    const std::optional<std::string> fragment =
        text::decode_uri_fragment(std::string_view(text).substr(1));
    if (!fragment) { return nullptr; }
    try {
        const Json::json_pointer pointer(*fragment);
        return root.contains(pointer) ? &root.at(pointer) : nullptr;
    } catch (const Json::exception&) { return nullptr; }
}

// The types of the values a schema lists (enum, const) where it names none: a Literal of strings
// is a string, and "123" one of its values. A list that mixes strings with numbers or booleans is
// left to inference, which reads each value as the kind it looks like.
bool compile_listed_types(const Json& schema, TypeSet& types) {
    Json values         = Json::array();
    const auto constant = schema.find("const");
    const auto listed   = schema.find("enum");
    if (constant != schema.end()) {
        values.push_back(*constant);
    } else if (listed != schema.end() && listed->is_array()) {
        values = *listed;
    }
    types = {};
    for (const Json& value : values) {
        types.bits |= type_bit(value.is_null()             ? SchemaType::Null
                               : value.is_boolean()        ? SchemaType::Boolean
                               : value.is_number_integer() ? SchemaType::Integer
                               : value.is_number()         ? SchemaType::Number
                               : value.is_string()         ? SchemaType::String
                               : value.is_object()         ? SchemaType::Object
                                                           : SchemaType::Array);
    }
    constexpr std::uint8_t kNullableString =
        type_bit(SchemaType::String) | type_bit(SchemaType::Null);
    return types.bits != 0 && (!admits_type(types, SchemaType::String) ||
                               (types.bits & static_cast<std::uint8_t>(~kNullableString)) == 0);
}

bool compile_schema_types(const Json& schema, TypeSet& types, const Json& root, int depth) {
    if (!schema.is_object() || depth > kMaximumReferenceDepth) { return false; }
    const auto direct = schema.find("type");
    if (direct != schema.end()) { return compile_direct_types(*direct, types); }
    if (const auto reference = schema.find("$ref"); reference != schema.end()) {
        const Json* target = resolve_local_reference(root, *reference);
        return target != nullptr && compile_schema_types(*target, types, root, depth + 1);
    }
    if (schema.contains("const") || schema.contains("enum")) {
        return compile_listed_types(schema, types);
    }
    // Every member of allOf holds, so the types they share do. Pydantic wraps one $ref this way to
    // put a description or default beside it; a member without a type of its own takes none away.
    if (const auto all_of = schema.find("allOf"); all_of != schema.end() && all_of->is_array()) {
        std::optional<TypeSet> shared;
        for (const Json& member : *all_of) {
            TypeSet branch;
            if (!compile_schema_types(member, branch, root, depth + 1)) { continue; }
            if (admits_type(branch, SchemaType::Number)) {
                branch.bits |= type_bit(SchemaType::Integer);
            }
            shared =
                shared ? TypeSet{static_cast<std::uint8_t>(shared->bits & branch.bits)} : branch;
        }
        types = shared.value_or(TypeSet{});
        return types.bits != 0;
    }

    const auto any_of     = schema.find("anyOf");
    const auto one_of     = schema.find("oneOf");
    const bool has_any_of = any_of != schema.end();
    const bool has_one_of = one_of != schema.end();
    if (has_any_of == has_one_of) { return false; }

    const Json& alternatives = has_any_of ? *any_of : *one_of;
    if (!alternatives.is_array() || alternatives.empty()) { return false; }

    TypeSet combined;
    for (const Json& alternative : alternatives) {
        TypeSet branch;
        if (!compile_schema_types(alternative, branch, root, depth + 1)) { return false; }
        combined.bits |= branch.bits;
    }
    if (combined.bits == 0) { return false; }
    types = combined;
    return true;
}

Contract::Tool compile_tool_contract(const Json& definition) {
    Contract::Tool contract;
    if (!definition.is_object()) { return contract; }
    const auto function = definition.find("function");
    if (function == definition.end() || !function->is_object()) { return contract; }
    const auto name = function->find("name");
    if (name == function->end() || !name->is_string()) { return contract; }
    contract.name = name->get<std::string>();

    const auto schema = function->find("parameters");
    if (schema == function->end() || !schema->is_object()) { return contract; }
    const auto required         = schema->find("required");
    contract.requires_arguments = required != schema->end() && !required->empty();
    const auto properties = schema->find("properties");
    if (properties == schema->end() || !properties->is_object()) { return contract; }

    contract.parameters.reserve(properties->size());
    for (const auto& [parameter_name, property] : properties->items()) {
        Contract::Parameter parameter;
        parameter.name = parameter_name;
        if (compile_schema_types(property, parameter.types, *schema, 0)) {
            parameter.policy = NormalizationPolicy::DeclaredTypes;
        }
        contract.parameters.push_back(std::move(parameter));
    }
    return contract;
}

bool same_contract(const Contract::Tool& lhs, const Contract::Tool& rhs) {
    if (lhs.parameters.size() != rhs.parameters.size()) { return false; }
    for (std::size_t i = 0; i < lhs.parameters.size(); ++i) {
        const Contract::Parameter& left  = lhs.parameters[i];
        const Contract::Parameter& right = rhs.parameters[i];
        if (left.name != right.name || left.policy != right.policy ||
            left.types.bits != right.types.bits) {
            return false;
        }
    }
    return true;
}

void append_tool_contract(Contract& contracts, const Json& definition) {
    Contract::Tool compiled = compile_tool_contract(definition);
    if (compiled.name.empty()) { return; }
    const auto existing =
        std::find_if(contracts.tools.begin(), contracts.tools.end(),
                     [&](const auto& tool) { return tool.name == compiled.name; });
    if (existing == contracts.tools.end()) {
        contracts.tools.push_back(std::move(compiled));
        return;
    }
    if (existing->unambiguous && !same_contract(*existing, compiled)) {
        existing->parameters.clear();
        existing->unambiguous = false;
    }
    existing->requires_arguments = existing->requires_arguments || compiled.requires_arguments;
}

const Contract::Tool* find_tool_contract(const Contract& contract, std::string_view tool_name) {
    const auto tool =
        std::find_if(contract.tools.begin(), contract.tools.end(),
                     [&](const auto& candidate) { return candidate.name == tool_name; });
    return tool == contract.tools.end() ? nullptr : &*tool;
}

const Contract::Parameter* find_parameter_contract(const Contract::Tool& tool,
                                                   std::string_view parameter_name) {
    const auto parameter =
        std::find_if(tool.parameters.begin(), tool.parameters.end(),
                     [&](const auto& candidate) { return candidate.name == parameter_name; });
    return parameter == tool.parameters.end() ? nullptr : &*parameter;
}

std::string_view remove_parameter_framing_newlines(std::string_view text) {
    std::size_t begin = 0;
    std::size_t end   = text.size();
    if (text.starts_with("\r\n")) {
        begin = 2;
    } else if (text.starts_with('\n')) {
        begin = 1;
    }
    if (end >= begin + 2 && text.substr(end - 2, 2) == "\r\n") {
        end -= 2;
    } else if (end > begin && text[end - 1] == '\n') {
        --end;
    }
    return text.substr(begin, end - begin);
}

bool ascii_case_equal(std::string_view text, std::string_view lowercase) {
    if (text.size() != lowercase.size()) { return false; }
    for (std::size_t i = 0; i < text.size(); ++i) {
        char byte = text[i];
        if (byte >= 'A' && byte <= 'Z') { byte = static_cast<char>(byte + ('a' - 'A')); }
        if (byte != lowercase[i]) { return false; }
    }
    return true;
}

bool json_number_is_integer(std::string_view number) {
    std::size_t pos = number.starts_with('-') ? 1 : 0;
    if (pos >= number.size()) { return false; }

    const std::size_t integer_begin = pos;
    while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
    const std::size_t integer_end = pos;

    std::size_t fraction_begin = pos;
    std::size_t fraction_end   = pos;
    if (pos < number.size() && number[pos] == '.') {
        fraction_begin = ++pos;
        while (pos < number.size() && is_ascii_digit(number[pos])) { ++pos; }
        fraction_end = pos;
    }

    bool exponent_negative     = false;
    std::size_t exponent_value = 0;
    if (pos < number.size() && (number[pos] == 'e' || number[pos] == 'E')) {
        ++pos;
        if (pos < number.size() && (number[pos] == '+' || number[pos] == '-')) {
            exponent_negative = number[pos] == '-';
            ++pos;
        }
        const std::size_t cap = number.size();
        while (pos < number.size() && is_ascii_digit(number[pos])) {
            const std::size_t digit = static_cast<std::size_t>(number[pos] - '0');
            if (exponent_value != cap) {
                if (exponent_value > cap / 10 || (exponent_value == cap / 10 && digit > cap % 10)) {
                    exponent_value = cap;
                } else {
                    exponent_value = exponent_value * 10 + digit;
                }
            }
            ++pos;
        }
    }
    if (integer_begin == integer_end || pos != number.size()) { return false; }

    bool coefficient_is_zero   = true;
    std::size_t trailing_zeros = 0;
    const auto observe_digit   = [&](char digit) {
        if (digit == '0') {
            ++trailing_zeros;
        } else {
            coefficient_is_zero = false;
            trailing_zeros      = 0;
        }
    };
    for (std::size_t i = integer_begin; i < integer_end; ++i) { observe_digit(number[i]); }
    for (std::size_t i = fraction_begin; i < fraction_end; ++i) { observe_digit(number[i]); }
    if (coefficient_is_zero) { return true; }

    const std::size_t fraction_digits = fraction_end - fraction_begin;
    if (!exponent_negative) {
        if (exponent_value >= fraction_digits) { return true; }
        return fraction_digits - exponent_value <= trailing_zeros;
    }
    if (exponent_value > trailing_zeros) { return false; }
    return fraction_digits <= trailing_zeros - exponent_value;
}

bool classify_json_value(std::string_view value, JsonValueKind& kind) {
    if (value.empty() || !Json::accept(value.begin(), value.end())) { return false; }
    switch (value.front()) {
    case 'n':
        kind = JsonValueKind::Null;
        return true;
    case 't':
    case 'f':
        kind = JsonValueKind::Boolean;
        return true;
    case '"':
        kind = JsonValueKind::String;
        return true;
    case '{':
        kind = JsonValueKind::Object;
        return true;
    case '[':
        kind = JsonValueKind::Array;
        return true;
    default:
        if (value.front() == '-' || is_ascii_digit(value.front())) {
            kind = json_number_is_integer(value) ? JsonValueKind::Integer : JsonValueKind::Number;
            return true;
        }
        return false;
    }
}

bool admits_value(TypeSet types, JsonValueKind kind) {
    switch (kind) {
    case JsonValueKind::Null:
        return admits_type(types, SchemaType::Null);
    case JsonValueKind::Boolean:
        return admits_type(types, SchemaType::Boolean);
    case JsonValueKind::Integer:
        return admits_type(types, SchemaType::Integer) || admits_type(types, SchemaType::Number);
    case JsonValueKind::Number:
        return admits_type(types, SchemaType::Number);
    case JsonValueKind::String:
        return admits_type(types, SchemaType::String);
    case JsonValueKind::Object:
        return admits_type(types, SchemaType::Object);
    case JsonValueKind::Array:
        return admits_type(types, SchemaType::Array);
    }
    return false;
}

std::string encode_json_string(std::string_view value) { return Json(std::string(value)).dump(); }

// null for a parameter that may be null or a string: the syntax has no quotes to tell them apart,
// and an optional string left out is far more common than the word.
bool is_declared_null(std::string_view value, TypeSet types) {
    return admits_type(types, SchemaType::Null) && trim_format_whitespace(value) == "null";
}

NormalizedParameter normalize_declared_parameter(std::string_view encoded_value, TypeSet types) {
    const std::string_view framed = remove_parameter_framing_newlines(encoded_value);
    if (is_declared_null(framed, types)) { return {.json_value = "null"}; }
    if (admits_type(types, SchemaType::String)) {
        return {.json_value = encode_json_string(framed)};
    }

    const std::string_view value = trim_format_whitespace(framed);
    if (value.empty()) { return {.disposition = ParameterNormalization::Omitted}; }

    JsonValueKind kind;
    if (classify_json_value(value, kind)) {
        return {.disposition = admits_value(types, kind) ? ParameterNormalization::Emitted
                                                         : ParameterNormalization::SchemaMismatch,
                .json_value  = std::string(value)};
    }

    if (admits_type(types, SchemaType::Boolean)) {
        if (ascii_case_equal(value, "true")) { return {.json_value = "true"}; }
        if (ascii_case_equal(value, "false")) { return {.json_value = "false"}; }
    }
    return {.disposition = ParameterNormalization::SchemaMismatch,
            .json_value  = encode_json_string(framed)};
}

NormalizedParameter normalize_parameter(std::string_view encoded_value,
                                        const Contract::Parameter* parameter,
                                        ValueFraming framing = ValueFraming::NewlineFramed) {
    if (parameter != nullptr && parameter->policy == NormalizationPolicy::DeclaredTypes) {
        if (framing == ValueFraming::AsIs && admits_type(parameter->types, SchemaType::String) &&
            !is_declared_null(encoded_value, parameter->types)) {
            return {.json_value = encode_json_string(encoded_value)};
        }
        return normalize_declared_parameter(encoded_value, parameter->types);
    }

    // Text that is not JSON is a string: only the format's framing newlines are removed, so code
    // keeps its indentation and final newline (as Qwen's reference parser keeps them).
    const std::string_view framed = framing == ValueFraming::AsIs
                                        ? encoded_value
                                        : remove_parameter_framing_newlines(encoded_value);
    const std::string_view value  = trim_format_whitespace(framed);
    if (Json::accept(value.begin(), value.end())) { return {.json_value = std::string(value)}; }
    return {.json_value = encode_json_string(framed)};
}

} // namespace

// None of the tags is escaped inside a value.
struct CallTags {
    std::string_view call_open;  // up to the function's name
    std::string_view param_open; // up to the parameter's name
    std::string_view name_end;
    std::string_view param_close;
    std::string_view call_close;
    std::string_view block_close = {}; // ends the calls; set where call_close may be left out
    // What may end a value or the message around it: a value being written is read up to there.
    std::span<const std::string_view> ends;
    ValueFraming framing = ValueFraming::NewlineFramed;
};

namespace {

constexpr std::array<std::string_view, 6> kQwenEnds = {kParamClose,   kParamOpen, kFunctionClose,
                                                       kFunctionOpen, kToolOpen,  kToolClose};

constexpr CallTags kQwenTags = {.call_open   = kFunctionOpen,
                                .param_open  = kParamOpen,
                                .name_end    = ">",
                                .param_close = kParamClose,
                                .call_close  = kFunctionClose,
                                .ends        = kQwenEnds};

// Where parameter values end. A value may hold the syntax's own tags (a file about tool calls, a
// test of this parser), so a closing tag ends it only when what follows can follow a value, and a
// call only when the rest of the region has no closing tag left over: that one would be the
// value's true end, and the call taken without it a cut file written as if it were whole.
class CallValues {
public:
    enum class End : std::uint8_t {
        Closed,
        Unclosed,  // no closing tag is this value's
        Ambiguous, // more than one reading of the rest is a call
    };

    struct ValueEnd {
        End end        = End::Unclosed;
        std::size_t at = 0;     // the closing tag of a Closed value
        bool extended  = false; // past a closing tag that looked like the call's end
    };

    // `ended`: the model ended its message at the end of the text, which then closes a call too.
    CallValues(std::string_view text, const CallTags& tags, const Contract& contract,
               bool ended = false)
        : text_(text), tags_(tags), contract_(contract), ended_(ended) {}

    [[nodiscard]] ValueEnd find_end(std::size_t begin, const Contract::Tool* tool) const {
        const ValueEnd paired = find_end(begin, tool, false);
        // An opening tag without a closing one of its own inside the value (echo '<parameter=x>')
        // took the value's: it is text unless it could begin a parameter.
        return paired.end == End::Unclosed ? find_end(begin, tool, true) : paired;
    }

    // The name in the parameter tag at `open`, or nothing when no name follows it.
    [[nodiscard]] std::optional<std::string_view> parameter_name(std::size_t open) const {
        const std::size_t begin = open + tags_.param_open.size();
        const std::size_t end   = text_.find(tags_.name_end, begin);
        if (end == std::string_view::npos || end == begin) { return std::nullopt; }
        return trim_format_whitespace(text_.substr(begin, end - begin));
    }

    [[nodiscard]] bool begins_line(std::size_t pos) const {
        while (pos != 0 && (text_[pos - 1] == ' ' || text_[pos - 1] == '\t')) { --pos; }
        return pos == 0 || text_[pos - 1] == '\n';
    }

private:
    [[nodiscard]] ValueEnd find_end(std::size_t begin, const Contract::Tool* tool,
                                    bool parameters_only) const {
        std::size_t depth = 1;
        std::size_t scan  = begin;
        bool extended     = false;
        for (;;) {
            const std::size_t close = text_.find(tags_.param_close, scan);
            if (close == std::string_view::npos) { return {}; }
            if (const auto open_end = nested_open_end(scan, close, tool, parameters_only)) {
                ++depth;
                scan = *open_end;
                continue;
            }
            scan = close + tags_.param_close.size();
            if (depth != 1) {
                --depth;
                continue;
            }
            std::size_t next = scan;
            skip_format_whitespace(text_, next);
            if (starts_with_at(text_, next, tags_.param_open)) {
                return {End::Closed, close, extended};
            }
            if (!closes_call(next)) { continue; }
            const std::optional<std::size_t> left_over = unmatched_close(next);
            if (!left_over) { return {End::Closed, close, extended}; }
            // Another call before the closing tag left over may hold that tag in a value of its
            // own: whose it is cannot be told.
            if (opens_declared_call(next, *left_over)) { return {.end = End::Ambiguous}; }
            extended = true;
        }
    }

    // The end of the first opening parameter tag in [scan, limit). With `parameters_only`, only a
    // tag that could begin a parameter: one on a line of its own, or one that names a parameter
    // of the tool.
    [[nodiscard]] std::optional<std::size_t> nested_open_end(std::size_t scan, std::size_t limit,
                                                             const Contract::Tool* tool,
                                                             bool parameters_only) const {
        for (std::size_t open = text_.find(tags_.param_open, scan); open < limit;
             open             = text_.find(tags_.param_open, open + 1)) {
            const std::size_t name_begin = open + tags_.param_open.size();
            const std::size_t name_end   = text_.find(tags_.name_end, name_begin);
            if (name_end >= limit || name_end == name_begin) { continue; }
            if (parameters_only && tool != nullptr && !tool->parameters.empty() &&
                !begins_line(open) &&
                find_parameter_contract(*tool, *parameter_name(open)) == nullptr) {
                continue;
            }
            return name_end + tags_.name_end.size();
        }
        return std::nullopt;
    }

    // The call's closer at pos, whole or cut short by the end of the output.
    [[nodiscard]] bool closes_call(std::size_t pos) const {
        const std::string_view rest = text_.substr(pos);
        return rest.starts_with(tags_.call_close) ||
               (!tags_.block_close.empty() && rest.starts_with(tags_.block_close)) ||
               (rest.size() >= 2 && tags_.call_close.starts_with(rest)) || (ended_ && rest.empty());
    }

    // The first closing parameter tag from `pos` on that stands where a parameter ends and closes
    // none opened after `pos`.
    [[nodiscard]] std::optional<std::size_t> unmatched_close(std::size_t pos) const {
        std::size_t opened = 0;
        for (;;) {
            const std::size_t close = text_.find(tags_.param_close, pos);
            if (close == std::string_view::npos) { return std::nullopt; }
            for (std::size_t open = text_.find(tags_.param_open, pos); open < close;
                 open             = text_.find(tags_.param_open, open + 1)) {
                // A parameter follows the call's opening tag or another parameter's closing one.
                std::size_t before = open;
                while (before != 0 && is_format_whitespace(text_[before - 1])) { --before; }
                if (before != 0 && text_[before - 1] == '>') { ++opened; }
            }
            pos              = close + tags_.param_close.size();
            std::size_t next = pos;
            skip_format_whitespace(text_, next);
            if (!starts_with_at(text_, next, tags_.param_open) && !closes_call(next)) { continue; }
            if (opened == 0) { return close; }
            --opened;
        }
    }

    [[nodiscard]] bool opens_declared_call(std::size_t pos, std::size_t limit) const {
        for (std::size_t open = text_.find(tags_.call_open, pos); open < limit;
             open             = text_.find(tags_.call_open, open + 1)) {
            const std::size_t begin = open + tags_.call_open.size();
            const std::size_t end   = text_.find(tags_.name_end, begin);
            if (end < limit &&
                contract_.declares(trim_format_whitespace(text_.substr(begin, end - begin)))) {
                return true;
            }
        }
        return false;
    }

    std::string_view text_;
    const CallTags& tags_;
    const Contract& contract_;
    bool ended_;
};

// Whether a <function=NAME> block stands in a <tool_call> element or on its own.
enum class QwenCallForm : std::uint8_t { Wrapped, Bare };

class QwenToolRegionParser {
public:
    QwenToolRegionParser(std::string_view text, std::size_t max_name_length,
                         const Contract& contract, bool enforce_names, QwenCallForm form)
        : text_(text), max_name_length_(max_name_length), contract_(contract),
          values_(text, kQwenTags, contract),
          enforce_names_(enforce_names && contract.enforce_declared_names),
          bare_(form == QwenCallForm::Bare) {}

    FallbackReason parse(RawCalls& calls) const {
        std::size_t pos = 0;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (pos == text_.size()) {
                return calls.empty() ? FallbackReason::MalformedStructure : FallbackReason::None;
            }
            // Among bare blocks a wrapped one now and then.
            if (std::size_t inner = pos; bare_ && consume(inner, kToolOpen)) {
                skip_format_whitespace(text_, inner);
                if (starts_with_at(text_, inner, kFunctionOpen)) { pos = inner; }
            }
            if (!starts_with_at(text_, pos, call_open())) {
                calls.trailing = pos;
                return calls.empty() ? FallbackReason::MalformedStructure
                                     : FallbackReason::TrailingContent;
            }

            RawToolCall call;
            const FallbackReason failure = parse_tool_call(pos, call, calls.unclosed_value);
            if (failure != FallbackReason::None) { return failure; }
            calls.push_back(std::move(call));
        }
    }

private:
    [[nodiscard]] std::string_view call_open() const { return bare_ ? kFunctionOpen : kToolOpen; }

    bool consume(std::size_t& pos, std::string_view token) const {
        if (!starts_with_at(text_, pos, token)) { return false; }
        pos += token.size();
        return true;
    }

    FallbackReason parse_tool_call(std::size_t& pos, RawToolCall& call,
                                   std::size_t& unclosed_value) const {
        if (!bare_ && !consume(pos, kToolOpen)) { return FallbackReason::MalformedStructure; }
        skip_format_whitespace(text_, pos);
        const FallbackReason failure = parse_function(pos, call, unclosed_value);
        if (failure != FallbackReason::None) { return failure; }
        skip_format_whitespace(text_, pos);
        // A bare block may still be followed by the closer of the wrapper the model did not open.
        if (consume(pos, kToolClose) || bare_ || ends_in_closer(pos, kToolClose, 0)) {
            return FallbackReason::None;
        }
        return FallbackReason::MalformedStructure;
    }

    // The output ends at pos with a closer that was cut short (none of it, or a prefix of at
    // least min_prefix bytes). A small quant ends its turn there now and then: Qwen3.8-27B
    // UD-IQ2_XXS stopped on <|im_end|> after "</function" or "</function>", every parameter
    // closed, and the call reached the client as raw markup. A call cut inside a parameter, or
    // before the function's closer starts, stays malformed.
    bool ends_in_closer(std::size_t& pos, std::string_view closer, std::size_t min_prefix) const {
        const std::string_view rest = text_.substr(pos);
        if (rest.size() < min_prefix || rest.size() >= closer.size() ||
            closer.substr(0, rest.size()) != rest) {
            return false;
        }
        pos = text_.size();
        return true;
    }

    FallbackReason parse_function(std::size_t& pos, RawToolCall& call,
                                  std::size_t& unclosed_value) const {
        if (!consume(pos, kFunctionOpen)) { return FallbackReason::MalformedStructure; }
        const std::size_t name_begin = pos;
        const std::size_t name_end   = text_.find('>', name_begin);
        if (name_end == std::string_view::npos || name_end == name_begin) {
            return FallbackReason::InvalidToolName;
        }
        // A small quant writes "<function= NAME>" now and then: the spaces are not the name's.
        call.name = trim_format_whitespace(text_.substr(name_begin, name_end - name_begin));
        if (!valid_function_name(call.name, max_name_length_)) {
            return FallbackReason::InvalidToolName;
        }
        const Contract::Tool* tool = find_tool_contract(contract_, call.name);
        if (enforce_names_ && tool == nullptr) { return FallbackReason::UndeclaredTool; }
        pos = name_end + 1;

        std::size_t body = pos;
        skip_format_whitespace(text_, body);
        if (body < text_.size() && text_[body] == '{') { return parse_json_body(body, pos, call); }
        bool extended = false;
        for (;;) {
            skip_format_whitespace(text_, pos);
            if (consume(pos, kFunctionClose) || ends_in_closer(pos, kFunctionClose, 2)) {
                // A value that holds closing tags, or one the model did not close, beside a
                // parameter written twice: the second may be the value's text.
                if ((extended || call.closed) && call.repeated_parameters != 0) {
                    if (tool != nullptr) { unclosed_value = name_end; }
                    return FallbackReason::MalformedStructure;
                }
                return FallbackReason::None;
            }
            if (!parse_parameter(pos, call, tool, extended, unclosed_value)) {
                return FallbackReason::MalformedStructure;
            }
        }
    }

    // Some models write the arguments as one JSON object in the function element
    // (<function=NAME>{"key": value}</function>) instead of parameter elements. The call is kept
    // when that object parses whole up to the function's closer; otherwise it stays malformed.
    FallbackReason parse_json_body(std::size_t body, std::size_t& pos, RawToolCall& call) const {
        std::size_t end  = text_.find(kFunctionClose, body);
        std::size_t next = end == std::string_view::npos ? end : end + kFunctionClose.size();
        if (end == std::string_view::npos) {
            // A closer cut short at the end of the output, as ends_in_closer accepts.
            const std::size_t open = text_.rfind('<');
            if (open == std::string_view::npos || open < body || text_.size() - open < 2 ||
                kFunctionClose.substr(0, text_.size() - open) != text_.substr(open)) {
                return FallbackReason::MalformedStructure;
            }
            end  = open;
            next = text_.size();
        }
        const std::string_view object = trim_format_whitespace(text_.substr(body, end - body));
        const nlohmann::ordered_json parsed =
            nlohmann::ordered_json::parse(object.begin(), object.end(), nullptr, false);
        if (parsed.is_discarded() || !parsed.is_object()) {
            return FallbackReason::MalformedStructure;
        }
        call.json_arguments = parsed.dump();
        pos                 = next;
        return FallbackReason::None;
    }

    bool parse_parameter(std::size_t& pos, RawToolCall& call, const Contract::Tool* tool,
                         bool& extended, std::size_t& unclosed_value) const {
        if (!starts_with_at(text_, pos, kParamOpen)) { return false; }
        const std::optional<std::string_view> name = values_.parameter_name(pos);
        if (!name || name->empty()) { return false; }

        const std::size_t value_begin  = text_.find('>', pos) + 1;
        const CallValues::ValueEnd end = values_.find_end(value_begin, tool);
        if (end.end == CallValues::End::Closed) {
            set_parameter(call, *name, text_.substr(value_begin, end.at - value_begin));
            pos      = end.at + kParamClose.size();
            extended = extended || end.extended;
            return true;
        }
        if (end.end == CallValues::End::Unclosed) {
            if (const auto next = unclosed_end(value_begin, tool, *name, call)) {
                set_parameter(call, *name, text_.substr(value_begin, *next - value_begin));
                call.closed = true;
                pos         = *next;
                return true;
            }
        }
        if (tool != nullptr) { unclosed_value = value_begin; }
        return false;
    }

    // Where a value without its </parameter> ends: at the next line that opens another parameter
    // the tool declares and the call does not have yet, or at a closing </function> that ends the
    // region or is followed by the next call. The first of the call's tags at the start of a line
    // decides; with any other tag there (an example call) the value stays malformed.
    std::optional<std::size_t> unclosed_end(std::size_t begin, const Contract::Tool* tool,
                                            std::string_view name, const RawToolCall& call) const {
        static constexpr std::array<std::string_view, 5> kTags = {
            kParamOpen, kFunctionClose, kFunctionOpen, kToolOpen, kToolClose};
        const auto decides = [&](std::size_t at) {
            return values_.begins_line(at) &&
                   std::any_of(kTags.begin(), kTags.end(), [&](std::string_view tag) {
                       return starts_with_at(text_, at, tag);
                   });
        };
        std::size_t at = text_.find('<', begin);
        while (at != std::string_view::npos && !starts_with_at(text_, at, kParamClose) &&
               !decides(at)) {
            at = text_.find('<', at + 1);
        }
        if (at == std::string_view::npos || starts_with_at(text_, at, kParamClose)) {
            return std::nullopt;
        }
        if (starts_with_at(text_, at, kParamOpen)) {
            const std::optional<std::string_view> next = values_.parameter_name(at);
            const bool repeated =
                next && (*next == name ||
                         std::any_of(call.parameters.begin(), call.parameters.end(),
                                     [&](const RawParameter& p) { return p.name == *next; }));
            const bool declared =
                next && tool != nullptr && find_parameter_contract(*tool, *next) != nullptr;
            return declared && !repeated ? std::optional(at) : std::nullopt;
        }
        std::size_t after = at;
        if (!consume(after, kFunctionClose)) { return std::nullopt; }
        skip_format_whitespace(text_, after);
        if (!consume(after, kToolClose) && !bare_) { return std::nullopt; }
        skip_format_whitespace(text_, after);
        return after == text_.size() || starts_with_at(text_, after, call_open())
                   ? std::optional(at)
                   : std::nullopt;
    }

    std::string_view text_;
    std::size_t max_name_length_;
    const Contract& contract_;
    CallValues values_;
    bool enforce_names_;
    bool bare_;
};

GeneratedToolCall normalize_raw_tool_call(const RawToolCall& raw, const Contract& contract,
                                          ToolCallParseDiagnostics& diagnostics,
                                          ValueFraming framing = ValueFraming::NewlineFramed) {
    const Contract::Tool* tool = find_tool_contract(contract, raw.name);
    if (tool != nullptr && !tool->unambiguous) { tool = nullptr; }

    diagnostics.repeated_parameters += raw.repeated_parameters;
    diagnostics.closed_calls += raw.closed ? 1U : 0U;
    if (raw.json_arguments) {
        return GeneratedToolCall{.name           = std::string(raw.name),
                                 .arguments_json = *raw.json_arguments};
    }
    std::string arguments = "{";
    bool first            = true;
    for (const RawParameter& raw_parameter : raw.parameters) {
        const Contract::Parameter* parameter =
            tool == nullptr ? nullptr : find_parameter_contract(*tool, raw_parameter.name);
        NormalizedParameter normalized =
            normalize_parameter(raw_parameter.value, parameter, framing);
        if (tool != nullptr && parameter == nullptr) {
            normalized.disposition = ParameterNormalization::SchemaMismatch;
        }
        if (normalized.disposition == ParameterNormalization::Omitted) {
            ++diagnostics.empty_arguments_omitted;
            continue;
        }
        if (normalized.disposition == ParameterNormalization::SchemaMismatch) {
            ++diagnostics.schema_mismatch_arguments;
        }

        if (!first) { arguments.push_back(','); }
        first = false;
        arguments += encode_json_string(raw_parameter.name);
        arguments.push_back(':');
        arguments += normalized.json_value;
    }
    arguments.push_back('}');

    return GeneratedToolCall{.name = std::string(raw.name), .arguments_json = std::move(arguments)};
}

// No tool-call syntax escapes its markers, so the first open marker may be prose quoting one (a
// model reasoning about tool calls before making one). When the region from it fails for any
// reason but text after complete calls (content_around_calls keeps those calls), the parse is
// retried from the last kQuotedMarkerRetries later markers, earliest first so that every call of a
// multi-call suffix is kept. `parse_from` parses the region from an offset, replacing its calls;
// after a success they are that region's.
constexpr std::size_t kQuotedMarkerRetries = 4;

struct CallRegion {
    std::size_t start;
    FallbackReason failure; // of the first marker's region when no retry parses
};

template <class ParseFrom>
CallRegion find_call_region_pass(const std::string& text, std::size_t first, std::string_view open,
                                 ParseFrom&& parse_from) {
    const FallbackReason failure = parse_from(first);
    if (failure == FallbackReason::None || failure == FallbackReason::TrailingContent) {
        return {first, failure};
    }
    std::vector<std::size_t> later;
    for (std::size_t pos = text.find(open, first + open.size()); pos != std::string::npos;
         pos             = text.find(open, pos + open.size())) {
        later.push_back(pos);
    }
    const std::size_t skip =
        later.size() > kQuotedMarkerRetries ? later.size() - kQuotedMarkerRetries : 0;
    for (std::size_t i = skip; i < later.size(); ++i) {
        if (parse_from(later[i]) == FallbackReason::None) {
            return {later[i], FallbackReason::None};
        }
    }
    return {first, failure};
}

// `parse_from(start, enforce_names)`. Declared names pick the region first, so a quoted example
// naming no declared tool still yields to a later call that does. When only an undeclared name
// stands in the way, the calls are taken as they are (vLLM and llama.cpp do the same): the client
// answers an unknown tool and the model recovers, where text would end the agent's turn and lose
// every parallel call of it.
template <class ParseFrom>
CallRegion find_call_region(const std::string& text, std::size_t first, std::string_view open,
                            ParseFrom&& parse_from) {
    const CallRegion declared = find_call_region_pass(
        text, first, open, [&](std::size_t start) { return parse_from(start, true); });
    if (declared.failure != FallbackReason::UndeclaredTool) { return declared; }
    return find_call_region_pass(text, first, open,
                                 [&](std::size_t start) { return parse_from(start, false); });
}

template <class Calls>
std::uint32_t count_undeclared(const Contract& contract, const Calls& calls) {
    if (!contract.enforce_declared_names) { return 0; }
    return static_cast<std::uint32_t>(
        std::count_if(calls.begin(), calls.end(),
                      [&](const auto& call) { return !contract.declares(call.name); }));
}

// The content of a parsed region: the text before it and, when complete calls are followed by text
// (TrailingContent at calls.trailing within the region), that text. The calls stay calls (vLLM
// keeps them too): a model that adds a remark after its call would otherwise lose the call and end
// the agent's turn. A remark that leads to another call ("Now the tests:") keeps that call as
// well: `parse_next(text, start, calls)` reads the calls from `start` on, `next_call(from)` finds
// where they begin. False, and the whole output stays text, when the region holds no calls, or
// what follows a remark is no whole call of a declared tool or stands in the remark's code (after
// an odd number of backticks), which quotes one.
template <class Calls, class NextCall, class ParseNext>
bool take_content_around_calls(const std::string& text, const CallRegion& region, Calls& calls,
                               ParsedToolCallOutput& out, NextCall&& next_call,
                               ParseNext&& parse_next) {
    if (region.failure != FallbackReason::None &&
        region.failure != FallbackReason::TrailingContent) {
        return false;
    }
    out.content = rtrim_format_whitespace(std::string_view(text).substr(0, region.start));
    out.content_follows_calls = out.content.empty();
    FallbackReason failure    = region.failure;
    std::size_t at            = region.start + calls.trailing;
    while (failure == FallbackReason::TrailingContent) {
        const std::size_t next = next_call(at);
        const std::string_view remark =
            trim_format_whitespace(std::string_view(text).substr(at, next - at));
        out.diagnostics.trailing_content_bytes += static_cast<std::uint32_t>(remark.size());
        if (!out.content.empty() && !remark.empty()) { out.content += '\n'; }
        out.content += remark;
        if (next == std::string::npos) { break; }
        if (std::count(remark.begin(), remark.end(), '`') % 2 != 0) { return false; }
        Calls more;
        failure = parse_next(next, more);
        if (failure != FallbackReason::None && failure != FallbackReason::TrailingContent) {
            return false;
        }
        calls.insert(calls.end(), std::make_move_iterator(more.begin()),
                     std::make_move_iterator(more.end()));
        at = next + more.trailing;
    }
    return true;
}

ParsedToolCallOutput fallback(const std::string& text, ToolCallParseDiagnostics diagnostics = {}) {
    ParsedToolCallOutput out;
    out.content     = text;
    out.diagnostics = diagnostics;
    return out;
}

// The calls of `text` from its first `form` opener on, and the text around them.
ParsedToolCallOutput parse_qwen_calls(const std::string& text, std::size_t max_tool_name_length,
                                      const Contract& contract, QwenCallForm form) {
    const std::string_view open = form == QwenCallForm::Bare ? kFunctionOpen : kToolOpen;
    const std::size_t first     = text.find(open);
    if (first == std::string::npos) { return fallback(text); }

    ParsedToolCallOutput out;
    out.diagnostics.marker_seen = true;

    // An opener after a value that never ends may be that value's text (an example call in a file
    // the model was writing): it is no call to make.
    std::size_t value_begin = std::string::npos;
    const auto parse        = [&](std::size_t start, bool enforce_names, RawCalls& calls) {
        if (start > value_begin) { return FallbackReason::MalformedStructure; }
        calls = {};
        const FallbackReason failure =
            QwenToolRegionParser(std::string_view(text).substr(start), max_tool_name_length,
                                        contract, enforce_names, form)
                .parse(calls);
        if (start == first && calls.unclosed_value != std::string_view::npos) {
            value_begin = first + calls.unclosed_value;
        }
        return failure;
    };
    RawCalls raw_calls;
    const CallRegion region =
        find_call_region(text, first, open, [&](std::size_t start, bool enforce_names) {
            return parse(start, enforce_names, raw_calls);
        });
    const bool complete = take_content_around_calls(
        text, region, raw_calls, out, [&](std::size_t from) { return text.find(open, from); },
        [&](std::size_t start, RawCalls& more) { return parse(start, true, more); });
    if (!complete) {
        out.diagnostics                 = {};
        out.diagnostics.marker_seen     = true;
        out.diagnostics.fallback_reason = region.failure;
        return fallback(text, out.diagnostics);
    }

    out.tool_calls.reserve(raw_calls.size());
    for (const RawToolCall& raw : raw_calls) {
        out.tool_calls.push_back(normalize_raw_tool_call(raw, contract, out.diagnostics));
    }

    out.diagnostics.undeclared_calls      = count_undeclared(contract, out.tool_calls);
    out.diagnostics.structured_call_count = static_cast<std::uint32_t>(out.tool_calls.size());
    out.is_tool_call_response             = true;
    return out;
}

} // namespace

bool valid_tool_name(std::string_view name, std::size_t max_length) noexcept {
    if (name.empty() || name.size() > max_length) { return false; }
    return std::all_of(name.begin(), name.end(), tool_name_byte);
}

bool ToolCallOutputContract::declares(std::string_view name) const noexcept {
    return std::any_of(tools.begin(), tools.end(),
                       [&](const Tool& tool) { return tool.name == name; });
}

std::shared_ptr<const ToolCallOutputContract>
build_tool_call_output_contract(std::span<const std::string> tool_jsons, bool enabled,
                                ToolCallFormat format, bool discarded, bool forced_calls) {
    if (!enabled || format == ToolCallFormat::None) { return {}; }
    auto contract                    = std::make_shared<ToolCallOutputContract>();
    contract->enforce_declared_names = true;
    contract->format                 = format;
    contract->discarded              = discarded;
    contract->forced_calls           = forced_calls;
    contract->tools.reserve(tool_jsons.size());
    for (const std::string& tool_json : tool_jsons) {
        const Json definition = Json::parse(tool_json, nullptr, false);
        if (!definition.is_discarded()) { append_tool_contract(*contract, definition); }
    }
    return contract;
}

ParsedToolCallOutput parse_qwen_tool_call_output(const std::string& text,
                                                 std::size_t max_tool_name_length,
                                                 const ToolCallOutputContract& contract) {
    // A Qwen 3.x model now and then writes its calls as bare <function=NAME>...</function> blocks
    // without the <tool_call> wrapper; vLLM's Qwen parser takes them as calls. Here they count only
    // when every one names a declared tool, so prose quoting the markup stays text. A wrapper that
    // comes after the first block may stand inside one of its values.
    const std::size_t wrapped = text.find(kToolOpen);
    if (contract.enforce_declared_names && text.find(kFunctionOpen) < wrapped) {
        ParsedToolCallOutput out =
            parse_qwen_calls(text, max_tool_name_length, contract, QwenCallForm::Bare);
        if (out.is_tool_call_response && out.diagnostics.undeclared_calls == 0) {
            out.diagnostics.unwrapped_calls = static_cast<std::uint32_t>(out.tool_calls.size());
            return out;
        }
    }
    return wrapped == std::string::npos
               ? fallback(text)
               : parse_qwen_calls(text, max_tool_name_length, contract, QwenCallForm::Wrapped);
}

namespace {

// Whitespace that may end the output after the calls, a few bytes of it. A model that writes "\n"
// after its last call (Nemotron 3) otherwise had that newline taken as the separator and was made
// to open one more call, again and again until max_tokens. Unbounded, it let a model that ranks a
// forbidden token above its stop token after the call (SmolLM3: its answer's text) write newlines
// until max_tokens instead.
constexpr std::string_view kCallsTrailingWhitespace = "[ \\t\\r\\n]{1,4}";

// Whether <parameter=NAME> carries a name the parser reads back: it ends at the first '>' and is
// never empty; a line break is kept out as well.
bool qwen_parameter_name(std::string_view name) {
    return !name.empty() && name.find_first_of(">\n\r") == std::string_view::npos;
}

// A non-strict tool's arguments under a tool-call constraint: its declared parameter names as
// literal keys with any value, in any order, none required (other names still admitted), so the
// call keeps the syntax the parser reads without holding to the schema. Names the syntax cannot
// carry are left to the generic name rule.
nlohmann::ordered_json loose_qwen_parameters(const ToolCallConstraintTool& tool) {
    using Ordered        = nlohmann::ordered_json;
    Ordered properties   = Ordered::object();
    const Ordered schema = Ordered::parse(tool.parameters_json, nullptr, false);
    if (schema.is_object()) {
        const auto declared = schema.find("properties");
        if (declared != schema.end() && declared->is_object()) {
            for (const auto& [name, unused] : declared->items()) {
                if (qwen_parameter_name(name)) { properties[name] = Ordered{{"type", "string"}}; }
            }
        }
    }
    // Every value is the raw text up to </parameter> (a "string" in the XML style): the language of
    // "any value" (that text, a JSON array or a JSON object) minus JSON holding "</parameter>",
    // whose masks cost up to 50 ms at a value's start on a 262k vocabulary, and under 1 ms here.
    return Ordered{{"type", "object"},
                   {"properties", std::move(properties)},
                   {"additionalProperties", Ordered{{"type", "string"}}}};
}

// A strict tool's arguments hold to its schema, so every declared name must be one the syntax
// carries: a grammar forcing another would produce a call the parser reads as malformed.
nlohmann::ordered_json strict_qwen_parameters(const ToolCallConstraintTool& tool) {
    nlohmann::ordered_json schema = nlohmann::ordered_json::parse(tool.parameters_json);
    if (const auto declared = schema.find("properties");
        declared != schema.end() && declared->is_object()) {
        for (const auto& [name, unused] : declared->items()) {
            if (!qwen_parameter_name(name)) {
                throw std::invalid_argument("tool '" + tool.name + "' parameter name '" + name +
                                            "' cannot be written as a Qwen XML parameter");
            }
        }
    }
    return schema;
}

} // namespace

std::string build_tool_call_structural_tag(std::span<const ToolCallConstraintTool> tools,
                                           ToolCallRequirement requirement,
                                           std::string_view named_tool, bool parallel_tool_calls) {
    using Ordered  = nlohmann::ordered_json;
    const auto tag = [](const ToolCallConstraintTool& tool) {
        // Strict arguments hold to the declared schema; non-strict ones keep only the syntax.
        Ordered content{{"type", "json_schema"},
                        {"json_schema", tool.strict ? strict_qwen_parameters(tool)
                                                    : loose_qwen_parameters(tool)},
                        {"style", "qwen_xml"},
                        {"any_order", !tool.strict}};
        return Ordered{{"type", "tag"},
                       {"begin", std::string(kToolOpen) + "\n" + std::string(kFunctionOpen) +
                                     tool.name + ">\n"},
                       {"content", std::move(content)},
                       {"end", "\n" + std::string(kFunctionClose) + "\n" + std::string(kToolClose)}};
    };
    Ordered format;
    if (requirement == ToolCallRequirement::Named) {
        const auto it = std::find_if(tools.begin(), tools.end(), [&](const auto& tool) {
            return tool.name == named_tool;
        });
        if (it == tools.end()) {
            throw std::invalid_argument("named tool '" + std::string(named_tool) +
                                        "' is not among the constrained tools");
        }
        format = tag(*it);
    } else {
        if (tools.empty()) { throw std::invalid_argument("tool-call constraint has no tools"); }
        Ordered tags = Ordered::array();
        for (const ToolCallConstraintTool& tool : tools) { tags.push_back(tag(tool)); }
        Ordered text = Ordered{{"type", "any_text"},
                               {"excludes", Ordered::array({std::string(kToolOpen)})}};
        Ordered calls{{"type", "tags_with_separator"},
                      {"tags", std::move(tags)},
                      {"separator", "\n"},
                      {"at_least_one", requirement == ToolCallRequirement::Required},
                      {"stop_after_first", !parallel_tool_calls}};
        // Whitespace may end the output after the calls (kCallsTrailingWhitespace).
        Ordered tail{{"type", "optional"},
                     {"content", Ordered{{"type", "regex"},
                                         {"pattern", std::string(kCallsTrailingWhitespace)}}}};
        // tool_choice "required": the answer is the call(s), as for a named tool. Text first let
        // a model with nothing to call write until max_tokens, since the text cannot end
        // without a call.
        format =
            requirement == ToolCallRequirement::Required
                ? Ordered{{"type", "sequence"},
                          {"elements", Ordered::array({std::move(calls), std::move(tail)})}}
                : Ordered{{"type", "sequence"},
                          {"elements",
                           Ordered::array({std::move(text), std::move(calls), std::move(tail)})}};
    }
    return Ordered{{"type", "structural_tag"}, {"format", std::move(format)}}.dump();
}

namespace {

using CallStart = ToolCallStart;

// Whether held bytes can still begin a tool-call suffix: whitespace, an optional lead marker and
// whitespace, then the open marker (Complete once the marker is whole).
CallStart match_call_start(std::string_view held, std::string_view lead, std::string_view open) {
    std::size_t at = 0;
    while (at < held.size() && is_format_whitespace(held[at])) { ++at; }
    std::string_view rest = held.substr(at);
    if (!lead.empty()) {
        if (rest.size() < lead.size()) {
            if (lead.starts_with(rest)) { return CallStart::Partial; }
        } else if (rest.starts_with(lead)) {
            rest.remove_prefix(lead.size());
            std::size_t gap = 0;
            while (gap < rest.size() && is_format_whitespace(rest[gap])) { ++gap; }
            rest.remove_prefix(gap);
        }
    }
    if (rest.size() < open.size()) {
        return open.starts_with(rest) ? CallStart::Partial : CallStart::No;
    }
    return rest == open ? CallStart::Complete : CallStart::No;
}

} // namespace

namespace {

// A call header (its parts, format whitespace allowed before each) and the name after it in a
// call the output limit cut off: nullopt when the body leaves the header, an empty name while
// the body ends inside the header.
std::optional<ToolCallSyntax::CutCallName>
cut_name_after_header(std::string_view body, std::span<const std::string_view> header) {
    std::size_t pos = 0;
    for (const std::string_view part : header) {
        while (pos < body.size() && is_format_whitespace(body[pos])) { ++pos; }
        const std::string_view rest = body.substr(pos);
        if (rest.size() < part.size()) {
            if (!part.starts_with(rest)) { return std::nullopt; }
            return ToolCallSyntax::CutCallName{};
        }
        if (!rest.starts_with(part)) { return std::nullopt; }
        pos += part.size();
    }
    const auto name_byte = [](char byte) {
        return std::isalnum(static_cast<unsigned char>(byte)) != 0 || byte == '_' ||
               byte == '.' || byte == ':' || byte == '/' || byte == '-';
    };
    std::size_t end = pos;
    while (end < body.size() && name_byte(body[end])) { ++end; }
    return ToolCallSyntax::CutCallName{.name     = body.substr(pos, end - pos),
                                       .complete = end < body.size()};
}

std::optional<ToolCallSyntax::CutCallName>
cut_name_after_header(std::string_view body, std::initializer_list<std::string_view> header) {
    return cut_name_after_header(body,
                                 std::span<const std::string_view>(header.begin(), header.size()));
}

} // namespace

ToolCallStart ToolCallSyntax::match_start(std::string_view held, const Contract&) const {
    return match_call_start(held, lead(), open());
}

namespace {

std::optional<std::size_t> json_value_end(std::string_view text, std::size_t pos);

// The end of any JSON value starting at `pos` (an object or an array to its closing bracket, a
// string to its closing quote, a number or a literal to the byte after it): nullopt while it is
// still being written.
std::optional<std::size_t> any_json_value_end(std::string_view text, std::size_t pos) {
    if (pos >= text.size()) { return std::nullopt; }
    if (text[pos] == '{' || text[pos] == '[') { return json_value_end(text, pos); }
    if (text[pos] == '"') {
        for (std::size_t at = pos + 1; at < text.size(); ++at) {
            if (text[at] == '\\') {
                ++at;
            } else if (text[at] == '"') {
                return at + 1;
            }
        }
        return std::nullopt;
    }
    std::size_t at = pos;
    while (at < text.size() && text[at] != ',' && text[at] != '}' && text[at] != ']' &&
           !is_format_whitespace(text[at])) {
        ++at;
    }
    if (at == text.size()) { return std::nullopt; }
    return at;
}

// A bare JSON call's bytes with the keys a call object may carry before its name ("id", "type",
// is_bare_call_object) taken out: {"id": "c", "type": "function", "name": ... reads as
// {"name": ... for the header. nullopt while such a key's value or the comma after it is still
// being written (the bytes may yet become a call); the bytes unchanged when they hold no such key
// or are no JSON header.
std::optional<std::string> without_leading_call_keys(std::string_view held,
                                                     std::span<const std::string_view> header) {
    if (header.empty() || header.front() != "{") { return std::string(held); }
    // An id and a type, each short, and the whitespace around them: bytes past that hold no call
    // header (the hold stays bounded however the bytes go on).
    constexpr std::size_t kLongestLeadingKeys = 768;
    if (held.size() > kLongestLeadingKeys) { return std::string(held); }
    std::size_t pos = 0;
    skip_format_whitespace(held, pos);
    if (pos == held.size() || held[pos] != '{') { return std::string(held); }
    const std::size_t open = pos++;
    bool skipped           = false;
    int keys               = 0;
    for (;;) {
        std::size_t key = pos;
        skip_format_whitespace(held, key);
        const std::string_view rest = held.substr(key);
        std::string_view name;
        for (const std::string_view candidate :
             {std::string_view("\"id\""), std::string_view("\"type\"")}) {
            if (rest.starts_with(candidate)) { name = candidate; }
            // Still being written ("i of "id"): it may yet be such a key.
            if (rest.size() >= 2 && rest.size() < candidate.size() && candidate.starts_with(rest)) {
                return std::nullopt;
            }
        }
        // Each of the two keys once: a third leading key is no call's header.
        if (name.empty() || ++keys > 2) { break; }
        std::size_t at = key + name.size();
        skip_format_whitespace(held, at);
        if (at == held.size()) { return std::nullopt; }
        if (held[at] != ':') { break; }
        ++at;
        skip_format_whitespace(held, at);
        if (at == held.size()) { return std::nullopt; }
        // A call's id or type is short: a longer value is no call's, and the bytes go on (the
        // hold, and the rescan of the value on every byte, stay bounded).
        constexpr std::size_t kLongestCallKeyValue = 256;
        const std::optional<std::size_t> end       = any_json_value_end(held, at);
        if (!end) {
            return held.size() - at > kLongestCallKeyValue ? std::optional(std::string(held))
                                                           : std::nullopt;
        }
        std::size_t comma = *end;
        skip_format_whitespace(held, comma);
        if (comma == held.size()) { return std::nullopt; }
        if (held[comma] != ',') { break; }
        pos     = comma + 1;
        skipped = true;
    }
    if (!skipped) { return std::string(held); }
    return std::string(held.substr(0, open + 1)) + std::string(held.substr(pos));
}

// Whether held bytes begin a bare call (the syntax's call header, then a declared tool's name):
// Complete once the name is whole (a byte after it written), Partial while the bytes can still
// become that.
CallStart bare_call_start(std::string_view raw, std::span<const std::string_view> header,
                          const ToolCallOutputContract& contract) {
    const std::optional<std::string> keyed = without_leading_call_keys(raw, header);
    if (!keyed) { return CallStart::Partial; }
    const std::string_view held = *keyed;
    const auto cut              = cut_name_after_header(held, header);
    if (!cut) { return CallStart::No; }
    if (cut->name.empty()) { return cut->complete ? CallStart::No : CallStart::Partial; }
    if (cut->complete) {
        return contract.declares(cut->name) ? CallStart::Complete : CallStart::No;
    }
    return std::any_of(contract.tools.begin(), contract.tools.end(),
                       [&](const ToolCallOutputContract::Tool& tool) {
                           return std::string_view(tool.name).starts_with(cut->name);
                       })
               ? CallStart::Partial
               : CallStart::No;
}

} // namespace

ToolCallOutputDecoder::ToolCallOutputDecoder(std::shared_ptr<const ToolCallOutputContract> contract,
                                             std::size_t max_tool_name_length)
    : contract_(std::move(contract)),
      syntax_(contract_ ? &tool_call_syntax(contract_->format) : nullptr),
      max_tool_name_length_(max_tool_name_length) {}

namespace {

// The keys of the object's top level, those whose value has begun included, in an object that may
// be cut off anywhere.
std::vector<std::string> top_level_keys(std::string_view object,
                                        std::optional<std::string>* partial = nullptr) {
    std::vector<std::string> keys;
    std::size_t depth = 0;
    char previous     = 0; // the last byte outside strings that is not whitespace
    for (std::size_t at = 0; at < object.size(); ++at) {
        const char byte = object[at];
        if (byte == '"') {
            std::string text;
            bool closed = false;
            for (++at; at < object.size(); ++at) {
                if (object[at] == '"') {
                    closed = true;
                    break;
                }
                if (object[at] == '\\' && at + 1 < object.size()) { ++at; }
                text.push_back(object[at]);
            }
            // A string is a key only at the object's top level, after its { or a comma; one after
            // a colon is a value.
            const bool key_position = depth == 1 && (previous == '{' || previous == ',');
            std::size_t after       = at + 1;
            while (after < object.size() && is_format_whitespace(object[after])) { ++after; }
            if (key_position && closed && after < object.size() && object[after] == ':') {
                keys.push_back(std::move(text));
            } else if (key_position && after >= object.size() && partial != nullptr) {
                // The cut-off object ends in this key, its colon not yet written.
                *partial = std::move(text);
            }
            previous = '"';
        } else if (is_format_whitespace(byte)) {
            continue;
        } else {
            if (byte == '{' || byte == '[') {
                ++depth;
            } else if ((byte == '}' || byte == ']') && depth != 0) {
                --depth;
            }
            previous = byte;
        }
    }
    return keys;
}

// A JSON object that is a call: name, exactly one of arguments and parameters, and at most an id
// and a type. A tool definition (description, parameters), a router's {"name", "reason"} or a
// lookup's {"name", "result"} is some other object, text.
struct CallKeys {
    bool name  = false;
    int args   = 0;
    bool other = false; // a key no call has: the object is not one
};

CallKeys call_keys(const std::vector<std::string>& keys) {
    CallKeys seen;
    for (const std::string& key : keys) {
        if (key == "name") {
            seen.name = true;
        } else if (key == "arguments" || key == "parameters") {
            ++seen.args;
        } else if (key != "id" && key != "type") {
            seen.other = true;
        }
    }
    return seen;
}

bool is_bare_call_object(std::string_view object) {
    const CallKeys keys = call_keys(top_level_keys(object));
    return !keys.other && keys.name && keys.args == 1;
}

// A cut-off object that had begun its arguments (the key itself may be cut: "argu", or right after
// its opening quote) and whose keys so far are a call's: one with another key, or with both
// argument keys, is text like the complete object.
bool is_cut_bare_call_object(std::string_view object) {
    std::optional<std::string> partial;
    const CallKeys keys = call_keys(top_level_keys(object, &partial));
    const auto begins = [&](std::string_view key) { return partial && key.starts_with(*partial); };
    const bool other  = partial && !begins("name") && !begins("arguments") &&
                       !begins("parameters") && !begins("id") && !begins("type");
    const bool cut_args = begins("arguments") || begins("parameters");
    return !keys.other && !other && keys.args <= 1 && (keys.args == 1 || cut_args);
}

// The end of Gemma 4's bare call, call:NAME{...}: the brace that closes its argument object,
// strings wrapped in <|"|> held opaque.
std::optional<std::size_t> bare_call_end(std::string_view body) {
    constexpr std::string_view kQuote = "<|\"|>";
    std::size_t depth                 = 0;
    bool in_string                    = false;
    for (std::size_t at = 0; at < body.size(); ++at) {
        if (body.compare(at, kQuote.size(), kQuote) == 0) {
            in_string = !in_string;
            at += kQuote.size() - 1;
        } else if (!in_string && body[at] == '{') {
            ++depth;
        } else if (!in_string && body[at] == '}' && depth != 0 && --depth == 0) {
            return at + 1;
        }
    }
    return std::nullopt;
}

} // namespace

std::string ToolCallOutputDecoder::feed(std::string_view text) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    if (text.empty()) { return {}; }
    if (!contract_) { return std::string(text); }
    if (saw_tool_marker_) {
        tool_region_.append(text);
        return bare_region_ ? settle_bare() : std::string();
    }

    // The held bytes against the syntax's call start, and where the syntax has bare JSON calls
    // and they are being dropped, against a bare call too (bare_call_start).
    bool bare        = false;
    const auto match = [&](std::string_view held) {
        bare              = false;
        CallStart matched = syntax_->match_start(held, *contract_);
        if (matched == CallStart::No && contract_->discarded && !emitted_text_ &&
            !syntax_->bare_call_header().empty()) {
            matched = bare_call_start(held, syntax_->bare_call_header(), *contract_);
            bare    = matched != CallStart::No;
        }
        return matched;
    };
    std::string visible;
    for (std::size_t index = 0; index < text.size(); ++index) {
        held_.push_back(text[index]);
        CallStart start = match(held_);
        // Publish the held bytes that can no longer begin the suffix, oldest first.
        while (start == CallStart::No) {
            visible.push_back(held_.front());
            held_.erase(0, 1);
            start = held_.empty() ? CallStart::Partial : match(held_);
        }
        if (!emitted_text_) {
            emitted_text_ = std::any_of(visible.begin(), visible.end(), [](char byte) {
                return std::isspace(static_cast<unsigned char>(byte)) == 0;
            });
        }
        if (start == CallStart::Complete) {
            // A bare call is read as the call the syntax's opener would have opened.
            bare_region_ = bare;
            tool_region_ = bare ? std::string(syntax_->open()) + held_ : std::move(held_);
            held_.clear();
            tool_region_.append(text.substr(index + 1));
            saw_tool_marker_ = true;
            if (bare_region_) { visible += settle_bare(); }
            break;
        }
    }
    return visible;
}

bool WrittenToolCall::read_header(std::string_view region, const Contract& contract) {
    std::size_t pos = 0;
    // The tag at pos; nothing when it may still come.
    const auto consume = [&](std::string_view tag) -> std::optional<bool> {
        skip_format_whitespace(region, pos);
        const std::string_view rest = region.substr(pos);
        if (rest.size() < tag.size() && tag.starts_with(rest)) { return std::nullopt; }
        if (!rest.starts_with(tag)) { return false; }
        pos += tag.size();
        return true;
    };
    if (!consume(kToolOpen)) { return false; }
    const std::optional<bool> function = consume(kFunctionOpen);
    if (!function) { return false; }
    const std::size_t end = *function ? region.find('>', pos) : pos;
    if (end == std::string_view::npos) { return false; }
    tool_ = *function ? find_tool_contract(contract,
                                           trim_format_whitespace(region.substr(pos, end - pos)))
                      : nullptr;
    // Without its types the call is read whole.
    at_    = tool_ != nullptr && tool_->unambiguous ? At::Parameter : At::End;
    tags_  = &kQwenTags;
    pos_   = end + 1;
    ready_ = "{";
    return true;
}

bool WrittenToolCall::read_parameter(std::string_view region) {
    std::size_t pos = pos_;
    skip_format_whitespace(region, pos);
    const std::string_view rest = region.substr(pos);
    const std::string_view open = tags_->param_open;
    if (rest.size() < open.size() && open.starts_with(rest)) { return false; }
    at_ = At::End;
    if (!rest.starts_with(open)) { return true; }
    const std::size_t end = region.find(tags_->name_end, pos + open.size());
    if (end == std::string_view::npos) {
        at_ = At::Parameter;
        return false;
    }
    pos += open.size();
    std::string_view name = region.substr(pos, end - pos);
    if (tags_->framing == ValueFraming::NewlineFramed) {
        name = trim_format_whitespace(name);
        if (name.empty()) { return true; }
    }
    // Of a parameter written twice the last value counts.
    if (std::find(names_.begin(), names_.end(), name) != names_.end()) { return true; }
    names_.emplace_back(name);
    type_  = find_parameter_contract(*tool_, name);
    at_    = At::Value;
    pos_   = end + tags_->name_end.size();
    scan_  = pos_;
    given_ = 0;
    open_  = false;
    return true;
}

bool WrittenToolCall::read_value(std::string_view region) {
    for (;; ++scan_) {
        scan_                        = std::min(region.find('<', scan_), region.size());
        const std::string_view rest  = region.substr(scan_);
        const std::string_view value = region.substr(pos_, scan_ - pos_);
        const auto tag =
            std::find_if(tags_->ends.begin(), tags_->ends.end(), [&](std::string_view tag) {
                return rest.starts_with(tag) || tag.starts_with(rest);
            });
        if (tag == tags_->ends.end()) { continue; }
        write_value(value, false);
        if (rest.size() < tag->size()) { return false; }
        std::size_t next = scan_ + tag->size();
        skip_format_whitespace(region, next);
        const std::string_view after = region.substr(next);
        const bool closes            = *tag == tags_->param_close;
        if (closes && after.size() < tags_->param_open.size() &&
            tags_->param_open.starts_with(after)) {
            return false;
        }
        if (closes && after.starts_with(tags_->param_open)) {
            write_value(value, true);
            at_  = At::Parameter;
            pos_ = next;
        } else {
            at_ = At::End;
        }
        return true;
    }
}

void WrittenToolCall::write_name() {
    if (any_) { ready_.push_back(','); }
    any_ = true;
    ready_ += encode_json_string(names_.back());
    ready_.push_back(':');
}

// The value as normalize_raw_tool_call writes it: one that may be a string piece by piece, any
// other once it is closed.
void WrittenToolCall::write_value(std::string_view value, bool closed) {
    const bool declared = type_ != nullptr && type_->policy == NormalizationPolicy::DeclaredTypes;
    if (!declared || !admits_type(type_->types, SchemaType::String)) {
        if (!closed) { return; }
        const NormalizedParameter normalized = normalize_parameter(value, type_, tags_->framing);
        if (normalized.disposition == ParameterNormalization::Omitted) { return; }
        write_name();
        ready_ += normalized.json_value;
        return;
    }
    // A line break at the value's end so far may be the one that frames it.
    std::string_view text = value;
    const bool framed     = tags_->framing == ValueFraming::NewlineFramed;
    if (framed && closed) {
        text = remove_parameter_framing_newlines(value);
    } else if (framed) {
        text.remove_prefix(text.starts_with("\r\n") ? 2U : text.starts_with('\n') ? 1U : 0U);
        if (text.ends_with('\n')) { text.remove_suffix(1); }
        if (text.ends_with('\r')) { text.remove_suffix(1); }
    }
    if (!closed && !open_ &&
        (text.empty() || (admits_type(type_->types, SchemaType::Null) &&
                          std::string_view("null").starts_with(trim_format_whitespace(text))))) {
        return;
    }
    if (!open_) {
        write_name();
        if (closed && is_declared_null(text, type_->types)) {
            ready_ += "null";
            return;
        }
        ready_.push_back('"');
        open_ = true;
    }
    const std::string piece = encode_json_string(text.substr(given_));
    ready_.append(piece, 1, piece.size() - 2U);
    given_ = text.size();
    if (closed) { ready_.push_back('"'); }
}

// The call of a syntax whose head its own reader finds.
bool WrittenToolCall::read_head(std::string_view region, const Contract& contract,
                                const ToolCallSyntax& syntax) {
    const std::optional<ToolCallSyntax::WrittenHead> head = syntax.written_head(region);
    if (!head) { return false; }
    tool_ = find_tool_contract(contract, head->name);
    if (head->tags != nullptr) {
        // Without its types the call is read whole.
        at_    = tool_ != nullptr && tool_->unambiguous ? At::Parameter : At::End;
        tags_  = head->tags;
        pos_   = head->arguments;
        ready_ = "{";
        return true;
    }
    at_ = tool_ != nullptr ? At::Object : At::End;
    if (tool_ != nullptr) { object_.begin(head->arguments, head->gemma4); }
    return true;
}

std::optional<ToolCallDelta> WrittenToolCall::advance(std::string_view region,
                                                      const Contract& contract,
                                                      const ToolCallSyntax& syntax) {
    for (bool more = true; more && at_ != At::End;) {
        switch (at_) {
        case At::Header:
            more = contract.format == ToolCallFormat::QwenXml ? read_header(region, contract)
                                                              : read_head(region, contract, syntax);
            break;
        case At::Parameter:
            more = read_parameter(region);
            break;
        case At::Value:
            more = read_value(region);
            break;
        case At::Object:
            object_.advance(region, ready_);
            any_ = any_ || ready_.size() > 1; // more than the object's '{'
            more = false;
            break;
        case At::End:
            break;
        }
    }
    // A short call comes whole a moment later, and prose that quotes one is short.
    constexpr std::size_t kLongCallBytes = 512;
    if (!any_ || ready_.empty() || region.size() < kLongCallBytes) { return std::nullopt; }
    ToolCallDelta delta{.arguments = std::exchange(ready_, {})};
    if (!named_) { delta.name = tool_->name; }
    named_ = true;
    return delta;
}

std::optional<ToolCallDelta> ToolCallOutputDecoder::take_written() {
    if (!saw_tool_marker_ || bare_region_ || contract_->discarded) { return std::nullopt; }
    return written_.advance(tool_region_, *contract_, *syntax_);
}

// A bare call region is closed where its object ends: a complete call object becomes the call, the
// text after it is streamed as usual (a second bare call stays text); an object that is no call
// is text. While the object is open, nothing is published.
std::string ToolCallOutputDecoder::settle_bare() {
    const std::string_view body = std::string_view(tool_region_).substr(syntax_->open().size());
    const bool json             = syntax_->bare_call_header().front() == "{";
    if (!json) {
        // Gemma 4 writes the arguments right after the name: anything else there ("call:x is a
        // function") was prose.
        const auto cut = cut_name_after_header(body, syntax_->bare_call_header());
        if (cut && cut->complete) {
            const std::size_t name_end =
                static_cast<std::size_t>(cut->name.data() - body.data()) + cut->name.size();
            if (body[name_end] != '{') {
                std::string text(body);
                saw_tool_marker_ = false;
                bare_region_     = false;
                emitted_text_    = true;
                tool_region_.clear();
                return text;
            }
        }
    }
    std::size_t start = 0;
    skip_format_whitespace(body, start);
    const std::optional<std::size_t> end = json ? json_value_end(body, start) : bare_call_end(body);
    if (!end) { return {}; }
    const std::string object(body.substr(0, *end));
    std::string rest(body.substr(*end));
    std::string visible;
    if (!json || is_bare_call_object(object)) {
        ParsedToolCallOutput one = syntax_->parse(std::string(syntax_->open()) + object +
                                                      (json ? "" : std::string(syntax_->close())),
                                                  max_tool_name_length_, *contract_);
        if (one.is_tool_call_response) {
            for (GeneratedToolCall& call : one.tool_calls) {
                bare_calls_.push_back(std::move(call));
            }
        } else {
            ++bare_dropped_;
        }
    } else {
        visible = object;
    }
    saw_tool_marker_ = false;
    bare_region_     = false;
    emitted_text_    = true;
    tool_region_.clear();
    if (!rest.empty()) { visible += feed(rest); }
    return visible;
}

namespace {

// Whether `text` (a stop's bytes past the markup it swallowed) begins a call: it starts with the
// syntax's call start, or is all a prefix of one. The held-bytes matcher answers for exactly the
// bytes it is given, so it is asked for each prefix.
bool begins_call(const ToolCallSyntax& syntax, const Contract& contract, std::string_view text) {
    for (std::size_t n = 1; n <= text.size(); ++n) {
        const CallStart start = syntax.match_start(text.substr(0, n), contract);
        if (start == CallStart::Complete) { return true; }
        if (start == CallStart::No) { return false; }
    }
    return !text.empty();
}

// Whether a stop string that ended a call region swallowed (the start of) `closer`: its text, past
// leading whitespace, shares at least three bytes ("</f") with the closer's start. A shorter or
// different stop ("<parameter", "\n<") also matches between a call's parts, where closing would
// publish a call with parameters missing.
bool stop_swallows(std::string_view stop, std::string_view closer) {
    while (!stop.empty() && is_format_whitespace(stop.front())) { stop.remove_prefix(1); }
    const std::size_t shared = std::min(stop.size(), closer.size());
    return shared >= 3 && stop.substr(0, shared) == closer.substr(0, shared);
}

} // namespace

ToolCallSyntax::LastCall ToolCallOutputDecoder::stopped_last_call() const {
    ToolCallSyntax::LastCall last = syntax_->last_call(tool_region_);
    const std::string_view open   = syntax_->open();
    // Whether the region before `at` is complete calls only (or nothing): a stop's region is calls
    // only, so a call starts exactly there.
    const auto calls_before = [&](std::size_t at) {
        const std::string before = rtrim_format_whitespace(tool_region_.substr(0, at));
        if (std::all_of(before.begin(), before.end(),
                        [](char byte) { return is_format_whitespace(byte); })) {
            return true;
        }
        const ParsedToolCallOutput parsed =
            syntax_->parse(before, max_tool_name_length_, *contract_);
        return parsed.is_tool_call_response && !parsed.tool_calls.empty() && parsed.content.empty();
    };
    while (!open.empty() && last.start != std::string::npos && last.start > 0 &&
           !calls_before(last.start)) {
        const std::size_t earlier = tool_region_.rfind(open, last.start - 1);
        if (earlier == std::string::npos) { break; }
        last = syntax_->last_call(std::string_view(tool_region_).substr(0, earlier + open.size()));
    }
    return last;
}

ToolCallOutputDecoder::Terminal
ToolCallOutputDecoder::finish(bool cut_off, std::optional<std::string_view> stop_text) {
    if (finished_) { throw std::logic_error("tool-call output decoder is already finished"); }
    finished_ = true;
    if (!contract_) { return {}; }
    Terminal terminal = finish_region(cut_off, stop_text);
    terminal.tool_calls.insert(terminal.tool_calls.begin(),
                               std::make_move_iterator(bare_calls_.begin()),
                               std::make_move_iterator(bare_calls_.end()));
    terminal.diagnostics.cut_calls_dropped += bare_dropped_;
    if (!bare_calls_.empty()) {
        terminal.diagnostics.structured_call_count =
            static_cast<std::uint32_t>(terminal.tool_calls.size());
    }
    return terminal;
}

// The terminal stages of a region, tried in order (finish_region); each answers for the output it
// recognizes and leaves the rest to the next.

ToolCallOutputDecoder::Terminal
ToolCallOutputDecoder::finish_region(bool cut_off, std::optional<std::string_view> stop_text) {
    if (auto terminal = finish_bare_region()) { return std::move(*terminal); }
    if (auto terminal = finish_bare_name_cut()) { return std::move(*terminal); }
    RegionParse region{
        .parsed = tool_call_syntax(contract_->format)
                      .parse(tool_region_, max_tool_name_length_, *contract_),
        .last_open = syntax_->last_call(tool_region_),
        .stop_text = stop_text,
        .cut_off   = cut_off,
    };
    if (auto terminal = finish_parsed_calls(region)) { return std::move(*terminal); }
    if (auto terminal = finish_ended_call(region)) { return std::move(*terminal); }
    if (auto terminal = finish_stop_swallowed_close(region)) { return std::move(*terminal); }
    if (auto terminal = finish_cut_last_call(region)) { return std::move(*terminal); }
    if (auto terminal = finish_forced_stop(region)) { return std::move(*terminal); }
    // Nothing recognized a call: what is held and the region are text.
    std::string tail = std::move(held_);
    held_.clear();
    tail += tool_region_;
    tool_region_.clear();
    return Terminal{
        .content = std::move(tail), .tool_calls = {}, .diagnostics = region.parsed.diagnostics};
}

ToolCallOutputDecoder::Terminal ToolCallOutputDecoder::take_calls(ParsedToolCallOutput parsed) {
    held_.clear();
    tool_region_.clear();
    // Text after the calls is a paragraph of its own behind the text published before them.
    if (emitted_text_ && parsed.content_follows_calls && !parsed.content.empty()) {
        parsed.content.insert(0, 1, '\n');
    }
    return Terminal{.content     = std::move(parsed.content),
                    .tool_calls  = std::move(parsed.tool_calls),
                    .diagnostics = parsed.diagnostics};
}

ToolCallOutputDecoder::Terminal
ToolCallOutputDecoder::drop_cut_call(ToolCallParseDiagnostics diagnostics) {
    held_.clear();
    tool_region_.clear();
    diagnostics.fallback_reason   = ToolCallParseFallbackReason::None;
    diagnostics.cut_calls_dropped = 1;
    return Terminal{.content = {}, .tool_calls = {}, .diagnostics = diagnostics};
}

// A stop that, past the closing markup it swallowed (`swallowed`, in order), began another call
// ("</tool_call>\n<tool_call>"): the model was writing one more call when the stop matched. The
// calls closed before it are kept, and that one is counted as cut, so the turn does not read as a
// complete call set.
std::uint32_t
ToolCallOutputDecoder::next_call_cut(std::optional<std::string_view> stop_text,
                                     std::initializer_list<std::string_view> swallowed) const {
    if (!stop_text) { return 0; }
    std::string_view rest = *stop_text;
    const auto skip_space = [&] {
        while (!rest.empty() && is_format_whitespace(rest.front())) { rest.remove_prefix(1); }
    };
    std::string_view unreached; // the first closer the stop did not swallow
    for (const std::string_view closer : swallowed) {
        skip_space();
        if (unreached.empty() && stop_swallows(rest, closer)) {
            rest.remove_prefix(std::min(rest.size(), closer.size()));
        } else if (unreached.empty()) {
            unreached = closer;
        }
    }
    skip_space();
    // What is left may still be the start of that closer ("<" of </tool_call> after </function>):
    // no call begun.
    if (!rest.empty() && !unreached.empty() && unreached.starts_with(rest)) { return 0; }
    return begins_call(*syntax_, *contract_, rest) ? 1 : 0;
}

// A bare call's region (tool_choice none) whose object never closed: the output ended or the
// limit cut it off. A JSON object that had begun its arguments, or a Gemma 4 call, was a call and
// is dropped; anything else is text.
std::optional<ToolCallOutputDecoder::Terminal> ToolCallOutputDecoder::finish_bare_region() {
    if (!bare_region_ || !saw_tool_marker_) { return std::nullopt; }
    std::string body = tool_region_.substr(syntax_->open().size());
    tool_region_.clear();
    held_.clear();
    const bool json = syntax_->bare_call_header().front() == "{";
    const bool call = !json || is_cut_bare_call_object(body);
    ToolCallParseDiagnostics diagnostics;
    if (call) {
        diagnostics.cut_calls_dropped = 1;
        return Terminal{.content = {}, .tool_calls = {}, .diagnostics = diagnostics};
    }
    return Terminal{.content = std::move(body), .tool_calls = {}, .diagnostics = diagnostics};
}

// The output ended inside a bare call before the end of its tool's name (the limit, a stop
// string, the end of the turn): its markup is not the answer (the held bytes would otherwise be
// published).
std::optional<ToolCallOutputDecoder::Terminal> ToolCallOutputDecoder::finish_bare_name_cut() {
    if (saw_tool_marker_ || !contract_->discarded || emitted_text_ ||
        syntax_->bare_call_header().empty()) {
        return std::nullopt;
    }
    const std::optional<std::string> keyed =
        without_leading_call_keys(held_, syntax_->bare_call_header());
    const auto cut =
        keyed ? cut_name_after_header(*keyed, syntax_->bare_call_header()) : std::nullopt;
    if (!cut || cut->name.empty() || cut->complete) { return std::nullopt; }
    held_.clear();
    ToolCallParseDiagnostics diagnostics;
    diagnostics.cut_calls_dropped = 1;
    return Terminal{.content = {}, .tool_calls = {}, .diagnostics = diagnostics};
}

// The region parses as calls. A caller's stop string that ended the last call before its close
// marker is the exception: a parser that closes a complete body at the end of the output (Hermes,
// Gemma) is taken at its word only where the stop swallowed that marker; a shorter stop ("\n<",
// "<t") also matches between a call's parts. A stop text comes only with a forced call, whose
// grammar writes nothing but calls: the last call is closed exactly when the region ends with its
// marker (a marker quoted inside its arguments is no close).
std::optional<ToolCallOutputDecoder::Terminal>
ToolCallOutputDecoder::finish_parsed_calls(RegionParse& region) {
    const ToolCallSyntax::LastCall& last = region.last_open;
    const bool ends_closed      = rtrim_format_whitespace(tool_region_).ends_with(last.close);
    const bool stopped_unclosed = region.stop_text && last.start != std::string::npos &&
                                  !last.close.empty() && !ends_closed &&
                                  !stop_swallows(*region.stop_text, last.close);
    if (!saw_tool_marker_ || !region.parsed.is_tool_call_response || stopped_unclosed) {
        return std::nullopt;
    }
    // The region closed its last call already: nothing for the stop to swallow.
    const bool closed = last.close.empty() || ends_closed;
    region.parsed.diagnostics.cut_calls_dropped +=
        closed ? next_call_cut(region.stop_text, {})
               : next_call_cut(region.stop_text, {last.close});
    // The prose before a recovered later marker, and text after complete calls.
    return take_calls(std::move(region.parsed));
}

// The stop token ended the turn before the last call's closing tags, where the call is complete all
// the same (ToolCallSyntax::ended_region; vLLM closes such a call at the end of the stream too).
// One the output limit cut off is not closed, since more of its parameters may have followed. A
// stop string can end the call the same way when it matches in the closing markup alone.
std::optional<ToolCallOutputDecoder::Terminal>
ToolCallOutputDecoder::finish_ended_call(RegionParse& region) {
    const bool stop_closes = region.stop_text && stop_swallows(*region.stop_text, kFunctionClose);
    if (region.cut_off && !stop_closes) { return std::nullopt; }
    // A call without arguments may be all header, still held as the start of a region.
    const std::optional<std::string> ended =
        syntax_->ended_region(saw_tool_marker_ ? tool_region_ : held_);
    if (!ended) { return std::nullopt; }
    ParsedToolCallOutput completed = syntax_->parse(*ended, max_tool_name_length_, *contract_);
    if (!completed.is_tool_call_response || completed.tool_calls.empty()) { return std::nullopt; }
    completed.diagnostics.closed_calls = std::max(completed.diagnostics.closed_calls, 1U);
    completed.diagnostics.cut_calls_dropped +=
        next_call_cut(region.stop_text, {kFunctionClose, kToolClose});
    return take_calls(std::move(completed));
}

// A forced call's stop string that swallowed only the markup closing a call whose body is
// complete: the call is closed and kept (Qwen's </tool_call> after its </function>, every other
// syntax's own close marker).
std::optional<ToolCallOutputDecoder::Terminal>
ToolCallOutputDecoder::finish_stop_swallowed_close(RegionParse& region) {
    if (!region.stop_text || !saw_tool_marker_) { return std::nullopt; }
    std::string closed = rtrim_format_whitespace(tool_region_);
    bool closes        = false;
    if (contract_->format == ToolCallFormat::QwenXml) {
        if (closed.ends_with(kFunctionClose) && stop_swallows(*region.stop_text, kToolClose) &&
            closed.find(kToolOpen) != std::string::npos) {
            closed.append("\n").append(kToolClose);
            closes = true;
        }
    } else if (!syntax_->close().empty() && stop_swallows(*region.stop_text, syntax_->close()) &&
               !closed.ends_with(syntax_->close())) {
        closed.append(syntax_->close());
        closes = true;
    }
    if (!closes) { return std::nullopt; }
    ParsedToolCallOutput completed = syntax_->parse(closed, max_tool_name_length_, *contract_);
    if (!completed.is_tool_call_response || completed.tool_calls.empty()) { return std::nullopt; }
    completed.diagnostics.closed_calls = 1;
    // Past the closer it swallowed, the stop may have begun the next call.
    completed.diagnostics.cut_calls_dropped += next_call_cut(
        region.stop_text,
        {contract_->format == ToolCallFormat::QwenXml ? kToolClose : syntax_->close()});
    return take_calls(std::move(completed));
}

// The output limit cut the last call off (its open marker has no close marker after it): the calls
// before that marker were complete and are the turn's calls (as an all-or-nothing parse, every one
// of them was lost as text). The unfinished call cannot run; its markup is dropped and counted. A
// region that fails for any other reason (a malformed call, a call after prose that follows
// complete calls), or does not parse up to that marker, stays text.
std::optional<ToolCallOutputDecoder::Terminal>
ToolCallOutputDecoder::finish_cut_last_call(RegionParse& region) {
    const std::string_view close = syntax_->close();
    if (!region.cut_off || !saw_tool_marker_ || close.empty()) { return std::nullopt; }
    const ToolCallSyntax::LastCall last_call =
        region.stop_text ? stopped_last_call() : syntax_->last_call(tool_region_);
    const std::size_t last = last_call.start;
    // Whether the last call has no close marker: after a forced call's stop the region is calls
    // only, so it is closed exactly when it ends with the marker (one quoted in its arguments is
    // none); otherwise no marker follows its open one.
    const bool last_open_unclosed =
        last != std::string::npos &&
        (region.stop_text ? !rtrim_format_whitespace(tool_region_).ends_with(last_call.close)
                          : tool_region_.find(last_call.close, last) == std::string::npos);
    if (!last_open_unclosed) { return std::nullopt; }
    // The only call of the region was cut off (nothing but format whitespace before its open
    // marker): no call is complete, and its markup is not the answer either (a forced call must
    // not reach the client as text). The answer is empty, with the finish reason length. Only a
    // call that began is dropped: after the marker, the body writes the syntax's call header and,
    // at its name position, a declared tool's name or (cut there) a prefix of one. Prose that
    // quotes the marker ("the `<tool_call>` tag") opens a region too, and stays text. A region
    // without the open marker is a bare call (Qwen's <function=NAME> block, which opens a region
    // on its own): its body is the whole region.
    const auto began_call = [&]() {
        if (last_call.body == std::string::npos) { return false; }
        const std::string_view body = std::string_view(tool_region_).substr(last_call.body);
        const auto cut              = syntax_->cut_call_name(body);
        if (!cut) { return false; }
        if (cut->name.empty()) { return !cut->complete; }
        return std::any_of(contract_->tools.begin(), contract_->tools.end(),
                           [&](const ToolCallOutputContract::Tool& tool) {
                               const std::string_view name = tool.name;
                               return cut->complete ? name == cut->name
                                                    : name.starts_with(cut->name);
                           });
    };
    if (std::all_of(tool_region_.begin(), tool_region_.begin() + static_cast<std::ptrdiff_t>(last),
                    [](char byte) { return is_format_whitespace(byte); }) &&
        began_call()) {
        return drop_cut_call(region.parsed.diagnostics);
    }
    if (last == 0) { return std::nullopt; }
    ParsedToolCallOutput complete =
        syntax_->parse(tool_region_.substr(0, last), max_tool_name_length_, *contract_);
    if (!complete.is_tool_call_response || complete.tool_calls.empty()) { return std::nullopt; }
    complete.diagnostics.cut_calls_dropped = 1;
    return take_calls(std::move(complete));
}

// What is left of a forced call's stop is not the answer. A region that is no complete call (a
// syntax without a close marker, or a region the cut above could not place) is dropped and
// counted, never returned as text. So is a stop that matched inside the call's open marker
// ("_call>" in "<tool_call>"): what is held is the start of that marker (feed holds text only while
// it may begin a call), the start of a call, never the answer. A stop that was the whole opener at
// the output's start ("<tool_call>" itself) leaves nothing held, and cut a call all the same (a
// forced call's grammar writes nothing but calls, so no answer text came before it).
std::optional<ToolCallOutputDecoder::Terminal>
ToolCallOutputDecoder::finish_forced_stop(RegionParse& region) {
    if (!region.stop_text) { return std::nullopt; }
    if (saw_tool_marker_) { return drop_cut_call(region.parsed.diagnostics); }
    std::string_view stop = *region.stop_text;
    while (!stop.empty() && is_format_whitespace(stop.front())) { stop.remove_prefix(1); }
    if (held_.empty() && !begins_call(*syntax_, *contract_, stop)) { return std::nullopt; }
    return drop_cut_call(region.parsed.diagnostics);
}

// ---------------------------------------------------------------------------------------------
// Tool-call syntaxes. Qwen XML is the parser above; the JSON-argument syntaxes share one frame.

namespace {

using OrderedJson = nlohmann::ordered_json;

struct ParsedCall {
    std::string name;
    std::string arguments_json;
    bool closed = false; // a closing bracket the model left out was put back
};

// A region's calls and, when complete calls are followed by text (TrailingContent), where that
// text starts in the region.
struct ParsedCalls : std::vector<ParsedCall> {
    std::size_t trailing = 0;
};

// Text before the call region is content; the region is parsed into calls by the syntax, from the
// first open marker or, past a quoted one, a later marker (find_call_region); any failure restores
// the whole text as content, as the Qwen parser does.
template <class RegionParser>
ParsedToolCallOutput parse_calls(const std::string& text, std::string_view open,
                                 std::size_t max_tool_name_length, const Contract& contract,
                                 RegionParser&& region_parser) {
    const std::size_t first = text.find(open);
    if (first == std::string::npos) { return fallback(text); }
    ParsedToolCallOutput out;
    out.diagnostics.marker_seen = true;
    const auto parse            = [&](std::size_t start, bool enforce_names, ParsedCalls& calls) {
        calls                  = {};
        FallbackReason failure = region_parser(std::string_view(text).substr(start), calls);
        for (const ParsedCall& call : calls) {
            if (failure != FallbackReason::None && failure != FallbackReason::TrailingContent) {
                break;
            }
            if (!valid_function_name(call.name, max_tool_name_length)) {
                failure = FallbackReason::InvalidToolName;
            } else if (enforce_names && contract.enforce_declared_names &&
                       !contract.declares(call.name)) {
                failure = FallbackReason::UndeclaredTool;
            }
        }
        return failure;
    };
    ParsedCalls calls;
    const CallRegion region =
        find_call_region(text, first, open, [&](std::size_t start, bool enforce_names) {
            return parse(start, enforce_names, calls);
        });
    const bool complete = take_content_around_calls(
        text, region, calls, out, [&](std::size_t from) { return text.find(open, from); },
        [&](std::size_t start, ParsedCalls& more) { return parse(start, true, more); });
    if (!complete) {
        out.diagnostics                 = {};
        out.diagnostics.marker_seen     = true;
        out.diagnostics.fallback_reason = region.failure;
        return fallback(text, out.diagnostics);
    }
    out.diagnostics.undeclared_calls = count_undeclared(contract, calls);
    out.tool_calls.reserve(calls.size());
    for (ParsedCall& call : calls) {
        out.diagnostics.closed_calls += call.closed ? 1U : 0U;
        out.tool_calls.push_back(GeneratedToolCall{.name           = std::move(call.name),
                                                   .arguments_json = std::move(call.arguments_json)});
    }
    out.diagnostics.structured_call_count = static_cast<std::uint32_t>(out.tool_calls.size());
    out.is_tool_call_response             = true;
    return out;
}

// Arguments as a JSON object: an object, a string holding one, or absent (no arguments).
std::optional<std::string> arguments_object(const OrderedJson* arguments) {
    if (arguments == nullptr || arguments->is_null()) { return std::string("{}"); }
    if (arguments->is_object()) { return arguments->dump(); }
    if (arguments->is_string()) {
        const OrderedJson parsed = OrderedJson::parse(arguments->get<std::string>(), nullptr, false);
        if (!parsed.is_discarded() && parsed.is_object()) { return parsed.dump(); }
    }
    return std::nullopt;
}

// {"name": ..., "arguments"|"parameters": {...}}
std::optional<ParsedCall> json_call(const OrderedJson& value) {
    if (!value.is_object()) { return std::nullopt; }
    const auto name = value.find("name");
    if (name == value.end() || !name->is_string()) { return std::nullopt; }
    const OrderedJson* arguments = nullptr;
    for (const char* key : {"arguments", "parameters"}) {
        if (const auto it = value.find(key); it != value.end()) {
            arguments = &*it;
            break;
        }
    }
    std::optional<std::string> object = arguments_object(arguments);
    if (!object) { return std::nullopt; }
    return ParsedCall{name->get<std::string>(), std::move(*object)};
}

// End of the JSON object or array starting at pos, honouring strings.
std::optional<std::size_t> json_value_end(std::string_view text, std::size_t pos) {
    std::size_t depth = 0;
    bool in_string    = false;
    for (std::size_t index = pos; index < text.size(); ++index) {
        const char byte = text[index];
        if (in_string) {
            if (byte == '\\') {
                ++index;
            } else if (byte == '"') {
                in_string = false;
            }
            continue;
        }
        if (byte == '"') {
            in_string = true;
        } else if (byte == '{' || byte == '[') {
            ++depth;
        } else if (byte == '}' || byte == ']') {
            if (depth == 0) { return std::nullopt; }
            if (--depth == 0) { return index + 1; }
        }
    }
    return std::nullopt;
}

// Tool-call arguments in a call syntax XGrammar has no style for: the constraint compiler
// turns this format into that syntax's grammar held to the schema (ninferno/types.h).
OrderedJson argument_style_format(OrderedJson schema, std::string_view style) {
    return OrderedJson{
        {"type", "json_schema"}, {"json_schema", std::move(schema)}, {"style", std::string(style)}};
}

OrderedJson schema_or_object(const ToolCallConstraintTool& tool) {
    return tool.strict ? OrderedJson::parse(tool.parameters_json)
                       : OrderedJson{{"type", "object"}};
}

// The structural tag frame shared by the syntaxes: free text that never opens a call, then calls.
template <class MakeTag>
std::string calls_structural_tag(std::span<const ToolCallConstraintTool> tools,
                                 ToolCallRequirement requirement, std::string_view named_tool,
                                 bool parallel_tool_calls, std::string_view open,
                                 std::string_view separator, MakeTag&& make_tag) {
    OrderedJson format;
    if (requirement == ToolCallRequirement::Named) {
        const auto it = std::find_if(tools.begin(), tools.end(), [&](const auto& tool) {
            return tool.name == named_tool;
        });
        if (it == tools.end()) {
            throw std::invalid_argument("named tool '" + std::string(named_tool) +
                                        "' is not among the constrained tools");
        }
        format = make_tag(*it);
    } else {
        if (tools.empty()) { throw std::invalid_argument("tool-call constraint has no tools"); }
        OrderedJson tags = OrderedJson::array();
        for (const ToolCallConstraintTool& tool : tools) { tags.push_back(make_tag(tool)); }
        OrderedJson text = OrderedJson{{"type", "any_text"},
                                       {"excludes", OrderedJson::array({std::string(open)})}};
        OrderedJson calls{{"type", "tags_with_separator"},
                          {"tags", std::move(tags)},
                          {"separator", std::string(separator)},
                          {"at_least_one", requirement == ToolCallRequirement::Required},
                          {"stop_after_first", !parallel_tool_calls}};
        // Whitespace may end the output after the calls (kCallsTrailingWhitespace).
        OrderedJson tail{
            {"type", "optional"},
            {"content",
             OrderedJson{{"type", "regex"}, {"pattern", std::string(kCallsTrailingWhitespace)}}}};
        // tool_choice "required": the answer is the call(s), as for a named tool (see above).
        format =
            requirement == ToolCallRequirement::Required
                ? OrderedJson{{"type", "sequence"},
                              {"elements", OrderedJson::array({std::move(calls), std::move(tail)})}}
                : OrderedJson{{"type", "sequence"},
                              {"elements", OrderedJson::array({std::move(text), std::move(calls),
                                                               std::move(tail)})}};
    }
    return OrderedJson{{"type", "structural_tag"}, {"format", std::move(format)}}.dump();
}

constexpr std::array<std::string_view, 4> kBareJsonHeader = {"{", "\"name\"", ":", "\""};

class QwenXmlSyntax final : public ToolCallSyntax {
public:
    [[nodiscard]] std::string_view open() const noexcept override { return kToolOpen; }

    [[nodiscard]] std::string_view close() const noexcept override { return kToolClose; }

    // A bare <function=NAME> block opens the region too (parse_bare_function_calls).
    [[nodiscard]] ToolCallStart match_start(std::string_view held, const Contract&) const override {
        const ToolCallStart wrapped = match_call_start(held, {}, kToolOpen);
        return wrapped != ToolCallStart::No ? wrapped : match_call_start(held, {}, kFunctionOpen);
    }
    // A <function=NAME> block right after <tool_call> (format whitespace between) is that wrapped
    // call's; one anywhere else is a bare call, ended by its </function>.
    [[nodiscard]] LastCall last_call(std::string_view region) const override {
        const std::size_t wrapped = region.rfind(kToolOpen);
        const std::size_t bare    = region.rfind(kFunctionOpen);
        if (bare == std::string_view::npos || (wrapped != std::string_view::npos && bare < wrapped)) {
            return ToolCallSyntax::last_call(region);
        }
        if (wrapped != std::string_view::npos) {
            const std::size_t after = wrapped + kToolOpen.size();
            const std::string_view gap = region.substr(after, bare - after);
            if (std::all_of(gap.begin(), gap.end(),
                            [](char byte) { return is_format_whitespace(byte); })) {
                return LastCall{wrapped, after, kToolClose};
            }
        }
        return LastCall{bare, bare, kFunctionClose};
    }

    // After the last call's closed parameter, before its </function>.
    [[nodiscard]] std::optional<std::string> ended_region(std::string_view region) const override {
        std::string closed = rtrim_format_whitespace(region);
        if (!closed.ends_with(kParamClose)) { return std::nullopt; }
        closed.append("\n").append(kFunctionClose);
        if (closed.find(kToolOpen) != std::string::npos) { closed.append("\n").append(kToolClose); }
        return closed;
    }
    [[nodiscard]] std::optional<CutCallName> cut_call_name(std::string_view body) const override {
        if (auto xml = cut_name_after_header(body, {kFunctionOpen})) { return xml; }
        return cut_name_after_header(body, {"{", "\"name\"", ":", "\""});
    }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        return parse_qwen_tool_call_output(text, max_length, contract);
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        return build_tool_call_structural_tag(tools, requirement, named_tool, parallel_tool_calls);
    }
};

// <tool_call>\n{"name": NAME, "arguments": {...}}\n</tool_call>, calls separated by whitespace.
// What a syntax's call header being written is read by: each step moves pos past what it expects
// or says that it may still come (waits) or is something else (fails), and then the rest do
// nothing.
struct HeadReader {
    std::string_view text;
    std::size_t pos = 0;
    bool waits      = false;
    bool fails      = false;

    [[nodiscard]] bool reads() const noexcept { return !waits && !fails; }

    HeadReader& tag(std::string_view expected) {
        if (!reads()) { return *this; }
        skip_format_whitespace(text, pos);
        const std::string_view rest = text.substr(pos);
        if (rest.starts_with(expected)) {
            pos += expected.size();
        } else if (expected.starts_with(rest)) {
            waits = true;
        } else {
            fails = true;
        }
        return *this;
    }

    // The bytes up to `end`, and past it.
    std::string_view until(std::string_view end) {
        if (!reads()) { return {}; }
        const std::size_t at = text.find(end, pos);
        if (at == std::string_view::npos) {
            waits = true;
            return {};
        }
        const std::string_view out = text.substr(pos, at - pos);
        pos                        = at + end.size();
        return out;
    }

    // The object that must come next: the head of a call of `name`.
    [[nodiscard]] std::optional<ToolCallSyntax::WrittenHead> object(std::string_view name,
                                                                    bool gemma4 = false) {
        tag("{");
        if (waits) { return std::nullopt; }
        if (fails) { return ToolCallSyntax::WrittenHead{}; }
        return ToolCallSyntax::WrittenHead{.name = name, .arguments = pos - 1, .gemma4 = gemma4};
    }
};

class HermesJsonSyntax final : public ToolCallSyntax {
public:
    [[nodiscard]] std::string_view open() const noexcept override { return kToolOpen; }

    [[nodiscard]] std::optional<WrittenHead> written_head(std::string_view region) const override {
        HeadReader head{region};
        head.tag(kToolOpen).tag("{").tag("\"name\"").tag(":").tag("\"");
        const std::string_view name = head.until("\""); // a declared name has no escapes
        return head.tag(",").tag("\"arguments\"").tag(":").object(name);
    }

    [[nodiscard]] std::span<const std::string_view> bare_call_header() const noexcept override {
        return kBareJsonHeader;
    }

    [[nodiscard]] std::string_view close() const noexcept override { return kToolClose; }
    [[nodiscard]] std::optional<CutCallName> cut_call_name(std::string_view body) const override {
        return cut_name_after_header(body, {"{", "\"name\"", ":", "\""});
    }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        return parse_calls(text, kToolOpen, max_length, contract,
                           [](std::string_view region, ParsedCalls& calls) {
            std::size_t pos = 0;
            for (;;) {
                skip_format_whitespace(region, pos);
                if (pos == region.size()) {
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::None;
                }
                if (!starts_with_at(region, pos, kToolOpen)) {
                    calls.trailing = pos;
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::TrailingContent;
                }
                pos += kToolOpen.size();
                // The call's JSON value ends the body, so a closer inside one of its strings
                // stays in the argument; the closer follows the value.
                skip_format_whitespace(region, pos);
                const std::optional<std::size_t> end = json_value_end(region, pos);
                if (!end) { return FallbackReason::MalformedStructure; }
                std::size_t next = *end;
                skip_format_whitespace(region, next);
                if (starts_with_at(region, next, kToolClose)) {
                    next += kToolClose.size();
                } else {
                    // The turn ended inside or before the closer of a complete call (a small
                    // quant stops there now and then, as with the Qwen XML closers): keep it.
                    const std::string_view rest = region.substr(next);
                    if (rest.size() >= kToolClose.size() ||
                        kToolClose.substr(0, rest.size()) != rest) {
                        return FallbackReason::MalformedStructure;
                    }
                    next = region.size();
                }
                const std::string_view body = region.substr(pos, *end - pos);
                std::optional<ParsedCall> call =
                    json_call(OrderedJson::parse(body, nullptr, false));
                if (!call) { return FallbackReason::MalformedStructure; }
                calls.push_back(std::move(*call));
                pos = next;
            }
        });
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        return calls_structural_tag(
            tools, requirement, named_tool, parallel_tool_calls, kToolOpen, "\n",
            [](const ToolCallConstraintTool& tool) {
                return OrderedJson{
                    {"type", "tag"},
                    {"begin", std::string(kToolOpen) + "\n{\"name\": " +
                                  OrderedJson(tool.name).dump() + ", \"arguments\": "},
                    {"content",
                     OrderedJson{{"type", "json_schema"}, {"json_schema", schema_or_object(tool)}}},
                    {"end", "}\n" + std::string(kToolClose)}};
            });
    }
};

// <|tool_call>call:NAME{key:value,...}<tool_call|>; strings are wrapped in <|"|>, keys are bare.
class Gemma4Syntax final : public ToolCallSyntax {
public:
    static constexpr std::string_view kOpen  = "<|tool_call>";
    static constexpr std::string_view kClose = "<tool_call|>";
    static constexpr std::string_view kQuote = "<|\"|>";
    static constexpr std::string_view kCall  = "call:";


    [[nodiscard]] std::string_view open() const noexcept override { return kOpen; }

    [[nodiscard]] std::span<const std::string_view> bare_call_header() const noexcept override {
        static constexpr std::array<std::string_view, 1> kHeader = {kCall};
        return kHeader;
    }

    [[nodiscard]] std::optional<WrittenHead> written_head(std::string_view region) const override {
        HeadReader head{region};
        head.tag(kOpen);
        if (head.reads() && !starts_with_at(region, head.pos, ":")) { head.tag("call"); }
        head.tag(":");
        const std::string_view name = head.until("{");
        if (head.reads()) { --head.pos; }
        return head.object(name, true);
    }

    [[nodiscard]] std::string_view close() const noexcept override { return kClose; }
    [[nodiscard]] std::optional<CutCallName> cut_call_name(std::string_view body) const override {
        // The 4-bit checkpoints' shorthand writes the name after a bare colon (":NAME{").
        if (auto call = cut_name_after_header(body, {kCall})) { return call; }
        return cut_name_after_header(body, {":"});
    }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        return parse_calls(text, kOpen, max_length, contract,
                           [](std::string_view region, ParsedCalls& calls) {
            std::size_t pos = 0;
            for (;;) {
                skip_format_whitespace(region, pos);
                if (pos == region.size()) {
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::None;
                }
                if (!starts_with_at(region, pos, kOpen)) {
                    calls.trailing = pos;
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::TrailingContent;
                }
                pos += kOpen.size();
                if (starts_with_at(region, pos, kCall)) {
                    pos += kCall.size();
                } else if (starts_with_at(region, pos, ":")) {
                    // 4-bit Gemma 4 drops the call keyword and keeps its colon,
                    // <|tool_call>:name{...}: the same call.
                    ++pos;
                } else {
                    return FallbackReason::MalformedStructure;
                }
                const std::size_t brace = region.find('{', pos);
                if (brace == std::string_view::npos || brace == pos) {
                    return FallbackReason::InvalidToolName;
                }
                ParsedCall call{std::string(region.substr(pos, brace - pos)), {}};
                pos = brace;
                Reader reader{region, pos};
                std::optional<OrderedJson> arguments = reader.object();
                if (!arguments) { return FallbackReason::MalformedStructure; }
                pos = reader.pos;
                if (starts_with_at(region, pos, kClose)) {
                    pos += kClose.size();
                } else {
                    // The turn ended where the closer belongs, after a complete call: keep it.
                    std::size_t tail = pos;
                    skip_format_whitespace(region, tail);
                    if (tail != region.size()) { return FallbackReason::MalformedStructure; }
                    pos = tail;
                }
                call.arguments_json = arguments->dump();
                calls.push_back(std::move(call));
            }
        });
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        // Arguments are Gemma's own value syntax, not JSON: an object of bare (or <|"|>-quoted)
        // keys, <|"|>-quoted strings and bare numbers, booleans and null, braces included
        // (kGemma4ArgumentStyle), held to a strict tool's schema and otherwise any such object.
        // Free text up to the close let a model made to call with nothing to call (tool_choice
        // "required") open a thought channel inside the arguments, or write on past their brace,
        // and never close the call (gemma-4-26B-A4B-it Q4_0, "Hello there!").
        return calls_structural_tag(
            tools, requirement, named_tool, parallel_tool_calls, kOpen, "",
            [](const ToolCallConstraintTool& tool) {
                return OrderedJson{
                    {"type", "tag"},
                    {"begin", std::string(kOpen) + std::string(kCall) + tool.name},
                    {"content", argument_style_format(tool.strict ? OrderedJson::parse(
                                                                        tool.parameters_json)
                                                                  : OrderedJson{{"type", "object"}},
                                                      kGemma4ArgumentStyle)},
                    {"end", std::string(kClose)}};
            });
    }

    struct Reader {
        std::string_view text;
        std::size_t pos = 0;

        void skip() { skip_format_whitespace(text, pos); }

        std::optional<std::string> quoted() {
            if (!starts_with_at(text, pos, kQuote)) { return std::nullopt; }
            const std::size_t begin = pos + kQuote.size();
            const std::size_t end   = text.find(kQuote, begin);
            if (end == std::string_view::npos) { return std::nullopt; }
            pos = end + kQuote.size();
            return std::string(text.substr(begin, end - begin));
        }

        // A key in ASCII quotes that parses as a JSON string and is followed by ':' (pos is left
        // on the colon); nullopt, pos unchanged, otherwise.
        std::optional<std::string> json_quoted_key() {
            if (pos >= text.size() || text[pos] != '"') { return std::nullopt; }
            std::size_t end = pos + 1;
            while (end < text.size() && text[end] != '"') { end += text[end] == '\\' ? 2 : 1; }
            if (end >= text.size()) { return std::nullopt; }
            std::size_t colon = end + 1;
            while (colon < text.size() && std::isspace(static_cast<unsigned char>(text[colon]))) {
                ++colon;
            }
            if (colon >= text.size() || text[colon] != ':') { return std::nullopt; }
            const OrderedJson parsed =
                OrderedJson::parse(text.substr(pos, end + 1 - pos), nullptr, false);
            if (parsed.is_discarded() || !parsed.is_string()) { return std::nullopt; }
            pos = colon;
            return parsed.get<std::string>();
        }

        // A key and its colon.
        std::optional<std::string> key() {
            std::string key;
            if (starts_with_at(text, pos, kQuote)) {
                std::optional<std::string> quoted_key = quoted();
                if (!quoted_key) { return std::nullopt; }
                key = std::move(*quoted_key);
                skip();
                if (pos >= text.size() || text[pos] != ':') { return std::nullopt; }
            } else if (std::optional<std::string> json_key = json_quoted_key()) {
                // A key written as a JSON string ("urn:id": 1) keeps its colons and escapes.
                key = std::move(*json_key);
            } else {
                const std::size_t colon = text.find(':', pos);
                if (colon == std::string_view::npos) { return std::nullopt; }
                key = std::string(trim_format_whitespace(text.substr(pos, colon - pos)));
                // A key the model wrote as JSON ("start_line": 400) is the name without its
                // quotes: the tool would ignore "\"start_line\"" (vLLM #71397).
                if (key.size() >= 2 && key.front() == '"' && key.back() == '"') {
                    key = key.substr(1, key.size() - 2);
                }
                pos = colon;
            }
            if (key.empty()) { return std::nullopt; }
            ++pos; // ':'
            return key;
        }

        std::optional<OrderedJson> value() {
            skip();
            if (pos >= text.size()) { return std::nullopt; }
            if (starts_with_at(text, pos, kQuote)) {
                std::optional<std::string> string = quoted();
                if (!string) { return std::nullopt; }
                return OrderedJson(std::move(*string));
            }
            if (text[pos] == '{') { return object(); }
            if (text[pos] == '[') { return array(); }
            const std::size_t begin = pos;
            // A JSON string written in ASCII quotes ("Paris, France") holds its commas and
            // brackets: the scan skips to its closing quote before it looks for a delimiter.
            // A quote left open, or one followed by more than a delimiter (a Windows path's
            // unescaped last backslash, "C:\dir\", ...), is not such a string: the plain scan.
            if (text[pos] == '"') {
                std::size_t end = pos + 1;
                while (end < text.size() && text[end] != '"') { end += text[end] == '\\' ? 2 : 1; }
                std::size_t next = end + 1;
                while (next < text.size() && std::isspace(static_cast<unsigned char>(text[next]))) {
                    ++next;
                }
                if (end < text.size() && (next >= text.size() || text[next] == ',' ||
                                          text[next] == '}' || text[next] == ']')) {
                    pos = end + 1;
                }
            }
            while (pos < text.size() && text[pos] != ',' && text[pos] != '}' && text[pos] != ']') {
                ++pos;
            }
            std::string_view bare = trim_format_whitespace(text.substr(begin, pos - begin));
            // A bare value the model closed with an unpaired <|"|> (status:pending<|"|>) is the
            // value without it (vLLM #70354).
            if (bare.size() > kQuote.size() && bare.ends_with(kQuote)) {
                bare = trim_format_whitespace(bare.substr(0, bare.size() - kQuote.size()));
            }
            if (bare.empty()) { return std::nullopt; }
            // JSON written into Gemma's syntax ("start_line": 400, "path": "a.py") is read as
            // JSON: a scalar, or a JSON string without its quotes (vLLM #71397).
            OrderedJson literal = OrderedJson::parse(bare, nullptr, false);
            if (!literal.is_discarded() && !literal.is_structured()) { return literal; }
            return OrderedJson(std::string(bare));
        }

        std::optional<OrderedJson> object() {
            if (pos >= text.size() || text[pos] != '{') { return std::nullopt; }
            ++pos;
            OrderedJson result = OrderedJson::object();
            skip();
            if (pos < text.size() && text[pos] == '}') {
                ++pos;
                return result;
            }
            for (;;) {
                skip();
                const std::optional<std::string> name = key();
                if (!name) { return std::nullopt; }
                std::optional<OrderedJson> item = value();
                if (!item) { return std::nullopt; }
                // A key written twice keeps its last value, as the JSON and XML parsers do.
                result[*name] = std::move(*item);
                skip();
                if (pos < text.size() && text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < text.size() && text[pos] == '}') {
                    ++pos;
                    return result;
                }
                return std::nullopt;
            }
        }

        std::optional<OrderedJson> array() {
            ++pos;  // '['
            OrderedJson result = OrderedJson::array();
            skip();
            if (pos < text.size() && text[pos] == ']') {
                ++pos;
                return result;
            }
            for (;;) {
                std::optional<OrderedJson> item = value();
                if (!item) { return std::nullopt; }
                result.push_back(std::move(*item));
                skip();
                if (pos < text.size() && text[pos] == ',') {
                    ++pos;
                    continue;
                }
                if (pos < text.size() && text[pos] == ']') {
                    ++pos;
                    return result;
                }
                return std::nullopt;
            }
        }
    };
};

// The JSON object at `pos` with one ']' put back where the model left it out ({"items": ["a"}), and
// its end in `text`. A '}' that comes while a list is open tells where that list's ']' is missing.
// Nothing is repaired when a second bracket is missing, after a comma, after another list's ']'
// ([[1, 2]} may lack either), or in an object the output does not finish.
struct RepairedObject {
    std::string json;
    std::size_t end = 0;
};

std::optional<RepairedObject> close_open_list(std::string_view text, std::size_t pos) {
    RepairedObject repaired;
    std::string open;
    char last     = '\0'; // the last byte outside strings and whitespace
    bool inserted = false;
    for (std::size_t at = pos; at < text.size(); ++at) {
        const char byte = text[at];
        if (byte == '"') {
            const std::optional<std::size_t> end = any_json_value_end(text, at);
            if (!end) { return std::nullopt; }
            repaired.json.append(text, at, *end - at);
            at   = *end - 1;
            last = byte;
            continue;
        }
        if (byte == '{' || byte == '[') {
            open.push_back(byte);
        } else if (byte == '}' || byte == ']') {
            if (byte == '}' && open.ends_with("{[")) {
                if (inserted || last == ',' || last == ']') { return std::nullopt; }
                repaired.json.push_back(']');
                open.pop_back();
                inserted = true;
            }
            if (open.empty() || open.back() != (byte == '}' ? '{' : '[')) { return std::nullopt; }
            open.pop_back();
        }
        repaired.json.push_back(byte);
        if (open.empty()) {
            repaired.end = at + 1;
            return repaired;
        }
        if (!is_format_whitespace(byte)) { last = byte; }
    }
    return std::nullopt;
}

// [TOOL_CALLS]NAME[ARGS]{...} per call, or the older [TOOL_CALLS][{"name":...,"arguments":...}].
class MistralJsonSyntax final : public ToolCallSyntax {
public:
    static constexpr std::string_view kOpen = "[TOOL_CALLS]";
    static constexpr std::string_view kArgs = "[ARGS]";

    [[nodiscard]] std::string_view open() const noexcept override { return kOpen; }

    [[nodiscard]] std::optional<WrittenHead> written_head(std::string_view region) const override {
        HeadReader head{region};
        head.tag(kOpen);
        if (head.reads()) { skip_format_whitespace(region, head.pos); }
        const std::string_view name = head.until(kArgs); // the older list of calls never has it
        return head.object(name);
    }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        return parse_calls(text, kOpen, max_length, contract,
                           [](std::string_view region, ParsedCalls& calls) {
            std::size_t pos = 0;
            for (;;) {
                skip_format_whitespace(region, pos);
                if (pos == region.size()) {
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::None;
                }
                if (!starts_with_at(region, pos, kOpen)) {
                    calls.trailing = pos;
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::TrailingContent;
                }
                pos += kOpen.size();
                skip_format_whitespace(region, pos);
                if (pos < region.size() && region[pos] == '[') {
                    const std::optional<std::size_t> end = json_value_end(region, pos);
                    if (!end) { return FallbackReason::MalformedStructure; }
                    const OrderedJson list =
                        OrderedJson::parse(region.substr(pos, *end - pos), nullptr, false);
                    if (list.is_discarded() || !list.is_array() || list.empty()) {
                        return FallbackReason::MalformedStructure;
                    }
                    for (const OrderedJson& item : list) {
                        std::optional<ParsedCall> call = json_call(item);
                        if (!call) { return FallbackReason::MalformedStructure; }
                        calls.push_back(std::move(*call));
                    }
                    pos = *end;
                    continue;
                }
                const std::size_t args = region.find(kArgs, pos);
                if (args == std::string_view::npos || args == pos) {
                    return FallbackReason::InvalidToolName;
                }
                ParsedCall call{std::string(region.substr(pos, args - pos)), {}};
                pos = args + kArgs.size();
                skip_format_whitespace(region, pos);
                if (!starts_with_at(region, pos, "{")) {
                    return FallbackReason::MalformedStructure;
                }
                std::optional<std::size_t> end = json_value_end(region, pos);
                OrderedJson arguments =
                    end ? OrderedJson::parse(region.substr(pos, *end - pos), nullptr, false)
                        : OrderedJson(OrderedJson::value_t::discarded);
                if (arguments.is_discarded()) {
                    // Mistral 5 Nano leaves out a list's ']' now and then. The object must then end
                    // the call: whatever else follows it says the bracket was missing elsewhere.
                    const std::optional<RepairedObject> repaired = close_open_list(region, pos);
                    if (!repaired) { return FallbackReason::MalformedStructure; }
                    end              = repaired->end;
                    std::size_t next = *end;
                    skip_format_whitespace(region, next);
                    arguments = OrderedJson::parse(repaired->json, nullptr, false);
                    if (arguments.is_discarded() ||
                        (next != region.size() && !starts_with_at(region, next, kOpen))) {
                        return FallbackReason::MalformedStructure;
                    }
                    call.closed = true;
                }
                call.arguments_json = arguments.dump();
                calls.push_back(std::move(call));
                pos = *end;
            }
        });
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        return calls_structural_tag(tools, requirement, named_tool, parallel_tool_calls, kOpen, "",
                                    [](const ToolCallConstraintTool& tool) {
            return OrderedJson{
                {"type", "tag"},
                {"begin", std::string(kOpen) + tool.name + std::string(kArgs)},
                {"content",
                 OrderedJson{{"type", "json_schema"}, {"json_schema", schema_or_object(tool)}}},
                {"end", ""}};
        });
    }
};

// {"name": NAME, "parameters": {...}}: Llama 3.1+'s JSON tool calling, where the call is the reply
// itself, with no marker around it; calls are separated by whitespace or ';'.
class Llama3JsonSyntax final : public ToolCallSyntax {
public:
    static constexpr std::string_view kOpen = "{\"name\": ";
    // Llama 3.1 marks a tool call with <|python_tag|> (the ipython environment); the JSON form
    // may follow it, so the tag belongs to the call.
    static constexpr std::string_view kLead = "<|python_tag|>";

    [[nodiscard]] std::string_view open() const noexcept override { return kOpen; }
    [[nodiscard]] std::string_view lead() const noexcept override { return kLead; }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        ParsedToolCallOutput out = parse_json_calls(text, max_length, contract);
        // The open marker is any JSON answer's: only declared names tell a call from one.
        if (out.diagnostics.undeclared_calls != 0) {
            return fallback(
                text, ToolCallParseDiagnostics{.marker_seen     = true,
                                               .fallback_reason = FallbackReason::UndeclaredTool});
        }
        if (out.is_tool_call_response && out.content.ends_with(kLead)) {
            out.content = rtrim_format_whitespace(
                std::string_view(out.content).substr(0, out.content.size() - kLead.size()));
        }
        return out;
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        return calls_structural_tag(
            tools, requirement, named_tool, parallel_tool_calls, kOpen, "; ",
            [](const ToolCallConstraintTool& tool) {
                return OrderedJson{
                    {"type", "tag"},
                    {"begin", std::string(kOpen) + OrderedJson(tool.name).dump() +
                                  ", \"parameters\": "},
                    {"content",
                     OrderedJson{{"type", "json_schema"}, {"json_schema", schema_or_object(tool)}}},
                    {"end", "}"}};
            });
    }

private:
    static ParsedToolCallOutput parse_json_calls(const std::string& text, std::size_t max_length,
                                                 const Contract& contract) {
        return parse_calls(text, kOpen, max_length, contract,
                           [](std::string_view region, ParsedCalls& calls) {
            std::size_t pos = 0;
            for (;;) {
                while (pos < region.size() &&
                       (is_format_whitespace(region[pos]) || region[pos] == ';')) {
                    ++pos;
                }
                if (pos == region.size()) {
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::None;
                }
                if (!starts_with_at(region, pos, kOpen)) {
                    calls.trailing = pos;
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::TrailingContent;
                }
                const std::optional<std::size_t> end = json_value_end(region, pos);
                if (!end) { return FallbackReason::MalformedStructure; }
                std::optional<ParsedCall> call =
                    json_call(OrderedJson::parse(region.substr(pos, *end - pos), nullptr, false));
                if (!call) { return FallbackReason::MalformedStructure; }
                calls.push_back(std::move(*call));
                pos = *end;
            }
        });
    }
};

// OpenAI harmony (gpt-oss): a call is a message of its own to a function recipient,
//   <|start|>assistant<|channel|>commentary to=functions.NAME
//   <|constrain|>json<|message|>{...}<|call|>
// with the recipient written in the channel or in the role (" to=functions.NAME<|channel|>...");
// <|call|> ends generation, so a reply's last call may arrive without it.
// Under tool_choice none (ToolCallOutputContract::discarded) a message to any recipient is a call
// the turn refuses: gpt-oss, kept from its functions, addresses tools of its own ("to=tool file",
// "to=python"), and a recipient is structure, never prose, so that message is cut like a declared
// tool's (#578).
class HarmonySyntax final : public ToolCallSyntax {
public:
    static constexpr std::string_view kOpen         = "<|start|>assistant";
    static constexpr std::string_view kRecipient    = "to=functions.";
    static constexpr std::string_view kAnyRecipient = " to=";
    static constexpr std::string_view kMessage      = "<|message|>";
    static constexpr std::string_view kCall         = "<|call|>";
    static constexpr std::string_view kEnd          = "<|end|>";

    [[nodiscard]] std::string_view open() const noexcept override { return kOpen; }

    [[nodiscard]] std::optional<WrittenHead> written_head(std::string_view region) const override {
        HeadReader head{region};
        const std::string_view header = head.until(kMessage);
        if (!head.reads()) { return std::nullopt; }
        const std::size_t to = header.find(kRecipient);
        if (to == std::string_view::npos ||
            header.find("<|channel|>commentary") == std::string_view::npos) {
            return WrittenHead{};
        }
        const std::string_view name = header.substr(to + kRecipient.size());
        return head.object(name.substr(0, name.find_first_of(" \t\r\n<")));
    }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        const bool any_recipient = contract.discarded;
        return parse_calls(
            text, kOpen, max_length, contract,
            [any_recipient](std::string_view region, ParsedCalls& calls) {
                // Under none, where the refused calls end (a message to no one, or a header the
                // limit cut): the answer is the last message's text when that message is a final
                // one to no one; a region ending in a call, an analysis message or a cut header
                // leaves none.
                const auto answer_after_calls = [&] {
                    const std::size_t last      = region.rfind(kOpen);
                    const std::size_t body      = region.find(kMessage, last);
                    const std::string_view head = body == std::string_view::npos
                                                      ? std::string_view()
                                                      : region.substr(last, body - last);
                    calls.trailing = head.find("<|channel|>final") != std::string_view::npos &&
                                             head.find(kAnyRecipient) == std::string_view::npos
                                         ? body + kMessage.size()
                                         : region.size();
                    return FallbackReason::TrailingContent;
                };
                std::size_t pos = 0;
                for (;;) {
                    skip_format_whitespace(region, pos);
                    if (pos == region.size()) {
                        return calls.empty() ? FallbackReason::MalformedStructure
                                             : FallbackReason::None;
                    }
                    if (!starts_with_at(region, pos, kOpen)) {
                        calls.trailing = pos;
                        return calls.empty() ? FallbackReason::MalformedStructure
                                             : FallbackReason::TrailingContent;
                    }
                    const std::size_t header_end = region.find(kMessage, pos);
                    if (header_end == std::string_view::npos) {
                        if (any_recipient && !calls.empty()) { return answer_after_calls(); }
                        return FallbackReason::MalformedStructure;
                    }
                    const std::string_view header = region.substr(pos, header_end - pos);
                    std::size_t name_at           = std::string_view::npos;
                    if (const std::size_t at = header.find(kRecipient);
                        at != std::string_view::npos) {
                        name_at = at + kRecipient.size();
                    } else if (const std::size_t to = header.find(kAnyRecipient);
                               any_recipient && to != std::string_view::npos) {
                        name_at = to + kAnyRecipient.size();
                    }
                    // A call is on the commentary channel; under none a built-in tool's on the
                    // analysis channel too ("<|channel|>analysis to=python code").
                    if (name_at == std::string_view::npos ||
                        (header.find("<|channel|>commentary") == std::string_view::npos &&
                         !(any_recipient &&
                           header.find("<|channel|>analysis") != std::string_view::npos))) {
                        if (any_recipient && !calls.empty()) { return answer_after_calls(); }
                        return FallbackReason::MalformedStructure;
                    }
                    std::size_t name_end = name_at;
                    while (name_end < header.size() && !is_format_whitespace(header[name_end]) &&
                           header[name_end] != '<') {
                        ++name_end;
                    }
                    std::string name(header.substr(name_at, name_end - name_at));
                    pos = header_end + kMessage.size();
                    skip_format_whitespace(region, pos);
                    // The arguments, when the body is a JSON object.
                    std::optional<std::size_t> end;
                    OrderedJson arguments;
                    if (pos < region.size() && region[pos] == '{') {
                        end = json_value_end(region, pos);
                        if (end) {
                            arguments =
                                OrderedJson::parse(region.substr(pos, *end - pos), nullptr, false);
                            if (arguments.is_discarded() || !arguments.is_object()) { end.reset(); }
                        }
                    }
                    if (any_recipient && !end) {
                        // Under none an addressed message is refused whatever it carries (python
                        // writes code, not JSON): the body runs to <|call|>, <|end|>, the next
                        // message or the end of the output.
                        std::size_t body_end = region.size();
                        for (const std::string_view mark : {kCall, kEnd, kOpen}) {
                            body_end = std::min(body_end, region.find(mark, pos));
                        }
                        calls.push_back(ParsedCall{std::move(name), "{}"});
                        pos = body_end;
                        if (starts_with_at(region, pos, kCall)) { pos += kCall.size(); }
                        if (starts_with_at(region, pos, kEnd)) { pos += kEnd.size(); }
                        continue;
                    }
                    if (!end) { return FallbackReason::MalformedStructure; }
                    calls.push_back(ParsedCall{std::move(name), arguments.dump()});
                    pos = *end;
                    skip_format_whitespace(region, pos);
                    if (starts_with_at(region, pos, kCall)) { pos += kCall.size(); }
                    if (any_recipient && starts_with_at(region, pos, kEnd)) { pos += kEnd.size(); }
                }
            });
    }

    // The output of a turn whose calls are refused (#578): at most one analysis message, then
    // the final message, nothing else. The prompt ends at "<|start|>assistant", so the output
    // begins with a channel, and the tag spells every header the output writes
    // (OutputConstraintSpec::reads_answer_header):
    //   "<|channel|>analysis<|message|>" ... "<|start|>assistant<|channel|>final<|message|>" text
    //   "<|channel|>final<|message|>" text
    // The analysis text and its <|end|> are not the tag's: the constraint gate steps over the
    // reasoning section the model opens, unconstrained, and the tag goes on after it. So after
    // the role only <|channel|> follows, after <|channel|> only "analysis" or "final" (no
    // "commentary", no " to=" recipient, no <|constrain|>), then only <|message|>; nothing parse()
    // could read as a call can be written. A second analysis is refused: the output presentation
    // opens the reasoning only at the output's start, so its text would reach the content. The
    // final text holds no harmony markup, so it ends at <|return|> (a stop) or the token cap
    // (<|end|> would open another message). The prose is free (" to", "to=3" and "commentary"
    // are words).
    [[nodiscard]] std::string refusal_structural_tag() const override {
        const auto literal = [](std::string_view value) {
            return OrderedJson{{"type", "const_string"}, {"value", std::string(value)}};
        };
        const auto final_text = [&literal](std::string_view header) {
            return OrderedJson{
                {"type", "sequence"},
                {"elements", OrderedJson::array(
                                 {literal(header),
                                  OrderedJson{{"type", "any_text"},
                                              {"excludes", OrderedJson::array(
                                                               {"<|start|>", "<|end|>",
                                                                "<|channel|>", "<|message|>",
                                                                "<|constrain|>", "<|call|>"})}}})}};
        };
        const std::string final_header = "<|channel|>final" + std::string(kMessage);
        const OrderedJson after_analysis{
            {"type", "sequence"},
            {"elements", OrderedJson::array({literal("<|channel|>analysis" + std::string(kMessage)),
                                             final_text(std::string(kOpen) + final_header)})}};
        return OrderedJson{
            {"type", "structural_tag"},
            {"format", OrderedJson{{"type", "or"},
                                   {"elements", OrderedJson::array(
                                                    {after_analysis, final_text(final_header)})}}}}
            .dump();
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        return calls_structural_tag(
            tools, requirement, named_tool, parallel_tool_calls, kOpen, "",
            [](const ToolCallConstraintTool& tool) {
                return OrderedJson{
                    {"type", "tag"},
                    {"begin", std::string(kOpen) + "<|channel|>commentary " +
                                  std::string(kRecipient) + tool.name +
                                  " <|constrain|>json" + std::string(kMessage)},
                    {"content",
                     OrderedJson{{"type", "json_schema"}, {"json_schema", schema_or_object(tool)}}},
                    {"end", std::string(kCall)}};
            });
    }
};

// One argument value of a Python-style call: a JSON value, or Python's True, False, None or a
// single-quoted string, read as JSON. Returns the value and advances pos past it.
std::optional<OrderedJson> pythonic_value(std::string_view text, std::size_t& pos) {
    if (pos >= text.size()) { return std::nullopt; }
    const char first = text[pos];
    std::size_t end  = pos;
    if (first == '{' || first == '[') {
        const std::optional<std::size_t> close = json_value_end(text, pos);
        if (!close) { return std::nullopt; }
        end = *close;
    } else if (first == '"' || first == '\'') {
        std::string value;
        for (end = pos + 1; end < text.size() && text[end] != first; ++end) {
            if (text[end] == '\\' && end + 1 < text.size()) { value.push_back(text[end++]); }
            value.push_back(text[end]);
        }
        if (end >= text.size()) { return std::nullopt; }
        ++end;
        if (first == '"') {
            OrderedJson parsed =
                OrderedJson::parse(text.substr(pos, end - pos), nullptr, false);
            if (parsed.is_discarded()) { return std::nullopt; }
            pos = end;
            return parsed;
        }
        // A single-quoted string: its escapes are JSON's once the quote is.
        std::string json = "\"";
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (value[i] == '\\' && i + 1 < value.size() && value[i + 1] == '\'') { continue; }
            if (value[i] == '"') { json.push_back('\\'); }
            json.push_back(value[i]);
        }
        json.push_back('"');
        OrderedJson parsed = OrderedJson::parse(json, nullptr, false);
        if (parsed.is_discarded()) { return std::nullopt; }
        pos = end;
        return parsed;
    } else {
        while (end < text.size() && text[end] != ',' && text[end] != ')' &&
               !is_format_whitespace(text[end])) {
            ++end;
        }
        const std::string_view word = text.substr(pos, end - pos);
        OrderedJson parsed;
        if (word == "True") {
            parsed = true;
        } else if (word == "False") {
            parsed = false;
        } else if (word == "None") {
            parsed = nullptr;
        } else {
            parsed = OrderedJson::parse(word, nullptr, false);
            if (parsed.is_discarded() || parsed.is_object() || parsed.is_array() ||
                parsed.is_string()) {
                return std::nullopt;
            }
        }
        pos = end;
        return parsed;
    }
    OrderedJson parsed = OrderedJson::parse(text.substr(pos, end - pos), nullptr, false);
    if (parsed.is_discarded()) { return std::nullopt; }
    pos = end;
    return parsed;
}

bool python_identifier_byte(char byte, bool first) noexcept {
    return byte == '_' || (byte >= 'A' && byte <= 'Z') || (byte >= 'a' && byte <= 'z') ||
           (!first && byte >= '0' && byte <= '9');
}

// NAME(key=value, ...) at pos, read value by value so a parenthesis, a newline or the close
// marker inside a string stays in it; advances pos past the closing parenthesis. A positional
// argument (no name to give it) or a key that is not a Python identifier is malformed.
std::optional<ParsedCall> pythonic_call(std::string_view text, std::size_t& pos) {
    const std::size_t open = text.find('(', pos);
    if (open == std::string_view::npos) { return std::nullopt; }
    const std::string_view name = trim_format_whitespace(text.substr(pos, open - pos));
    if (name.empty() || name.find_first_of(" \t\r\n") != std::string_view::npos) {
        return std::nullopt;
    }
    ParsedCall call{std::string(name), {}};
    OrderedJson object = OrderedJson::object();
    std::size_t at     = open + 1;
    for (;;) {
        skip_format_whitespace(text, at);
        if (at < text.size() && text[at] == ')') { break; }
        const std::size_t key_begin = at;
        while (at < text.size() && python_identifier_byte(text[at], at == key_begin)) { ++at; }
        const std::string key(text.substr(key_begin, at - key_begin));
        skip_format_whitespace(text, at);
        if (key.empty() || at >= text.size() || text[at] != '=') {
            return std::nullopt;
        }
        ++at;
        skip_format_whitespace(text, at);
        std::optional<OrderedJson> value = pythonic_value(text, at);
        if (!value) { return std::nullopt; }
        // A key written twice keeps its last value, as the JSON and XML parsers do.
        object[key] = std::move(*value);
        skip_format_whitespace(text, at);
        if (at >= text.size()) { return std::nullopt; }
        if (text[at] == ')') { break; }
        if (text[at] != ',') { return std::nullopt; }
        ++at;
    }
    pos                 = at + 1;
    call.arguments_json = object.dump();
    return call;
}

// <function_calls>NAME(key=value, ...)\nNAME(...)</function_calls>: OLMo 3's calls, one per line,
// each argument a JSON value (its template writes value | tojson) or a Python literal.
class PythonicSyntax final : public ToolCallSyntax {
public:
    static constexpr std::string_view kOpen  = "<function_calls>";
    static constexpr std::string_view kClose = "</function_calls>";

    [[nodiscard]] std::string_view open() const noexcept override { return kOpen; }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        return parse_calls(text, kOpen, max_length, contract,
                           [](std::string_view region, ParsedCalls& calls) {
            std::size_t pos = 0;
            for (;;) {
                skip_format_whitespace(region, pos);
                if (pos == region.size()) {
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::None;
                }
                if (!starts_with_at(region, pos, kOpen)) {
                    calls.trailing = pos;
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::TrailingContent;
                }
                pos += kOpen.size();
                // Calls one per line up to the close, which may be missing when the reply ends
                // right after the last call.
                bool any = false;
                for (;;) {
                    skip_format_whitespace(region, pos);
                    if (pos == region.size()) { break; }
                    if (starts_with_at(region, pos, kClose)) {
                        pos += kClose.size();
                        break;
                    }
                    std::optional<ParsedCall> call = pythonic_call(region, pos);
                    if (!call) { return FallbackReason::MalformedStructure; }
                    calls.push_back(std::move(*call));
                    any = true;
                }
                if (!any) { return FallbackReason::MalformedStructure; }
            }
        });
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        // Arguments are Python-style keywords: free text, or for a strict tool the keywords held
        // to its schema (kPythonicArgumentStyle).
        return calls_structural_tag(tools, requirement, named_tool, parallel_tool_calls, kOpen,
                                    "\n", [](const ToolCallConstraintTool& tool) {
            return OrderedJson{{"type", "tag"},
                               {"begin", std::string(kOpen) + tool.name + "("},
                               {"content", tool.strict
                                               ? argument_style_format(OrderedJson::parse(tool.parameters_json),
                                                                       kPythonicArgumentStyle)
                                               : OrderedJson{{"type", "any_text"}}},
                               {"end", ")" + std::string(kClose)}};
        });
    }
};

// <|tool_call|> then a JSON list of {"name": NAME, "arguments": {...}} (Granite 3.x; vLLM's granite
// parser). Several lists may follow each other: a constrained reply writes one list per call.
class GraniteJsonSyntax final : public ToolCallSyntax {
public:
    static constexpr std::string_view kOpen = "<|tool_call|>";

    [[nodiscard]] std::string_view open() const noexcept override { return kOpen; }
    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        return parse_calls(text, kOpen, max_length, contract,
                           [](std::string_view region, ParsedCalls& calls) {
            std::size_t pos = 0;
            for (;;) {
                skip_format_whitespace(region, pos);
                if (pos == region.size()) {
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::None;
                }
                if (!starts_with_at(region, pos, kOpen)) {
                    calls.trailing = pos;
                    return calls.empty() ? FallbackReason::MalformedStructure
                                         : FallbackReason::TrailingContent;
                }
                pos += kOpen.size();
                skip_format_whitespace(region, pos);
                if (pos == region.size() || region[pos] != '[') {
                    return FallbackReason::MalformedStructure;
                }
                const std::optional<std::size_t> end = json_value_end(region, pos);
                if (!end) { return FallbackReason::MalformedStructure; }
                const OrderedJson list =
                    OrderedJson::parse(region.substr(pos, *end - pos), nullptr, false);
                if (list.is_discarded() || !list.is_array() || list.empty()) {
                    return FallbackReason::MalformedStructure;
                }
                for (const OrderedJson& item : list) {
                    std::optional<ParsedCall> call = json_call(item);
                    if (!call) { return FallbackReason::MalformedStructure; }
                    calls.push_back(std::move(*call));
                }
                pos = *end;
            }
        });
    }
    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        return calls_structural_tag(
            tools, requirement, named_tool, parallel_tool_calls, kOpen, "",
            [](const ToolCallConstraintTool& tool) {
                return OrderedJson{
                    {"type", "tag"},
                    {"begin", std::string(kOpen) + "[{\"name\": " + OrderedJson(tool.name).dump() +
                                  ", \"arguments\": "},
                    {"content",
                     OrderedJson{{"type", "json_schema"}, {"json_schema", schema_or_object(tool)}}},
                    {"end", "}]"}};
            });
    }
};

// ATEM (Muse Glimmer): every call is an assistant message addressed to the function,
//   <|start|>assistant to=NAME<|message|><atem:function_calls>
//   <atem:invoke name="NAME">
//   <atem:parameter name="K">V</atem:parameter>
//   </atem:invoke>
//   </atem:function_calls>
// and consecutive calls are separated by <|eom|>; the last ends with <|eot|>, a stop token. The
// generation prompt ends at "<|start|>assistant", so a reply that calls at once begins with
// " to=NAME<|message|>". V is a string or scalar as is, or a list or object as JSON. The header's
// recipient must be the invoked function: the template writes a call only that way.
//
// The model leaves tags out. What the message says without them is enough to read the call: its
// header names the function, so the opening tags may be missing; <|eom|> (or the stop token) ends
// it, so the closing ones may be missing behind a closed parameter or a whole list or object. A
// string without its closing tag may be unfinished: that output stays text.
class AtemSyntax final : public ToolCallSyntax {
public:
    static constexpr std::string_view kStart       = "<|start|>assistant";
    static constexpr std::string_view kTo          = "to=";
    static constexpr std::string_view kMessage     = "<|message|>";
    static constexpr std::string_view kEom         = "<|eom|>";
    static constexpr std::string_view kOpen        = "<atem:function_calls>";
    static constexpr std::string_view kClose       = "</atem:function_calls>";
    static constexpr std::string_view kInvoke      = "<atem:invoke name=\"";
    static constexpr std::string_view kInvokeClose = "</atem:invoke>";
    static constexpr std::string_view kParam       = "<atem:parameter name=\"";
    static constexpr std::string_view kParamClose  = "</atem:parameter>";
    static constexpr std::string_view kNameEnd     = "\">";

    [[nodiscard]] std::string_view open() const noexcept override { return kOpen; }

    [[nodiscard]] ToolCallStart match_start(std::string_view held,
                                            const Contract& contract) const override {
        std::size_t pos = 0;
        skip_format_whitespace(held, pos);
        const Header header = match_header(held, pos);
        if (header.state != ToolCallStart::Complete) { return header.state; }
        pos = header.end;
        skip_format_whitespace(held, pos);
        const std::string_view rest = held.substr(pos);
        ToolCallStart start         = ToolCallStart::No;
        for (const std::string_view opener : {kOpen, kInvoke, kParam, kEom}) {
            if (opener == kEom && !takes_no_arguments(contract, header.recipient)) { continue; }
            if (rest.starts_with(opener)) { return ToolCallStart::Complete; }
            if (opener.starts_with(rest)) { start = ToolCallStart::Partial; }
        }
        return start;
    }

    [[nodiscard]] std::optional<std::string> ended_region(std::string_view region) const override {
        return region.empty() ? std::nullopt
                              : std::optional(std::string(region) + std::string(kEom));
    }

    [[nodiscard]] std::optional<WrittenHead> written_head(std::string_view region) const override {
        std::size_t pos = 0;
        skip_format_whitespace(region, pos);
        const Header header = match_header(region, pos);
        if (header.state == ToolCallStart::Partial) { return std::nullopt; }
        if (header.state == ToolCallStart::No) { return WrittenHead{}; }
        pos              = header.end;
        const auto comes = [&](std::string_view tag) {
            skip_format_whitespace(region, pos);
            const std::string_view rest = region.substr(pos);
            return rest.size() < tag.size() && tag.starts_with(rest);
        };
        // The opening tags may be missing: the message's header names the function.
        if (comes(kOpen)) { return std::nullopt; }
        if (starts_with_at(region, pos, kOpen)) { pos += kOpen.size(); }
        if (comes(kInvoke)) { return std::nullopt; }
        if (starts_with_at(region, pos, kInvoke)) {
            pos += kInvoke.size();
            const std::size_t end = region.find(kNameEnd, pos);
            if (end == std::string_view::npos) { return std::nullopt; }
            if (region.substr(pos, end - pos) != header.recipient) { return WrittenHead{}; }
            pos = end + kNameEnd.size();
        }
        return WrittenHead{.name = header.recipient, .arguments = pos, .tags = &kTags};
    }

    [[nodiscard]] ParsedToolCallOutput parse(const std::string& text, std::size_t max_length,
                                             const Contract& contract) const override {
        ParsedToolCallOutput out;
        const std::size_t start = find_call_message(text, 0, contract);
        if (start == std::string::npos) {
            // A block without its message header is no call.
            if (text.find(kOpen) != std::string::npos) {
                out.diagnostics.marker_seen     = true;
                out.diagnostics.fallback_reason = FallbackReason::MalformedStructure;
            }
            return fallback(text, out.diagnostics);
        }
        out.diagnostics.marker_seen = true;
        const auto parse_from       = [&](std::size_t from, RawCalls& calls) {
            FallbackReason failure =
                parse_region(std::string_view(text).substr(from), contract, calls);
            for (const RawToolCall& call : calls) {
                if (failure != FallbackReason::None && failure != FallbackReason::TrailingContent) {
                    break;
                }
                if (!valid_function_name(call.name, max_length)) {
                    failure = FallbackReason::InvalidToolName;
                }
            }
            return failure;
        };
        // No quoted-marker retry: an undeclared name is a call (find_call_region).
        RawCalls raw_calls;
        const FallbackReason failure = parse_from(start, raw_calls);
        const bool complete          = take_content_around_calls(
            text, CallRegion{start, failure}, raw_calls, out,
            [&](std::size_t from) { return find_call_message(text, from, contract); }, parse_from);
        if (!complete) {
            out.diagnostics                 = {};
            out.diagnostics.marker_seen     = true;
            out.diagnostics.fallback_reason = failure;
            return fallback(text, out.diagnostics);
        }
        out.diagnostics.undeclared_calls = count_undeclared(contract, raw_calls);
        out.tool_calls.reserve(raw_calls.size());
        for (const RawToolCall& raw : raw_calls) {
            out.tool_calls.push_back(
                normalize_raw_tool_call(raw, contract, out.diagnostics, ValueFraming::AsIs));
        }
        out.diagnostics.structured_call_count = static_cast<std::uint32_t>(out.tool_calls.size());
        out.is_tool_call_response             = true;
        return out;
    }

    [[nodiscard]] std::string structural_tag(std::span<const ToolCallConstraintTool> tools,
                                             ToolCallRequirement requirement,
                                             std::string_view named_tool,
                                             bool parallel_tool_calls) const override {
        // Arguments are tagged text: free, or for a strict tool the parameters held to its schema
        // (kAtemArgumentStyle). A call right after the generation prompt continues its
        // "<|start|>assistant" header; later calls open their own message.
        return calls_structural_tag(
            tools, requirement, named_tool, parallel_tool_calls, kOpen,
            std::string(kEom) + std::string(kStart), [](const ToolCallConstraintTool& tool) {
                return OrderedJson{
                    {"type", "tag"},
                    {"begin", " " + std::string(kTo) + tool.name + std::string(kMessage) +
                                  std::string(kOpen) + "\n" + std::string(kInvoke) + tool.name +
                                  std::string(kNameEnd) + "\n"},
                    {"content", tool.strict ? argument_style_format(OrderedJson::parse(tool.parameters_json),
                                                                    kAtemArgumentStyle)
                                            : OrderedJson{{"type", "any_text"}}},
                    {"end", std::string(kInvokeClose) + "\n" + std::string(kClose)}};
            });
    }

private:
    struct Header {
        ToolCallStart state = ToolCallStart::No;
        std::size_t end     = 0;
        std::string_view recipient;
    };

    static constexpr std::array<std::string_view, 8> kEnds = {
        kParamClose, kParam, kInvokeClose, kInvoke, kClose, kOpen, kEom, kStart};
    static constexpr CallTags kTags = {.call_open   = kInvoke,
                                       .param_open  = kParam,
                                       .name_end    = kNameEnd,
                                       .param_close = kParamClose,
                                       .call_close  = kInvokeClose,
                                       .block_close = kClose,
                                       .ends        = kEnds,
                                       .framing     = ValueFraming::AsIs};

    static constexpr bool name_byte(char byte) { return tool_name_byte(byte); }

    // The tool a written name means: the model doubles one now and then ("run.run" for run).
    static std::string_view tool_name(std::string_view written, const Contract& contract) {
        const std::size_t half      = written.size() / 2;
        const std::string_view name = written.substr(0, half);
        const bool doubled          = written.size() % 2 == 1 && written[half] == '.' &&
                             written.substr(half + 1) == name && contract.declares(name);
        return doubled && !contract.declares(written) ? name : written;
    }

    // Whether a message to `recipient` without a body is a call: of a declared tool that needs no
    // argument.
    static bool takes_no_arguments(const Contract& contract, std::string_view recipient) {
        const Contract::Tool* tool = find_tool_contract(contract, tool_name(recipient, contract));
        return tool != nullptr && !tool->requires_arguments;
    }

    // A call header at pos: the <|eom|> of the message before it, "<|start|>assistant" (both
    // optional), whitespace, then "to=NAME<|message|>". Partial when the text ends inside one.
    static Header match_header(std::string_view text, std::size_t pos) {
        if (starts_with_at(text, pos, kEom)) {
            pos += kEom.size();
            skip_format_whitespace(text, pos);
        } else if (pos < text.size() && kEom.starts_with(text.substr(pos))) {
            return {.state = ToolCallStart::Partial};
        }
        std::string_view rest = text.substr(pos);
        if (rest.starts_with(kStart)) {
            pos += kStart.size();
        } else if (kStart.starts_with(rest)) {
            return {.state = ToolCallStart::Partial};
        }
        skip_format_whitespace(text, pos);
        rest = text.substr(pos);
        if (rest.size() < kTo.size()) {
            return {.state = kTo.starts_with(rest) ? ToolCallStart::Partial : ToolCallStart::No};
        }
        if (!rest.starts_with(kTo)) { return {}; }
        pos += kTo.size();
        const std::size_t name_begin = pos;
        while (pos < text.size() && name_byte(text[pos])) { ++pos; }
        if (pos == text.size()) { return {.state = ToolCallStart::Partial}; }
        if (pos == name_begin) { return {}; }
        const std::string_view recipient = text.substr(name_begin, pos - name_begin);
        rest                             = text.substr(pos);
        if (rest.size() < kMessage.size()) {
            return {.state = kMessage.starts_with(rest) ? ToolCallStart::Partial : ToolCallStart::No};
        }
        if (!rest.starts_with(kMessage)) { return {}; }
        return {.state = ToolCallStart::Complete, .end = pos + kMessage.size(), .recipient = recipient};
    }

    // Where the header that ends at `block` begins: "to=NAME<|message|>" and whitespace right
    // before it, with the whitespace, "<|start|>assistant" and <|eom|> before that.
    static std::optional<std::size_t> header_before(std::string_view text, std::size_t block) {
        std::size_t at = block;
        while (at > 0 && is_format_whitespace(text[at - 1])) { --at; }
        if (at < kMessage.size() || text.substr(at - kMessage.size(), kMessage.size()) != kMessage) {
            return std::nullopt;
        }
        at -= kMessage.size();
        const std::size_t name_end = at;
        while (at > 0 && name_byte(text[at - 1])) { --at; }
        if (at == name_end || at < kTo.size() || text.substr(at - kTo.size(), kTo.size()) != kTo) {
            return std::nullopt;
        }
        at -= kTo.size();
        while (at > 0 && is_format_whitespace(text[at - 1])) { --at; }
        if (at >= kStart.size() && text.substr(at - kStart.size(), kStart.size()) == kStart) {
            at -= kStart.size();
        }
        std::size_t before = at;
        while (before > 0 && is_format_whitespace(text[before - 1])) { --before; }
        return text.substr(0, before).ends_with(kEom) ? before - kEom.size() : at;
    }

    // Where the first call message from `from` on begins; npos for none.
    static std::size_t find_call_message(std::string_view text, std::size_t from,
                                         const Contract& contract) {
        for (std::size_t mark = text.find(kMessage, from); mark != std::string_view::npos;
             mark             = text.find(kMessage, mark + 1)) {
            const auto start = header_before(text, mark + kMessage.size());
            if (!start || *start < from) { continue; }
            std::size_t body = mark + kMessage.size();
            skip_format_whitespace(text, body);
            if (starts_with_at(text, body, kOpen) || starts_with_at(text, body, kInvoke) ||
                starts_with_at(text, body, kParam) ||
                (starts_with_at(text, body, kEom) &&
                 takes_no_arguments(contract, match_header(text, *start).recipient))) {
                return *start;
            }
        }
        return std::string_view::npos;
    }

    // Where the message whose body begins at pos ends: at an <|eom|> that ends the region or leads
    // to the next message, or at that message's header; npos while neither has come.
    static std::size_t message_end(std::string_view region, std::size_t pos) {
        for (;; ++pos) {
            pos = std::min(region.find(kEom, pos), region.find(kStart, pos));
            if (pos == std::string_view::npos) { return pos; }
            std::size_t next = pos;
            if (starts_with_at(region, pos, kEom)) {
                next += kEom.size();
                skip_format_whitespace(region, next);
                if (next == region.size() || starts_with_at(region, next, kStart)) { return pos; }
            } else if (match_header(region, pos).state == ToolCallStart::Complete) {
                return pos;
            }
        }
    }

    // Calls from the region start, message by message.
    static FallbackReason parse_region(std::string_view region, const Contract& contract,
                                       RawCalls& calls) {
        std::size_t pos = 0;
        for (;;) {
            skip_format_whitespace(region, pos);
            std::size_t next = pos;
            if (starts_with_at(region, pos, kEom)) { next += kEom.size(); }
            skip_format_whitespace(region, next);
            if (next == region.size()) {
                return calls.empty() ? FallbackReason::MalformedStructure : FallbackReason::None;
            }
            const Header header = match_header(region, pos);
            if (header.state != ToolCallStart::Complete) {
                calls.trailing = pos;
                return calls.empty() ? FallbackReason::MalformedStructure
                                     : FallbackReason::TrailingContent;
            }
            const std::size_t end = message_end(region, header.end);
            Message message{.body  = region.substr(0, end),
                            .pos   = header.end,
                            .name  = tool_name(header.recipient, contract),
                            .ended = end != std::string_view::npos};
            if (!parse_message(message, contract, calls)) {
                return FallbackReason::MalformedStructure;
            }
            pos = message.pos;
            skip_format_whitespace(message.body, pos);
            if (pos != message.body.size()) {
                calls.trailing = pos;
                return FallbackReason::TrailingContent;
            }
        }
    }

    struct Message {
        std::string_view body; // the region up to the message's end
        std::size_t pos = 0;
        std::string_view name; // the tool its header addresses
        bool ended = false;    // the model ended it, so nothing of it is still to come
    };

    // The calls of one message, message.pos left behind them. False when it holds none, or one
    // that is not whole.
    static bool parse_message(Message& message, const Contract& contract, RawCalls& calls) {
        const std::string_view body = message.body;
        std::size_t& pos            = message.pos;
        const std::size_t before    = calls.size();
        const auto consume          = [&](std::string_view tag) {
            skip_format_whitespace(body, pos);
            if (!starts_with_at(body, pos, tag)) { return false; }
            pos += tag.size();
            return true;
        };
        const auto at_end = [&] {
            skip_format_whitespace(body, pos);
            return message.ended && pos == body.size();
        };
        if (at_end()) {
            calls.push_back(RawToolCall{.name = message.name, .closed = true});
            return takes_no_arguments(contract, message.name);
        }
        const bool opened = consume(kOpen);
        for (;;) {
            RawToolCall call{.name = message.name};
            if (consume(kInvoke)) {
                const std::size_t name_end = body.find(kNameEnd, pos);
                if (name_end == std::string_view::npos ||
                    tool_name(body.substr(pos, name_end - pos), contract) != message.name) {
                    return false;
                }
                pos = name_end + kNameEnd.size();
            } else if (calls.size() == before && starts_with_at(body, pos, kParam)) {
                call.closed = true;
            } else {
                break;
            }
            if (!parse_parameters(message, contract, call)) { return false; }
            if (!consume(kInvokeClose)) {
                if (!at_end() && !starts_with_at(body, pos, kClose)) { return false; }
                call.closed = true;
            }
            calls.push_back(std::move(call));
        }
        if (calls.size() == before) { return false; }
        if (!consume(kClose)) {
            if (opened && !at_end()) { return false; }
            calls.back().closed = true;
        }
        return true;
    }

    static bool parse_parameters(Message& message, const Contract& contract, RawToolCall& call) {
        const std::string_view body = message.body;
        std::size_t& pos            = message.pos;
        const Contract::Tool* tool  = find_tool_contract(contract, message.name);
        const CallValues values(body, kTags, contract, message.ended);
        bool extended = false;
        for (;;) {
            skip_format_whitespace(body, pos);
            if (!starts_with_at(body, pos, kParam)) {
                // As in Qwen's calls: a parameter written twice beside a value of uncertain end.
                return (!extended && !call.closed) || call.repeated_parameters == 0;
            }
            pos += kParam.size();
            // An empty name (name="") is well formed: a schema may declare the key "".
            const std::size_t key_end = body.find(kNameEnd, pos);
            if (key_end == std::string_view::npos) { return false; }
            const std::string_view key     = body.substr(pos, key_end - pos);
            const std::size_t value_begin  = key_end + kNameEnd.size();
            const CallValues::ValueEnd end = values.find_end(value_begin, tool);
            if (end.end == CallValues::End::Closed) {
                set_parameter(call, key, body.substr(value_begin, end.at - value_begin));
                pos      = end.at + kParamClose.size();
                extended = extended || end.extended;
                continue;
            }
            const auto value_end = end.end == CallValues::End::Unclosed
                                       ? unclosed_json_end(message, value_begin, tool, key)
                                       : std::nullopt;
            if (!value_end) { return false; }
            set_parameter(call, key, body.substr(value_begin, *value_end - value_begin));
            call.closed = true;
            pos         = *value_end;
        }
    }

    // The end of a list or object without its </atem:parameter>, which its last bracket ends. The
    // next tag or the message's end must follow it, and a parameter that may be a string is not
    // one: its text only looks like JSON.
    static std::optional<std::size_t> unclosed_json_end(const Message& message, std::size_t begin,
                                                        const Contract::Tool* tool,
                                                        std::string_view key) {
        const Contract::Parameter* parameter =
            tool == nullptr ? nullptr : find_parameter_contract(*tool, key);
        if (parameter != nullptr && admits_type(parameter->types, SchemaType::String)) {
            return std::nullopt;
        }
        skip_format_whitespace(message.body, begin);
        if (!starts_with_at(message.body, begin, "{") &&
            !starts_with_at(message.body, begin, "[")) {
            return std::nullopt;
        }
        const std::optional<std::size_t> end = any_json_value_end(message.body, begin);
        if (!end || !Json::accept(message.body.begin() + static_cast<std::ptrdiff_t>(begin),
                                  message.body.begin() + static_cast<std::ptrdiff_t>(*end))) {
            return std::nullopt;
        }
        std::size_t next = *end;
        skip_format_whitespace(message.body, next);
        const bool tag = starts_with_at(message.body, next, kParam) ||
                         starts_with_at(message.body, next, kInvokeClose) ||
                         starts_with_at(message.body, next, kClose);
        return tag || (message.ended && next == message.body.size()) ? end : std::nullopt;
    }
};

} // namespace

void WrittenObject::begin(std::size_t at, bool gemma4) {
    pos_    = at;
    gemma4_ = gemma4;
    at_     = At::Value;
}

void WrittenObject::advance(std::string_view region, std::string& out) {
    for (bool more = true; more && at_ != At::End;) {
        if (at_ != At::String) { skip_format_whitespace(region, pos_); }
        if (pos_ >= region.size()) { return; }
        switch (at_) {
        case At::Key:
            more = read_key(region, out);
            break;
        case At::Value:
            more = read_value(region, out);
            break;
        case At::String:
            more = read_string(region, out);
            break;
        case At::Next:
            more = read_next(region, out);
            break;
        case At::End:
            break;
        }
    }
}

bool WrittenObject::stop() {
    at_ = At::End;
    return true;
}

bool WrittenObject::open(bool object, std::string& out) {
    levels_.push_back(Level{.object = object});
    out.push_back(object ? '{' : '[');
    at_ = object ? At::Key : At::Value;
    ++pos_;
    return true;
}

bool WrittenObject::close(bool object, std::string& out) {
    if (levels_.back().object != object || levels_.size() == 1) { return stop(); }
    levels_.pop_back();
    out.push_back(object ? '}' : ']');
    at_ = At::Next;
    ++pos_;
    return true;
}

bool WrittenObject::read_key(std::string_view region, std::string& out) {
    using Gemma4 = Gemma4Syntax;
    Level& level = levels_.back();
    if (region[pos_] == '}') { return level.any ? stop() : close(true, out); }
    const std::string_view rest = region.substr(pos_);
    std::optional<std::string> key;
    std::size_t end = pos_;
    if (gemma4_ && rest.front() != '"') {
        // Up to the colon, which a quoted key may hold: then it is past the closing quote.
        if (Gemma4::kQuote.starts_with(rest)) { return false; }
        std::size_t from = 0;
        if (rest.starts_with(Gemma4::kQuote)) {
            from = rest.find(Gemma4::kQuote, Gemma4::kQuote.size());
            if (from == std::string_view::npos) { return false; }
        }
        if (rest.find(':', from) == std::string_view::npos) { return false; }
        Gemma4::Reader reader{region, pos_};
        key = reader.key();
        end = reader.pos;
    } else {
        if (rest.front() != '"') { return stop(); }
        const std::optional<std::size_t> close = any_json_value_end(region, pos_);
        if (!close) { return false; }
        end = *close;
        skip_format_whitespace(region, end);
        if (end == region.size()) { return false; }
        const OrderedJson name =
            OrderedJson::parse(region.substr(pos_, *close - pos_), nullptr, false);
        // Gemma 4's reader takes other bytes before the colon for a part of the name.
        if (region[end] != ':' || !name.is_string()) { return stop(); }
        key = name.get<std::string>();
        ++end;
    }
    if (!key || (gemma4_ && key->empty()) ||
        std::find(level.keys.begin(), level.keys.end(), *key) != level.keys.end()) {
        return stop();
    }
    if (level.any) { out.push_back(','); }
    out += encode_json_string(*key);
    out.push_back(':');
    level.any = true;
    level.keys.push_back(std::move(*key));
    pos_ = end;
    at_  = At::Value;
    return true;
}

bool WrittenObject::read_value(std::string_view region, std::string& out) {
    using Gemma4                = Gemma4Syntax;
    const char first            = region[pos_];
    const std::string_view rest = region.substr(pos_);
    if (levels_.empty()) { return first == '{' ? open(true, out) : stop(); }
    Level& level = levels_.back();
    if (!level.object && !level.any && first == ']') { return close(false, out); }
    const auto comma = [&] {
        if (!level.object && level.any) { out.push_back(','); }
        level.any = true;
    };
    if (first == '{' || first == '[') {
        comma();
        return open(first == '{', out);
    }
    if (gemma4_ && rest.size() < Gemma4::kQuote.size() && Gemma4::kQuote.starts_with(rest)) {
        return false;
    }
    if (gemma4_ ? rest.starts_with(Gemma4::kQuote) : first == '"') {
        comma();
        out.push_back('"');
        pos_ += gemma4_ ? Gemma4::kQuote.size() : 1U;
        at_ = At::String;
        return true;
    }
    OrderedJson value;
    std::size_t end = pos_;
    if (gemma4_) {
        // A string in ASCII quotes is told from a bare value by what follows its closing quote.
        if (first == '"') {
            const std::optional<std::size_t> close = any_json_value_end(region, pos_);
            if (!close) { return false; }
            std::size_t next = *close;
            skip_format_whitespace(region, next);
            if (next == region.size()) { return false; }
        }
        Gemma4::Reader reader{region, pos_};
        std::optional<OrderedJson> read = reader.value();
        if (reader.pos >= region.size()) { return false; }
        if (!read) { return stop(); }
        value = std::move(*read);
        end   = reader.pos;
    } else {
        end = region.find_first_of(",]} \t\r\n", pos_);
        if (end == std::string_view::npos) { return false; }
        value = OrderedJson::parse(region.substr(pos_, end - pos_), nullptr, false);
        if (value.is_discarded()) { return stop(); }
    }
    comma();
    out += value.dump();
    pos_ = end;
    at_  = At::Next;
    return true;
}

bool WrittenObject::read_string(std::string_view region, std::string& out) {
    std::size_t end = pos_; // of what is certain of the string
    bool closed     = false;
    std::string text;
    if (gemma4_) {
        constexpr std::string_view kQuote = Gemma4Syntax::kQuote;
        end                               = region.find(kQuote, pos_);
        closed                            = end != std::string_view::npos;
        if (!closed) {
            end = region.size();
            for (std::size_t held = std::min(kQuote.size() - 1U, end - pos_); held != 0; --held) {
                if (kQuote.starts_with(region.substr(end - held))) {
                    end -= held;
                    break;
                }
            }
        }
        text = region.substr(pos_, end - pos_);
    } else {
        while (end < region.size() && region[end] != '"') {
            std::size_t size = 1;
            if (region[end] == '\\') {
                // An escape whole, with the second half of a pair it begins.
                const auto unit = [&](std::size_t at) { return region.substr(at, 2) == "\\u"; };
                size            = unit(end) ? 6U : 2U;
                if (unit(end) && end + 4U <= region.size() &&
                    (region[end + 2] == 'd' || region[end + 2] == 'D') &&
                    std::string_view("89abAB").find(region[end + 3]) != std::string_view::npos) {
                    size = 12U;
                }
            }
            if (end + size > region.size()) { break; }
            end += size;
        }
        closed                  = end < region.size() && region[end] == '"';
        const OrderedJson piece = OrderedJson::parse(
            '"' + std::string(region.substr(pos_, end - pos_)) + '"', nullptr, false);
        if (!piece.is_string()) { return stop(); }
        text = piece.get<std::string>();
    }
    const std::string piece = encode_json_string(text);
    out.append(piece, 1, piece.size() - 2U);
    pos_ = end;
    if (!closed) { return false; }
    out.push_back('"');
    pos_ += gemma4_ ? Gemma4Syntax::kQuote.size() : 1U;
    at_ = At::Next;
    return true;
}

bool WrittenObject::read_next(std::string_view region, std::string& out) {
    const char byte = region[pos_];
    if (byte == '}' || byte == ']') { return close(byte == '}', out); }
    if (byte != ',') { return stop(); }
    ++pos_;
    at_ = levels_.back().object ? At::Key : At::Value;
    return true;
}

const ToolCallSyntax& tool_call_syntax(ToolCallFormat format) {
    static const QwenXmlSyntax qwen_xml;
    static const HermesJsonSyntax hermes_json;
    static const Gemma4Syntax gemma4;
    static const MistralJsonSyntax mistral_json;
    static const Llama3JsonSyntax llama3_json;
    static const HarmonySyntax harmony;
    static const PythonicSyntax pythonic;
    static const GraniteJsonSyntax granite_json;
    static const AtemSyntax atem;
    switch (format) {
    case ToolCallFormat::QwenXml:
        return qwen_xml;
    case ToolCallFormat::HermesJson:
        return hermes_json;
    case ToolCallFormat::Gemma4:
        return gemma4;
    case ToolCallFormat::MistralJson:
        return mistral_json;
    case ToolCallFormat::Llama3Json:
        return llama3_json;
    case ToolCallFormat::Harmony:
        return harmony;
    case ToolCallFormat::Pythonic:
        return pythonic;
    case ToolCallFormat::GraniteJson:
        return granite_json;
    case ToolCallFormat::Atem:
        return atem;
    case ToolCallFormat::None:
        break;
    }
    throw std::invalid_argument("this chat template declares no tool-call syntax");
}

} // namespace ninferno::chat
