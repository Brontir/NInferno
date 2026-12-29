#include "value.h"

#include <nlohmann/json.hpp>

#include <charconv>

namespace jinja {
namespace {

// A finite number as Python's repr and json.dumps write it: the shortest digits that read back,
// with an exponent below 1e-4 and from 1e16 on.
std::string python_float(double number) {
    char text[32];
    const auto end =
        std::to_chars(text, text + sizeof(text), number, std::chars_format::scientific).ptr;
    const char* mark = std::find(text, end, 'e');
    int exponent     = 0;
    std::from_chars(mark[1] == '+' ? mark + 2 : mark + 1, end, exponent);
    if (exponent < -4 || exponent >= 16) return std::string(text, end);
    const auto fixed = std::to_chars(text, text + sizeof(text), number, std::chars_format::fixed);
    std::string result(text, fixed.ptr);
    if (result.find('.') == std::string::npos) result += ".0";
    return result;
}

} // namespace

string value_float_t::as_string() const {
    if (std::isnan(val_flt)) return std::string("nan");
    if (std::isinf(val_flt)) return std::string(val_flt < 0 ? "-inf" : "inf");
    return python_float(val_flt);
}

namespace {

void write_json(std::ostringstream& out, const value& input, int level, int indent,
                std::string_view item_separator, std::string_view key_separator, bool ensure_ascii,
                bool sort_keys, std::vector<const value_t*>& ancestors) {
    using Json = nlohmann::ordered_json;
    if (is_val<value_none>(input))
        out << "null";
    else if (is_val<value_bool>(input))
        out << (input->as_bool() ? "true" : "false");
    else if (is_val<value_int>(input))
        out << input->as_int();
    else if (is_val<value_float>(input)) {
        const auto number = input->as_float();
        if (std::isnan(number))
            out << "NaN";
        else if (std::isinf(number))
            out << (number < 0 ? "-Infinity" : "Infinity");
        else
            out << python_float(number);
    } else if (is_val<value_string>(input)) {
        out << Json(input->as_string().str()).dump(-1, ' ', ensure_ascii);
    } else if (is_val<value_array>(input) || is_val<value_object>(input)) {
        if (std::find(ancestors.begin(), ancestors.end(), input.get()) != ancestors.end()) {
            throw std::runtime_error("Circular value cannot be serialized to JSON");
        }
        ancestors.push_back(input.get());
        const bool object = is_val<value_object>(input);
        std::vector<std::pair<value, value>> entries;
        if (object) entries = input->as_ordered_object();
        if (object && sort_keys) {
            std::stable_sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
                return value_compare(a.first, b.first, lt);
            });
        }
        const auto size = object ? entries.size() : input->as_array().size();
        out << (object ? '{' : '[');
        for (size_t i = 0; i < size; ++i) {
            if (i) out << item_separator;
            if (indent >= 0) out << '\n' << std::string((level + 1) * indent, ' ');
            if (object) {
                const auto& key = entries[i].first;
                std::string name;
                if (is_val<value_string>(key))
                    name = key->as_string().str();
                else if (is_val<value_bool>(key))
                    name = key->as_bool() ? "true" : "false";
                else if (key->is_none())
                    name = "null";
                else if (key->is_numeric())
                    name = key->as_string().str();
                else
                    throw std::runtime_error("Invalid JSON object key: " + key->type());
                out << Json(name).dump(-1, ' ', ensure_ascii) << key_separator;
            }
            write_json(out, object ? entries[i].second : input->as_array()[i], level + 1, indent,
                       item_separator, key_separator, ensure_ascii, sort_keys, ancestors);
        }
        if (size && indent >= 0) out << '\n' << std::string(level * indent, ' ');
        out << (object ? '}' : ']');
        ancestors.pop_back();
    } else {
        throw std::runtime_error("Cannot serialize " + input->type() + " to JSON");
    }
}

} // namespace

std::string value_to_json(const value& input, int indent, std::string_view item_separator,
                          std::string_view key_separator, bool ensure_ascii, bool sort_keys) {
    std::ostringstream out;
    std::vector<const value_t*> ancestors;
    write_json(out, input, 0, indent, item_separator, key_separator, ensure_ascii, sort_keys,
               ancestors);
    return out.str();
}

} // namespace jinja
