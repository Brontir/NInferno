#pragma once

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace ninferno::text {

// The SAX events of a JSON text to an ordered_json, as ordered_json::parse builds it (member order
// kept; a repeated key keeps its first place and takes its last value) but in time that grows with
// the text: nlohmann's own builder looks every key up among all earlier ones of its object, 19 s
// for an object of 200,000 members. Here members are appended, and an object's repeated keys are
// found by one sort when it closes.
class OrderedJsonBuilder {
public:
    using Json = nlohmann::ordered_json;

    explicit OrderedJsonBuilder(Json& root) : root_(root) {}

    bool null() { return place(nullptr); }

    bool boolean(bool value) { return place(value); }

    bool number_integer(Json::number_integer_t value) { return place(value); }

    bool number_unsigned(Json::number_unsigned_t value) { return place(value); }

    bool number_float(Json::number_float_t value, const std::string&) { return place(value); }

    bool string(std::string& value) { return place(std::move(value)); }

    bool binary(Json::binary_t& value) { return place(std::move(value)); }

    bool start_object(std::size_t) { return open(Json::object()); }

    bool key(std::string& name) {
        open_.back()->get_ref<Json::object_t&>().emplace_back(std::move(name), nullptr);
        return true;
    }

    bool end_object() {
        merge_repeated_keys(open_.back()->get_ref<Json::object_t&>());
        open_.pop_back();
        return true;
    }

    bool start_array(std::size_t) { return open(Json::array()); }

    bool end_array() {
        open_.pop_back();
        return true;
    }

    bool parse_error(std::size_t, const std::string&, const nlohmann::detail::exception&) {
        return false;
    }

private:
    // Where the next value goes: the document, the end of the open array, or the member whose key
    // was read last.
    Json& put(Json value) {
        if (open_.empty()) { return root_ = std::move(value); }
        Json& parent = *open_.back();
        if (parent.is_array()) { return parent.emplace_back(std::move(value)); }
        return parent.get_ref<Json::object_t&>().back().second = std::move(value);
    }

    bool place(Json value) {
        put(std::move(value));
        return true;
    }

    // An open container is the last child of its parent, which adds nothing while it is open: the
    // pointer holds.
    bool open(Json container) {
        open_.push_back(&put(std::move(container)));
        return true;
    }

    static void merge_repeated_keys(Json::object_t::Container& members) {
        std::vector<std::uint32_t> order(members.size());
        std::iota(order.begin(), order.end(), 0U);
        std::sort(order.begin(), order.end(), [&](std::uint32_t a, std::uint32_t b) {
            const int compared = members[a].first.compare(members[b].first);
            return compared != 0 ? compared < 0 : a < b;
        });
        std::vector<bool> repeated;
        for (std::size_t first = 0, next = 1; next < order.size(); ++next) {
            if (members[order[first]].first != members[order[next]].first) {
                first = next;
                continue;
            }
            repeated.resize(members.size());
            repeated[order[next]]        = true;
            members[order[first]].second = std::move(members[order[next]].second);
        }
        if (repeated.empty()) { return; }
        Json::object_t::Container kept;
        for (std::size_t index = 0; index < members.size(); ++index) {
            if (!repeated[index]) {
                kept.emplace_back(members[index].first, std::move(members[index].second));
            }
        }
        members = std::move(kept);
    }

    Json& root_;
    std::vector<Json*> open_;
};

// ordered_json::parse(text, nullptr, false) in linear time: a discarded value for a text that is
// not JSON. For text a request brings, whose objects may have any number of members.
[[nodiscard]] inline nlohmann::ordered_json parse_ordered_json(std::string_view text) {
    nlohmann::ordered_json parsed;
    OrderedJsonBuilder builder(parsed);
    if (!nlohmann::ordered_json::sax_parse(text, &builder)) {
        return nlohmann::ordered_json(nlohmann::detail::value_t::discarded);
    }
    return parsed;
}

} // namespace ninferno::text
