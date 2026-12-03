#include "spec/artifact_round_facts.h"

#include <cctype>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <tuple>

namespace ninferno::spec {
namespace {

using artifact::Binding;
using artifact::Directory;
using artifact::Json;
using artifact::TensorObject;

std::string_view component_of(std::string_view name) { return name.substr(0, name.find('/')); }

bool is_output_head(std::string_view parameter) { return parameter.ends_with("/output_head"); }

// ".../experts/<digits>/...": one routed expert's matrix.
bool is_routed_expert(std::string_view parameter) {
    constexpr std::string_view mark = "/experts/";
    for (auto at = parameter.find(mark); at != std::string_view::npos;
         at      = parameter.find(mark, at + 1)) {
        std::size_t i            = at + mark.size();
        const std::size_t digits = i;
        while (i < parameter.size() && std::isdigit(static_cast<unsigned char>(parameter[i]))) {
            ++i;
        }
        if (i > digits && i < parameter.size() && parameter[i] == '/') { return true; }
    }
    return false;
}

std::uint64_t elements_of(const TensorObject& t) {
    std::uint64_t n = 1;
    for (const auto d : t.shape) { n *= d; }
    return n;
}

// The published spelling of a stored format, as the registry's facts name it: a GGML block format
// "gguf:<TYPE>" (round_cost.cpp head_over_rows keeps a GGUF head's own rows), else the stored one.
std::string format_name(const std::string& stored) {
    constexpr std::string_view ggml = "ggml_";
    if (!stored.starts_with(ggml)) { return stored; }
    std::string type = stored.substr(ggml.size());
    for (auto& c : type) { c = static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }
    return "gguf:" + type;
}

// One physical slice of a tensor: (object index, first element, end element).
using Slice = std::tuple<std::size_t, std::uint64_t, std::uint64_t>;

struct Sums {
    double bytes = 0, params = 0, expert_bytes = 0, expert_params = 0;
    std::vector<LinearGroup> head;
};

// Adds the slices `binding` holds that `seen` has not counted.
void add(const Directory& dir, const Binding& binding, bool expert, bool head,
         std::set<Slice>& seen, Sums& sums) {
    for (const auto& part : binding.parts) {
        const TensorObject& t     = dir.tensor(part.object);
        const std::uint64_t all   = elements_of(t);
        const std::uint64_t begin = binding.whole_object ? 0 : part.begin;
        const std::uint64_t end   = binding.whole_object || part.end == 0 ? all : part.end;
        if (all == 0 || end <= begin || !seen.insert({part.object.index, begin, end}).second) {
            continue;
        }
        const double values = double(end - begin);
        const double bytes  = double(t.bytes) * values / double(all);
        if (expert) {
            sums.expert_bytes += bytes;
            sums.expert_params += values;
        } else {
            sums.bytes += bytes;
            sums.params += values;
        }
        if (head && !t.shape.empty()) {
            const auto k = std::int64_t(t.shape.back());
            sums.head.push_back(LinearGroup{.format = format_name(t.format),
                                            .n      = k > 0 ? std::int64_t(values) / k : 0,
                                            .k      = k,
                                            .count  = 1,
                                            .head   = true,
                                            .expert = false});
        }
    }
}

std::int32_t config_int(const Json& config, std::initializer_list<const char*> keys) {
    for (const Json* scope : {&config, config.contains("moe") ? &config.at("moe") : nullptr}) {
        if (scope == nullptr || !scope->is_object()) { continue; }
        for (const char* key : keys) {
            if (const auto it = scope->find(key); it != scope->end() && it->is_number_integer()) {
                return it->get<std::int32_t>();
            }
        }
    }
    return 0;
}

PassFacts pass_of(const Sums& s, const Json& config) {
    PassFacts p;
    p.bytes   = s.bytes;
    p.params  = s.params;
    p.linears = s.head;
    if (s.expert_bytes > 0) {
        p.expert_bytes  = s.expert_bytes;
        p.expert_params = s.expert_params;
        p.experts = config_int(config, {"num_experts", "num_local_experts", "n_routed_experts"});
        p.experts_used = config_int(config, {"num_experts_per_tok", "experts_per_token", "top_k"});
        if (p.experts <= 0 || p.experts_used <= 0) { // routed without a known split: read whole
            p.bytes += p.expert_bytes;
            p.params += p.expert_params;
            p.expert_bytes = p.expert_params = 0;
            p.experts = p.experts_used = 0;
        }
    }
    return p;
}

} // namespace

std::optional<RoundFacts> artifact_round_facts(const Directory& dir) {
    // The target: "text", else the one component that names no target and is no drafter (a built-in
    // DFlash component records no target either).
    const auto drafter_name = [](std::string_view n) {
        return n == "mtp" || n == "dflash" || n == "dflash2";
    };
    std::string target = dir.components.contains("text") ? "text" : "";
    for (const auto& [name, component] : dir.components) {
        if (!target.empty()) { break; }
        if (!component.target && !drafter_name(name)) { target = name; }
    }
    if (target.empty()) { return std::nullopt; }

    // Every matrix by the component whose input it reads; the output head apart, wherever it is
    // read (the target's head is the drafters' head too).
    std::map<std::string, Sums> sums;
    std::map<std::string, std::set<Slice>> seen;
    Sums head;
    std::set<Slice> head_seen;
    for (const auto& [key, use] : dir.uses) {
        const auto& parameter = use.parameter;
        const auto binding    = dir.bindings.find(parameter);
        if (binding == dir.bindings.end()) { continue; }
        const std::string reader(component_of(use.input));
        if (component_of(parameter) == "proposal") { continue; } // ProposalRows' business
        if (is_output_head(parameter)) {
            add(dir, binding->second, false, true, head_seen, head);
            if (reader != target) {
                continue;
            } // a drafter's round reads it apart (DraftFacts::head)
        }
        add(dir, binding->second, is_routed_expert(parameter), is_output_head(parameter),
            seen[reader], sums[reader]);
    }
    const auto t = sums.find(target);
    if (t == sums.end() || t->second.bytes <= 0) { return std::nullopt; }

    RoundFacts out;
    out.target = pass_of(t->second, dir.component(target).config);
    PassFacts head_pass;
    head_pass.bytes   = head.bytes;
    head_pass.params  = head.params;
    head_pass.linears = head.head;
    for (const auto& [name, s] : sums) {
        if (name == target || !drafter_name(name) || !dir.components.contains(name) ||
            s.bytes <= 0) {
            continue;
        }
        const Json& config = dir.component(name).config;
        DraftFacts d;
        d.pass = pass_of(s, config);
        if (head_pass.bytes > 0) { d.head = head_pass; }
        if (name == "mtp") {
            d.rows      = 1;
            d.per_draft = true;
        } else if (name == "dflash" || name == "dflash2") {
            // A built-in component without one runs 16 (convert/drafters.cpp pins it so).
            const auto block = config.value("block_size", 16);
            if (block < 1 || block > 16) { continue; }
            d.rows      = block;
            d.per_draft = false;
        } else {
            continue;
        }
        out.drafters[name] = std::move(d);
    }
    if (out.drafters.empty()) { return std::nullopt; }
    return out;
}

} // namespace ninferno::spec
