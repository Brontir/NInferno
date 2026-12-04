#include "spec/artifact_round_facts.h"

#include <cctype>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <span>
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
    // The other linears (the dense and the routed experts' matrices), counted by their published
    // format and shape: (format, n, k, expert) -> matrices.
    std::map<std::tuple<std::string, std::int64_t, std::int64_t, bool>, std::int32_t> linears;
};

// The smallest K a matrix is listed as a linear with (tools/spec/round_facts.py linear_shape: a
// convolution's taps or a norm's groups are no linear).
constexpr std::int64_t kLinearMinK = 32;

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
        } else if (t.shape.size() >= 2) {
            // A matrix the pass multiplies (#1350: the round cost's linear price reads these, as
            // the registry's facts list them): n rows of its K, whole rows only.
            const auto k = std::int64_t(t.shape.back());
            if (k >= kLinearMinK && std::uint64_t(k) <= std::uint64_t(values) &&
                (end - begin) % std::uint64_t(k) == 0) {
                ++sums.linears[{format_name(t.format), std::int64_t(values) / k, k, expert}];
            }
        }
    }
}

std::int32_t config_int(const Json& config, std::initializer_list<const char*> keys,
                        const Json* fallback = nullptr) {
    const auto moe_of = [](const Json* c) {
        return c != nullptr && c->is_object() && c->contains("moe") ? &c->at("moe") : nullptr;
    };
    for (const Json* scope : {&config, moe_of(&config), fallback, moe_of(fallback)}) {
        if (scope == nullptr || !scope->is_object()) { continue; }
        for (const char* key : keys) {
            if (const auto it = scope->find(key); it != scope->end() && it->is_number_integer()) {
                return it->get<std::int32_t>();
            }
        }
    }
    return 0;
}

// `fallback`: the target's config, for a built-in drafter whose own config names no expert split
// (a Qwen3.5 MoE's "mtp" records its architectures only, src/convert/qwen3_5.cpp; its MTP layer
// routes over the target's experts, as convert/checks.cpp reads it).
PassFacts pass_of(const Sums& s, const Json& config, const Json* fallback = nullptr) {
    PassFacts p;
    p.bytes   = s.bytes;
    p.params  = s.params;
    p.linears = s.head;
    for (const auto& [key, count] : s.linears) {
        const auto& [format, n, k, expert] = key;
        p.linears.push_back(LinearGroup{
            .format = format, .n = n, .k = k, .count = count, .head = false, .expert = expert});
    }
    if (s.expert_bytes > 0) {
        p.expert_bytes  = s.expert_bytes;
        p.expert_params = s.expert_params;
        p.experts =
            config_int(config, {"num_experts", "num_local_experts", "n_routed_experts"}, fallback);
        p.experts_used =
            config_int(config, {"num_experts_per_tok", "experts_per_token", "top_k"}, fallback);
        if (p.experts <= 0 || p.experts_used <= 0) { // routed without a known split: read whole
            p.bytes += p.expert_bytes;
            p.params += p.expert_params;
            p.expert_bytes = p.expert_params = 0;
            p.experts = p.experts_used = 0;
        }
    }
    return p;
}

// Every matrix of `dir` summed by the component whose input it reads, the output head also apart
// (`head`: wherever it is read). A proposal head ("proposal/...") is ProposalRows' business.
void collect(const Directory& dir, std::map<std::string, Sums>& sums, Sums& head) {
    std::map<std::string, std::set<Slice>> seen;
    std::set<Slice> head_seen;
    for (const auto& [key, use] : dir.uses) {
        const auto& parameter = use.parameter;
        const auto binding    = dir.bindings.find(parameter);
        if (binding == dir.bindings.end() || component_of(parameter) == "proposal") { continue; }
        const std::string reader(component_of(use.input));
        const bool output_head = is_output_head(parameter);
        if (output_head) { add(dir, binding->second, false, true, head_seen, head); }
        add(dir, binding->second, is_routed_expert(parameter), output_head, seen[reader],
            sums[reader]);
    }
}

PassFacts head_pass_of(const Sums& head) {
    PassFacts p;
    p.bytes   = head.bytes;
    p.params  = head.params;
    p.linears = head.head;
    return p;
}

// `s` without its output head (a drafter's round reads the target's head apart).
Sums without_head(Sums s, const Sums& head) {
    s.bytes -= head.bytes;
    s.params -= head.params;
    s.head.clear();
    return s;
}

// A DFlash pass's block (config block_size; a built-in component without one runs 16,
// convert/drafters.cpp pins it so). 0 outside [1, 16].
std::int32_t block_of(const Json& config) {
    const auto block = config.value("block_size", 16);
    return block >= 1 && block <= 16 ? block : 0;
}

} // namespace

std::optional<RoundFacts>
artifact_round_facts(const Directory& dir, std::span<const artifact::Directory* const> separate) {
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

    std::map<std::string, Sums> sums;
    Sums head;
    collect(dir, sums, head);
    const auto t = sums.find(target);
    if (t == sums.end() || t->second.bytes <= 0) { return std::nullopt; }

    RoundFacts out;
    out.target                = pass_of(t->second, dir.component(target).config);
    const PassFacts head_pass = head_pass_of(head);
    const auto with_head      = [&](DraftFacts& d) {
        if (head_pass.bytes > 0) { d.head = head_pass; }
    };

    // Built-in drafter components: their matrices, the target's head read apart.
    for (const auto& [name, s] : sums) {
        if (name == target || !drafter_name(name) || !dir.components.contains(name) ||
            s.bytes <= 0) {
            continue;
        }
        const Json& config = dir.component(name).config;
        DraftFacts d;
        // A drafter component reads the target's head through a use of its own: not its pass's.
        Sums own = s;
        if (!own.head.empty()) {
            own.bytes -= head.bytes;
            own.params -= head.params;
            own.head.clear();
        }
        d.pass = pass_of(own, config, &dir.component(target).config);
        with_head(d);
        if (name == "mtp") {
            d.rows      = 1;
            d.per_draft = true;
        } else {
            d.rows = block_of(config);
            if (d.rows == 0) { continue; }
            d.per_draft = false;
        }
        out.drafters[name] = std::move(d);
    }

    // Drafter artifacts of their own: every matrix they compute, by their model type.
    for (const Directory* drafter : separate) {
        if (drafter == nullptr || !drafter->components.contains("text")) { continue; }
        const Json& config = drafter->component("text").config;
        const auto type    = config.value("model_type", std::string());
        std::map<std::string, Sums> parts;
        Sums own_head;
        collect(*drafter, parts, own_head);
        Sums all;
        for (const auto& [reader, s] : parts) {
            all.bytes += s.bytes;
            all.params += s.params;
            all.expert_bytes += s.expert_bytes;
            all.expert_params += s.expert_params;
            for (const auto& [key, count] : s.linears) { all.linears[key] += count; }
        }
        if (all.bytes <= 0) { continue; }
        DraftFacts d;
        std::string mode;
        if (type == "dflash" || type == "gemma4_dflash") {
            // The target's head scores the drafted rows once a round
            // (models/speculation/dflash.cpp).
            d.pass = pass_of(without_head(all, own_head), config);
            d.rows = block_of(config);
            if (d.rows == 0) { continue; }
            d.per_draft = false;
            with_head(d);
            mode = "dflash";
        } else if (type == "gemma4_assistant") {
            // Its own head over the shortlist it stores, per draft, part of its pass.
            d.pass      = pass_of(all, config);
            d.rows      = 1;
            d.per_draft = true;
            mode        = "mtp";
        } else if (type == "nemotron_h_mtp") {
            // Its layers and experts per draft; the target's head per draft when it has none.
            d.pass      = pass_of(all, config);
            d.rows      = 1;
            d.per_draft = true;
            if (own_head.bytes <= 0) { with_head(d); }
            mode = "mtp";
        } else {
            continue;
        }
        out.drafters[mode] = std::move(d);
    }
    if (out.drafters.empty()) { return std::nullopt; }
    return out;
}

} // namespace ninferno::spec
