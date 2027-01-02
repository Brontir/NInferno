#include "spec/artifact_round_facts.h"

#include "artifact/reader.h"
#include "spec/engine_support.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <initializer_list>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <span>
#include <tuple>
#include <utility>

namespace ninferno::spec {
namespace {

using artifact::Binding;
using artifact::Directory;
using artifact::Json;
using artifact::TensorObject;

std::string_view component_of(std::string_view name) { return name.substr(0, name.find('/')); }

bool is_output_head(std::string_view parameter) { return parameter.ends_with("/output_head"); }

// A recurrent layer's output projection (gated delta net, Mamba2): one of the layer's columns each.
bool is_recurrent_output(std::string_view parameter) {
    return parameter.ends_with("/gdn/output") || parameter.ends_with("/mamba/out_proj");
}

// The published matrix a parameter is a slice of, "" for one of its own. A gated delta net's
// queries, keys and values are one projection (in_proj_qkv, a GGUF's attn_qkv; Qwen4's with the
// gate, and its two rates in another: attn_qkv_gate, ssm_beta_alpha), and so are the queries and
// gates of the attention between such nets (q_proj, attn_q). The converter lays other matrices side
// by side in one object as well (a SwiGLU's two, an attention's three): those are published apart,
// and the registry's facts list them so (tools/spec/round_facts.py).
std::string published_matrix(std::string_view parameter, std::string_view model_type) {
    struct Slice {
        std::string_view name, whole;
        bool qwen4 = false; // published so by Qwen4 alone
    };

    constexpr Slice kSlices[] = {{"/gdn/query", "/gdn/qkv"},
                                 {"/gdn/key", "/gdn/qkv"},
                                 {"/gdn/value", "/gdn/qkv"},
                                 {"/gdn/z", "/gdn/qkv", true},
                                 {"/gdn/a_projection", "/gdn/rates", true},
                                 {"/gdn/b_projection", "/gdn/rates", true},
                                 {"/attention/query", "/attention/gated_query"},
                                 {"/attention/gate", "/attention/gated_query"}};
    const bool qwen4          = model_type == "qwen4_moe_text";
    if (!qwen4 && engine_family_of(model_type) != "qwen3_5") { return {}; }
    for (const Slice& s : kSlices) {
        if (parameter.ends_with(s.name) && (qwen4 || !s.qwen4)) {
            return std::string(parameter.substr(0, parameter.size() - s.name.size())) +
                   std::string(s.whole);
        }
    }
    return {};
}

// A second copy of a DFlash drafter's keys and values, for the target's rows it reads.
bool is_context_copy(std::string_view parameter) {
    return parameter.ends_with("/attention/context_key") ||
           parameter.ends_with("/attention/context_value");
}

// A matrix's part in a layer of routed experts: ".../moe/router", ".../mlp/shared_up",
// ".../moe/shared/gate". NemoChonk's shared expert follows its routed ones (pass_nemochonk.cu).
MoePart moe_part_of(std::string_view parameter, std::string_view model_type) {
    if (model_type == "nemochonk") { return MoePart::None; }
    if (parameter.ends_with("/router")) { return MoePart::Router; }
    return parameter.find("/shared") != std::string_view::npos ? MoePart::Shared : MoePart::None;
}

// The side of a hyper-connection mix a matrix is: ".../hc_ffn/down_inject" (or "down", its inject
// rows apart), ".../hc_ffn/up".
MixPart mix_part_of(std::string_view parameter) {
    if (parameter.find("/hc_") == std::string_view::npos) { return MixPart::None; }
    if (parameter.ends_with("/down_inject") || parameter.ends_with("/down")) {
        return MixPart::Down;
    }
    return parameter.ends_with("/up") ? MixPart::Up : MixPart::None;
}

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

// One physical slice of a tensor: (object index, first element, end element).
using Slice = std::tuple<std::size_t, std::uint64_t, std::uint64_t>;

struct Sums {
    double bytes = 0, params = 0, expert_bytes = 0, expert_params = 0;
    double expert_run = 0;             // the experts' parameters, once a run of their layer
    double recurrent = 0;             // PassFacts::recurrent
    std::vector<LinearGroup> linears; // its matrices by shape, the output head marked
    // The matrix of `linears` the slices of a published one went to (published_matrix, its format
    // and activations).
    std::map<std::tuple<std::string, std::string, bool>, std::size_t> published;
};

// Adds the slices `binding` holds that `seen` has not counted; `a16`: read with BF16 activations.
// `published`: the matrix it is a slice of (published_matrix). The columns of its matrix, 0 where
// every slice was counted before. `runs`: of its layer in a pass (LayerLoop).
std::uint64_t add(const Directory& dir, const Binding& binding, bool expert, bool head, bool a16,
                  MoePart moe, MixPart mix, const std::string& published, std::set<Slice>& seen,
                  Sums& sums, std::int32_t runs = 1) {
    std::uint64_t columns = 0;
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
            sums.expert_run += runs * values;
        } else {
            sums.bytes += runs * bytes;
            sums.params += runs * values;
        }
        // Every matrix a linear group (#1526: the joint verify's curve prices the target's dense
        // linears by their shapes, as the registry's facts list them), the head marked; a vector (a
        // norm, a bias, the one row that scores a shared expert) is none.
        const auto k = t.shape.empty() ? 0 : std::int64_t(t.shape.back());
        const auto n = k > 0 ? std::int64_t(values) / k : 0;
        if (head || !published.empty() || (t.shape.size() >= 2 && n > 1)) {
            columns = t.shape.back();
            if (!published.empty()) {
                const auto [at, first] =
                    sums.published.try_emplace({published, t.format, a16}, sums.linears.size());
                if (!first) {
                    sums.linears[at->second].n += n;
                    continue;
                }
            }
            sums.linears.push_back(LinearGroup{.format = facts_format(t.format),
                                               .n      = n,
                                               .k      = k,
                                               .count  = runs,
                                               .head   = head,
                                               .expert = expert,
                                               .a16    = a16,
                                               .moe    = moe,
                                               .mix    = mix});
        }
    }
    return columns;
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
    p.bytes     = s.bytes;
    p.params    = s.params;
    p.recurrent = s.recurrent;
    // The same shape read again (each layer's copy) is one group of its count.
    for (const LinearGroup& g : s.linears) {
        const auto same = std::find_if(p.linears.begin(), p.linears.end(), [&](const auto& o) {
            return o.format == g.format && o.n == g.n && o.k == g.k && o.head == g.head &&
                   o.expert == g.expert && o.a16 == g.a16 && o.moe == g.moe && o.mix == g.mix;
        });
        if (same != p.linears.end()) {
            same->count += g.count;
        } else {
            p.linears.push_back(g);
        }
    }
    if (s.expert_bytes > 0) {
        p.expert_bytes  = s.expert_bytes;
        p.expert_params = s.expert_params;
        p.expert_runs   = s.expert_run / s.expert_params;
        p.experts =
            config_int(config, {"num_experts", "num_local_experts", "n_routed_experts"}, fallback);
        p.experts_used =
            config_int(config, {"num_experts_per_tok", "experts_per_token", "top_k"}, fallback);
        if (p.experts <= 0 || p.experts_used <= 0) { // routed without a known split: read whole
            p.bytes += p.expert_bytes;
            p.params += p.expert_params;
            p.expert_bytes = p.expert_params = 0;
            p.expert_runs                    = 1;
            p.experts = p.experts_used = 0;
        }
    }
    return p;
}

LayerLoop loop_of(const Json& config) {
    const auto loop = config.find("loop_config");
    if (loop == config.end() || !loop->is_object()) { return {}; }
    return {.first  = loop->value("core_start", std::int64_t{0}),
            .end    = loop->value("core_end", std::int64_t{0}),
            .passes = loop->value("num_passes", 1)};
}

// The layer of a parameter ("text/layers/7/..."), -1 outside them.
std::int64_t layer_of(std::string_view parameter) {
    constexpr std::string_view kLayers = "/layers/";
    const auto at                      = parameter.find(kLayers);
    std::int64_t layer                 = -1;
    if (at != std::string_view::npos) {
        const auto number = parameter.substr(at + kLayers.size());
        std::from_chars(number.data(), number.data() + number.size(), layer);
    }
    return layer;
}

// Every matrix of `dir`, whose target is of `model_type`, summed by the component whose input it
// reads, the output head also apart (`head`: wherever it is read). A proposal head
// ("proposal/...") is ProposalRows' business.
void collect(const Directory& dir, std::string_view model_type, std::map<std::string, Sums>& sums,
             Sums& head) {
    std::map<std::string, std::set<Slice>> seen;
    std::set<Slice> head_seen;
    std::map<std::string, LayerLoop> loops;
    for (const auto& [name, component] : dir.components) {
        loops[name] = loop_of(component.config);
    }
    for (const auto& [key, use] : dir.uses) {
        const auto& parameter = use.parameter;
        const auto binding    = dir.bindings.find(parameter);
        if (binding == dir.bindings.end() || component_of(parameter) == "proposal" ||
            is_context_copy(parameter)) {
            continue;
        }
        const std::string reader(component_of(use.input));
        const bool output_head = is_output_head(parameter);
        const bool a16         = use.activation_policy == artifact::ActivationPolicy::A16Only;
        if (output_head) {
            add(dir, binding->second, false, true, a16, MoePart::None, MixPart::None, {}, head_seen,
                head);
        }
        Sums& own          = sums[reader];
        const auto columns = add(dir, binding->second, is_routed_expert(parameter), output_head,
                                 a16, moe_part_of(parameter, model_type), mix_part_of(parameter),
                                 published_matrix(parameter, model_type), seen[reader], own,
                                 loops[reader].runs(layer_of(parameter)));
        if (is_recurrent_output(parameter)) { own.recurrent += double(columns); }
    }
}

PassFacts head_pass_of(const Sums& head) {
    PassFacts p;
    p.bytes   = head.bytes;
    p.params  = head.params;
    p.linears = head.linears;
    return p;
}

// `s` without its output head (a drafter's round reads the target's head apart).
Sums without_head(Sums s, const Sums& head) {
    s.bytes -= head.bytes;
    s.params -= head.params;
    std::erase_if(s.linears, [](const LinearGroup& g) { return g.head; });
    return s;
}

// A drafter's pass as the engine runs it: its Q8 projections take eight-bit activations whatever
// their uses record (ops::drafter_linear_policy).
PassFacts drafter_pass_of(const Sums& s, const Json& config, const Json* fallback = nullptr) {
    PassFacts p = pass_of(s, config, fallback);
    for (LinearGroup& g : p.linears) {
        if (!g.head && format_of_facts(g.format) == QType::Q8_G32_FP16) { g.a16 = false; }
    }
    return p;
}

// A DFlash pass's block (config block_size; a built-in component without one runs 16,
// convert/drafters.cpp pins it so). 0 outside [1, 16].
std::int32_t block_of(const Json& config) {
    const auto block = config.value("block_size", 16);
    return block >= 1 && block <= 16 ? block : 0;
}

// A DFlash2 drafter's own artifact has a DFlash one's model type and its own architecture
// (convert/qwen3_5.cpp, gemma4.cpp, gguf_model.cpp).
bool drafts_dflash2(const Json& config) {
    const auto names = config.find("architectures");
    return names != config.end() && names->is_array() &&
           std::find(names->begin(), names->end(), "DFlash2DraftModel") != names->end();
}

} // namespace

// round_cost.cpp head_over_rows keeps the rows of a GGUF's head ("gguf:...") in its own format.
std::string facts_format(const std::string& stored) {
    constexpr std::string_view ggml = "ggml_";
    if (!stored.starts_with(ggml)) { return stored; }
    std::string type = stored.substr(ggml.size());
    for (auto& c : type) { c = static_cast<char>(std::toupper(static_cast<unsigned char>(c))); }
    return "gguf:" + type;
}

namespace {

bool drafter_name(std::string_view n) { return n == "mtp" || n == "dflash" || n == "dflash2"; }

// The target: "text", else the one component that names no target and is no drafter (a built-in
// DFlash component records no target either); "" for none.
std::string target_of(const Directory& dir) {
    if (dir.components.contains("text")) { return "text"; }
    for (const auto& [name, component] : dir.components) {
        if (!component.target && !drafter_name(name)) { return name; }
    }
    return {};
}

} // namespace

std::string target_model_type(const Directory& dir) {
    const std::string target = target_of(dir);
    return target.empty() ? target
                          : dir.component(target).config.value("model_type", std::string());
}

std::optional<RoundFacts>
artifact_round_facts(const Directory& dir, std::span<const artifact::Directory* const> separate) {
    const std::string target = target_of(dir);
    if (target.empty()) { return std::nullopt; }

    const std::string model_type = target_model_type(dir);
    // A family that drafts a block drafter's whole block for one request (DraftFacts::rows).
    const bool whole_block = engine_support(model_type).dflash_block_width;
    std::map<std::string, Sums> sums;
    Sums head;
    collect(dir, model_type, sums, head);
    const auto t = sums.find(target);
    if (t == sums.end() || t->second.bytes <= 0) { return std::nullopt; }

    RoundFacts out;
    out.head_keeps            = engine_support(model_type).head_keeps;
    out.target                = pass_of(t->second, dir.component(target).config);
    const PassFacts head_pass = head_pass_of(head);
    if (head_pass.bytes > 0) { out.head = head_pass; }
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
        if (std::any_of(own.linears.begin(), own.linears.end(),
                        [](const LinearGroup& g) { return g.head; })) {
            own.bytes -= head.bytes;
            own.params -= head.params;
            std::erase_if(own.linears, [](const LinearGroup& g) { return g.head; });
        }
        d.pass = drafter_pass_of(own, config, &dir.component(target).config);
        with_head(d);
        if (name == "mtp") {
            d.rows      = 1;
            d.per_draft = true;
        } else {
            d.rows = whole_block ? block_of(config) : 0;
            if (whole_block && d.rows == 0) { continue; }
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
        collect(*drafter, type, parts, own_head);
        Sums all;
        for (const auto& [reader, s] : parts) {
            all.bytes += s.bytes;
            all.params += s.params;
            all.expert_bytes += s.expert_bytes;
            all.expert_params += s.expert_params;
            all.expert_run += s.expert_run;
            all.recurrent += s.recurrent;
            all.linears.insert(all.linears.end(), s.linears.begin(), s.linears.end());
        }
        if (all.bytes <= 0) { continue; }
        DraftFacts d;
        std::string mode;
        if (type == "dflash" || type == "gemma4_dflash") {
            // The target's head scores the drafted rows once a round
            // (models/speculation/dflash.cpp).
            d.pass = drafter_pass_of(without_head(all, own_head), config);
            d.rows = whole_block ? block_of(config) : 0;
            if (whole_block && d.rows == 0) { continue; }
            d.per_draft = false;
            with_head(d);
            mode = drafts_dflash2(config) ? "dflash2" : "dflash";
        } else if (type == "gemma4_assistant") {
            // Its own head over the shortlist it stores, per draft, part of its pass.
            d.pass      = drafter_pass_of(all, config);
            d.rows      = 1;
            d.per_draft = true;
            mode        = "mtp";
        } else if (type == "nemotron_h_mtp") {
            // Its layers and experts per draft; the target's head per draft when it has none.
            d.pass      = drafter_pass_of(all, config);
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

std::optional<RoundFacts> artifact_round_facts(const std::filesystem::path& artifact,
                                               const std::vector<std::filesystem::path>& separate) {
    const artifact::Reader target(artifact);
    std::vector<artifact::Reader> attached;
    for (const auto& path : separate) {
        try {
            attached.emplace_back(path);
        } catch (const std::exception&) {}
    }
    std::vector<const Directory*> directories;
    for (const auto& reader : attached) { directories.push_back(&reader.directory()); }
    return artifact_round_facts(target.directory(), directories);
}

} // namespace ninferno::spec
