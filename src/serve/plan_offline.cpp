#include "serve/plan_offline.h"

#include "artifact/reader.h"
#include "convert/acquire.h"
#include "convert/cache.h"
#include "convert/drafters.h"
#include "convert/fetch.h"
#include "convert/gguf_headers.h"
#include "convert/gguf_model.h"
#include "convert/mtp_sidecar.h"
#include "convert/safetensors.h"
#include "convert/support.h"
#include "core/quant_label.h"
#include "product/plan/plan_cached.h"
#include "product/plan/plan_choice.h"
#include "product/plan/plan_facts.h"
#include "product/plan/plan_quants.h"
#include "serve/generation_service.h"
#include "spec/fingerprint.h"
#include "spec/pairs.h"
#include "spec/registry.h"
#include "spec/gpu_identity.h"

#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <memory>
#include <regex>
#include <set>
#include <stdexcept>
#include <tuple>

namespace ninferno::serve {

namespace {

namespace fs = std::filesystem;
using Json   = nlohmann::json;

// What a model is before its weights: its facts at one quantization (the shape every one shares)
// and, for a hub repository, every quantization's listing.
struct ModelRead {
    product::PlanSourceFacts facts;
    std::vector<product::QuantListing> listing; // empty for a single file or artifact
    std::string source, kind;                   // kind: hub | gguf | checkpoint | artifact
    std::string repo;                           // a hub id
    std::string revision;                       // its revision asked for ("": main)
    bool gguf = false;
    fs::path artifact; // a .ninferno file
    std::string quant; // the quantization the facts were read at ("" for a single model)
    // The weights the facts were read at (spec::weights_identity of their files' digests): the key
    // of the lab's speculation pairs. "" when the listing gives no digest for one of them.
    std::string weights;
    std::string commit; // the commit the hub listing was read at ("" unknown)
    // The repository's GGUF models that a start takes only by name (convert::RepoQuant::by_name).
    std::vector<std::string> by_name;
};

std::string weights_of(const convert::RepoQuant& q) { return spec::weights_identity(q.digests()); }

// A split GGUF's last part's bytes (0: one file), where a Qwen4 quantization keeps its per-layer
// token table (product::row_host_table).
std::uint64_t last_part_bytes(const convert::RepoQuant& q) {
    if (q.format != "gguf" || q.files.size() < 2) { return 0; }
    // The parts' names differ in their -0000N- index alone: the last one sorts last.
    return std::max_element(q.files.begin(), q.files.end(),
                            [](const auto& a, const auto& b) { return a.path < b.path; })
        ->size;
}

std::string ascii_lower(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return text;
}

// The local GGUF and cache reads shared with ninferno-ui (product/plan/plan_cached.h).
using product::local_gguf_bytes;
using product::local_tensor_table;
using product::tables_of_cached;

// The GGUF quantizations of a hub repository already in this process's hub cache (the root the
// fetch and a start take: convert::default_hub_cache, HF_HUB_CACHE).
std::map<std::string, fs::path> cached_quants(const std::string& repo,
                                              const std::string& revision) {
    return product::cached_quants(convert::default_hub_cache(), convert::FetchOptions{}.hub, repo,
                                  revision);
}

std::uint64_t safetensors_bytes(const fs::path& dir) {
    std::uint64_t total = 0;
    for (const auto& entry : fs::directory_iterator(dir)) {
        if (ascii_lower(entry.path().extension().string()) == ".safetensors" &&
            entry.path().filename().string().find('/') == std::string::npos) {
            total += entry.file_size();
        }
    }
    return total;
}

// The facts of a checkpoint directory's or a hub repository's safetensors weights: from the tensors
// their headers list (`visit` calls its argument with each), else, where one cannot be read, from
// the files' size.
template <class Visit>
product::PlanSourceFacts checkpoint_facts(const Json& config, std::uint64_t file_bytes,
                                          const Visit& visit) {
    product::CheckpointBytes bytes;
    try {
        visit([&](const std::string& name, std::uint64_t size) { bytes.add(name, size); });
    } catch (const std::exception&) { bytes = {}; }
    return bytes.text > 0
               ? product::plan_facts_of_config(config, bytes)
               : product::plan_facts_of_config(config, file_bytes, runtime::WeightBasis::FileSize);
}

convert::FetchOptions fetch_options() {
    convert::FetchOptions fetch;
    return fetch;
}

// The bytes of the vision projector the start fetches beside a GGUF model under --vision (the same
// choice: convert::best_projector, every part of a split one); 0 when there is none.
std::uint64_t listed_projector_bytes(const std::vector<convert::RepoQuant>& quants) {
    std::vector<std::string> names;
    for (const auto& q : quants) {
        for (const auto& file : q.files) { names.push_back(file.path); }
    }
    const auto parts = convert::best_projector(names);
    std::uint64_t bytes = 0;
    for (const auto& q : quants) {
        // A projector file is a listing entry of its own (a sidecar), its bytes its own.
        if (q.files.size() == 1 &&
            std::find(parts.begin(), parts.end(), q.files.front().path) != parts.end()) {
            bytes += q.bytes;
        }
    }
    return bytes;
}

// --vision on a GGUF model: its projector's type, read from the projector's header (one range
// request), must be one the converter maps; otherwise the start would fail only after the
// download (#282). A projector the listing does not show, or a header the hub does not serve, is
// left to the start.
void check_listed_projector(const std::string& spec, const convert::FetchOptions& fetch,
                            const std::vector<convert::RepoQuant>& quants) {
    std::vector<std::string> names;
    for (const auto& q : quants) {
        for (const auto& file : q.files) { names.push_back(file.path); }
    }
    const auto parts = convert::best_projector(names);
    if (parts.empty()) { return; }
    std::string type;
    convert::FetchOptions ask = fetch;
    ask.quant.clear();
    ask.include = {parts.front()};
    try {
        type = convert::clip_projector_type(
            convert::fetch_gguf_header(spec, ask, 0, convert::GgufArrays::Short).file);
    } catch (const std::exception&) { return; }
    if (!type.empty() && !convert::clip_projector_supported(type)) {
        throw std::runtime_error(spec + " cannot be run with --vision: its projector " +
                                 parts.front() + " is of type '" + type +
                                 "', not supported yet (supported: " +
                                 convert::kSupportedClipProjectors + "); start it without --vision");
    }
}

// A hub GGUF quantization's own tensor table: its header read as read_hub reads one (nullopt: not
// read). What a row of the table prices (product::plan_quants_read).
std::optional<product::GgufTensorTable> hub_tensor_table(const std::string& spec,
                                                         const std::string& quant) {
    convert::FetchOptions fetch = fetch_options();
    fetch.quant                 = quant;
    try {
        const auto header = convert::fetch_model_header(spec, fetch, convert::GgufArrays::Short);
        return product::table_of_gguf_header(header.file, header.file_bytes);
    } catch (const convert::GgufUnreadable& error) {
        product::GgufTensorTable table;
        table.refused = error.what();
        return table;
    } catch (const std::exception&) { return std::nullopt; }
}

// A fine-tune's GGUF names the fine-tune as its base model, whose own model card names the model it
// was tuned from: one more step of the lineage (convert::plan_drafters matches the registry by it),
// taken only where the registry knows none of the bases named. Each step a model card's read;
// none offline.
void extend_lineage(std::vector<std::string>& bases, const convert::FetchOptions& fetch) {
    const auto& registry = spec::Registry::builtin();
    const auto known     = [&](const std::string& base) {
        return registry.by_repo(base) != nullptr || registry.by_lineage(base) != nullptr;
    };
    if (bases.empty() || std::any_of(bases.begin(), bases.end(), known)) { return; }
    const std::vector<std::string> named = bases;
    for (const auto& base : named) {
        try {
            for (auto& next : convert::hub_base_models(base, fetch)) {
                if (std::find(bases.begin(), bases.end(), next) == bases.end()) {
                    bases.push_back(std::move(next));
                }
            }
        } catch (const std::exception&) {}
    }
}

// The hub spec at the commit the listing was read at (a moving branch may advance between the
// listing and a header read: the tables are the listing's revision's).
std::string pinned_spec(const ModelRead& model) {
    return model.commit.empty() ? model.source : model.repo + "@" + model.commit;
}

// A hub repository: its listing and the facts at `quant` (the smallest GGUF when none is named).
// With `vision`, a GGUF model's facts count the projector the start fetches beside it.
ModelRead read_hub(const std::string& spec, const std::string& quant, bool vision,
                   bool template_given = false) {
    ModelRead out;
    out.kind                          = "hub";
    out.source                        = spec;
    convert::FetchOptions fetch       = fetch_options();
    // A model the engine does not run is not planned: the converter's own rules, from what the
    // hub shows before a download (convert/support.h). A hub not asked or not answering leaves
    // the listing below to fail or plan. The card read for it names the base models too.
    std::vector<std::string> base_models;
    {
        auto ask  = fetch;
        ask.quant = quant;
        std::optional<convert::SupportFacts> facts;
        try {
            facts = convert::hub_support_facts(spec, ask);
        } catch (const std::exception&) {}
        if (facts) {
            base_models = facts->base_models;
            if (template_given) { facts->chat_template = true; } // --chat-template
            if (const auto refusal = convert::serve_refusal(convert::model_support(*facts));
                !refusal.empty()) {
                throw std::runtime_error(spec + " cannot be run: " + refusal);
            }
        }
    }
    const auto listing                = convert::list_quants(spec, fetch);
    const auto& quants                = listing.quants;
    std::tie(out.repo, out.revision)  = convert::split_spec(spec, fetch);
    out.commit                        = listing.commit;
    std::optional<convert::RepoQuant> named; // the one --quant names (listed_quant_for)
    std::vector<const convert::RepoQuant*> headers; // the GGUF models to read the shape of
    const convert::RepoQuant* weights = nullptr;
    const convert::RepoQuant* native  = nullptr;
    for (const auto& q : quants) {
        if (q.by_name) {
            out.by_name.push_back(q.quant);
            if (quant.empty()) { continue; } // no row of the table, no choice of a start
        }
        out.listing.push_back({.quant           = q.quant,
                               .format          = q.format,
                               .bytes           = q.bytes,
                               .bits            = q.bits,
                               .drafter         = q.drafter,
                               .weights         = weights_of(q),
                               .last_part_bytes = last_part_bytes(q)});
        if (q.drafter) { continue; }
        if (q.format == "gguf") {
            if (quant.empty()) { headers.push_back(&q); }
        } else if (q.format == "safetensors") {
            weights = &q;
        } else if (q.format == "ninferno") {
            native = &q;
        }
    }
    // --quant: the GGUF model the fetch takes for it (convert::listed_quant_for: "Q4_K_M" takes
    // UD-Q4_K_M where that is the one, "4bit" the largest 4-bit model), throwing as the fetch does.
    if (!quant.empty() &&
        std::any_of(quants.begin(), quants.end(),
                    [](const auto& q) { return !q.drafter && q.format == "gguf"; })) {
        named   = convert::listed_quant_for(quants, quant, out.repo);
        headers = {&*named};
    }
    // No --quant: a revision with top-level safetensors weights is fetched as them, whatever GGUF
    // files it also holds (convert/fetch.cpp choose_files), so the plan is theirs.
    if (quant.empty() && weights != nullptr) {
        headers.clear();
        native = nullptr; // and not as a published .ninferno beside them
    }
    if (!headers.empty()) {
        // The smallest, and where this build does not read it or its header names no shape (no
        // model: an adapter, a part of one) the next, a few times over: that one is no choice.
        std::sort(headers.begin(), headers.end(),
                  [](const auto* x, const auto* y) { return x->bytes < y->bytes; });
        const convert::RepoQuant* header = nullptr;
        const std::size_t tries          = std::min<std::size_t>(headers.size(), 4);
        for (std::size_t i = 0; i < tries && !(header != nullptr && out.facts.model.known()); ++i) {
            const convert::RepoQuant& q = *headers[i];
            const auto row              = [&](const product::QuantListing& l) {
                return !l.drafter && l.quant == q.quant;
            };
            fetch.quant = q.quant;
            try {
                const auto file  = convert::fetch_model_header(spec, fetch).file;
                const auto facts = product::plan_facts_of_gguf(file, q.bytes);
                if (header == nullptr || facts.model.known()) {
                    header    = &q;
                    out.facts = facts;
                }
                if (!facts.model.known() && tries > 1) { std::erase_if(out.listing, row); }
            } catch (const convert::GgufUnreadable& error) {
                if (i + 1 == tries && header == nullptr) { throw; }
                for (auto& l : out.listing) {
                    if (row(l)) { l.table.emplace().refused = error.what(); }
                }
            }
        }
        out.gguf    = true;
        out.quant   = header->quant;
        out.weights = weights_of(*header);
        fetch.quant             = header->quant;
        out.facts.shape.weights = out.weights;
        // The GGUF's own base model first, else the model card's; a fine-tune's one step further
        // (extend_lineage).
        if (out.facts.shape.base_models.empty()) { out.facts.shape.base_models = base_models; }
        extend_lineage(out.facts.shape.base_models, fetch);
        if (vision) {
            check_listed_projector(spec, fetch, quants);
            out.facts.model.vision_bytes = listed_projector_bytes(quants);
        }
        // The quantization read prices its own tensors in the table.
        for (auto& l : out.listing) {
            if (!l.drafter && l.format == "gguf" && l.quant == header->quant) {
                l.table = product::gguf_tensor_table(out.facts);
            }
        }
        return out;
    }
    if (!quant.empty()) {
        throw std::runtime_error(spec + ": no GGUF quantization " + quant + " in the listing");
    }
    if (native != nullptr) {
        // The engine's own artifact: its manifest names the base model's config.
        const Json manifest    = convert::fetch_repo_json(spec, fetch, "artifact-manifest.json");
        const std::string base = manifest.value("source", Json::object())
                                     .value("base", Json::object())
                                     .value("repo_id", out.repo);
        out.facts = product::plan_facts_of_config(convert::fetch_config(base, fetch), native->bytes,
                                                  runtime::WeightBasis::FileSize);
        out.quant   = native->quant;
        out.weights = weights_of(*native);
        out.listing.clear();
        return out;
    }
    if (weights != nullptr) {
        const Json config = convert::fetch_config(spec, fetch);
        out.facts         = checkpoint_facts(config, weights->bytes, [&](const auto& add) {
            convert::FetchPlan files;
            files.repo   = out.repo;
            files.commit = out.commit;
            files.files  = weights->paths();
            convert::visit_safetensors(files, fetch,
                                               [&](const std::string& name, const std::string&,
                                           std::uint64_t bytes) { add(name, bytes); });
        });
        // The files' MTP bytes, unless the facts price a converted MTP block (Qwen4's checkpoint
        // runs as its default recipe converts it).
        if (out.facts.model.mtp_bytes == 0) { out.facts.model.mtp_bytes = weights->mtp_bytes; }
        out.facts.shape.base_models = base_models;
        extend_lineage(out.facts.shape.base_models, fetch);
        out.weights               = weights_of(*weights);
        // MTP layers are what the weights hold, declared or not: a part of their own
        // (model_mtp.safetensors), else what the weight index lists, as the converter finds them
        // (convert::sharded_checkpoint_mtp) whatever the number of weight files; no index to
        // read: the declaration.
        if (weights->mtp_bytes > 0) {
            out.facts.shape.builtin_mtp = true;
        } else {
            Json index;
            try {
                index = convert::fetch_repo_json(spec, fetch, "model.safetensors.index.json");
            } catch (const std::exception&) {}
            if (index.is_object()) {
                out.facts.shape.builtin_mtp = convert::sharded_checkpoint_mtp(config, index);
            }
        }
        out.listing.clear();
        return out;
    }
    throw std::runtime_error(spec + " holds neither GGUF models nor safetensors weights");
}

ModelRead read_model(const ServeOptions& options) {
    const std::string& name = options.model_source;
    std::error_code error;
    ModelRead out;
    out.source = name;
    if (fs::exists(name, error)) {
        const fs::path path(name);
        // A checkpoint or GGUF file the engine does not run is not planned (convert/support.h).
        if (convert::is_convertible(name)) {
            auto facts = convert::local_support_facts(path);
            if (!options.chat_template_path.empty()) { facts.chat_template = true; } // --chat-template
            if (const auto refusal = convert::serve_refusal(convert::model_support(facts));
                !refusal.empty()) {
                throw std::runtime_error(name + " cannot be run: " + refusal);
            }
        }
        if (fs::is_directory(path)) {
            if (!fs::exists(path / "config.json")) {
                throw std::runtime_error(name + " has no config.json to plan from");
            }
            std::ifstream in(path / "config.json");
            const Json config = Json::parse(in);
            out.kind          = "checkpoint";
            out.facts = checkpoint_facts(config, safetensors_bytes(path), [&](const auto& add) {
                const convert::Checkpoint files(path);
                for (const auto& [name, tensor] : files.tensors()) { add(name, tensor.bytes); }
            });
            // What the converter finds (convert::checkpoint_mtp): the weights' own MTP part, the
            // index, or the one weight file's header; else the declaration.
            out.facts.shape.builtin_mtp = convert::checkpoint_mtp(path, config);
            out.facts.shape.base_models = convert::readme_base_models(path / "README.md");
            return out;
        }
        if (ascii_lower(path.extension().string()) == ".gguf") {
            out.kind  = "gguf";
            out.gguf  = true;
            out.facts = product::plan_facts_of_gguf(convert::read_model_header(path),
                                                    local_gguf_bytes(path));
            return out;
        }
        out.kind     = "artifact";
        out.artifact = path;
        out.facts    = product::plan_facts_of_artifact(path);
        return out;
    }
    if (!convert::is_repository_spec(name)) {
        throw std::runtime_error("'" + name + "' is neither a file or directory nor a hub id");
    }
    return read_hub(name, options.quant, options.enable_vision,
                    !options.chat_template_path.empty());
}

// The quantization label a plan reads a bit class from (spec::label_bits): a hub listing's, or a
// local GGUF's file name ("Qwen3.5-9B-UD-IQ2_M.gguf"), which names it the same way.
std::string quant_label_of(const ModelRead& model) {
    if (!model.quant.empty() || model.kind != "gguf") { return model.quant; }
    return fs::path(model.source).stem().string();
}

// The axes the user pinned with flags (the configuration choice picks the others).
product::ChoicePins pins_of(const ServeOptions& options) {
    return {.kv          = options.kv_cache.has_value(),
            .activations = options.activations_given,
            .state       = options.recurrent_state.has_value(),
            .ring        = options.sliding_kv_given,
            .chunk       = options.prefill_chunk_explicit};
}

// --drafter REPO (ServeOptions::named_drafter) checked against a hub model read without its weights
// (convert::check_named_drafter: the drafter's config and tokenizer, never its weights). nullopt
// without one, for a model not on the hub, or a converted drafter file (the explicit --drafter).
std::optional<convert::PlannedDrafter> named_check(const ServeOptions& options,
                                                   const ModelRead& model) {
    if (options.named_drafter.empty() || model.kind != "hub") { return std::nullopt; }
    const auto named = convert::parse_named_drafter(options.named_drafter);
    if (!named) { return std::nullopt; }
    const convert::FetchOptions fetch = fetch_options();
    // The tokenizer the conversion will carry: a drafter of the same vocabulary size and other
    // tokens is refused here, before any download.
    const auto vocabulary = convert::hub_vocab_fingerprint(
        pinned_spec(model), model.quant, model.gguf, model.facts.shape.base_models, fetch);
    const product::PlannedTarget target{.repo              = model.repo,
                                        .facts             = model.facts,
                                        .gguf              = model.gguf,
                                        .commit            = model.commit,
                                        .vocab_fingerprint = vocabulary.value,
                                        .pruned_tokens     = vocabulary.pruned};
    return convert::check_named_drafter(product::drafter_target_of(target), *named, fetch);
}

// The registry drafter of the model a checked named drafter is (convert::registry_equivalent: the
// same repository, or byte-identical weights by their LFS digests); "" for another drafter.
std::string registry_own(const ModelRead& model, const convert::PlannedDrafter& named,
                         std::string* source = nullptr) {
    if (!named.compatible) { return {}; }
    const product::PlannedTarget target{
        .repo = model.repo, .facts = model.facts, .gguf = model.gguf, .commit = model.commit};
    const auto plan  = convert::plan_drafters(product::drafter_target_of(target));
    const auto fetch = fetch_options();
    const std::string name = convert::registry_equivalent(plan, named, &fetch);
    for (const auto& d : plan.drafters) {
        if (source != nullptr && d.decl.name == name) {
            *source = HubRevision{d.decl.repo, d.decl.revision}.id();
        }
    }
    return name;
}

// What the plan says of a named drafter: its kind, where it runs, whether it fits and why not,
// and its provenance.
Json named_json(const std::string& given, const convert::PlannedDrafter& d, bool own) {
    Json out{{"given", given},
             {"repo", d.decl.repo},
             {"revision", d.decl.revision},
             {"commit", d.commit},
             {"kind", d.decl.kind},
             {"name", d.decl.name},
             {"placement", d.decl.component.empty() ? "separate" : "component"},
             {"recipe", d.decl.recipe},
             {"compatible", d.compatible},
             {"checks", d.checks}};
    if (!d.compatible) {
        out["reason"] = d.reason;
    } else if (own) {
        out["provenance"] = "the registry's pinned drafter for this model: taken as declared, its "
                            "measurements stand";
    } else {
        out["provenance"] = "named with --drafter: its acceptance on this model is not measured; "
                            "priced at its kind's group prior (a fine-tune's acceptance) until a "
                            "calibration (ninferno-kit) measures it";
    }
    return out;
}

struct Planning {
    product::DryRunInputs inputs;
    std::optional<product::SpeculationSubject> subject;
    // A hub model's quantizations' subjects (inputs.subject_of), each made when first asked.
    std::shared_ptr<product::PlannedSubjects> subjects;
    // --drafter REPO checked against the model (named_check), or why it could not be checked.
    std::optional<convert::PlannedDrafter> named;
    std::string named_error;
    // The named drafter is the registry's own for the model (convert::add_named_drafter keeps it).
    bool named_is_registry = false;
    // A Qwen GGUF table's other quantizations' output heads (convert::gguf_quants_head_bytes),
    // read beside the MTP reads; invalid when not asked.
    std::shared_future<std::map<std::string, std::uint64_t>> heads;
};

// The inputs a server's options give for a model read without its weights.
Planning planning_of(const ServeOptions& options, const ModelRead& model,
                     const runtime::PlanDeviceFacts& device, const spec::GpuKey& gpu) {
    Planning out;
    out.inputs.device  = device;
    out.inputs.gpu     = gpu;
    out.inputs.options = engine_options_of(options);
    out.inputs.pins    = pins_of(options);
    out.inputs.ask     = product::SpeculationAsk{.automatic   = options.speculation_from_profile,
                                                 .given       = options.speculative,
                                                 .thinking    = options.enable_thinking.value_or(true),
                                                 .per_request = options.per_request_speculation,
                                                 .per_request_from_profile =
                                                     options.speculation_from_profile &&
                                                     !options.per_request_given,
                                                 .depth_from_profile = options.draft_tokens_from_model};
    // A chat thinks where the model's template does and the server does not switch it off.
    out.inputs.ask.thinking = out.inputs.ask.thinking && model.facts.shape.thinks;
    out.inputs.gpu.thinks   = out.inputs.ask.thinking;
    out.inputs.gpu.block_drafters =
        !runtime::host_table_on_disk(model.facts.model, device, out.inputs.options.host_table);
    if (!model.artifact.empty()) {
        out.subject =
            product::speculation_subject(model.artifact, out.inputs.gpu, options.spec_profile);
        // A drafter in a file of its own is uploaded beside the artifact: the one given
        // (--drafter), or the model's, which an explicit --spec takes as the start does.
        SpeculativeOptions& given = out.inputs.ask.given;
        if (!out.inputs.ask.automatic && given.drafter.empty()) {
            given.drafter = product::model_drafter(model.artifact, given.backend);
            out.inputs.options.speculative.drafter = given.drafter;
        }
        const std::uint32_t hidden = model.facts.model.hidden;
        const product::AttachedDrafterMemory drafter =
            given.drafter.empty() ? product::resolved_drafter_memory(*out.subject, hidden)
                                  : product::supplied_drafter_memory(given.drafter, hidden);
        out.inputs.drafter_bytes    = drafter.bytes;
        out.inputs.drafter_state    = drafter.state;
        out.inputs.drafter_geometry = drafter.assistant;
        return out;
    }
    // A quantization converted here with its drafters is started from that conversion, the
    // --with-drafters flag or not (convert::cached_conversion_with_drafters).
    product::PlannedSubjects::ConversionOf conversion_of;
    if (model.gguf) {
        conversion_of = [repo = model.repo, revision = model.revision, recipe = options.recipe,
                         vision = options.enable_vision](const std::string& quant) {
            return convert::cached_conversion_with_drafters(convert::default_hub_cache(), repo,
                                                            revision, quant, recipe, vision);
        };
    }
    // Each GGUF quantization's own MTP layers: the facts are the one file's read (model.quant).
    // Only for the table (no --quant): a named quantization plans its own file alone.
    product::PlannedSubjects::MtpOf mtp_of;
    if (model.gguf && !model.repo.empty() && options.quant.empty()) {
        // Every other GGUF quantization's, read together (a table plans them all).
        std::vector<std::string> others;
        for (const auto& q : model.listing) {
            if (!q.drafter && q.format == "gguf" && q.quant != model.quant) { others.push_back(q.quant); }
        }
        convert::read_gguf_headers(pinned_spec(model), fetch_options(), others);
        // A Qwen target's default proposal head is priced by each quantization's own head: their
        // 1 MiB header windows, read at the same time (and kept per commit), only where the
        // converter would add one.
        // Only where one is planned (Codex on #170: not for every Qwen table).
        if (product::default_proposal_possible(
                product::PlannedTarget{.repo = model.repo, .facts = model.facts, .gguf = model.gguf,
                                       .commit = model.commit},
                out.inputs.ask)) {
            // The parsed one's too where its header did not hold the head (a split model's part
            // 0 lists only its own tensors).
            std::vector<std::string> heads_of = others;
            if (model.facts.model.head_bytes == 0) { heads_of.push_back(model.quant); }
            out.heads = std::async(std::launch::async, [spec = model.commit.empty()
                                                                   ? model.repo
                                                                   : model.repo + "@" + model.commit,
                                                        others = std::move(heads_of),
                                                        facts = model.facts.model,
                                                        tied = model.facts.shape.tied_embeddings] {
                            return convert::gguf_quants_head_bytes(spec, fetch_options(), others,
                                                                   facts.gguf_data_offset,
                                                                   facts.hidden, facts.vocab, tied);
                        }).share();
        }
        auto read = std::make_shared<const std::map<std::string, std::optional<bool>>>(
            convert::gguf_quants_carry_mtp(
                model.commit.empty() ? model.repo : model.repo + "@" + model.commit, fetch_options(),
                others));
        mtp_of = [read](const std::string& quant) -> std::optional<bool> {
            const auto it = read->find(quant);
            return it == read->end() ? std::nullopt : it->second;
        };
    }
    try {
        out.named = named_check(options, model);
        if (out.named) {
            out.named->same_as    = registry_own(model, *out.named);
            out.named_is_registry = !out.named->same_as.empty();
        }
    } catch (const std::exception& error) { out.named_error = error.what(); }
    out.subjects = std::make_shared<product::PlannedSubjects>(
        product::PlannedTarget{
            .repo              = model.repo,
            .facts             = model.facts,
            .gguf              = model.gguf,
            .drafter_downloads = options.drafter_download != DrafterDownload::Off,
            .commit            = model.commit,
            .named_drafter     = out.named && out.named->compatible ? out.named : std::nullopt},
        gpu, std::move(conversion_of), options.spec_profile, std::move(mtp_of));
    // The model's facts are the file's of that label.
    out.subject = out.subjects->of(quant_label_of(model), model.weights, model.facts.round_facts);
    // The separate drafters' weights and a DFlash drafter's state, uploaded beside the target
    // where the speculation served drafts with one: a drafter file given (--drafter), which
    // drafts in place of the model's own, else the model's.
    const convert::FetchOptions fetch = fetch_options();
    const product::AttachedDrafterMemory drafter =
        options.speculative.drafter.empty()
            ? product::attached_drafter_memory(*out.subject, model.listing,
                                               model.facts.model.model_type,
                                               model.facts.model.hidden, &fetch)
            : product::supplied_drafter_memory(options.speculative.drafter,
                                               model.facts.model.hidden);
    out.inputs.drafter_bytes = drafter.bytes;
    out.inputs.drafter_state = drafter.state;
    out.inputs.drafter_geometry = drafter.assistant;
    out.inputs.proposal_planned       = drafter.proposal_planned;
    out.inputs.proposal_drafter       = drafter.proposal_drafter;
    // A repository's quantizations each have their weights, and the lab's pairs are of weights:
    // every row of the table resolves its own (the subject above is the one read).
    if (model.listing.size() > 1) { out.inputs.subject_of = out.subjects->lookup(); }
    return out;
}

// The automatic context a start that attaches the drafters plans (`with`) and the one it would
// plan without them (`without`); both 0 unless attaching them shrinks it.
struct AttachContexts {
    std::uint32_t with    = 0;
    std::uint32_t without = 0;
};

bool attaches_at(const product::PlanSourceFacts& facts, const product::DryRunInputs& at,
                 const ServeOptions& options, const std::string& label,
                 const product::PlannedSpeculation& planned,
                 const product::SpeculationSubject* alone, std::string* note = nullptr,
                 AttachContexts* contexts = nullptr);

// The log line of AttachContexts (#1508): the drafter's memory costs the automatic context this
// much, said where the start decides to attach it.
std::string context_cost_line(const AttachContexts& c) {
    return "drafters | automatic context " + std::to_string(c.with) + " with the drafter (" +
           std::to_string(c.without) + " without)";
}

// What the engine takes without --expert-offload (take_offload).
struct OffloadWeighed {
    std::string why; // the experts go to system RAM (product::offload_for_room, _for_price); "":
                     // they do not
    // The configuration choice of the start taken, made on the way; not `made`: none was.
    std::optional<product::ServedChoice> served;
    bool made = false;
};

// Without --expert-offload, whether the start planned by `inputs` keeps the experts in system RAM:
// `options` and `inputs` are then that start's. The cheap questions come first: whether the offload
// is one at all, then the room of the whole model at its least memory. Only a price needs the whole
// model's own choice, which a start that stays whole makes anyway.
OffloadWeighed take_offload(ServeOptions& options, const product::PlanSourceFacts& facts,
                            product::DryRunInputs& inputs, const std::string& label) {
    OffloadWeighed out;
    if (options.expert_offload_given || options.expert_offload != ExpertOffload::Off ||
        facts.model.routed_expert_bytes == 0 ||
        !runtime::expert_offload_family(facts.model.model_type)) {
        return out;
    }
    ServeOptions with                 = options;
    with.expert_offload               = ExpertOffload::Auto;
    product::DryRunInputs other       = inputs;
    const std::string drafter         = inputs.options.speculative.drafter;
    other.options                     = engine_options_of(with);
    other.options.speculative.drafter = drafter; // planning_of's
    const product::ChoicePins pins    = pins_of(options);
    const auto planned = [&](const product::DryRunInputs& at, product::PlannedSpeculation plan) {
        out.served = product::choose_at_weights(facts, at, pins, label);
        return out.served ? product::plan_at_choice(facts, at, *out.served, pins, std::move(plan))
                          : std::move(plan);
    };
    try {
        // The offload is weighed by its default axes: what its choice moves is small beside what
        // the rule asks for, and a start that stays whole need not make it.
        const auto there =
            product::start_plan(facts, other, product::plan_model(facts, other), label);
        if (there.pinned_expert_bytes == 0 || there.every_expert_held) { return out; }
        std::optional<product::StartPlan> own;
        const auto whole = [&] {
            if (!own) {
                own = product::start_plan(
                    facts, inputs, planned(inputs, product::plan_model(facts, inputs)), label);
            }
            return *own;
        };
        out.why = product::offload_for_room(product::start_at_least_memory(facts, inputs, pins),
                                            there, whole);
        if (out.why.empty()) {
            out.why  = product::offload_for_price(whole(), there);
            out.made = out.why.empty();
        }
        if (!out.why.empty()) {
            out.served.reset();
            options = std::move(with);
            inputs  = std::move(other);
        }
        return out;
    } catch (const std::exception&) { return {}; } // the start says what it cannot plan
}

} // namespace

std::string describe(const OffloadedFit& fit) {
    char host[64];
    std::snprintf(host, sizeof host, ", with %.1f GiB of experts in system RAM",
                  static_cast<double>(fit.host_bytes) / 1073741824.0);
    return (fit.quant.empty() ? std::string() : "--quant " + fit.quant + " ") +
           "--expert-offload auto holds " + runtime::describe_plan_rung(fit.rung, fit.concurrency) +
           host;
}

std::string offload_advice(ServeOptions options) {
    if (options.expert_offload != ExpertOffload::Off) { return ""; }
    options.plan_no_load   = true;
    options.expert_offload = ExpertOffload::Auto;
    try {
        const OfflinePlan plan = plan_without_load(options);
        return plan.offloaded ? describe(*plan.offloaded) : std::string();
    } catch (const std::exception&) { return ""; } // the refusal stands without it
}

std::string offload_instead(ServeOptions& asked) {
    if (asked.expert_offload_given || asked.expert_offload != ExpertOffload::Off) { return ""; }
    std::string holds = offload_advice(asked);
    if (!holds.empty()) { asked.expert_offload = ExpertOffload::Auto; }
    return holds;
}

OfflinePlan plan_without_load(const ServeOptions& asked,
                              std::optional<std::uint64_t> weight_bytes) {
    ServeOptions options = asked;
    // The choice, its plan and the plan shown now lay out many rungs alike: one memo of their
    // arenas (#1505).
    const runtime::ScopedPlanWorkspaceMemo memo;
    const artifact::ScopedDirectories directories; // and of the artifacts it reads
    runtime::PlanDeviceFacts device;
    spec::GpuKey gpu;
    // The CUDA error of a card that refused a context for another reason than memory (an exclusive
    // compute mode held by another process): `now` is planned at nothing and names it (#891).
    std::string refused_now;
    if (!options.plan_device.empty()) {
        std::string error;
        const auto board = product::plan_device_of_board(options.plan_device, &error);
        if (!board) { throw std::runtime_error("--plan-device: " + error); }
        device = *board;
        gpu    = product::gpu_key_of(device);
    } else {
        try {
            device = product::plan_device_of_cuda(
                options.device, true, runtime::plan_automatic_fit(engine_options_of(options)));
        } catch (const std::exception& measured) {
            // A busy card may have no memory left for a context (cudaSetDevice: out of memory),
            // yet its properties still name the board: the plan is the idle card's, with no free
            // memory now beside it (#285).
            try {
                device = product::plan_device_of_cuda(options.device, false);
            } catch (const std::exception&) {
                throw std::runtime_error(std::string("no GPU to plan for (") + measured.what() +
                                         "): name a board with --plan-device");
            }
            // The caller's reading of the free memory (--plan-free-now: ninferno-ui's NVML), so
            // `now` still says whether a start right now would fit (#891). Only where the card
            // refused for want of memory (PlanDeviceError of cudaErrorMemoryAllocation): a card
            // that refused otherwise (another process holds it in an exclusive compute mode) would
            // not start now whatever NVML says is free, so `now` is planned at nothing. Never more
            // than the card has (under MIG NVML reads the whole board, CUDA the slice).
            if (options.plan_free_now) {
                const auto* cuda         = dynamic_cast<const product::PlanDeviceError*>(&measured);
                const bool out_of_memory = cuda != nullptr && cuda->out_of_memory;
                // The cap first, then the context's reserve, as on a card that reads its own.
                device.free_bytes =
                    out_of_memory
                        ? product::plan_free_now_of_nvml(
                              std::min<std::uint64_t>(*options.plan_free_now, device.total_bytes),
                              device)
                        : 0;
                if (!out_of_memory) refused_now = measured.what();
            }
        }
        gpu = spec::gpu_identity(options.device).key;
    }
    gpu.streams     = options.max_concurrency; // the start's streams (spec::GpuKey::streams)
    gpu.activations = options.activations;
    gpu.stop_chains = options.speculative.stop_chains;
    gpu.thinks      = options.enable_thinking.value_or(true);
    ModelRead model = read_model(options);
    if (weight_bytes && !model.gguf) {
        model.facts = product::with_weights(model.facts, *weight_bytes, runtime::WeightBasis::FileSize);
    }
    // A quantization is chosen on an idle card of this GPU (as the fetch without --quant does:
    // the same card type, the same flags, the same file); the free memory now is reported beside.
    const bool table = model.kind == "hub" && model.gguf && options.quant.empty();
    // --plan-idle: any model's plan is the idle card's too, the free memory now beside it (#843).
    const std::optional<std::uint64_t> free_now = device.free_bytes;
    if (table || options.plan_idle) { device.free_bytes.reset(); }
    Planning planning       = planning_of(options, model, device, gpu);
    planning.inputs.subject = planning.subject ? &*planning.subject : nullptr;
    OfflinePlan out;
    // Without --expert-offload, the start that the engine takes by itself. A table of
    // quantizations is chosen from for the whole model.
    OffloadWeighed weighed;
    if (!table) {
        weighed         = take_offload(options, model.facts, planning.inputs, model.quant);
        out.offload_why = weighed.why;
    }
    // `now` of a card that refused a context otherwise than for memory: its reason is the
    // refusal, not the plan's at 0 bytes (reason_code_now card_refused, the CUDA message).
    const std::string refused_reason =
        "the card refuses a new CUDA context (" + refused_now +
        "): likely its compute mode, exclusive and held by another process, or prohibited";
    const auto name_refusal = [&] {
        if (refused_now.empty()) return;
        out.json["now"]["reason_code_now"]   = "card_refused";
        out.json["now"]["reason_params_now"] = {{"message", refused_now}};
        out.json["now"]["reason_now"]        = refused_reason;
    };
    const auto now_reason = [&](const product::PlannedSpeculation& at_now) {
        return refused_now.empty() ? at_now.plan.reason : refused_reason;
    };
    std::optional<product::QuantPlan> quants;
    product::PlannedSpeculation planned;
    product::PlanSourceFacts facts = model.facts;
    bool planned_at_row = false; // a table row's plan: at the row's choice already
    std::string planned_quant;              // and that row's quantization
    // A GGUF repository without --quant: every quantization and the largest that fits.
    if (model.kind == "hub" && model.gguf && options.quant.empty()) {
        // Each quantization's own output head where a default proposal head is planned: read
        // from its header (the parsed one's is the header row's).
        std::vector<product::QuantListing> listing = model.listing;
        if (planning.inputs.proposal_planned) {
            for (auto& q : listing) {
                if (q.quant == model.quant) { q.head_bytes = model.facts.model.head_bytes; }
            }
            // Every other GGUF row's head, read beside the MTP reads (planning_of).
            const std::map<std::string, std::uint64_t> heads =
                planning.heads.valid() ? planning.heads.get()
                                       : std::map<std::string, std::uint64_t>{};
            for (auto& q : listing) {
                if (const auto it = heads.find(q.quant); it != heads.end() && it->second != 0) {
                    q.head_bytes = it->second;
                }
            }
        }
        // As the start prices them (largest_fitting_hub_quant): the quantizations here by their files.
        tables_of_cached(listing, cached_quants(model.repo, model.revision));
        quants = product::plan_quants_read(model.facts, listing, planning.inputs,
                                           [&](const std::string& q) {
                                               return hub_tensor_table(pinned_spec(model), q);
                                           });
        const product::QuantRow* chosen = quants->chosen ? &quants->rows[*quants->chosen] : nullptr;
        if (chosen == nullptr) {
            // Nothing fits: the smallest supported one's plan says why.
            for (const auto& row : quants->rows) {
                if (row.candidate.supported &&
                    (chosen == nullptr || row.candidate.bytes < chosen->candidate.bytes)) {
                    chosen = &row;
                }
            }
        }
        if (chosen != nullptr) {
            planned        = chosen->planned;
            planned_quant  = chosen->listing.quant;
            planned_at_row = true;
            facts   = product::row_facts(model.facts, *chosen);
        } else {
            planned = product::plan_model(model.facts, planning.inputs);
        }
    } else {
        planned = product::plan_model(model.facts, planning.inputs);
    }
    // A pinned --activations mode the model's family does not run: the start refuses it, so the
    // plan does (product::activation_refusal), whatever the memory would hold.
    product::refuse_unrun_pins(facts, planning.inputs, planned);
    // The configuration choice at the chosen weights: what the start would pick for the axes left
    // automatic, and what every other value would change.
    std::string label = model.quant;
    if (quants && quants->chosen) { label = quants->rows[*quants->chosen].listing.quant; }
    const product::DryRunInputs at_chosen =
        quants && quants->chosen
            ? product::inputs_for(planning.inputs, quants->rows[*quants->chosen].listing)
            : planning.inputs;
    const auto served = weighed.made
                            ? std::move(weighed.served)
                            : product::choose_at_weights(facts, at_chosen, pins_of(options), label);
    // A start serves the choice's drafter (product::StartAxes::drafter) and storages: the plan
    // shown is of them (a table's row is planned there already: product::plan_quants).
    if (served && !planned_at_row) {
        planned = product::plan_at_choice(facts, at_chosen, *served, pins_of(options), planned);
    }
    const std::string source =
        model.source + (model.quant.empty() || quants ? std::string() : " " + model.quant);
    out.json = product::dry_plan_document(facts, source, model.kind, planning.inputs, planned,
                                          quants ? &*quants : nullptr);
    out.text = product::render_dry_plan_text(facts, source, planning.inputs, planned,
                                             quants ? &*quants : nullptr);
    if (quants && !model.by_name.empty()) {
        // What else the repository holds: a few names, the rest counted.
        constexpr std::size_t kNamed = 6;
        std::string names;
        for (std::size_t i = 0; i < std::min(model.by_name.size(), kNamed); ++i) {
            names += (i == 0 ? "" : ", ") + model.by_name[i];
        }
        if (model.by_name.size() > kNamed) {
            names += " and " + std::to_string(model.by_name.size() - kNamed) + " more";
        }
        out.text += "others | GGUF models here that only --quant NAME takes: " + names + "\n";
        out.json["by_name"] = model.by_name;
    }
    // The facts the plan stood on (tools/plan/bench_models.py records them for the bench-fits
    // test).
    out.json["source_facts"] = product::plan_facts_json(facts);
    out.fits = planned.plan.fits;
    if (!out.fits) { out.reason = planned.plan.reason; }
    // Routed experts by the geometry, not their bytes: a split GGUF's first part and a checkpoint's
    // config give no routed byte count before the download (Codex on #1600).
    out.expert_offload = facts.model.experts > 1 && facts.model.experts_used > 0 &&
                         runtime::expert_offload_family(facts.model.model_type);
    if (options.expert_offload != ExpertOffload::Off) {
        if (const runtime::DryRunRung* rung = planned.plan.chosen();
            rung != nullptr && planned.plan.expert_file_layers == 0 &&
            planned.plan.expert_pinned_bytes != 0) {
            out.offloaded = OffloadedFit{.quant       = "",
                                         .rung        = rung->rung,
                                         .concurrency = options.max_concurrency,
                                         .cache_mib   = planned.plan.expert_cache_mib.value_or(0),
                                         .host_bytes  = planned.plan.expert_pinned_bytes};
        }
    } else if (!out.fits && out.expert_offload && planned.plan.refused_code.empty()) {
        // What the card's memory refuses may fit with the experts in system RAM.
        ServeOptions with   = options;
        with.expert_offload = ExpertOffload::Auto;
        if (quants) { with.quant = planned_quant; }
        try {
            out.offloaded = plan_without_load(with, weight_bytes).offloaded;
        } catch (const std::exception&) {} // the plan stands without it
        if (out.offloaded) {
            out.offloaded->quant       = planned_quant;
            const OffloadedFit& fit    = *out.offloaded;
            out.json["fits_offloaded"] = {
                {"quant", fit.quant},
                {"context", fit.rung.max_context},
                {"concurrency", fit.concurrency},
                {"kv_tokens", std::uint64_t{fit.rung.kv_pages} * runtime::kAutomaticContextGrain},
                {"prefill_chunk", fit.rung.prefill_chunk},
                {"expert_cache_mib", fit.cache_mib},
                {"host_bytes", fit.host_bytes}};
            out.text += "offload| " + describe(fit) + "\n";
        }
    }
    if (!out.offload_why.empty()) {
        out.json["expert_offload_why"] = out.offload_why;
        out.text += "offload| " + out.offload_why + "\n";
    }
    if (served) {
        out.json["choice"] = product::choice_json(*served);
        out.text += product::choice_line(*served) + "\n";
    }
    // --drafter REPO: what the check found, before anything of it is downloaded.
    if (!options.named_drafter.empty()) {
        if (planning.named) {
            out.json["named_drafter"] =
                named_json(options.named_drafter, *planning.named, planning.named_is_registry);
            out.text += "drafter| --drafter " + options.named_drafter + ": " +
                        (!planning.named->compatible ? "refused: " + planning.named->reason
                         : planning.named_is_registry
                             ? "the registry's pinned " + planning.named->decl.kind +
                                   " drafter for this model (measured)"
                             : "a " + planning.named->decl.kind +
                                   " drafter that fits; acceptance on this model not measured "
                                   "(its kind's group prior; ninferno-kit calibrates it)") +
                        "\n";
        } else {
            const std::string why =
                !planning.named_error.empty()
                    ? planning.named_error
                    : std::string("--drafter REPO attaches to a hub model only");
            out.json["named_drafter"] =
                Json{{"given", options.named_drafter}, {"compatible", false}, {"reason", why}};
            out.text +=
                "drafter| --drafter " + options.named_drafter + ": not checked (" + why + ")\n";
        }
    }
    // Whether the start attaches the model's separate drafters (a download of their own) beside a
    // GGUF hub model, as largest_fitting_hub_quant and hub_start_attaches_drafters decide.
    if (model.kind == "hub" && model.gguf && at_chosen.subject != nullptr) {
        const std::string& weights = quants && quants->chosen
                                         ? quants->rows[*quants->chosen].listing.weights
                                         : model.weights;
        try {
            AttachContexts contexts;
            out.json["start_drafters"] =
                options.with_drafters ||
                (options.drafter_download != DrafterDownload::Off &&
                 attaches_at(facts, at_chosen, options, label, planned,
                             planning.subjects ? planning.subjects->alone(label, weights) : nullptr,
                             nullptr, &contexts));
            if (contexts.with != 0) {
                out.json["start_drafters_context"] = {{"with", contexts.with},
                                                      {"without", contexts.without}};
                out.text += context_cost_line(contexts) + "\n";
            }
        } catch (const std::exception&) {} // not planned: the start says why (drafters | ...)
    }
    // The free memory now (another process may hold some): would the pick start right now?
    if (table && free_now && quants && quants->pick) {
        const product::QuantRow& row             = quants->rows[quants->pick->index];
        // Under the row's ceiling when a start passes one (several streams, automatic context).
        const product::DryRunInputs listed       = product::inputs_for(planning.inputs, row.listing);
        const product::DryRunInputs at_row =
            row.launch_context != 0 && listed.options.max_context_automatic
                ? product::under_context_cap(listed, row.launch_context)
                : listed;
        const product::PlanSourceFacts at_weights =
            product::row_facts(model.facts, row);
        // The choice is made at the chosen row: there, its storages and the drafter it serves.
        const bool at_choice = served && quants->chosen && *quants->chosen == quants->pick->index;
        const product::PlannedSpeculation at_now = product::plan_now(
            at_weights, at_row, at_choice ? &*served : nullptr, pins_of(options), *free_now);
        out.json["device"]["free_now_bytes"] = *free_now;
        out.json["device"]["fits_now"]       = at_now.plan.fits;
        out.json["now"]                      = product::plan_now_json(at_now, *free_now);
        name_refusal();
        if (!at_now.plan.fits) {
            out.text += "now    | free now " +
                        std::to_string(*free_now / (std::uint64_t{1} << 20)) +
                        " MiB: " + row.listing.quant + " would not start right now (" +
                        now_reason(at_now) + ")\n";
        }
    } else if (!table && options.plan_idle && free_now) {
        // One model's idle plan: a start right now replays its choice at the free memory, as
        // ninferno-ui's plan of a local artifact says it (product::plan_now).
        const product::PlannedSpeculation at_now = product::plan_now(
            facts, planning.inputs, served ? &*served : nullptr, pins_of(options), *free_now);
        out.json["device"]["free_now_bytes"] = *free_now;
        out.json["device"]["fits_now"]       = at_now.plan.fits;
        out.json["now"]                      = product::plan_now_json(at_now, *free_now);
        name_refusal();
        if (!at_now.plan.fits) {
            out.text += "now    | free now " +
                        std::to_string(*free_now / (std::uint64_t{1} << 20)) +
                        " MiB: would not start right now (" + now_reason(at_now) + ")\n";
        }
    }
    return out;
}

namespace {

// Whether a start at these weights attaches the subject's separate drafters
// (product::start_attaches_drafters): the speculation it serves (the choice's at these weights,
// product::choose_at_weights, the drafter StartAxes serves; else the planned one) drafts with one,
// or a start without them (`alone`, PlannedSubjects::alone) would serve another.
bool attaches_at(const product::PlanSourceFacts& facts, const product::DryRunInputs& at,
                 const ServeOptions& options, const std::string& label,
                 const product::PlannedSpeculation& planned,
                 const product::SpeculationSubject* alone, std::string* note,
                 AttachContexts* contexts) {
    // A drafter file given (--drafter) drafts in place of the model's own.
    if (at.subject == nullptr || !options.speculative.drafter.empty()) { return false; }
    // The drafters are fetched for the start that follows, and it plans at the free memory it
    // reads (#1530). The idle card of the class plans less: 10.08 GiB on a headless 2080 Ti
    // that had 10.49 GiB free, where Gemma-12B's assistant serves at 8 x 8192 on the survival
    // rung (3.61 of 3.62 GiB after the weights). There it did not fit, and a start that drafts
    // at 2.1x plain decode for one request was served plain at every load. A card that cannot
    // be read now (busy, or a board named by --plan-device) keeps the idle card's plan.
    product::DryRunInputs at_start = at;
    if (!at.device.free_bytes && at.device.cuda_device >= 0) {
        try {
            at_start.device.free_bytes =
                product::plan_device_of_cuda(at.device.cuda_device, true,
                                             runtime::plan_automatic_fit(at.options))
                    .free_bytes;
        } catch (const std::exception&) {}
        // --prepare-only fetches for a start of another hour, on a card another model may hold now.
        if (options.prepare_only && at_start.device.free_bytes) {
            at_start.device.free_bytes =
                std::max(*at_start.device.free_bytes, runtime::plan_idle_free_bytes(at.device));
        }
    }
    const auto served_at = [&](const product::DryRunInputs& in,
                               const product::PlannedSpeculation& p) {
        const auto served = product::choose_at_weights(facts, in, pins_of(options), label);
        return served ? product::plan_at_choice(facts, in, *served, pins_of(options), p) : p;
    };
    // `planned` is the caller's, at the idle card: planned again where the free memory read now
    // differs (the choice may hold no candidate at the asked streams, and then the plan decides).
    const product::PlannedSpeculation with =
        served_at(at_start, at_start.device.free_bytes == at.device.free_bytes
                                ? planned
                                : product::plan_model(facts, at_start));
    // As the start without them plans: no separate drafter's weights beside the target.
    const auto bare_plan = [&] {
        product::DryRunInputs bare  = at_start;
        bare.subject                = alone;
        bare.subject_of             = nullptr;
        bare.drafter_bytes          = 0;
        bare.proposal_drafter       = {}; // a block drafter's share of the proposal head
        bare.drafter_state.reset();
        bare.drafter_geometry.reset();
        return served_at(bare, product::plan_model(facts, bare));
    };
    std::optional<product::PlannedSpeculation> without;
    if (alone != nullptr && !product::uses_attached_drafter(*at.subject, with.speculation)) {
        without = bare_plan();
    }
    const bool attach = product::start_attaches_drafters(
        *at.subject, with.speculation, without ? &without->speculation : nullptr, at.gpu.streams);
    if (attach && note != nullptr) { *note = drafter_gain_note(with.speculation); }
    // What attaching costs an automatic context (#1508): the drafter's weights and state take
    // memory the KV pool had, so the longest context the start plans may be shorter with it.
    if (attach && contexts != nullptr && alone != nullptr && options.max_context == 0) {
        if (!without) { without = bare_plan(); }
        const auto* at_with    = with.plan.chosen();
        const auto* at_without = without->plan.chosen();
        if (at_with != nullptr && at_without != nullptr &&
            at_without->rung.max_context > at_with->rung.max_context) {
            *contexts = {.with    = at_with->rung.max_context,
                         .without = at_without->rung.max_context};
        }
    }
    return attach;
}

// What the fetch is told and the launch pins (HubQuantChoice), with the rule's log lines.
HubQuantChoice choice_of(const product::QuantRow& row, const product::QuantPlan& plan,
                         const ServeOptions& options, const Planning& planning,
                         const product::PlanSourceFacts& facts,
                         const std::function<void(const std::string&)>& log) {
    HubQuantChoice out{.quant = row.listing.quant};
    const product::DryRunInputs at = product::inputs_for(planning.inputs, row.listing);
    AttachContexts contexts;
    out.drafters = attaches_at(
        product::row_facts(facts, row), at, options, row.listing.quant, row.planned,
        planning.subjects ? planning.subjects->alone(row.listing.quant, row.listing.weights)
                          : nullptr,
        &out.drafter_note, &contexts);
    if (log && contexts.with != 0) { log(context_cost_line(contexts)); }
    // An automatic context with several streams: the launch keeps the own context it was chosen
    // for (as ninferno-ui's does), never a pool the streams silently share.
    if (options.max_context == 0 && options.max_concurrency > 1 && row.launch_context != 0) {
        out.launch_context = row.launch_context;
        if (log) {
            const std::string cap = std::to_string(row.launch_context);
            const std::string each =
                "each of the " + std::to_string(options.max_concurrency) + " streams keeps ";
            log("quant | --max-context-cap " + cap + ": " +
                (row.drafter_context != 0
                     ? each + std::to_string(row.drafter_context) +
                           " tokens of its own beside the drafter (" + cap +
                           " only without one), and a request takes up to " + cap
                     : each + cap +
                           " tokens of its own (an automatic context would let them share one "
                           "pool; "
                           "a busy card still steps down)"));
        }
    }
    if (log && plan.pick && plan.pick->tier == runtime::QuantPickTier::Desktop &&
        &row == &plan.rows[plan.pick->index]) {
        log("quant | WARNING: " + row.listing.quant +
            " fits only by giving up the memory kept for the desktop: the screen may stutter");
    }
    return out;
}

} // namespace

std::optional<HubQuantChoice>
largest_fitting_hub_quant(const ServeOptions& options,
                          const std::function<void(const std::string&)>& log) {
    if (!options.quant.empty() || !convert::is_repository_spec(options.model_source)) {
        return std::nullopt;
    }
    const runtime::ScopedPlanWorkspaceMemo memo;
    const artifact::ScopedDirectories directories;
    const std::string repo = convert::split_spec(options.model_source, fetch_options()).first;
    const std::map<std::string, fs::path> cached =
        cached_quants(repo, convert::split_spec(options.model_source, fetch_options()).second);
    runtime::PlanDeviceFacts device;
    std::optional<spec::GpuKey> gpu;
    std::string no_gpu;
    try {
        // An idle card of this GPU's class: the same card type gets the same quantization.
        device = product::plan_device_of_cuda(options.device, false);
        gpu    = spec::gpu_identity(options.device).key;
        gpu->streams     = options.max_concurrency;
        gpu->activations = options.activations;
        gpu->stop_chains = options.speculative.stop_chains;
    } catch (const std::exception& e) { no_gpu = e.what(); }

    ModelRead model;
    try {
        model = read_hub(options.model_source, "", options.enable_vision,
                         !options.chat_template_path.empty());
    } catch (const std::exception& e) {
        // The hub cannot be reached: a quantization already here that fits is served (each
        // cached file planned from its own header); otherwise the choice is the user's, never a
        // default that ignores the card.
        if (!cached.empty() && gpu) {
            ModelRead local;
            local.kind     = "hub";
            local.repo     = repo;
            local.revision = convert::split_spec(options.model_source, fetch_options()).second;
            local.gguf  = true;
            bool shaped = false;
            for (const auto& [label, path] : cached) {
                std::error_code error;
                std::uint64_t bytes = 0;
                try {
                    if (ascii_lower(path.extension().string()) == ".gguf") {
                        bytes = local_gguf_bytes(path);
                        if (!shaped) {
                            local.facts = product::plan_facts_of_gguf(
                                convert::read_model_header(path), bytes);
                            shaped      = local.facts.model.known();
                        }
                    } else {
                        bytes = fs::file_size(path, error);
                        if (!shaped) {
                            local.facts = product::plan_facts_of_artifact(path);
                            shaped      = local.facts.model.known();
                        }
                    }
                } catch (const std::exception&) { continue; }
                local.listing.push_back({.quant  = label,
                                         .format = "gguf",
                                         .bytes  = bytes,
                                         .bits   = quant_label_bits(label).value_or(0)});
            }
            if (shaped) {
                tables_of_cached(local.listing, cached);
                Planning planning       = planning_of(options, local, device, *gpu);
                planning.inputs.subject = planning.subject ? &*planning.subject : nullptr;
                const product::QuantPlan plan =
                    product::plan_quants(local.facts, local.listing, planning.inputs);
                if (plan.pick) {
                    const product::QuantRow& row = plan.rows[plan.pick->index];
                    if (log) {
                        log("quant | can't reach the hub to choose a quant (" +
                            std::string(e.what()) + "); the cached " + row.listing.quant +
                            " fits: " + plan.rule + " (--quant LABEL takes another)");
                    }
                    return choice_of(row, plan, options, planning, local.facts, log);
                }
                convert::throw_as(e, repo + ": can't reach the hub to choose a quant (" + e.what() +
                                         "), and no cached one fits: " + plan.rule +
                                         "; pass --quant LABEL");
            }
        }
        if (log) { log(std::string("quant | the largest that fits is not planned: ") + e.what()); }
        return std::nullopt;
    }
    if (!model.gguf) { return std::nullopt; }
    // Safetensors weights beside the GGUF files: the fetch takes those (convert/fetch.cpp).
    for (const auto& q : model.listing) {
        if (q.format == "safetensors") { return std::nullopt; }
    }
    if (!gpu) {
        if (log) { log("quant | no GPU to plan for: " + no_gpu); }
        return std::nullopt;
    }
    // The shape could not be read: no plan before the download (the fetch's default).
    if (!model.facts.model.known()) {
        if (log) {
            log("quant | can't plan before download: the model's shape is not in its header "
                "(the fetch's default; --quant LABEL takes another)");
        }
        return std::nullopt;
    }
    Planning planning       = planning_of(options, model, device, *gpu);
    planning.inputs.subject = planning.subject ? &*planning.subject : nullptr;
    std::vector<product::QuantListing> listing = model.listing;
    tables_of_cached(listing, cached);
    const product::QuantPlan plan              = product::plan_quants_read(
        model.facts, listing, planning.inputs,
        [&](const std::string& q) { return hub_tensor_table(pinned_spec(model), q); });
    if (!plan.pick) {
        throw std::runtime_error(model.repo + ": " + plan.rule +
                                 " (nothing was downloaded; --quant LABEL takes one anyway, "
                                 "ninferno-serve " +
                                 model.repo + " --plan --no-load lists every quantization)");
    }
    const product::QuantRow& row = plan.rows[plan.pick->index];
    // A quantization already here that runs at the ask is kept: other flags never download
    // another file silently (product::cached_quant_to_keep).
    const product::QuantRow* kept = product::cached_quant_to_keep(
        plan, [&](const std::string& quant) { return cached.contains(quant); });
    if (kept != nullptr && kept != &row) {
        if (log) {
            if (plan.plain_largest_index && !product::quant_row_drafts(*kept)) {
                // The pick drafts; no cached one does here (#1437).
                log("quant | using the cached " + kept->listing.quant +
                    ", which decodes without speculation here; the pick at this ask is " +
                    row.listing.quant + ", with speculation (--quant " + row.listing.quant +
                    " downloads it)");
            } else if (runtime::quant_ranks_above(kept->candidate, row.candidate)) {
                // Larger than the pick (the pick is in an earlier tier: each stream its own
                // context, where the cached one only fits as a shared pool, or the reverse).
                log("quant | using the cached " + kept->listing.quant + " (" +
                    std::string(runtime::quant_fit_state_name(kept->fit.state)) +
                    " here); the rule's pick at this ask is " + row.listing.quant + " (--quant " +
                    row.listing.quant + " downloads it)");
            } else {
                log("quant | using the cached " + kept->listing.quant + "; " + row.listing.quant +
                    " would be larger (--quant " + row.listing.quant + " downloads it)");
            }
        }
        return choice_of(*kept, plan, options, planning, model.facts, log);
    }
    if (log) { log("quant | " + plan.rule + " (an estimate; --quant LABEL takes another)"); }
    return choice_of(row, plan, options, planning, model.facts, log);
}

NamedDrafterCheck
check_named_drafter_before_download(const ServeOptions& options,
                                    const std::function<void(const std::string&)>& log) {
    if (options.named_drafter.empty()) { return {}; }
    const ModelRead model = read_model(options);
    const auto checked    = named_check(options, model);
    if (!checked) { return {}; }
    if (!checked->compatible) {
        throw std::runtime_error("--drafter " + options.named_drafter + " does not fit " +
                                 model.repo + ": " + checked->reason);
    }
    std::string source;
    const std::string own = registry_own(model, *checked, &source);
    if (log && !own.empty()) {
        log("drafters | --drafter " + options.named_drafter + ": the registry's pinned " +
            checked->decl.kind + " drafter for " + model.repo + " (" + own +
            "), taken as declared: its measurements stand, the default conversion");
    } else if (log) {
        log("drafters | --drafter " + options.named_drafter + ": a " + checked->decl.kind +
            " drafter that fits " + model.repo + " (" +
            (checked->decl.component.empty() ? "a separate drafter" : "converted into the model") +
            "); its acceptance on this model is not measured: --spec auto prices it at its "
            "kind's group prior until a calibration (ninferno-kit) measures it");
    }
    return {.registry_drafter = own, .registry_source = source, .commit = checked->commit};
}

std::string drafter_gain_note(const product::SpeculationReport& with) {
    double gain = 0;
    if (const auto it = with.gains.find(with.label); it != with.gains.end()) {
        gain = it->second;
    } else {
        for (const auto* variant : {&with.without_thinking, &with.with_thinking}) {
            if (variant->has_value() && (*variant)->label == with.label &&
                (*variant)->speedup > 0) {
                gain = (*variant)->speedup;
                break;
            }
        }
    }
    if (gain <= 0) { return with.label + ", no speed-up measured for this card"; }
    char text[32];
    std::snprintf(text, sizeof(text), "%.2fx", gain);
    return with.label + ", " + text + " plain decode as measured";
}

bool hub_start_attaches_drafters(const ServeOptions& options,
                                 const std::function<void(const std::string&)>& log,
                                 std::string* note) {
    if (options.with_drafters) { return true; }
    if (options.quant.empty() || !convert::is_repository_spec(options.model_source)) {
        return false;
    }
    const runtime::ScopedPlanWorkspaceMemo memo;
    const artifact::ScopedDirectories directories;
    try {
        const runtime::PlanDeviceFacts device = product::plan_device_of_cuda(options.device, false);
        spec::GpuKey gpu                      = spec::gpu_identity(options.device).key;
        gpu.streams                           = options.max_concurrency;
        gpu.activations                       = options.activations;
        gpu.stop_chains                       = options.speculative.stop_chains;
        gpu.thinks                            = options.enable_thinking.value_or(true);
        const ModelRead model                 = read_model(options);
        if (!model.gguf || !model.facts.model.known()) { return false; }
        Planning planning       = planning_of(options, model, device, gpu);
        planning.inputs.subject = planning.subject ? &*planning.subject : nullptr;
        const product::PlannedSpeculation planned = product::plan_model(model.facts, planning.inputs);
        AttachContexts contexts;
        const bool attach = attaches_at(
            model.facts, planning.inputs, options, model.quant, planned,
            planning.subjects ? planning.subjects->alone(quant_label_of(model), model.weights)
                              : nullptr,
            note, &contexts);
        if (log && contexts.with != 0) { log(context_cost_line(contexts)); }
        return attach;
    } catch (const std::exception& e) {
        if (log) { log(std::string("drafters | not planned before the download: ") + e.what()); }
        return false;
    }
}

std::optional<product::StartAxes>
choose_served_axes(const ServeOptions& options, const std::function<void(const std::string&)>& log) {
    const product::ChoicePins pins = pins_of(options);
    // Every axis pinned and the drafter given (--spec): nothing left to choose.
    const bool pinned = pins.kv && pins.activations && pins.state && pins.ring && pins.chunk &&
                        !options.speculation_from_profile;
    if (pinned && options.expert_offload_given) { return std::nullopt; }
    runtime::PlanDeviceFacts device;
    spec::GpuKey gpu;
    try {
        device = product::plan_device_of_cuda(
            options.device, true, runtime::plan_automatic_fit(engine_options_of(options)));
        gpu         = spec::gpu_identity(options.device).key;
        gpu.streams = options.max_concurrency;
        gpu.activations = options.activations;
        gpu.stop_chains = options.speculative.stop_chains;
        gpu.thinks      = options.enable_thinking.value_or(true);
    } catch (const std::exception& e) {
        if (log) { log(std::string("not planned (no GPU facts: ") + e.what() + ")"); }
        return std::nullopt;
    }
    const runtime::ScopedPlanWorkspaceMemo memo;
    const artifact::ScopedDirectories directories;
    ServeOptions at_artifact = options;
    at_artifact.model_source = options.artifact_path;
    std::optional<product::ServedChoice> served;
    product::StartAxes axes;
    try {
        const ModelRead model   = read_model(at_artifact);
        Planning planning       = planning_of(at_artifact, model, device, gpu);
        planning.inputs.subject = planning.subject ? &*planning.subject : nullptr;
        OffloadWeighed weighed  = take_offload(at_artifact, model.facts, planning.inputs, "");
        axes.offload_why        = weighed.why;
        if (log && !axes.offload_why.empty()) {
            log(axes.offload_why + " (--expert-offload off keeps the whole model on the card)");
        }
        if (weighed.made) {
            served = std::move(weighed.served);
        } else if (!pinned) {
            served = product::choose_at_weights(model.facts, planning.inputs, pins);
        }
    } catch (const std::exception& e) {
        if (log) { log(std::string("not planned: ") + e.what()); }
        return std::nullopt;
    }
    if (log && served) { log(product::choice_line(*served).substr(9)); }
    if (!served || !served->choice.chosen) {
        return axes.offload_why.empty() ? std::nullopt : std::optional(std::move(axes));
    }
    std::string why  = std::move(axes.offload_why);
    axes             = product::start_axes(*served, pins);
    axes.offload_why = std::move(why);
    return axes;
}

} // namespace ninferno::serve
