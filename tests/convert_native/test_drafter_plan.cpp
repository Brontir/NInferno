// The drafter plan's rules that need no hub: a GGUF drafter that records no num_target_layers is
// held to the registry entry's layer count and its taps to the target's layers; a declared base
// model (lineage) matches only a target of the entry's geometry; the dense engine drafts only for
// the models it was validated on (a registry entry for it whose geometry the target has); a target
// of a listed repository with another layer count than the entry's (converted wrong) takes no
// drafter, not even a given one; the built-in Nemotron 3.5 Lightning entry by repository and by
// lineage; a Nemotron-H GGUF conversion that records no mapping version, at a depth no registry
// model has, takes no drafter, not even its built-in MTP layers, whatever its repository; a model
// no repository or lineage names takes the nearest registered model of its engine and vocabulary:
// all of it at the same shape, only the choices of its own MTP layers at a nearby one; a
// checkpoint the dense converter reads (gpt-oss) is described as the dense engine's; attaching
// is still to do while the manifest is missing or lists a published drafter as failed; a drafter
// that cannot be had leaves its place to the one an earlier start attached; builds of two GPU
// generations each serve their own file of a drafter from one manifest.
#include "convert/acquire.h"
#include "convert/drafters.h"

#include "artifact/fixture.h"
#include "spec/fingerprint.h"
#include "spec/manifest.h"
#include "support/temp_dir.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace cv   = ninferno::convert;
namespace spec = ninferno::spec;
using Json     = nlohmann::json;

namespace {

int failures = 0;

bool line_starts_warning(const std::string& line) { return line.starts_with("warning: "); }

std::string read_text(const std::filesystem::path& path) {
    std::ifstream stream(path);
    return {std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>()};
}

void expect(bool condition, const std::string& what, const std::string& detail = "") {
    if (!condition) {
        std::cerr << "FAIL: " << what << (detail.empty() ? "" : ": " + detail) << '\n';
        ++failures;
    }
}

const spec::Registry& builtin() { return spec::Registry::builtin(); }

const spec::Registry& registry() {
    static const spec::Registry out = spec::Registry::parse(R"({
      "schema": 1, "published": "test",
      "kinds": {"dflash": {"architectures": ["DFlashDraftModel", "MuseGlimmerAssistantModel"],
                           "recipe": "dflash_published"}},
      "models": [{"id": "muse", "engine": "dense",
                  "match": {"repos": ["org/muse", "org/muse-GGUF"], "lineage": ["org/muse"],
                            "geometry": {"hidden_size": 256, "num_hidden_layers": 4,
                                         "vocab_size": 1000}},
                  "drafters": [{"name": "dflash", "kind": "dflash", "repo": "org/muse-GGUF",
                                "revision": "70bf1b61ac09f91b24d39038091b41c582bc5d7a",
                                "gguf": "dflash-muse-Q4_K_M", "recipe": "dflash_published"}],
                  "profiles": [{"gpu_class": "gb203", "applies_to": ["org/muse-GGUF"],
                                "default": {"config": "dflash:3", "drafter": "dflash"},
                                "load": [{"lanes": 3, "depth": 0}]}]}]
    })");
    return out;
}

cv::DrafterTarget muse(std::uint64_t layers = 4) {
    cv::DrafterTarget t;
    t.repo         = "someone/muse-quants";
    t.engine       = "dense";
    t.architecture = "DenseDecoderForCausalLM";
    t.geometry =
        spec::Geometry{.hidden_size = 256, .num_hidden_layers = layers, .vocab_size = 1000};
    return t;
}

// A DFlash GGUF's metadata as the converter maps it: no num_target_layers.
Json gguf_config(Json taps) {
    return Json{{"architectures", Json::array({"DFlashDraftModel"})},
                {"model_type", "dflash"},
                {"hidden_size", 256},
                {"vocab_size", 1000},
                {"block_size", 16},
                {"dflash_config", {{"target_layer_ids", std::move(taps)}, {"mask_token_id", 999}}}};
}

bool has_check(const cv::PlannedDrafter& d, const std::string& start) {
    for (const auto& check : d.checks) {
        if (check.rfind(start, 0) == 0) { return true; }
    }
    return false;
}

void num_target_layers() {
    auto plan = cv::plan_drafters(
        [] {
            auto t = muse();
            t.repo = "org/muse-GGUF";
            return t;
        }(),
        registry());
    expect(plan.matched_by == "repo" && plan.drafters.size() == 1, "the entry by repository");
    expect(plan.drafters[0].supported && plan.drafters[0].entry_geometry.num_hidden_layers == 4,
           "a validated dense target runs the entry's drafter");
    auto d = plan.drafters[0];
    cv::check_drafter(plan.target, gguf_config({0, 3}), "", d, registry());
    expect(d.compatible, "taps up to L-1 and the entry's layer count pass", d.reason);
    expect(has_check(d, "ok num_target_layers unrecorded (a GGUF drafter, or null)"),
           "the layer count is checked against the entry's");

    d = plan.drafters[0];
    cv::check_drafter(plan.target, gguf_config({0, 4}), "", d, registry());
    expect(!d.compatible && d.reason.find("target_layer_ids") != std::string::npos,
           "a tap at L is refused", d.reason);

    // A target of another depth: the drafter was published for the entry's.
    auto deeper = cv::plan_drafters(
        [] {
            auto t = muse(6);
            t.repo = "org/muse-GGUF";
            return t;
        }(),
        registry());
    expect(deeper.matched_by == "repo" && deeper.drafters.size() == 1 &&
               !deeper.drafters[0].supported &&
               deeper.stale_target.find("reconvert") != std::string::npos &&
               deeper.stale_target.find("--model-id") != std::string::npos &&
               deeper.drafters[0].stale_target == deeper.stale_target &&
               !deeper.notes.empty() && deeper.notes.back() == deeper.stale_target,
           "a target of a listed repository with other than the entry's layers takes no drafter",
           deeper.drafters[0].reason);
    d = deeper.drafters[0];
    cv::check_drafter(deeper.target, gguf_config({0, 3}), "", d, registry());
    expect(!d.compatible && !d.supported && d.reason == deeper.drafters[0].stale_target,
           "nor does the check pass it", d.reason);
    // (Refused before the check: the check's own hold on the layer count alone here.)
    d              = deeper.drafters[0];
    d.stale_target = "";
    d.supported    = true;
    d.unvalidated  = false;
    cv::check_drafter(deeper.target, gguf_config({0, 3}), "", d, registry());
    expect(!d.compatible && d.reason.find("num_hidden_layers") != std::string::npos,
           "a target with other than the entry's layers is refused", d.reason);

    // A checkpoint drafter (no gguf file declared) must record num_target_layers.
    d           = plan.drafters[0];
    d.decl.gguf = "";
    cv::check_drafter(plan.target, gguf_config({0, 3}), "", d, registry());
    expect(!d.compatible && d.reason.find("num_target_layers") != std::string::npos,
           "a checkpoint drafter without num_target_layers is refused", d.reason);
}

// A drafter of a looped model (Inkling 2's DFlash2) counts the visits of its layers and may tap the
// final norm's output, one place past them; a model without a loop has no such place.
void looped_target() {
    cv::DrafterTarget t;
    t.repo         = "org/looped";
    t.engine       = "inkling2";
    t.architecture = "Inkling2LoopForCausalLM";
    t.geometry = spec::Geometry{.hidden_size = 2304, .num_hidden_layers = 24, .vocab_size = 201024};
    t.layer_visits    = 48;
    const auto config = [](Json taps) {
        return Json{{"architectures", Json::array({"DFlash2DraftModel"})},
                    {"model_type", "qwen3"},
                    {"hidden_size", 2304},
                    {"vocab_size", 201024},
                    {"num_target_layers", 48},
                    {"dflash_config",
                     {{"target_layer_ids", std::move(taps)},
                      {"block_size", 8},
                      {"mask_token_id", 200056}}}};
    };
    const auto checked = [&](const cv::DrafterTarget& target, Json taps) {
        cv::PlannedDrafter d;
        cv::check_named_drafter_config(target, config(std::move(taps)), "", d, builtin());
        return d;
    };
    const auto fits = checked(t, {5, 23, 41, 48});
    expect(fits.compatible && fits.supported && fits.decl.recipe == "dflash_q8",
           "a looped target's drafter taps its visits and the final norm", fits.reason);
    expect(!checked(t, {5, 23, 41, 49}).compatible, "no place past the final norm");
    t.layer_visits = 0;
    expect(!checked(t, {5, 23, 41, 48}).compatible, "a target without a loop has 24 layers");
}

// A DSpine draft is a DFlash draft by architecture name but not by arithmetic: the check reads its
// code bridge, and the plan never calls it usable (the engine does not run it).
void dspine_is_no_dflash() {
    auto plan = cv::plan_drafters(
        [] {
            auto t = muse();
            t.repo = "org/muse-GGUF";
            return t;
        }(),
        registry());
    auto d            = plan.drafters[0];
    d.decl.gguf       = "";
    const auto config = Json::parse(
        R"({"architectures":["DFlashDraftModel"],"model_type":"qwen3","block_size":16,"hidden_size":256,"intermediate_size":17408,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"num_hidden_layers":5,"num_target_layers":4,"vocab_size":1000,"is_causal":true,"layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","sliding_attention"],"sliding_window":8192,"rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":10000000,"rope_type":"default"},"code_bridge_second_pass":{"first_exact":4,"head_topk":16,"mode":"serial_table"},"dflash_config":{"context_fusion_checkpointing":true,"decoder_checkpointing":true,"draft_block_causal":true,"mask_token_id":999,"selected_prefix_code_bridge":{"code_size":1024,"eps":1e-06,"kappa":10.0,"rank":512},"selected_prefix_decode_mode":"serial","selected_prefix_feature_gt_training":true,"selected_prefix_feature_layers":[1,2,3,4,5],"selected_prefix_feature_teacher_layers":[1,2,3],"selected_prefix_feature_teacher_schedule":{"hold_fraction":0.16666666666666666,"kind":"block_bernoulli","peak_probability":0.5,"zero_fraction":0.3333333333333333},"selected_prefix_feature_write_mode":"independent","selected_prefix_feature_writes":true,"selected_prefix_last_write_refine":{"head_topk":16,"kind":"exact_sender","version":1,"weight":1.0},"selected_prefix_terminal":false,"target_layer_ids":[0,3]}})");
    cv::check_drafter(plan.target, config, "", d, registry());
    expect(has_check(d, "ok DSpine code bridge (code 1024, rank 512, top-16"),
           "the bridge is read and validated");
    expect(!d.supported && !d.compatible && d.reason.find("DSpine") != std::string::npos,
           "a DSpine draft is not run", d.reason);

    // The same config without its bridge is the plain DFlash draft it names.
    auto plain = config;
    plain["dflash_config"].erase("selected_prefix_code_bridge");
    d           = plan.drafters[0];
    d.decl.gguf = "";
    cv::check_drafter(plan.target, plain, "", d, registry());
    expect(d.reason.find("DSpine") == std::string::npos, "no bridge, no DSpine refusal", d.reason);

    // A bridge variant the arithmetic does not cover is refused by name.
    auto terminal                                         = config;
    terminal["dflash_config"]["selected_prefix_terminal"] = true;
    d                                                     = plan.drafters[0];
    d.decl.gguf                                           = "";
    cv::check_drafter(plan.target, terminal, "", d, registry());
    expect(d.reason.find("terminal") != std::string::npos, "a terminal bridge is refused",
           d.reason);
}

void lineage() {
    auto t    = muse();
    t.lineage = {"org/muse"};
    auto plan = cv::plan_drafters(t, registry());
    expect(plan.matched_by == "lineage" && plan.entry == "muse" && plan.drafters.size() == 1 &&
               plan.drafters[0].supported,
           "a descendant of the entry's geometry matches through its base model");

    auto small    = muse(2);
    small.lineage = {"org/muse"};
    plan          = cv::plan_drafters(small, registry());
    expect(plan.source == "none" && plan.entry.empty() && plan.drafters.empty() &&
               plan.profiles.empty(),
           "a descendant of another geometry is not the entry's");
}

// A kept artifact planned again after a registry update takes the base model its manifest
// recorded: describe_artifact reads no model card, and a fine-tune's drafter is the one its
// lineage matched.
void reused_lineage() {
    cv::ManifestState manifest;
    manifest.lineage = {"org/muse"};
    auto bare        = cv::plan_drafters(muse(), registry());
    expect(bare.matched_by != "lineage",
           "an artifact described without its lineage is not matched through it");
    auto t = cv::reused_target(muse(), manifest);
    expect(t.lineage == manifest.lineage, "the manifest's base models are the target's lineage");
    auto plan = cv::plan_drafters(t, registry());
    expect(plan.matched_by == "lineage" && plan.entry == "muse" && plan.drafters.size() == 1,
           "a fine-tune planned again keeps the drafter its lineage matched");
    auto described    = muse();
    described.lineage = {"org/muse", "org/other"};
    manifest.lineage  = {"org/muse", "org/third"};
    expect(cv::reused_target(described, manifest).lineage ==
               std::vector<std::string>({"org/muse", "org/other", "org/third"}),
           "a base model both name is listed once");
}

// A directory of GGUF shards leaves no .gguf path in the artifact: its manifest knows the model
// was a GGUF, as a start with the download present does, so the default start does not draft it.
void reused_gguf_source() {
    cv::ManifestState manifest;
    auto described = muse();
    expect(!cv::reused_target(described, manifest).gguf_source,
           "a checkpoint's artifact is not a GGUF's");
    manifest.gguf_source = true;
    expect(cv::reused_target(described, manifest).gguf_source,
           "a GGUF's artifact, whose source path is no .gguf file, is a GGUF's by its manifest");
    // A failed drafter makes the manifest incomplete: attached again only if the source is not a
    // GGUF, which the default start does not draft.
    manifest.exists           = true;
    manifest.parsed           = true;
    manifest.registry_current = true;
    manifest.failed           = true;
    const auto action         = [&](bool gguf) {
        return cv::decide_drafters(cv::Drafters::Default, gguf, false, manifest, false).kind;
    };
    expect(action(described.gguf_source) == cv::DrafterActionKind::Attach,
           "the artifact alone would be taken for a checkpoint's");
    expect(action(cv::reused_target(described, manifest).gguf_source) ==
               cv::DrafterActionKind::Nothing,
           "a GGUF's shards with a failed drafter are not drafted by default");
    described.gguf_source = true;
    manifest.gguf_source  = false;
    expect(cv::reused_target(described, manifest).gguf_source,
           "what the artifact says of its source is kept");
}

void dense_scope() {
    // A dense model the registry does not know, declaring a DFlash drafter itself.
    auto t        = muse();
    t.repo        = "someone/other-dense";
    t.declaration = Json{
        {"drafters", Json::array({Json{{"name", "dflash"}, {"kind", "dflash"}, {"repo", "a/b"}}})}};
    const auto plan = cv::plan_drafters(t, registry());
    expect(plan.source == "bundle" && plan.drafters.size() == 1 && !plan.drafters[0].supported &&
               plan.drafters[0].unvalidated,
           "the dense engine does not draft for a model it was not validated on");
    auto d = plan.drafters[0];
    cv::check_drafter(plan.target, gguf_config({0, 3}), "", d, registry());
    expect(!d.compatible && !d.supported, "nor does the check pass it");

    // A drafter the user gives (--drafter-artifact) for a dense model no entry names: a converted
    // GGUF drafter records no num_target_layers, so its taps alone are checked.
    const auto given_drafter = [] {
        cv::PlannedDrafter d;
        d.decl.name = "dflash";
        d.taps_only = true; // attach_drafters() marks every given drafter so
        return d;
    };
    auto given = given_drafter();
    cv::check_drafter(t, gguf_config({0, 3}), "", given, registry());
    expect(given.compatible && given.supported &&
               has_check(given, "note num_target_layers unrecorded: the taps alone are checked"),
           "a given drafter without num_target_layers runs on a model the registry does not name",
           given.reason);
    given = given_drafter();
    cv::check_drafter(t, gguf_config({0, 4}), "", given, registry());
    expect(!given.compatible && given.reason.find("target_layer_ids") != std::string::npos,
           "its taps are still held to the target's layers", given.reason);

    // The same kind for the Qwen engine is not limited.
    auto qwen         = t;
    qwen.engine       = "qwen3_5";
    qwen.architecture = "Qwen3_5ForCausalLM";
    const auto other  = cv::plan_drafters(qwen, registry());
    expect(other.drafters.size() == 1 && other.drafters[0].supported &&
               !other.drafters[0].unvalidated && other.drafters[0].taps_only,
           "other engines run the kinds they run; a bundle's drafter is held to its taps");
    auto bundled = other.drafters[0];
    cv::check_drafter(other.target, gguf_config({0, 3}), "", bundled, registry());
    expect(bundled.compatible, "a bundle's drafter without num_target_layers passes",
           bundled.reason);
}

// Nemotron 3.5 Lightning in the built-in registry: a target converted before the trunk mapper
// left out the MTP block counts 53 layers (unsloth's GGUF folds it into block_count). Its
// repository names the entry, but it takes no drafter and is told to be converted again; a base
// model alone does not name the entry for another depth.
void nemotron_geometry() {
    const auto nemotron = [](std::uint64_t layers) {
        cv::DrafterTarget t;
        t.engine       = "nemotron_h";
        t.architecture = "NemotronHForCausalLM";
        t.geometry =
            spec::Geometry{.hidden_size = 2688, .num_hidden_layers = layers, .vocab_size = 131072};
        return t;
    };
    const auto& builtin = spec::Registry::builtin();
    auto by_repo        = nemotron(53);
    by_repo.repo        = "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF";
    auto plan           = cv::plan_drafters(by_repo, builtin);
    expect(plan.matched_by == "repo" && plan.entry == "nemotron-3.5-lightning-30b-a3b" &&
               plan.drafters.size() == 1 && !plan.drafters[0].supported &&
               plan.drafters[0].reason.find("reconvert") != std::string::npos,
           "a 53-layer target of a listed repository takes no drafter: reconvert it",
           plan.drafters.empty() ? "" : plan.drafters[0].reason);
    by_repo.geometry.num_hidden_layers = 52;
    plan                               = cv::plan_drafters(by_repo, builtin);
    expect(plan.matched_by == "repo" && plan.drafters.size() == 1 && plan.drafters[0].supported,
           "the 52-layer target of a listed repository takes the entry's MTP drafter");

    auto descendant    = nemotron(53);
    descendant.repo    = "someone/nemotron-finetune-GGUF";
    descendant.lineage = {"nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"};
    plan               = cv::plan_drafters(descendant, builtin);
    expect(plan.source == "none" && plan.entry.empty() && plan.drafters.empty(),
           "a 53-layer descendant is refused through its base model alone");

    descendant.geometry.num_hidden_layers = 52;
    plan                                  = cv::plan_drafters(descendant, builtin);
    expect(plan.matched_by == "lineage" && plan.entry == "nemotron-3.5-lightning-30b-a3b" &&
               plan.drafters.size() == 1 && plan.drafters[0].supported,
           "a 52-layer descendant matches through its base model");
}

// Gemma 4's QAT weights in the built-in registry: a fine-tune whose card names them as its base
// model drafts with their assistant, one of the first weights with theirs, and a file nothing names
// is taken for the first model. Where a header names the first model, "qat" in the repository's
// name says which weights they are.
void gemma_qat() {
    const auto& builtin = spec::Registry::builtin();
    const auto plan_of  = [&](std::vector<std::string> lineage,
                             std::string repo = "someone/gemma-4-31B-finetune-GGUF") {
        cv::DrafterTarget t;
        t.engine       = "gemma4";
        t.architecture = "Gemma4ForConditionalGeneration";
        t.repo         = std::move(repo);
        t.lineage      = std::move(lineage);
        t.geometry =
            spec::Geometry{.hidden_size = 5376, .num_hidden_layers = 60, .vocab_size = 262144};
        if (const auto* model = builtin.by_repo("google/gemma-4-31B-it")) {
            t.fingerprint = model->vocab_fingerprint;
        }
        return cv::plan_drafters(std::move(t), builtin);
    };
    const auto drafts = [](const cv::DrafterPlan& plan, std::string_view entry,
                           std::string_view repo) {
        return plan.entry == entry && plan.drafters.size() == 1 && plan.drafters[0].supported &&
               plan.drafters[0].decl.repo == repo;
    };
    const auto of_qat = plan_of({"google/gemma-4-31B-it-qat-q4_0-unquantized"});
    expect(of_qat.matched_by == "lineage" &&
               drafts(of_qat, "gemma-4-31b-it-qat",
                      "google/gemma-4-31B-it-qat-q4_0-unquantized-assistant"),
           "a descendant of the QAT weights drafts with their assistant", of_qat.entry);
    const auto of_first = plan_of({"google/gemma-4-31B-it"});
    expect(drafts(of_first, "gemma-4-31b-it", "google/gemma-4-31B-it-assistant"),
           "a descendant of the first weights drafts with theirs", of_first.entry);
    const auto unnamed = plan_of({});
    expect(unnamed.matched_by == "similar" &&
               drafts(unnamed, "gemma-4-31b-it", "google/gemma-4-31B-it-assistant"),
           "a file nothing names is taken for the first model", unnamed.entry);
    for (const char* repo :
         {"someone/Gemma-4-31B-it-QAT-abliterated-GGUF", "someone/gemma4_qat_31b"}) {
        const auto named = plan_of({"google/gemma-4-31B-it"}, repo);
        expect(drafts(named, "gemma-4-31b-it-qat",
                      "google/gemma-4-31B-it-qat-q4_0-unquantized-assistant"),
               std::string("the header names the first model, the repository the QAT weights: ") +
                   repo,
               named.entry);
    }
    const auto shape = plan_of({}, "someone/gemma-4-31b-qat");
    expect(shape.matched_by == "similar" && shape.entry == "gemma-4-31b-it-qat", "by the shape too",
           shape.entry);
    const auto word = plan_of({"google/gemma-4-31B-it"}, "someone/gemma-4-31B-Qatar-GGUF");
    expect(word.entry == "gemma-4-31b-it", "a word that begins with qat is another", word.entry);
}

// A Nemotron-H artifact converted from a GGUF before nemotron_h_moe/2 records no gguf_mapper. At a
// depth a registry model has (52 layers at hidden size 2688) it is that model's trunk and runs its
// drafters; at another (53: the MTP block counted as a layer) no drafter runs for it, with or
// without a repository.
void nemotron_mapper() {
    const auto gguf = [](std::string repo, std::string mapper, std::uint64_t layers) {
        cv::DrafterTarget t;
        t.repo         = std::move(repo);
        t.engine       = "nemotron_h";
        t.architecture = "NemotronHForCausalLM";
        t.geometry =
            spec::Geometry{.hidden_size = 2688, .num_hidden_layers = layers, .vocab_size = 131072};
        t.gguf_source = true;
        t.gguf_mapper = std::move(mapper);
        return t;
    };
    const auto& builtin    = spec::Registry::builtin();
    const std::string repo = "unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF";

    // 52 layers without a mapper: the registry's depth, by repository or by its shape.
    auto plan = cv::plan_drafters(gguf("", "", 52), builtin);
    expect(plan.matched_by == "similar" && plan.entry == "nemotron-3.5-lightning-30b-a3b" &&
               plan.drafters.size() == 1 && plan.drafters[0].supported && plan.stale_target.empty(),
           "an unversioned conversion at the registry's depth without a repository is not stale: "
           "its shape names the entry",
           plan.stale_target);
    plan = cv::plan_drafters(gguf(repo, "", 52), builtin);
    expect(plan.matched_by == "repo" && plan.stale_target.empty() && plan.drafters.size() == 1 &&
               plan.drafters[0].supported,
           "an unversioned conversion at the registry's depth takes the entry's drafter",
           plan.stale_target);

    // 53 layers without a mapper: stale, by repository or none, built-in MTP layers too.
    plan = cv::plan_drafters(gguf("", "", 53), builtin);
    expect(plan.source == "none" && plan.drafters.empty() &&
               plan.stale_target.find("gguf_mapper") != std::string::npos &&
               plan.stale_target.find("reconvert") != std::string::npos &&
               !plan.notes.empty() && plan.notes.back() == plan.stale_target,
           "an unversioned 53-layer conversion without a repository is stale", plan.stale_target);
    auto builtin_mtp        = gguf("", "", 53);
    builtin_mtp.builtin_mtp = true;
    plan                    = cv::plan_drafters(builtin_mtp, builtin);
    expect(plan.drafters.size() == 1 && plan.drafters[0].decl.kind == "mtp" &&
               !plan.drafters[0].supported && !plan.drafters[0].compatible &&
               plan.drafters[0].reason == plan.stale_target && !plan.stale_target.empty(),
           "nor do its built-in MTP layers draft for it",
           plan.drafters.empty() ? "" : plan.drafters[0].reason);
    plan = cv::plan_drafters(gguf(repo, "", 53), builtin);
    expect(plan.matched_by == "repo" && plan.drafters.size() == 1 &&
               !plan.drafters[0].supported && plan.drafters[0].reason == plan.stale_target &&
               plan.stale_target.find("gguf_mapper") != std::string::npos,
           "an unversioned 53-layer conversion of a listed repository is stale",
           plan.drafters.empty() ? "" : plan.drafters[0].reason);

    // With the mapper: its layer count is the trunk's; 53 is refused only by the repository's.
    plan = cv::plan_drafters(gguf("", "nemotron_h_moe/2", 53), builtin);
    expect(plan.stale_target.empty(), "a versioned conversion of another depth is not stale",
           plan.stale_target);
    plan = cv::plan_drafters(gguf(repo, "nemotron_h_moe/2", 53), builtin);
    expect(plan.drafters.size() == 1 && !plan.drafters[0].supported &&
               plan.stale_target.find("--model-id") != std::string::npos,
           "a versioned conversion of a listed repository at another depth is refused by it",
           plan.stale_target);
    plan = cv::plan_drafters(gguf(repo, "nemotron_h_moe/2", 52), builtin);
    expect(plan.stale_target.empty() && plan.drafters.size() == 1 && plan.drafters[0].supported,
           "a conversion by nemotron_h_moe/2 takes the entry's drafter", plan.stale_target);

    // A Hugging Face checkpoint has no GGUF mapping to record: at a depth no registry model has
    // and without a repository, nothing refuses it.
    auto checkpoint        = gguf("", "", 53);
    checkpoint.gguf_source = false;
    plan                   = cv::plan_drafters(checkpoint, builtin);
    expect(plan.stale_target.empty(),
           "a conversion of a Hugging Face checkpoint is not held to the GGUF mapping's version",
           plan.stale_target);
}

// Qwen3.5-family checkpoints the built-in registry names by no repository and no lineage.
void similar() {
    const auto qwen = [](std::uint64_t hidden, std::uint64_t layers, bool mtp,
                         std::uint64_t vocab = 248320) {
        cv::DrafterTarget t;
        t.repo         = "someone/private-finetune";
        t.engine       = "qwen3_5";
        t.architecture = "Qwen3_5ForCausalLM";
        t.geometry =
            spec::Geometry{.hidden_size = hidden, .num_hidden_layers = layers, .vocab_size = vocab};
        t.builtin_mtp = mtp;
        return t;
    };
    const auto& builtin = spec::Registry::builtin();
    const auto names    = [](const cv::DrafterPlan& plan) {
        std::string out;
        for (const auto& d : plan.drafters) { out += d.decl.name + " "; }
        return out;
    };

    // The shape of Qwen3.6 35B-A3B: that model under another name, all of its drafters.
    auto plan = cv::plan_drafters(qwen(2048, 40, true), builtin);
    expect(plan.matched_by == "similar" && plan.source == "registry" &&
               plan.entry == "qwen3.6-35b-a3b" && plan.drafters.size() == 2 &&
               !plan.profiles.empty(),
           "a model of a registered shape takes that entry whole", names(plan));

    // Between Qwen3.5 4B and 9B, nearer 9B (0.39 against 0.68): its MTP choices, nothing else.
    plan = cv::plan_drafters(qwen(3584, 28, true), builtin);
    const bool noted =
        !plan.notes.empty() && plan.notes.back().find("shape distance 0.39") != std::string::npos;
    expect(plan.matched_by == "similar" && plan.entry == "qwen3.5-9b" &&
               plan.drafters.size() == 1 && plan.drafters[0].decl.kind == "mtp" &&
               plan.drafters[0].compatible && !plan.profiles.empty() && noted,
           "a model of another shape takes the nearest entry's MTP choices",
           plan.notes.empty() ? names(plan) : plan.notes.back());

    // Near Qwen3.6 27B's shape, which also has a DFlash drafter: only the MTP layers carry over.
    plan = cv::plan_drafters(qwen(5120, 48, true), builtin);
    expect(plan.matched_by == "similar" && plan.drafters.size() == 1 &&
               plan.drafters[0].decl.kind == "mtp",
           "a drafter trained for another shape does not carry over", names(plan));

    // Without MTP layers of its own a model of another shape shares nothing.
    plan = cv::plan_drafters(qwen(3584, 28, false), builtin);
    expect(plan.source == "none" && plan.entry.empty() && plan.drafters.empty(),
           "without MTP layers another shape takes nothing", names(plan));

    // Too far (2.4 times as wide and 1.5 times as deep as the 27Bs) or another vocabulary: nothing.
    plan = cv::plan_drafters(qwen(12288, 96, true), builtin);
    expect(plan.source == "builtin" && plan.entry.empty() && plan.profiles.empty(),
           "past kMaxModelDistance no entry stands in", plan.entry);
    plan = cv::plan_drafters(qwen(4096, 32, true, 151936), builtin);
    expect(plan.source == "builtin" && plan.entry.empty(),
           "another vocabulary is another tokenizer: no entry stands in", plan.entry);

    expect(std::abs(spec::shape_distance({2560, 32, 0}, {4096, 32, 0}) - 0.678) < 1e-3 &&
               spec::shape_distance({4096, 32, 0}, {4096, 32, 0}) == 0.0,
           "shape distance: |log2| of the width and depth ratios");
}

// The engine of a checkpoint directory comes from its config.json architecture.
void checkpoint_engine() {
    const TempDir scratch("ninferno_drafter_plan_ckpt");
    const auto& dir      = scratch.path();
    const auto engine_of = [&](const std::string& architecture) {
        std::ofstream(dir / "config.json") << Json{{"architectures", Json::array({architecture})},
                                                   {"hidden_size", 256},
                                                   {"num_hidden_layers", 4},
                                                   {"vocab_size", 1000}}
                                                  .dump();
        return cv::describe_checkpoint(dir, "org/model").engine;
    };
    expect(engine_of("GptOssForCausalLM") == "dense", "a gpt-oss checkpoint is the dense engine's");
    expect(engine_of("Qwen3MoeForCausalLM") == "dense",
           "a Qwen3 MoE checkpoint is the dense engine's");
    expect(engine_of("NemotronHForCausalLM") == "nemotron_h", "Nemotron-H keeps its engine");
    expect(engine_of("NemotronHMtpForCausalLM").empty(), "a Nemotron-H MTP sidecar is no target");
    expect(engine_of("UnknownForCausalLM").empty(), "an unknown architecture has no engine");
}

// Built-in MTP layers are what the weight index lists: a fine-tune saved without them keeps the
// declaration in its config.json and has none. Without an index, the declaration.
void checkpoint_mtp() {
    const TempDir scratch("ninferno_drafter_plan_mtp");
    const auto& dir = scratch.path();
    std::ofstream(dir / "config.json") << Json{{"architectures", Json::array({"Qwen3_5ForCausalLM"})},
                                               {"hidden_size", 256},
                                               {"num_hidden_layers", 4},
                                               {"vocab_size", 1000},
                                               {"mtp_num_hidden_layers", 1}}
                                              .dump();
    expect(cv::describe_checkpoint(dir, "org/model").builtin_mtp,
           "no weight listing: the declared MTP layers");
    const auto index = [&](const Json& names) {
        Json map = Json::object();
        for (const auto& name : names) { map[name.get<std::string>()] = "model-1.safetensors"; }
        std::ofstream(dir / "model.safetensors.index.json") << Json{{"weight_map", map}}.dump();
        return cv::describe_checkpoint(dir, "org/model").builtin_mtp;
    };
    expect(!index({"model.embed_tokens.weight", "lm_head.weight"}),
           "declared MTP layers absent from the index: none");
    expect(index({"model.embed_tokens.weight", "mtp.fc.weight"}), "MTP layers in the index");
    // NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4: 270 mtp.* tensors, which its conversion leaves
    // to a drafter of its own. As a component of the target they refused the start.
    std::ofstream(dir / "config.json") << Json{{"architectures", {"NemotronHForCausalLM"}},
                                               {"hidden_size", 256},
                                               {"num_hidden_layers", 4},
                                               {"vocab_size", 1000}}
                                              .dump();
    expect(!index({"backbone.embeddings.weight", "mtp.layers.1.mixer.gate.weight"}),
           "Nemotron-H's MTP blocks are no component of the target");
    // NextN layers (DeepSeek, GLM) are numbered past the decoder's: their declaration stands.
    const Json nextn  = {{"num_nextn_predict_layers", 1}};
    const Json listed = {{"weight_map", {{"model.layers.4.eh_proj.weight", "model-2.safetensors"}}}};
    expect(cv::sharded_checkpoint_mtp(nextn, listed), "declared NextN layers");
    expect(cv::sharded_checkpoint_mtp({{"text_config", nextn}}, listed),
           "NextN layers declared in text_config");
    expect(!cv::sharded_checkpoint_mtp({{"mtp_num_hidden_layers", 1}}, listed),
           "declared MTP layers the index does not list");
    expect(cv::sharded_checkpoint_mtp(Json::object(),
                                      {{"weight_map", {{"mtp.fc.weight", "model-2.safetensors"}}}}),
           "MTP layers the index lists, the config silent");
}

// A failed drafter is retried by the next run; a failed own quantization is not.
void retry_failed_drafter() {
    const TempDir scratch("ninferno_drafter_plan_manifest");
    const auto& dir     = scratch.path();
    const auto artifact = dir / "model.ninferno";
    const auto with     = [&](const std::string& text) {
        std::ofstream(ninferno::spec::manifest_path(artifact)) << text;
        return cv::drafters_incomplete(artifact);
    };
    const std::string registry =
        R"("registry_sha256": ")" + ninferno::spec::Registry::builtin().source_sha256() + R"(", )";
    expect(cv::drafters_incomplete(artifact), "no manifest: attaching is to do");
    expect(with("{" + registry +
                R"("drafters": [{"name": "dflash", "status": "failed: SSL connect error"}]})"),
           "a failed published drafter is retried");
    expect(!with("{" + registry + R"("drafters": [{"name": "dflash", "status": "converted"},
                                   {"name": "dflash.q8", "quant": "q8", "status": "failed: x"}]})"),
           "a failed own quantization is not retried");
    // Planned from another registry (before an update that names a new drafter), or before the
    // manifest recorded one: planned again.
    expect(with(R"({"registry_sha256": "0000", "drafters": [{"name": "mtp", "status": "embedded"}]})"),
           "a manifest of another registry: attaching is to do");
    expect(with(R"({"drafters": [{"name": "mtp", "status": "embedded"}]})"),
           "a manifest that names no registry: attaching is to do");
    expect(with("{"), "an unreadable manifest: attaching is to do");
    // An attached drafter whose artifact is gone, or is no longer the artifact the manifest
    // recorded, is attached again (otherwise every start serves plain: "changed since attach").
    const auto gone = (dir / "gone.ninferno").string();
    expect(with("{" + registry + R"("drafters": [{"name": "assistant", "status": "converted",
                "artifact": ")" +
                gone + R"(", "artifact_id": "00"}]})"),
           "an attached drafter whose artifact is gone: attaching is to do");
    // A drafter the user gave (--drafter-artifact) is not planned again when its file is gone: a
    // plan without that flag would drop the entry.
    expect(!with("{" + registry + R"("drafters": [{"name": "mine", "status": "attached",
                "artifact": ")" +
                 gone + R"(", "artifact_id": "00"}]})"),
           "a given drafter whose file is gone keeps its entry: nothing to plan");
    // ... and is named for a start that requires its drafters, which stops on it; a drafter the
    // registry planned is not (it is planned and attached again).
    const auto given_gone = cv::given_drafters_changed(artifact);
    expect(given_gone.size() == 1 && given_gone[0] == "mine",
           "a given drafter whose file is gone is named for a required start");
    with("{" + registry + R"("drafters": [{"name": "assistant", "status": "converted",
                "artifact": ")" +
         gone + R"(", "artifact_id": "00"}]})");
    expect(cv::given_drafters_changed(artifact).empty(),
           "a planned drafter whose file is gone is not a given one");
    const auto other = dir / "other.ninferno";
    std::ofstream(other) << "not an artifact";
    expect(with("{" + registry + R"("drafters": [{"name": "assistant", "status": "converted",
                "artifact": ")" +
                other.string() + R"(", "artifact_id": "00"}]})"),
           "an attached drafter whose artifact cannot be read: attaching is to do");
    expect(cv::refresh_changed_drafters(artifact).empty(),
           "a drafter file that cannot be read is not refreshed (an attach plans it again)");
    // A drafter file here written again since (its id is no longer the recorded one) takes its new
    // id, whatever the start asks of drafters: nothing is fetched, the other entries are kept.
    // A drafter whose vocabulary cannot be read (the fixture's tokenizer.json is not a tokenizer)
    // is left to an attach, and the others are refreshed all the same.
    const ninferno::test::artifact_fixture::Fixture unreadable;
    unreadable.write();
    std::ofstream(unreadable.entry.string() + ".conversion.json") << "{}";
    // A vocabulary the fingerprint can read.
    ninferno::test::artifact_fixture::Fixture drafter;
    const std::string tokenizer = R"({"model": {"vocab": {"a": 0, "b": 1}}})";
    for (std::size_t i = 0; i < tokenizer.size(); ++i) {
        drafter.payload[i] = std::byte(tokenizer[i]);
    }
    drafter.root["objects"][0]["bytes"] = tokenizer.size();
    drafter.write();
    std::ofstream(drafter.entry.string() + ".conversion.json") << "{}";
    const auto id    = ninferno::spec::artifact_id_hex(drafter.entry);
    const auto entry = [&](const std::string& status, const std::string& recorded) {
        return R"({"name": "assistant", "status": ")" + status + R"(", "artifact": ")" +
               drafter.entry.string() + R"(", "artifact_id": ")" + recorded + R"("})";
    };
    const auto manifest = [&](const std::string& target, const std::string& drafters) {
        return "{" + registry + R"("target": )" + target + R"(, "drafters": [)" + drafters + "]}";
    };
    const std::string companion = R"({"name": "dflash2", "status": "failed: SSL connect error"})";
    // The attach's checks, stood in by the vocabulary they compare (check_drafter itself is
    // tested apart); the production one describes the target, which this test has none of.
    std::string wanted = ninferno::spec::artifact_vocab_fingerprint(drafter.entry).value().value;
    int checked        = 0;
    const cv::DrafterCheck passes = [&](const Json&, const std::filesystem::path& file) {
        ++checked;
        return ninferno::spec::artifact_vocab_fingerprint(file).value().value == wanted;
    };
    const auto refresh = [&] { return cv::refresh_changed_drafters(artifact, passes); };
    expect(!with(manifest("{}", entry("cached", id))), "the recorded id: nothing to do");
    expect(refresh().empty() && checked == 0, "the recorded id: nothing checked or refreshed");
    expect(with(manifest("{}", entry("converted", "00") + ", " + companion)),
           "a drafter written again since: attaching is to do");
    const auto refreshed = refresh();
    expect(refreshed.size() == 1 && refreshed[0] == "assistant",
           "the changed drafter is refreshed");
    const auto after = Json::parse(read_text(ninferno::spec::manifest_path(artifact)));
    expect(after["drafters"][0]["artifact_id"] == id &&
               after["drafters"][0]["status"] == "converted",
           "the refreshed drafter takes the file's id and keeps its status");
    expect(after["drafters"][1]["status"] == "failed: SSL connect error",
           "another drafter's failure is kept for its retry");
    expect(refresh().empty(), "refreshed once: nothing more to do");
    // One drafter whose vocabulary cannot be read does not stop the others' refresh.
    const std::string bad = R"({"name": "other", "status": "cached", "artifact": ")" +
                            unreadable.entry.string() + R"(", "artifact_id": "00"})";
    with(manifest("{}", bad + ", " + entry("cached", "00")));
    const auto past_bad = refresh();
    expect(past_bad.size() == 1 && past_bad[0] == "assistant",
           "a drafter of an unreadable vocabulary is skipped, the next one refreshed");
    // Checks that cannot run on the file refuse it like checks that fail: its id is kept, so an
    // attach does not take it for a cache.
    const auto past = Json::parse(read_text(ninferno::spec::manifest_path(artifact)));
    expect(past["drafters"][0].value("refused_artifact_id", std::string()) ==
               ninferno::spec::artifact_id_hex(unreadable.entry),
           "a file the checks cannot read is recorded as refused");
    // A replacement the checks refuse keeps the entry as it was: the next start looks at the file
    // again, and takes a later replacement that passes.
    wanted = "v1:another";
    with(manifest("{}", entry("cached", "00")));
    expect(refresh().empty(), "a replacement the checks refuse is not refreshed");
    const auto refused = Json::parse(read_text(ninferno::spec::manifest_path(artifact)));
    expect(refused["drafters"][0]["status"] == "cached" &&
               refused["drafters"][0]["artifact_id"] == "00",
           "a refused replacement leaves the entry as it was");
    // The refused file is named on the entry, so an attach converts it again instead of taking it
    // for its cache.
    expect(refused["drafters"][0].value("refused_artifact_id", std::string()) == id,
           "the refused file's id is kept on the entry");
    wanted = ninferno::spec::artifact_vocab_fingerprint(drafter.entry).value().value;
    expect(refresh().size() == 1, "the next start takes a replacement that passes");
    const auto taken = Json::parse(read_text(ninferno::spec::manifest_path(artifact)));
    expect(!taken["drafters"][0].contains("refused_artifact_id"),
           "a replacement taken clears the refusal");
    // The production checks describe the target: one that cannot be read refreshes nothing.
    with(manifest("{}", entry("cached", "00")));
    expect(cv::refresh_changed_drafters(artifact).empty(),
           "no target to check against: nothing refreshed");
    // Never attached (failed), or without its conversion report (a conversion stopped half way):
    // left to an attach.
    with(manifest("{}", entry("failed: x", "00")));
    expect(refresh().empty(), "a failed drafter was never attached");
    std::filesystem::remove(drafter.entry.string() + ".conversion.json");
    with(manifest("{}", entry("cached", "00")));
    expect(refresh().empty(), "no conversion report: not refreshed");
    // A file the user gave (--drafter-artifact) has no conversion report and stays theirs.
    with(manifest("{}", entry("attached", "00")));
    expect(refresh().size() == 1, "a given drafter file is refreshed");
    const auto given = Json::parse(read_text(ninferno::spec::manifest_path(artifact)));
    expect(given["drafters"][0]["status"] == "attached" &&
               given["drafters"][0]["artifact_id"] == id,
           "a given drafter keeps its status and takes the file's id");

    // What the manifest says, read once: a bundle's plan and its failed drafter, a failed variant,
    // the target's lineage and source.
    const auto state_of = [&](const std::string& head, const std::string& drafters) {
        std::ofstream(ninferno::spec::manifest_path(artifact))
            << "{" << head << registry << R"("drafters": [)" << drafters << "]}";
        return cv::read_manifest_state(artifact);
    };
    const std::string failed_dflash = R"({"name": "dflash", "status": "failed: x"})";
    const std::string failed_variant =
        R"({"name": "dflash.q8", "quant": "q8", "status": "failed: x"})";
    const std::string declaration = R"("matched_by": "declaration", )";
    std::filesystem::remove(ninferno::spec::manifest_path(artifact));
    expect(!cv::read_manifest_state(artifact).exists, "no manifest: it does not exist");
    {
        const auto state = state_of("", failed_dflash);
        expect(state.exists && state.parsed && state.registry_current && state.failed &&
                   !state.bundle_planned && !state.bundle_failed,
               "a failed drafter of a registry plan");
    }
    {
        const auto state = state_of(declaration, failed_dflash);
        expect(state.bundle_planned && state.bundle_failed && state.failed,
               "a failed drafter of a bundle's plan");
        expect(cv::drafters_incomplete(state), "a failed bundle drafter: attaching is to do");
    }
    {
        // Not downloaded (--drafter-download off): complete as it is, so a start that keeps
        // downloads off does not plan it again; acquire_model has one that may download retry it.
        const auto state = state_of("", R"({"name": "dflash", "status": ")" +
                                            std::string(cv::kSkippedDownload) + R"("})");
        expect(state.download_skipped && !state.failed && !cv::drafters_incomplete(state),
               "a drafter skipped with downloads off");
        const auto allowed = cv::with_download_policy(state, true);
        expect(allowed.failed && !allowed.bundle_failed && cv::drafters_incomplete(allowed),
               "a skipped drafter is fetched by a start that may download");
    }
    {
        // A checkpoint's own declaration (ninferno_speculation.json) converted with downloads off,
        // its download then removed: a start that may download treats the skipped drafter as a
        // failed bundle drafter. --with-drafters fails saying to fetch the model again, the
        // default warns; with downloads still off nothing is said.
        const auto skipped = state_of(declaration, R"({"name": "dflash", "status": ")" +
                                                       std::string(cv::kSkippedDownload) + R"("})");
        const auto allowed = cv::with_download_policy(skipped, true);
        expect(allowed.bundle_planned && allowed.bundle_failed && allowed.failed,
               "a skipped bundle drafter is a failed bundle drafter once downloads are on");
        const auto required =
            cv::decide_drafters(cv::Drafters::Require, false, false, allowed, false);
        expect(required.kind == cv::DrafterActionKind::Fail &&
                   required.message.find("fetch the model again") != std::string::npos,
               "--with-drafters over a skipped bundle drafter without its download did not fail");
        expect(cv::decide_drafters(cv::Drafters::Default, false, false, allowed, false).kind ==
                   cv::DrafterActionKind::Warn,
               "the default over a skipped bundle drafter without its download did not warn");
        expect(cv::decide_drafters(cv::Drafters::Default, false, false,
                                   cv::with_download_policy(skipped, false), false)
                       .kind == cv::DrafterActionKind::Nothing,
               "downloads still off: a skipped bundle drafter said something");
    }
    {
        const auto state = state_of(declaration, R"({"name": "dflash", "status": "converted"})");
        expect(state.bundle_planned && !state.bundle_failed && !cv::drafters_incomplete(state),
               "a bundle's plan with nothing failed");
    }
    {
        const auto state = state_of(declaration, failed_variant);
        expect(state.bundle_planned && !state.bundle_failed && !state.failed &&
                   !cv::drafters_incomplete(state),
               "a failed variant of a bundle's plan is optional");
        expect(!state_of("", failed_variant).failed, "a failed variant is not a failure");
    }
    {
        // A bundle's drafter whose file is gone (or was refused by the refresh) cannot be planned
        // again without the checkpoint: --with-drafters fails on it (#503 review).
        const std::string changed =
            R"({"name": "dflash", "status": "cached", "artifact": "/nowhere/dflash.ninferno",
                "artifact_id": "00"})";
        const auto bundle = state_of(declaration, changed);
        expect(bundle.changed && bundle.bundle_failed && cv::drafters_incomplete(bundle),
               "a changed drafter of a bundle's plan is lost like a failed one");
        expect(cv::decide_drafters(cv::Drafters::Require, false, false, bundle, false).kind ==
                   cv::DrafterActionKind::Fail,
               "--with-drafters fails on a bundle's changed drafter once the download is gone");
        const auto registry_plan = state_of("", changed);
        expect(registry_plan.changed && !registry_plan.bundle_failed,
               "a registry plan's changed drafter is planned again, not failed");
    }
    {
        const std::string lacking = R"({"name": "dflash2", "status": "not in the artifact: x"})";
        const auto checkpoint     = state_of(R"("target": {"gguf_source": false}, )", lacking);
        expect(checkpoint.missing_companion && cv::drafters_incomplete(checkpoint),
               "a checkpoint's missing companion is retried");
        const auto gguf = state_of(R"("target": {"gguf_source": true}, )", lacking);
        expect(gguf.gguf_source && gguf.missing_companion && !cv::drafters_incomplete(gguf),
               "a GGUF's missing companion is not retried");
    }
    {
        const auto state = state_of(R"("target": {"lineage": ["org/base", 3, "org/other"]}, )", "");
        expect(state.lineage == std::vector<std::string>({"org/base", "org/other"}),
               "the target's lineage is read from the manifest");
    }
    {
        std::ofstream(ninferno::spec::manifest_path(artifact))
            << R"({"registry_sha256": "0000", "matched_by": "declaration", "drafters": []})";
        const auto state = cv::read_manifest_state(artifact);
        expect(state.parsed && !state.registry_current && cv::drafters_incomplete(state),
               "another registry's bundle plan: attaching is to do");
        std::ofstream(ninferno::spec::manifest_path(artifact)) << "{";
        const auto broken = cv::read_manifest_state(artifact);
        expect(broken.exists && !broken.parsed && !broken.bundle_failed, "an unreadable manifest");
    }
}

// A drafter that cannot be had stops a start that asked for it (--with-drafters) and is a warning
// for a start whose automatic choice drafts: served without it, the line naming the drafter, the
// reason and what it costs, and, only for a failed fetch, how to get the drafter. A drafter that
// is fine says nothing.
void automatic_drafter_missing() {
    cv::DrafterPlan plan;
    cv::PlannedDrafter missing;
    missing.decl.name     = "dflash";
    missing.decl.repo     = "z-lab/Qwen3.5-4B-DFlash";
    missing.decl.revision = "9a1996ccf887b79ab3af4fcbf8c1d1f4b5658bcf";
    missing.decl.gguf     = "dflash-muse-Q4_K_M";
    missing.status        = "failed: HF_HUB_OFFLINE is set; no snapshot in the cache.";
    missing.fetch_failed  = true;
    cv::PlannedDrafter disk;
    disk.decl.name = "assistant";
    disk.decl.repo = "google/gemma-4-12B-it-assistant";
    disk.status    = "failed: needs 3.1 GiB more in the hub cache";
    cv::PlannedDrafter nowhere;
    nowhere.decl.name    = "nowhere";
    nowhere.status       = "failed: no repository declared";
    nowhere.fetch_failed = true; // whatever the flag says, no repository means no advice
    cv::PlannedDrafter odd;
    odd.decl.name = "odd";
    odd.decl.repo = "org/odd";
    odd.status    = "incompatible: vocabulary differs";
    cv::PlannedDrafter lacking;
    lacking.decl.name = "lacking";
    lacking.status    = "not in the artifact: convert the target with --components";
    cv::PlannedDrafter fine;
    fine.decl.name = "mtp";
    fine.status    = "embedded";
    // #1433: a conversion that failed names its file and how to have it converted anew.
    cv::PlannedDrafter converting;
    converting.decl.name         = "dflash.q8";
    converting.decl.repo         = "z-lab/gpt-oss-20b-DFlash";
    converting.status            = "failed: conversion output already exists: /c/d.q8.ninferno";
    converting.conversion_output = "/c/d.q8.ninferno";
    cv::PlannedDrafter full      = converting;
    full.decl.name               = "dflash.bf16";
    full.status                  = "failed: not enough disk space for /c/d.q8.ninferno";
    cv::PlannedDrafter other     = converting;
    other.decl.name              = "dflash.nvfp4";
    other.status                 = "failed: unsupported tensor dtype F8_E5M2";
    plan.drafters = {fine, missing, disk, nowhere, odd, lacking, converting, full, other};

    std::vector<std::string> lines;
    cv::AcquireOptions options;
    options.log = [&](const std::string& line) { lines.push_back(line); };

    options.drafters = cv::Drafters::Require;
    bool threw       = false;
    try {
        cv::check_attached_drafters(plan, options);
    } catch (const std::exception& error) {
        threw = std::string(error.what()).find("dflash") != std::string::npos;
    }
    expect(threw && lines.empty(), "--with-drafters: the missing drafter is an error");

    options.drafters = cv::Drafters::Attach;
    try {
        cv::check_attached_drafters(plan, options);
    } catch (const std::exception& error) {
        expect(false, "the automatic choice's missing drafter threw", error.what());
    }
    expect(lines.size() == 8, "one warning per drafter left out", std::to_string(lines.size()));
    if (lines.size() == 8) {
        const auto has = [&](const std::string& line, const std::string& part) {
            return line.find(part) != std::string::npos;
        };
        expect(line_starts_warning(lines[0]) && has(lines[0], "drafter dflash") &&
                   has(lines[0], "HF_HUB_OFFLINE") && has(lines[0], "Unset HF_HUB_OFFLINE") &&
                   has(lines[0], "hf download z-lab/Qwen3.5-4B-DFlash --revision 9a1996cc") &&
                   has(lines[0], "--include \"dflash-muse-Q4_K_M*\"") &&
                   has(lines[0], "speculative decoding off") && !has(lines[0], ".."),
               "the fetch failure's warning names the drafter, the reason, the cure and the cost",
               lines[0]);
        expect(has(lines[1], "needs 3.1 GiB") && !has(lines[1], "hf download") &&
                   !has(lines[1], "REPO_ID"),
               "a full disk gets no download advice", lines[1]);
        expect(!has(lines[1], "converted anew"), "nor conversion advice when none ran", lines[1]);
        expect(!has(lines[2], "hf download") && !has(lines[2], "REPO_ID"),
               "no repository: no download advice", lines[2]);
        expect(has(lines[3], "incompatible") && !has(lines[3], "hf download"),
               "an incompatible drafter gets no download advice", lines[3]);
        expect(has(lines[4], "drafter lacking") && has(lines[4], "not in the artifact"),
               "a companion the artifact lacks is warned of too", lines[4]);
        expect(line_starts_warning(lines[5]) && has(lines[5], "drafter dflash.q8") &&
                   has(lines[5], "already exists") &&
                   has(lines[5], "Remove /c/d.q8.ninferno and the files beside it") &&
                   has(lines[5], "d.q8.ninferno.*") && has(lines[5], "convert it anew") &&
                   !has(lines[5], "hf download") && has(lines[5], "speculative decoding off"),
               "a file in a conversion's way: the warning names it, the cause and the cure",
               lines[5]);
        expect(has(lines[6], "Free disk space where /c/d.q8.ninferno is written") &&
                   !has(lines[6], "Remove "),
               "a conversion short of disk: free space, nothing to remove", lines[6]);
        expect(has(lines[7], "F8_E5M2") && !has(lines[7], "Remove ") &&
                   !has(lines[7], "Free disk space") && !has(lines[7], "convert it anew"),
               "another conversion error: no removal advice", lines[7]);
    }

    // Required by the selected backend, not by the flag: the error says so and offers the ways
    // out, and does not blame --with-drafters.
    options.drafters    = cv::Drafters::Require;
    options.required_by = "--spec dflash";
    std::string message;
    try {
        cv::check_attached_drafters(plan, options);
    } catch (const std::exception& error) { message = error.what(); }
    expect(message.find("the selected --spec dflash needs its drafter") != std::string::npos &&
               message.find("--spec none") != std::string::npos &&
               message.find("--spec mtp") != std::string::npos &&
               message.find("--with-drafters") == std::string::npos,
           "a --spec backend's error names the backend, not --with-drafters", message);
    options.required_by.clear();
    message.clear();
    try {
        cv::check_attached_drafters(plan, options);
    } catch (const std::exception& error) { message = error.what(); }
    expect(message.find("--with-drafters requires every drafter") != std::string::npos,
           "the flag's error is as before", message);

    lines.clear();
    options.drafters = cv::Drafters::Default;
    cv::check_attached_drafters(plan, options);
    options.drafters = cv::Drafters::Off;
    cv::check_attached_drafters(plan, options);
    expect(lines.empty(), "a checkpoint's default and --no-drafters say nothing here");
}

// A GGUF model's companion drafter whose fetch failed is listed as failed in the manifest, so
// the next run retries it; left to the plan made from the artifact it would read "not in the
// artifact", which a GGUF never retries.
void companion_failure_is_retried() {
    const TempDir scratch("ninferno_drafter_plan_companion");
    const auto artifact = scratch.path() / "model.ninferno";
    cv::DrafterPlan plan;
    cv::PlannedDrafter companion;
    companion.decl.name      = "dflash";
    companion.decl.component = "dflash";
    plan.drafters            = {companion};
    plan.target.gguf_source  = true;

    cv::PlannedDrafter failed = companion;
    failed.status             = "failed: HF_HUB_OFFLINE is set";
    failed.fetch_failed       = true;
    const auto retried        = [&](const cv::DrafterPlan& made) {
        auto manifest               = made.to_json();
        manifest["registry_sha256"] = ninferno::spec::Registry::builtin().source_sha256();
        std::ofstream(ninferno::spec::manifest_path(artifact)) << manifest.dump(1);
        return cv::drafters_incomplete(artifact);
    };

    auto lacking               = plan;
    lacking.drafters[0].status = "not in the artifact: convert the target with --components";
    expect(!retried(lacking), "a GGUF's missing companion alone is not retried (the cause)");

    cv::carry_failures(plan, {failed});
    expect(plan.drafters[0].status == failed.status && plan.drafters[0].fetch_failed,
           "the failure is carried into the plan made from the artifact");
    expect(retried(plan), "the carried failure is retried by the next run");

    cv::DrafterPlan other       = lacking; // a drafter of another name keeps its own status
    other.drafters[0].decl.name = "other";
    cv::carry_failures(other, {failed});
    expect(other.drafters[0].status.starts_with("not in the artifact"),
           "a failure carries only to the drafter of its name");
}

// What acquire_model does about a reused artifact's drafters, for every start mode, source and
// manifest. Each row lists the actions for the start modes Default, Attach, Require, Off, first
// with the download gone, then with it present, each for a checkpoint and a GGUF model:
// N nothing, A attach, C companions then attach, R reconvert, P replan from the checkpoint,
// W warn, F fail.
void decide_table() {
    using K             = cv::DrafterActionKind;
    const auto manifest = [](bool exists, bool current, bool failed, bool bundle,
                             bool bundle_failed, bool missing_companion, bool gguf_source) {
        cv::ManifestState state;
        state.exists            = exists;
        state.parsed            = exists;
        state.registry_current  = current;
        state.failed            = failed;
        state.bundle_planned    = bundle;
        state.bundle_failed     = bundle_failed;
        state.missing_companion = missing_companion;
        state.gguf_source       = gguf_source;
        return state;
    };

    struct Row {
        const char* name;
        cv::ManifestState state;
        const char* actions; // gone: checkpoint, GGUF; present: checkpoint, GGUF
    };

    const Row rows[] = {
        {"no manifest", manifest(false, false, false, false, false, false, false),
         "AAAN NAAN RRRN NCCN"},
        {"complete", manifest(true, true, false, false, false, false, false),
         "NNNN NNNN NNNN NNNN"},
        {"another registry", manifest(true, false, false, false, false, false, false),
         "AAAN NAAN PPPN NCCN"},
        {"a failed drafter", manifest(true, true, true, false, false, false, false),
         "AAAN NAAN PPPN NCCN"},
        {"a bundle's plan, another registry",
         manifest(true, false, false, true, false, false, false), "NNNN NNNN PPPN NCCN"},
        {"a bundle's failed drafter", manifest(true, true, true, true, true, false, false),
         "WWFN NWFN PPPN NCCN"},
        {"a missing companion", manifest(true, true, false, false, false, true, false),
         "AAFN NAAN PPPN NCCN"},
        {"a GGUF's missing companion", manifest(true, true, false, false, false, true, true),
         "NNFN NNNN NNNN NNNN"},
        // Drafters an earlier start attached, from another registry: a GGUF's are attached again
        // under the default too (#1622).
        {"attached drafters, another registry",
         [&] {
             auto state     = manifest(true, false, false, false, false, false, true);
             state.attached = true;
             return state;
         }(),
         "AAAN AAAN PPPN CCCN"},
        // A GGUF whose refresh failed after a start had drafted: retried under the default too.
        {"a drafting GGUF's failed refresh",
         [&] {
             auto state     = manifest(true, true, true, false, false, false, true);
             state.attached = true;
             return state;
         }(),
         "AAAN AAAN PPPN CCCN"},
    };
    const cv::Drafters modes[] = {cv::Drafters::Default, cv::Drafters::Attach,
                                  cv::Drafters::Require, cv::Drafters::Off};
    const auto code            = [](K kind) {
        switch (kind) {
        case K::Nothing:
            return 'N';
        case K::Attach:
            return 'A';
        case K::CompanionsThenAttach:
            return 'C';
        case K::Reconvert:
            return 'R';
        case K::ReplanFromCheckpoint:
            return 'P';
        case K::Warn:
            return 'W';
        case K::Fail:
            return 'F';
        }
        return '?';
    };
    for (const auto& row : rows) {
        std::string made;
        for (const bool present : {false, true}) {
            for (const bool gguf : {false, true}) {
                for (const auto mode : modes) {
                    made += code(cv::decide_drafters(mode, gguf, present, row.state, false).kind);
                }
                made += ' ';
            }
        }
        made.pop_back();
        expect(made == row.actions, std::string("drafter action: ") + row.name,
               "made " + made + ", wanted " + row.actions);
    }
    // A caller that named the components converts nothing in: a GGUF's artifact is attached to.
    expect(cv::decide_drafters(cv::Drafters::Attach, true, true, rows[0].state, true).kind ==
               K::Attach,
           "named components: a GGUF's artifact is attached to, not converted again");
    expect(cv::decide_drafters(cv::Drafters::Default, true, true, rows[0].state, true).kind ==
               K::Nothing,
           "named components: a GGUF is not drafted by default");
    // The words of the two ways a bundle's failed drafter ends a start whose download is gone.
    const auto fail =
        cv::decide_drafters(cv::Drafters::Require, false, false, rows[5].state, false);
    expect(fail.message.find("fetch the model again") != std::string::npos,
           "a failed bundle drafter says to fetch the model again");
    const auto warn = cv::decide_drafters(cv::Drafters::Attach, false, false, rows[5].state, false);
    expect(warn.message.find("fetch the model again") != std::string::npos,
           "a warned bundle drafter says to fetch the model again");
    // --with-drafters on a model whose download is gone and whose companion is not in the
    // artifact (a checkpoint's Qwen3.8 DFlash2); a GGUF's is lacking when its components were named
    // without it, and fetching again changes nothing: the way out is to fetch the model again.
    const auto lacking =
        cv::decide_drafters(cv::Drafters::Require, false, false, rows[6].state, false);
    expect(lacking.kind == K::Fail &&
               lacking.message.find("not in the artifact") != std::string::npos &&
               lacking.message.find("fetch the model again") != std::string::npos,
           "a missing companion fails --with-drafters, saying to fetch the model again",
           lacking.message);
    expect(cv::decide_drafters(cv::Drafters::Require, true, false, rows[7].state, false).kind ==
               K::Nothing,
           "a GGUF's missing companion keeps the old row: fetching again would not add it");
    auto both              = rows[5].state;
    both.missing_companion = true;
    expect(cv::decide_drafters(cv::Drafters::Require, false, false, both, false)
               .message.starts_with("failed"),
           "a failed drafter is reported before a missing companion");
    expect(cv::drafters_enabled(cv::Drafters::Default, false) &&
               !cv::drafters_enabled(cv::Drafters::Default, true) &&
               cv::drafters_enabled(cv::Drafters::Attach, true) &&
               cv::drafters_enabled(cv::Drafters::Require, true) &&
               !cv::drafters_enabled(cv::Drafters::Off, false),
           "drafters are on by default for a checkpoint, when asked for a GGUF, never when off");
}

// A drafter the user gave on an earlier start is kept when the drafters are planned again without
// that flag (another drafter's retry, a registry update); a start that gives the name again takes
// the new mapping instead.
void keeps_given_drafters() {
    const ninferno::test::artifact_fixture::Fixture target;
    target.write();
    const auto manifest_path = ninferno::spec::manifest_path(target.entry);
    const std::string old    = R"({"drafters": [
        {"name": "mine", "status": "attached", "artifact": "/models/mine.ninferno", "artifact_id": "ab"},
        {"name": "assistant", "status": "failed: SSL connect error"}]})";
    std::ofstream(manifest_path) << old;
    (void)cv::attach_drafters(cv::DrafterPlan{}, target.entry, cv::AttachOptions{});
    const auto kept  = Json::parse(read_text(manifest_path));
    const auto names = [](const Json& m) {
        std::vector<std::string> out;
        for (const auto& d : m.at("drafters")) { out.push_back(d.value("name", std::string())); }
        return out;
    };
    expect(names(kept) == std::vector<std::string>{"mine"} &&
               kept["drafters"][0]["artifact_id"] == "ab",
           "a given drafter the new plan does not name is kept as it was");
    std::ofstream(manifest_path) << old;
    cv::AttachOptions again;
    again.drafter_artifacts["mine"] = "/models/other.ninferno";
    (void)cv::attach_drafters(cv::DrafterPlan{}, target.entry, again);
    // The new mapping is this start's (here a file that is not there), never the earlier one.
    const auto given = Json::parse(read_text(manifest_path));
    expect(
        std::none_of(given.at("drafters").begin(), given.at("drafters").end(),
                     [](const Json& d) { return d.value("artifact_id", std::string()) == "ab"; }),
        "a start that gives the name again does not keep the old mapping");
}

// A drafter that cannot be had (no hub and no checkpoint in the cache, downloads off, a conversion
// that fails) leaves its place to the one an earlier start attached: the start keeps its
// speculation, one line says what serves, why and what cures it, and a later start tries again.
// Under --drafter-download off a checkpoint in the cache is converted: there is nothing to
// download.
void keeps_earlier_drafter() {
    const TempDir scratch("ninferno_drafter_plan_earlier");
    const ninferno::test::artifact_fixture::Fixture target;
    target.write();
    ninferno::test::artifact_fixture::Fixture drafter;
    drafter.root["components"]["text"]["config"] =
        Json{{"architectures", {"Gemma4AssistantForCausalLM"}}, {"backbone_hidden_size", 256}};
    const std::string tokenizer = R"({"model": {"vocab": {"a": 0, "b": 1}}})";
    for (std::size_t i = 0; i < tokenizer.size(); ++i) {
        drafter.payload[i] = std::byte(tokenizer[i]);
    }
    drafter.root["objects"][0]["bytes"] = tokenizer.size();
    drafter.write();
    const auto manifest_path = spec::manifest_path(target.entry);

    spec::DrafterDecl declared;
    declared.name     = "assistant";
    declared.kind     = "gemma4_assistant";
    declared.repo     = "org/assistant";
    declared.revision = "c0ffee0123456789abcdef0123456789abcdef01";
    declared.recipe   = "gemma4_assistant_published";
    declared.quant    = "nvfp4";
    auto earlier      = declared;
    earlier.quant     = "q8";

    cv::AttachOptions options;
    options.fetch.cache    = scratch.path();
    options.fetch.endpoint = "http://127.0.0.1:9"; // no hub answers there
    // A start whose plan asks for `asked`, after one that attached `before` from `file`.
    const auto start = [&](const spec::DrafterDecl& before, const spec::DrafterDecl& asked,
                           std::uint64_t hidden = 256, bool named = false) {
        auto entry           = spec::drafter_json(before);
        entry["status"]      = "converted";
        entry["artifact"]    = drafter.entry.string();
        entry["artifact_id"] = std::filesystem::exists(drafter.entry)
                                   ? spec::artifact_id_hex(drafter.entry)
                                   : std::string("00");
        std::ofstream(manifest_path) << Json{{"drafters", Json::array({entry})}}.dump();
        cv::DrafterPlan plan;
        plan.target.engine               = "gemma4";
        plan.target.geometry.hidden_size = hidden;
        cv::PlannedDrafter d;
        d.decl      = asked;
        d.supported = true;
        d.named     = named;
        plan.drafters.push_back(d);
        return cv::attach_drafters(plan, target.entry, options);
    };
    const auto manifest = [&] { return Json::parse(read_text(manifest_path))["drafters"][0]; };
    const auto file     = drafter.entry.string();

    // Another quantization of it, no hub and no checkpoint here.
    auto plan  = start(earlier, declared);
    auto entry = manifest();
    expect(plan.drafters[0].status == "cached" && plan.drafters[0].artifact == file &&
               entry.value("status", "") == "cached" && entry.value("artifact", "") == file &&
               entry.value("quant", "") == "q8",
           "a drafter that cannot be had leaves its place to the earlier one", entry.dump());
    const auto waiting = entry.value("waiting", Json::object());
    expect(waiting.value("quant", "") == "nvfp4" &&
               waiting.value("status", "").starts_with("failed: "),
           "the manifest names the drafter planned and why it waits", entry.dump());
    auto state = cv::read_manifest_state(target.entry);
    expect(state.attached && state.failed && !state.bundle_failed && cv::drafters_incomplete(state),
           "a later start tries the drafter planned again");
    std::vector<std::string> lines;
    cv::AcquireOptions acquire;
    acquire.log = [&](const std::string& line) { lines.push_back(line); };
    for (const auto mode : {cv::Drafters::Attach, cv::Drafters::Default, cv::Drafters::Require}) {
        lines.clear();
        acquire.drafters = mode;
        try {
            cv::check_attached_drafters(plan, acquire);
        } catch (const std::exception& error) {
            expect(false, "an earlier drafter that serves stopped the start", error.what());
        }
        const auto said = lines.size() == 1 ? lines[0] : std::string();
        expect(line_starts_warning(said) &&
                   said.find("org/assistant in nvfp4 failed") != std::string::npos &&
                   said.find(drafter.entry.filename().string()) != std::string::npos &&
                   said.find("hf download org/assistant") != std::string::npos &&
                   said.find("speculative decoding off") == std::string::npos,
               "one line says what serves, why and what cures it", said);
    }
    // The very drafter planned: attached, with nothing to wait for (an update of the registry
    // that changes nothing of it).
    plan  = start(declared, declared);
    entry = manifest();
    expect(entry.value("status", "") == "cached" && entry.value("artifact", "") == file &&
               !entry.contains("waiting") && !cv::drafters_incomplete(target.entry),
           "the drafter planned, attached before, needs no checkpoint", entry.dump());
    lines.clear();
    cv::check_attached_drafters(plan, acquire);
    expect(lines.empty(), "nothing is said of it", lines.empty() ? "" : lines[0]);
    // One that has its full output head because its ranking was not found, planned again by a start
    // that finds the ranking and cannot have the checkpoint: kept, and still one to mend.
    {
        auto ranked          = declared;
        ranked.ranking       = "gemma4_ranking2.i64";
        ranked.proposal_rows = 98304;
        (void)start(ranked, ranked); // its file, as a start leaves it
        auto doc                     = Json::parse(read_text(manifest_path));
        doc["drafters"][0]["checks"] = Json::array({"note ranking gemma4_ranking2.i64 not found "
                                                    "(tools/spec/rankings, "
                                                    "share/ninferno/rankings): full drafter head"});
        std::ofstream(manifest_path) << doc.dump();
        expect(cv::drafters_incomplete(target.entry), "a start that finds the ranking plans it");
        cv::DrafterPlan again;
        again.target.engine               = "gemma4";
        again.target.geometry.hidden_size = 256;
        cv::PlannedDrafter d;
        d.decl      = ranked;
        d.supported = true;
        again.drafters.push_back(d);
        const auto kept = cv::attach_drafters(again, target.entry, options);
        entry           = manifest();
        expect(entry.value("status", "") == "cached" && entry.value("artifact", "") == file,
               "it keeps the one it has", entry.dump());
        lines.clear();
        cv::check_attached_drafters(kept, acquire);
        expect(lines.size() == 1 && line_starts_warning(lines[0]) &&
                   lines[0].find("org/assistant in nvfp4 failed") != std::string::npos,
               "and says why it has no better one", lines.empty() ? "" : lines[0]);
        expect(cv::drafters_incomplete(target.entry), "and a later start tries again",
               entry.dump());
        cv::ranking_dirs_for_test(std::vector<std::filesystem::path>{});
        expect(cv::full_head_warnings(target.entry, scratch.path()).size() == 1,
               "and one without the ranking still says what it costs", entry.dump());
        cv::ranking_dirs_for_test(std::nullopt);
    }
    // Downloads off: kept without a retry until a start may download.
    options.download = false;
    plan             = start(earlier, declared);
    entry            = manifest();
    state            = cv::read_manifest_state(target.entry);
    expect(entry.value("artifact", "") == file &&
               entry.value("waiting", Json::object()).value("status", "") == cv::kSkippedDownload &&
               state.download_skipped && !cv::drafters_incomplete(state) &&
               cv::drafters_incomplete(cv::with_download_policy(state, true)),
           "downloads off: the earlier drafter serves until a start may download", entry.dump());
    lines.clear();
    cv::check_attached_drafters(plan, acquire);
    expect(lines.size() == 1 &&
               lines[0].find("Start without --drafter-download off") != std::string::npos,
           "the line names the flag", lines.empty() ? "" : lines[0]);
    // Downloads off with the checkpoint in the cache: converted, as far as these bytes go.
    const auto snapshot =
        scratch.path() / "models--org--assistant" / "snapshots" / declared.revision;
    std::filesystem::create_directories(snapshot);
    std::ofstream(snapshot / "config.json") << drafter.root["components"]["text"]["config"].dump();
    expect(start(earlier, declared).drafters[0].waiting_status == cv::kSkippedDownload,
           "downloads off: a checkpoint without its weights is a download");
    std::ofstream(snapshot / "model.safetensors") << "no tensors";
    const auto tried = start(earlier, declared).drafters[0];
    expect(tried.waiting_status.starts_with("failed: ") && tried.artifact == file,
           "downloads off: a checkpoint in the cache is converted", tried.waiting_status);
    std::filesystem::remove_all(scratch.path() / "models--org--assistant");
    options.download = true;
    // Another repository's drafter serves too, but never for one the user named.
    auto moved = declared;
    moved.repo = "org/assistant-2";
    expect(start(declared, moved).drafters[0].artifact == file,
           "the registry names another repository: the earlier drafter serves");
    expect(start(declared, moved, 256, true).drafters[0].status.starts_with("failed: "),
           "a drafter the user named is not replaced by another repository's");
    // One that does not fit the target, or whose file is gone, does not serve.
    expect(start(earlier, declared, 512).drafters[0].status.starts_with("failed: "),
           "an earlier drafter that no longer fits does not serve");
    std::filesystem::remove(drafter.entry);
    expect(start(earlier, declared).drafters[0].status.starts_with("failed: "),
           "an earlier drafter whose file is gone does not serve");
}

// GPUs of two generations share a cache, and their builds' registries give one drafter two
// quantizations ("quant_by_arch"): a manifest the other build wrote is planned again until this
// build's file lies beside the other's; then each build serves its own from that manifest as it is.
void two_generations_share_a_cache() {
    const ninferno::test::artifact_fixture::Fixture target, drafter;
    target.write();
    drafter.write();
    const auto manifest_path      = spec::manifest_path(target.entry);
    const spec::ModelEntry* model = nullptr;
    spec::DrafterDecl own;
    for (const auto& entry : builtin().models()) {
        for (const auto& d : entry.drafters) {
            if (model == nullptr && d.kind == "gemma4_assistant") {
                model = &entry;
                own   = d;
            }
        }
    }
    expect(model != nullptr && !own.quant.empty(), "a drafter whose kind names its quantization");
    if (model == nullptr) { return; }
    auto other  = own;
    other.quant = own.quant == "q8" ? "nvfp4" : "q8";
    // A drafter's converted file, its report and its options, as an attach leaves them.
    const auto id   = spec::artifact_id_hex(drafter.entry);
    const auto file = [&](const spec::DrafterDecl& d) {
        return (drafter.directory /
                ("assistant" + spec::drafter_file_tail(d.recipe, d.quant, d.proposal_rows)))
            .string();
    };
    const auto convert = [&](const spec::DrafterDecl& d, const std::string& reported,
                             const std::string& made_with) {
        std::filesystem::copy_file(drafter.entry, file(d),
                                   std::filesystem::copy_options::overwrite_existing);
        std::ofstream(file(d) + ".conversion.json") << Json{{"artifact_id", reported}}.dump();
        std::ofstream(file(d) + ".options") << made_with;
    };
    convert(other, id, "tokenizer=a");
    auto entry           = spec::drafter_json(other);
    entry["status"]      = "converted";
    entry["artifact"]    = file(other);
    entry["artifact_id"] = id;
    const auto write     = [&](const Json& drafter_entry) {
        std::ofstream(manifest_path) << Json{
                {"schema", 1},
                {"entry", model->id},
                {"registry_sha256", builtin().source_sha256()},
                {"drafters",
             Json::array({drafter_entry})}}.dump();
        return read_text(manifest_path);
    };
    const auto served = [&] {
        const auto m = spec::read_manifest(manifest_path);
        return m && m->drafters.size() == 1 ? m->drafters[0].artifact : std::string();
    };
    const auto written = write(entry);
    expect(served() == file(other) && cv::drafters_incomplete(target.entry),
           "the other generation's drafter serves until this build's is converted");
    convert(own, id, "tokenizer=a");
    expect(served() == file(own) && !cv::drafters_incomplete(target.entry) &&
               read_text(manifest_path) == written,
           "this build's file beside it serves, and the manifest is left to the other one",
           served());
    // The other build's wait for its own quantization is not this one's.
    auto waited                 = entry;
    waited["waiting"]           = spec::drafter_json(own);
    waited["waiting"]["status"] = "failed: x";
    write(waited);
    expect(!cv::drafters_incomplete(target.entry), "this build's file is here: nothing waits");
    // A file that is not the one its report describes, or made with other options, is no drafter
    // of this target: planned again.
    write(entry);
    convert(own, "00", "tokenizer=a");
    expect(served() == file(other) && cv::drafters_incomplete(target.entry),
           "a file its report does not describe does not serve");
    convert(own, id, "tokenizer=b");
    expect(served() == file(other) && cv::drafters_incomplete(target.entry),
           "a file made with other options does not serve");
    // This build's own entry, and one the user gave, are left as they are.
    auto mine           = spec::drafter_json(own);
    mine["status"]      = "cached";
    mine["artifact"]    = file(own);
    mine["artifact_id"] = id;
    write(mine);
    expect(served() == file(own) && !cv::drafters_incomplete(target.entry),
           "this build's own drafter needs no plan");
    convert(own, id, "tokenizer=a");
    entry["status"] = "attached";
    write(entry);
    expect(served() == file(other) && !cv::drafters_incomplete(target.entry),
           "a drafter the user gave stays the one given");
}

// --drafter REPO: a drafter the registry does not pin. Its kind is read from its config's
// architecture; it is checked against the target as a declared one is and refused with a plain
// reason; one that fits is placed as its kind runs on the target's engine and replaces the
// declared drafter of its kind (the registry's own, named by its repository, is kept).
cv::DrafterTarget qwen9b() {
    cv::DrafterTarget t;
    t.repo         = "unsloth/Qwen3.5-9B-GGUF";
    t.engine       = "qwen3_5";
    t.architecture = "Qwen3_5ForConditionalGeneration";
    t.geometry = spec::Geometry{.hidden_size = 4096, .num_hidden_layers = 32, .vocab_size = 248320};
    t.fingerprint = "v1:qwen";
    t.gguf_source = true;
    t.lineage     = {"Qwen/Qwen3.5-9B"};
    return t;
}

Json dflash_config(std::uint64_t hidden, std::uint64_t vocab, std::uint64_t layers,
                   const char* arch = "DFlashDraftModel") {
    return Json{
        {"architectures", {arch}},
        {"hidden_size", hidden},
        {"vocab_size", vocab},
        {"num_target_layers", layers},
        {"block_size", 16},
        {"dflash_config", {{"target_layer_ids", {1, 8, 15, 22, 29}}, {"mask_token_id", 248070}}}};
}

void named_kind() {
    const auto kind = [](const char* arch) {
        return cv::named_drafter_kind(Json{{"architectures", {arch}}}, builtin());
    };
    expect(kind("DFlashDraftModel") == "dflash", "DFlash drafter kind", kind("DFlashDraftModel"));
    expect(kind("DFlash2DraftModel") == "dflash2", "DFlash2 drafter kind");
    expect(kind("Gemma4AssistantForCausalLM") == "gemma4_assistant", "Gemma 4 assistant kind");
    expect(kind("NemotronHMtpForCausalLM") == "nemotron_h_mtp", "MTP file kind");
    expect(kind("Eagle3DraftModel") == "eagle3", "a kind the registry knows, no engine runs");
    expect(kind("Qwen3ForCausalLM").empty(), "a model is no drafter kind");
}

void named_parse() {
    const auto hub = cv::parse_named_drafter("z-lab/Qwen3.5-9B-DFlash@5fc3b3d4");
    expect(hub && hub->repo == "z-lab/Qwen3.5-9B-DFlash" && hub->revision == "5fc3b3d4" &&
               hub->gguf.empty() && !hub->is_local(),
           "--drafter REPO@REV");
    const auto file = cv::parse_named_drafter("bartowski/Nemotron-GGUF:mtp-Q4_0");
    expect(file && file->repo == "bartowski/Nemotron-GGUF" && file->gguf == "mtp-Q4_0",
           "--drafter REPO:FILE names its GGUF file");
    expect(!cv::parse_named_drafter("drafter.ninferno"),
           "a converted file is the explicit --drafter");
    // The page's parser reads hub ids from their text, a path never (not even one that exists).
    for (const char* path : {".", "./org/name", "/tmp", "C:/x"}) {
        bool threw = false;
        try {
            (void)cv::parse_hub_drafter(path);
        } catch (const std::invalid_argument&) { threw = true; }
        expect(threw, std::string("a path is no hub drafter: ") + path);
    }
    expect(cv::parse_hub_drafter("org/name@abc:FILE").gguf == "FILE", "a hub id with its file");
    bool threw = false;
    try {
        (void)cv::parse_named_drafter("not a repo");
    } catch (const std::invalid_argument&) { threw = true; }
    expect(threw, "--drafter of neither a path nor a hub id is refused");
}

void named_refusals() {
    const auto t = qwen9b();
    // Another family's DFlash drafter (gpt-oss-20b's): another tokenizer, refused by it first.
    cv::PlannedDrafter other;
    other.decl.repo = "z-lab/gpt-oss-20b-DFlash";
    cv::check_named_drafter_config(t, dflash_config(2880, 201088, 24), "v1:gptoss", other,
                                   builtin());
    expect(!other.compatible && other.decl.kind == "dflash",
           "another family's DFlash does not fit");
    expect(other.reason == "its tokenizer differs from the model's: speculation would never accept",
           "the plain reason names the tokenizer", other.reason);
    // No tokenizer.json: the vocabulary size says the same.
    cv::PlannedDrafter sized;
    cv::check_named_drafter_config(t, dflash_config(4096, 201088, 32), "", sized, builtin());
    expect(!sized.compatible && sized.reason.find("tokenizer differs") != std::string::npos,
           "a vocabulary of another size is another tokenizer", sized.reason);
    // The same tokenizer, another width: made for another model.
    cv::PlannedDrafter wide;
    cv::check_named_drafter_config(t, dflash_config(5120, 248320, 32), "v1:qwen", wide, builtin());
    expect(!wide.compatible && wide.reason.find("another width") != std::string::npos,
           "a drafter of another width", wide.reason);
    // A kind the registry knows that no engine runs.
    cv::PlannedDrafter eagle;
    cv::check_named_drafter_config(
        t, Json{{"architectures", {"Eagle3DraftModel"}}, {"vocab_size", 248320}}, "v1:qwen", eagle,
        builtin());
    expect(!eagle.compatible && eagle.reason == "the qwen3_5 engine runs no eagle3 drafter",
           "an unsupported kind", eagle.reason);
    // Not a drafter at all.
    cv::PlannedDrafter model;
    cv::check_named_drafter_config(t, Json{{"architectures", {"Qwen3ForCausalLM"}}}, "v1:qwen",
                                   model, builtin());
    expect(!model.compatible && model.reason.starts_with("it is not a drafter NInferno knows"),
           "a model is not a drafter", model.reason);
}

void named_placement() {
    const auto t = qwen9b();
    cv::PlannedDrafter d;
    d.decl.repo = "someone/Qwen3.5-9B-DFlash-ft";
    d.commit    = "0123456789abcdef";
    cv::check_named_drafter_config(t, dflash_config(4096, 248320, 32), "v1:qwen", d, builtin());
    expect(d.compatible && d.named && d.decl.kind == "dflash" && d.decl.name == "dflash" &&
               d.decl.component == "dflash",
           "a Qwen target's DFlash drafter is a companion of its artifact",
           d.reason + " " + d.decl.component);
    // In the plan: the registry's DFlash (z-lab's) gives way to it; MTP stays.
    auto plan      = cv::plan_drafters(t, builtin());
    const auto has = [&](const cv::DrafterPlan& p, const std::string& repo) {
        return std::any_of(p.drafters.begin(), p.drafters.end(),
                           [&](const cv::PlannedDrafter& x) { return x.decl.repo == repo; });
    };
    expect(has(plan, "z-lab/Qwen3.5-9B-DFlash"), "the registry plans z-lab's DFlash for the 9B");
    auto replaced = plan;
    cv::add_named_drafter(replaced, d);
    expect(!has(replaced, "z-lab/Qwen3.5-9B-DFlash") && has(replaced, d.decl.repo),
           "the named drafter replaces the registry's of its kind");
    const auto it = std::find_if(replaced.drafters.begin(), replaced.drafters.end(),
                                 [](const cv::PlannedDrafter& x) { return x.named; });
    expect(it != replaced.drafters.end() && it->decl.revision == d.commit && it->required,
           "pinned at the commit it was checked at, and required");
    const Json manifest = replaced.to_json();
    expect(std::any_of(manifest["drafters"].begin(), manifest["drafters"].end(),
                       [](const Json& x) { return x.value("origin", std::string()) == "named"; }),
           "the manifest says the drafter was named");
    // The registry's own, named by its repository: kept as declared.
    cv::PlannedDrafter pinned = d;
    pinned.decl.repo          = "z-lab/Qwen3.5-9B-DFlash";
    pinned.decl.revision      = "";
    pinned.commit             = "5fc3b3d474760f18c516db87d84c37edbfd3ede6"; // checked at the pin
    auto same                 = plan;
    cv::add_named_drafter(same, pinned);
    expect(has(same, "z-lab/Qwen3.5-9B-DFlash") &&
               std::none_of(same.drafters.begin(), same.drafters.end(),
                            [](const cv::PlannedDrafter& x) { return x.named; }),
           "the registry's own drafter named stays the registry's");
    expect(std::any_of(same.drafters.begin(), same.drafters.end(),
                       [](const cv::PlannedDrafter& x) {
                           return x.decl.repo == "z-lab/Qwen3.5-9B-DFlash" && x.required;
                       }) &&
               std::none_of(
                   same.drafters.begin(), same.drafters.end(),
                   [](const cv::PlannedDrafter& x) { return x.required && x.decl.kind == "mtp"; }),
           "only the named drafter is required, the others keep the start's mode");
    expect(cv::registry_equivalent(plan, pinned) == "dflash",
           "the registry's drafter by its repository");
    // A re-upload of the same weights under another name (registry_equivalent by the LFS
    // digests, found by the caller): the registry's drafter and its measurements.
    cv::PlannedDrafter copy = d;
    copy.decl.repo          = "someone/Qwen3.5-9B-DFlash-reupload";
    copy.same_as            = "dflash";
    auto copied             = plan;
    cv::add_named_drafter(copied, copy);
    expect(has(copied, "z-lab/Qwen3.5-9B-DFlash") && !has(copied, copy.decl.repo),
           "byte-identical weights take the registry's drafter");
    expect(cv::registry_equivalent(plan, d).empty(),
           "another repository is another drafter without its digests");
    // The same repository is the registry's drafter only at its full pinned commit: a one-character
    // revision, or another commit, is not.
    cv::PlannedDrafter short_rev = pinned;
    short_rev.commit.clear();
    short_rev.decl.revision = "5";
    expect(cv::registry_equivalent(plan, short_rev).empty(), "a one-character @REV is no pin");
    cv::PlannedDrafter moved = pinned;
    moved.commit             = "0000000000000000000000000000000000000000";
    expect(cv::registry_equivalent(plan, moved).empty(), "another commit is another drafter");
    // Taken for a registry drafter the plan does not have (a plan the start made otherwise):
    // refused, never the default conversion of another drafter.
    cv::PlannedDrafter ghost = copy;
    ghost.same_as            = "assistant";
    bool refused             = false;
    try {
        auto p = plan;
        cv::add_named_drafter(p, ghost);
    } catch (const cv::NamedDrafterError&) { refused = true; }
    expect(refused, "a named drafter taken for a drafter the plan lacks is refused");
    // A local drafter converts under the hub cache, never in the user's folder.
    cv::FetchOptions fetch;
    fetch.cache     = "/cache/hub";
    const auto home = cv::local_drafter_home("/home/me/drafters/my-dflash", fetch);
    expect(home.parent_path() == std::filesystem::path("/cache/hub/ninferno-local-drafters") &&
               home.filename().string().starts_with("my-dflash-"),
           "a local drafter's conversion home", home.string());
    // ... and another one once the drafter is rewritten in place (its conversion is not reused).
    const auto dir = std::filesystem::temp_directory_path() / "ninferno_named_local_drafter";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "dflash.gguf", std::ios::binary) << "old weights";
    const auto before = cv::local_drafter_home(dir / "dflash.gguf", fetch);
    std::ofstream(dir / "dflash.gguf", std::ios::binary) << "new weights!";
    const auto after = cv::local_drafter_home(dir / "dflash.gguf", fetch);
    expect(before != after, "a local drafter rewritten in place converts again");
    // A local GGUF companion converts from its file, not the folder it lies in (where an auxiliary
    // DFlash GGUF is skipped, or another model taken).
    cv::PlannedDrafter local_companion;
    local_companion.named     = true;
    local_companion.decl.repo = (dir / "dflash.gguf").string();
    cv::FetchResult fetched;
    fetched.model    = dir / "dflash.gguf";
    fetched.snapshot = dir;
    expect(cv::companion_source(local_companion, fetched) == dir / "dflash.gguf",
           "a local GGUF companion is its file");
    cv::FetchResult folder;
    folder.model = folder.snapshot = dir / "checkpoint";
    std::filesystem::create_directories(folder.model);
    expect(cv::companion_source(local_companion, folder) == folder.snapshot,
           "a checkpoint companion is its folder");
    std::filesystem::remove_all(dir);
    // A dense target's block-mask DFlash drafter is a separate drafter, converted as published.
    cv::DrafterTarget gptoss;
    gptoss.repo         = "unsloth/gpt-oss-20b-GGUF";
    gptoss.engine       = "dense";
    gptoss.architecture = "GptOssForCausalLM";
    gptoss.geometry =
        spec::Geometry{.hidden_size = 2880, .num_hidden_layers = 24, .vocab_size = 201088};
    cv::PlannedDrafter block;
    auto config                                 = dflash_config(2880, 201088, 24);
    config["dflash_config"]["target_layer_ids"] = {1, 5, 9, 13, 17};
    config["dflash_config"]["mask_token_id"]    = 200000;
    cv::check_named_drafter_config(gptoss, config, "", block, builtin());
    expect(block.compatible && block.decl.component.empty() &&
               block.decl.recipe == "dflash_published",
           "a dense target's DFlash drafter is its own artifact", block.reason);
}

// A separate drafter converted with its full output head because its ranking was not found: a start
// that finds the ranking attaches it anew, one that does not says so and serves it.
void drafter_without_ranking() {
    const TempDir scratch("ninferno_drafter_plan_ranking");
    const auto& dir     = scratch.path();
    const auto artifact = dir / "target.ninferno";
    Json assistant      = {{"name", "assistant"},
                           {"kind", "gemma4_assistant"},
                           {"status", "converted"},
                           {"ranking", "gemma4_ranking2.i64"},
                           {"proposal_rows", 98304},
                           {"checks", Json::array({"ok architecture Gemma4AssistantForCausalLM"})}};
    const auto write    = [&](const char* check) {
        auto entry = assistant;
        entry["checks"].push_back(check);
        std::ofstream(ninferno::spec::manifest_path(artifact)) << Json{
               {"registry_sha256", ninferno::spec::Registry::builtin().source_sha256()},
               {"target", {{"gguf_source", true}}},
               {"drafters", Json::array({entry})}}.dump();
        return cv::read_manifest_state(artifact);
    };
    const auto action = [](const cv::ManifestState& state) {
        return cv::decide_drafters(cv::Drafters::Default, true, true, state, false).kind;
    };
    const char* lost = "note ranking gemma4_ranking2.i64 not found (tools/spec/rankings, "
                       "share/ninferno/rankings): full drafter head";
    auto state       = write(lost);
    expect(!state.registry_current && action(state) == cv::DrafterActionKind::CompanionsThenAttach,
           "a start that finds the ranking attaches the drafter again");
    expect(cv::full_head_warnings(artifact, dir).empty(), "and has nothing to warn of");
    cv::ranking_dirs_for_test(std::vector<std::filesystem::path>{dir});
    state            = write(lost);
    const auto lines = cv::full_head_warnings(artifact, dir);
    expect(state.registry_current && action(state) == cv::DrafterActionKind::Nothing,
           "one that does not find it serves the drafter as it is");
    expect(lines.size() == 1 && lines.front().starts_with("warning: drafter assistant ") &&
               lines.front().find("gemma4_ranking2.i64") != std::string::npos &&
               lines.front().find(dir.string()) != std::string::npos,
           "after one warning that says where it looked", lines.empty() ? "" : lines.front());
    cv::ranking_dirs_for_test(std::nullopt);
    state = write("ok ranking gemma4_ranking2.i64 sha256:00 from /somewhere");
    expect(state.registry_current && cv::full_head_warnings(artifact, dir).empty(),
           "a drafter with its short head is attached once");
}

void base_model_of_fine_tunes() {
    // A safetensors fine-tune whose card names the base: its drafters, a fine-tune's.
    cv::DrafterTarget ft = qwen9b();
    ft.repo              = "someone/Qwen3.5-9B-roleplay";
    ft.gguf_source       = false;
    const auto tuned     = cv::plan_drafters(ft, builtin());
    expect(tuned.matched_by == "lineage" && tuned.base_model == "Qwen/Qwen3.5-9B",
           "a fine-tune names its base model", tuned.base_model);
    expect(tuned.to_json().value("base_model", std::string()) == "Qwen/Qwen3.5-9B",
           "the manifest records the base model");
    // A GGUF of the base itself (its GGUF names it): a quantization, not a fine-tune.
    const auto quant = cv::plan_drafters(qwen9b(), builtin());
    expect(quant.matched_by == "lineage" && quant.base_model.empty(),
           "a quantization of the base model is no fine-tune", quant.base_model);
    // A fine-tune's GGUF names the fine-tune, whose card names the base (two steps of lineage).
    cv::DrafterTarget ft_gguf = qwen9b();
    ft_gguf.repo              = "someone/Qwen3.5-9B-roleplay-GGUF";
    ft_gguf.lineage           = {"someone/Qwen3.5-9B-roleplay", "Qwen/Qwen3.5-9B"};
    const auto two            = cv::plan_drafters(ft_gguf, builtin());
    expect(two.base_model == "Qwen/Qwen3.5-9B", "a fine-tune's GGUF, two steps of lineage",
           two.base_model);
    // Named by nothing, of the base's shape and vocabulary: a fine-tune by its shape.
    cv::DrafterTarget shaped = qwen9b();
    shaped.repo              = "someone/unknown-9B-GGUF";
    shaped.lineage           = {};
    const auto similar_plan  = cv::plan_drafters(shaped, builtin());
    expect(similar_plan.matched_by == "similar" && similar_plan.base_model == "Qwen/Qwen3.5-9B",
           "a model of the base's shape takes its drafters as a fine-tune's",
           similar_plan.matched_by + " " + similar_plan.base_model);
}

// A drafter built into the artifact is the one it was converted from (its provenance), whatever the
// registry names by now: the snapshot's directory in the hub cache holds the repository and commit.
void built_in_identity() {
    const auto from = [](const std::string& path) {
        const ninferno::artifact::Json provenance{{"sources", {{"dflash2", {{"path", path}}}}}};
        return cv::built_from(provenance, "dflash2").id();
    };
    expect(from("/c/hub/models--org--A-Drafter/snapshots/abc123") == "org/A-Drafter@abc123",
           "a snapshot of the hub cache names its repository and commit");
    expect(from("/c/hub/models--org--A-Drafter/snapshots/abc123/draft.gguf") ==
               "org/A-Drafter@abc123",
           "a file of the snapshot too");
    expect(from("/home/me/drafter").empty() && from("").empty(),
           "a drafter from a local directory has no hub name");
    expect(cv::built_from(ninferno::artifact::Json::object(), "dflash2").empty(),
           "a component no source is recorded for has none");
}

} // namespace

int main() {
    num_target_layers();
    looped_target();
    dspine_is_no_dflash();
    keeps_given_drafters();
    keeps_earlier_drafter();
    two_generations_share_a_cache();
    lineage();
    reused_lineage();
    reused_gguf_source();
    dense_scope();
    nemotron_geometry();
    gemma_qat();
    nemotron_mapper();
    similar();
    checkpoint_engine();
    checkpoint_mtp();
    retry_failed_drafter();
    automatic_drafter_missing();
    companion_failure_is_retried();
    decide_table();
    named_kind();
    named_parse();
    named_refusals();
    named_placement();
    base_model_of_fine_tunes();
    drafter_without_ranking();
    built_in_identity();
    if (failures == 0) { std::cout << "drafter plan: ok\n"; }
    return failures == 0 ? 0 : 1;
}
