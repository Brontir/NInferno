#include "runtime/engine/model_instance.h"
#include "runtime/engine/family_experts.h"

#include "runtime/engine/hf_text_frontend.h"

#include "core/startup.h"
#include "models/dense/model.h"
#include "models/dense/program_family.h"
#include "models/speculation/dflash.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace ninferno::runtime {
namespace {

// The loaded decoder, its DFlash drafter (an artifact of its own) and the frontend resources its
// tokenizer and chat template were built from.
class DenseLoadedModel final : public LoadedModel {
public:
    std::unique_ptr<models::dense::Model> model;
    std::unique_ptr<models::speculation::DFlashDrafter> drafter;
    HfTextFiles text;
};

// LoadSummary::prompt_activations.
std::string prompt_activations_note(const models::dense::Model& model) {
    const auto rule = model.prompt_int8();
    if (!rule) { return {}; }
    const std::string& family = model.config().source_model_type;
    if (*rule == models::PromptInt8::Unmeasured) {
        return "prompts keep the publisher's 16 bits on the attention's matrices: what 8 cost has "
               "not been measured for " +
               (family.empty() ? std::string("this family") : family);
    }
    std::string measured;
    for (const auto& m : models::kPromptInt8Measurements) {
        if (m.source_model_type != family) { continue; }
        char numbers[96];
        std::snprintf(numbers, sizeof numbers,
                      ": mean KLD from exact %.5f for %.5f, %.0f %% less time", m.kld_8, m.kld_16,
                      100 * m.time_saved);
        measured += (measured.empty() ? "" : "; ") + std::string(m.board) + numbers;
    }
    return std::string(*rule == models::PromptInt8::Taken
                           ? "prompts run the attention's 16-bit matrices on int8 activations, "
                             "rounds on 16 bits (--activations exact: 16 everywhere)"
                           : "prompts keep the publisher's 16 bits on the attention's matrices: 8 "
                             "cost more accuracy than their time is worth") +
           " | measured on " + family + ": " + measured;
}

} // namespace

FamilyLoad load_dense(const EngineOptions& options, DeviceContext& device) {
    refuse_qwen_only_options(options, "the dense decoder");
    // A DFlash drafter, or a DFlash2 one (dynamic convolutions and a candidate selector: Muse
    // Glimmer 1.5's assistant, #1617).
    const bool dflash = options.speculative.backend == SpeculativeBackend::DFlash ||
                        options.speculative.backend == SpeculativeBackend::DFlash2;
    if (options.speculative.backend != SpeculativeBackend::None && !dflash) {
        throw std::invalid_argument("the dense decoder speculates with a DFlash or DFlash2 drafter "
                                    "only (--spec dflash --drafter)");
    }
    auto loaded = std::make_unique<DenseLoadedModel>();
    std::string drafter_note;
    {
        StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
        loaded->text = read_hf_text_files(options.artifact_path);
        inspect.complete();
    }
    {
        StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
        // --activations exact: BF16 activations on every projection, and (below) the invariant
        // route profile on every call.
        loaded->model = models::dense::Model::load(options.artifact_path, device,
                                                   options.activations == ActivationMode::Exact
                                                       ? models::dense::ActivationProfile::A16
                                                       : models::dense::ActivationProfile::Artifact,
                                                   models::expert_offload_load(options));
        if (dflash) {
            if (options.speculative.drafter.empty()) {
                throw std::invalid_argument(
                    "dense decoder DFlash speculation needs its drafter artifact: --drafter, or "
                    "the drafter named in the model's speculation profile");
            }
            loaded->drafter = models::speculation::DFlashDrafter::load(
                options.speculative.drafter, device, loaded->model->config());
            // The backend names the drafter's kind: a DFlash2 drafter drafts through its selector.
            if (loaded->drafter->config().dflash2.has_value() !=
                (options.speculative.backend == SpeculativeBackend::DFlash2)) {
                throw std::invalid_argument(
                    loaded->drafter->config().dflash2
                        ? "this drafter is a DFlash2 drafter: --spec dflash2"
                        : "this drafter is a DFlash (not DFlash2) drafter: --spec dflash");
            }
            // Split by tap, the drafter's feature projection lets the Program sum a prefill chunk's
            // projection as its forward reaches each tapped layer: the chunk keeps one [H, chunk]
            // sum instead of every tapped layer's [H, chunk] features. Whole (a format that does
            // not split, or no memory for the transient copy), the Program keeps the features and
            // projects them at once.
            std::string why;
            if (loaded->drafter->split_feature_projection(device, &why)) {
                drafter_note = "DFlash feature projection split by tap (" +
                               std::to_string(loaded->drafter->config().taps.size()) +
                               " slices): prefill sums it tap by tap";
            } else {
                drafter_note = "DFlash feature projection whole (" + why +
                               "): prefill keeps every tapped layer's features";
            }
        }
        device.synchronize();
        binding.complete();
    }
    const models::dense::Model& model = *loaded->model;
    const auto& config                = model.config();

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    FamilyLoad out;
    const std::int32_t vocabulary = attach_hf_text_frontend(
        out, loaded->text, options, static_cast<std::size_t>(config.vocab_size), "dense decoder");
    const ExpertFacts experts = expert_facts(config); // family_experts.h
    out.routed_experts        = experts.routed;
    out.experts_per_token     = experts.per_token;
    out.execution             = models::dense::make_program_execution(
        model, loaded->drafter.get(), device, vocabulary,
        models::qwen3_5::suppressed_tokens(loaded->text.generation_config_json, vocabulary),
        options.activations, options.purpose);
    frontend.complete();

    LoadSummary& summary         = out.summary;
    summary.architecture         = config.moe ? "moe_decoder" : "dense_decoder";
    summary.model_name           = options.artifact_path.stem().string();
    summary.upload_seconds       = model.upload_seconds();
    summary.host_to_device_bytes = model.host_to_device_bytes();
    // A separate drafter uploads its own weights: the plan ladder's weight bytes and the startup
    // log count them with the target's.
    if (loaded->drafter) { summary.host_to_device_bytes += loaded->drafter->device_bytes(); }
    summary.prefill_signature    = "dense-prefill-1:" + std::to_string(config.layers) + "x" +
                                std::to_string(config.hidden_size) + ":" +
                                std::to_string(config.vocab_size) +
                                (config.moe ? ":moe" + std::to_string(config.moe->experts) : "");
    summary.drafter            = std::move(drafter_note);
    summary.prompt_activations = prompt_activations_note(model);
    out.model       = std::move(loaded);
    return out;
}

} // namespace ninferno::runtime
