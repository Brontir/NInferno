#include "runtime/engine/model_instance.h"
#include "runtime/engine/family_experts.h"

#include "runtime/engine/hf_text_frontend.h"
#include "runtime/engine/prompt_activations_note.h"

#include "core/startup.h"
#include "models/inkling2/model.h"
#include "models/inkling2/program_family.h"
#include "models/speculation/dflash.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninferno::runtime {
namespace {

// The loaded model, its DFlash2 drafter (an artifact of its own) and the frontend resources its
// tokenizer and chat template were built from.
class Inkling2LoadedModel final : public LoadedModel {
public:
    std::unique_ptr<models::inkling2::Model> model;
    std::unique_ptr<models::speculation::DFlashDrafter> drafter;
    HfTextFiles text;
};

} // namespace

FamilyLoad load_inkling2(const EngineOptions& options, DeviceContext& device) {
    refuse_qwen_only_options(options, "Inkling 2");
    // Before the weights load (validate_options repeats it after).
    const bool drafts = options.speculative.backend != SpeculativeBackend::None;
    if (drafts && options.speculative.backend != SpeculativeBackend::DFlash2) {
        throw std::invalid_argument("Inkling 2 speculates with a DFlash2 drafter only (--spec "
                                    "dflash2 --drafter)");
    }
    if (drafts && options.speculative.drafter.empty()) {
        throw std::invalid_argument("Inkling 2 speculation needs its drafter artifact: --drafter, "
                                    "or the drafter named in the model's speculation profile");
    }
    std::string drafter_note;
    auto loaded = std::make_unique<Inkling2LoadedModel>();
    {
        StartupPhaseScope inspect(options.startup_observer, StartupPhase::ArtifactInspect);
        loaded->text = read_hf_text_files(options.artifact_path);
        inspect.complete();
    }
    {
        StartupPhaseScope binding(options.startup_observer, StartupPhase::TargetPlan);
        loaded->model =
            models::inkling2::Model::load(options.artifact_path, device,
                                          options.activations == ActivationMode::Exact
                                              ? models::inkling2::ActivationProfile::A16
                                              : models::inkling2::ActivationProfile::Artifact,
                                          models::expert_offload_load(options));
        if (drafts) {
            const auto& c   = loaded->model->config();
            loaded->drafter = models::speculation::DFlashDrafter::load(
                options.speculative.drafter, device,
                models::speculation::TargetShape{.hidden_size = c.hidden_size,
                                                 .vocab_size  = c.vocab_rows,
                                                 .layers      = c.visits(),
                                                 .places      = c.visits() + 1});
            if (!loaded->drafter->config().dflash2) {
                throw std::invalid_argument("this drafter is a DFlash (not DFlash2) drafter");
            }
            // As load_dense: prefill sums the feature projection tap by tap.
            std::string why;
            drafter_note = loaded->drafter->split_feature_projection(device, &why)
                               ? std::string("DFlash2 feature projection split by tap")
                               : "DFlash2 feature projection whole (" + why + ")";
        }
        device.synchronize();
        binding.complete();
    }
    const models::inkling2::Model& model = *loaded->model;
    const auto& config                   = model.config();

    StartupPhaseScope frontend(options.startup_observer, StartupPhase::FrontendInitialize);
    FamilyLoad out;
    // The routed experts (family_experts.h), as the dry run reads them from the config.
    const ExpertFacts experts     = expert_facts(config);
    out.routed_experts            = experts.routed;
    out.experts_per_token         = experts.per_token;
    const std::int32_t vocabulary = attach_hf_text_frontend(
        out, loaded->text, options, static_cast<std::size_t>(config.vocab_size), "inkling2");
    out.execution = models::inkling2::make_program_execution(
        model, loaded->drafter.get(), device, vocabulary,
        models::qwen3_5::suppressed_tokens(loaded->text.generation_config_json, vocabulary),
        options.activations, options.purpose);
    frontend.complete();

    LoadSummary& summary         = out.summary;
    summary.architecture         = "inkling2";
    summary.model_name           = options.artifact_path.stem().string();
    summary.upload_seconds       = model.upload_seconds();
    summary.host_to_device_bytes = model.host_to_device_bytes();
    if (loaded->drafter) { summary.host_to_device_bytes += loaded->drafter->device_bytes(); }
    summary.prefill_signature    = "inkling2-prefill-1:" + std::to_string(config.visits()) + "x" +
                                std::to_string(config.hidden_size) + ":" +
                                std::to_string(config.vocab_size);
    summary.prompt_activations =
        prompt_activations_note(model.prompt_experts(), "inkling2_text", "the experts'");
    summary.drafter = std::move(drafter_note);
    out.model       = std::move(loaded);
    return out;
}

} // namespace ninferno::runtime
