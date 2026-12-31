#pragma once

// A loaded dense decoder: its config and every parameter in the form its Op consumes. Immutable;
// execution state lives in Session.

#include "core/device.h"
#include "core/tensor.h"
#include "core/weight.h"
#include "models/common/expert_offload.h"
#include "models/common/prompt_activations.h"
#include "models/dense/config.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/weight_input.h"
#include "ninferno/types.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace ninferno::models {
struct ArtifactBacking; // models/common/loading.h
} // namespace ninferno::models

namespace ninferno::artifact {
class Reader;
struct Directory;
} // namespace ninferno::artifact

namespace ninferno::models::dense {

using Projection = ops::SingleProjectionWeight;

// A layer's parameters. Norm and bias tensors a configuration does not use stay empty.
struct Layer {
    Tensor attention_norm, attention_post_norm, ffn_norm, ffn_post_norm;
    Tensor query_norm, key_norm;
    Tensor query_bias, key_bias, value_bias, output_bias;
    // One plane whose rows are [q; k; v], or [q; k] with v apart (a GGUF layer whose v takes a
    // wider type), or three apart when the artifact could not pack them. With an output gate the
    // plane may hold its rows after k: [q; k; gate; v] or [q; k; gate] (gate_in_qkv).
    std::optional<Projection> qkv;
    Projection query, key, value; // value: beside a [q; k] qkv too
    Projection output;
    // The attention output gate W_g [Hq*D, H] (attention_output_gate) apart, else empty.
    std::optional<Projection> attention_gate;
    bool gate_in_qkv = false;
    // One plane whose rows are [gate; up], or two apart when the artifact could not pack them.
    std::optional<Projection> gate_up;
    Projection gate, up;
    Projection down;
    // A MoE decoder's routed feed-forward (every stacked bank one complete plane), and a layer's
    // attention sink logits (FP32 [Hq]).
    std::optional<ops::MoeWeights> moe;
    Tensor sinks;
};

// A layer's attention projections as they are stored: the packed plane, what stands apart from it,
// and the output.
[[nodiscard]] std::vector<const Projection*> attention_projections(const Layer& layer);

struct Weights {
    Weight token_embedding; // the embedding multiplier is folded in at conversion
    Projection output_head; // the logit divisor is folded in at conversion
    Tensor final_norm;
    // Gain-1 BF16 vectors for the norms that have no weight ([H]: the embedding norm; [D]: an
    // unscaled q/k norm); empty when the configuration has none.
    Tensor unit_gain_hidden, unit_gain_head;
    std::vector<Layer> layers;
    std::vector<Tensor> inv_freq;      // FP32 [rotary_dim/2] per rope group, on the device
    std::vector<Tensor> long_inv_freq; // a LongRoPE group's long mode (else empty), likewise
};

// Which activation policy the projections run: each Use's recorded one (W4A4 where an NVFP4
// checkpoint was calibrated for it) or BF16 activations everywhere.
enum class ActivationProfile : std::uint8_t { Artifact, A16 };

class Model {
public:
    static std::unique_ptr<Model> load(const std::filesystem::path& path, DeviceContext& device,
                                       ActivationProfile profile,
                                       const ExpertOffloadLoad& offload = {});
    // The model an artifact's directory describes, without its payload or a device (the plan
    // without the weights, #615): the parameters load binds and prepares, each a view of its
    // object at an address that is never read (loading::Demands::describe), so what the start's
    // workspace planner reads (target_workspace_plan) is the start's. The RoPE frequencies and
    // the unit gains a load uploads stay empty. Throws where load would refuse the bindings, or
    // where one reads the payload (a Use's activation divisor reads as 1).
    static std::unique_ptr<Model> describe(const artifact::Directory& directory,
                                           ActivationProfile profile);
    ~Model();

    [[nodiscard]] const Config& config() const noexcept { return config_; }
    [[nodiscard]] const Weights& weights() const noexcept { return weights_; }

    // The expert offload's cache; null without it.
    [[nodiscard]] ExpertCache* expert_cache() const noexcept { return expert_cache_.get(); }

    [[nodiscard]] const ExpertOffloadLoad& expert_offload() const noexcept { return offload_; }

    // What a prompt's calls do with the attention matrices the publisher marked for 16-bit
    // activations (models/common/prompt_activations.h); nullopt: the model has none, or runs
    // ActivationProfile::A16.
    [[nodiscard]] std::optional<PromptInt8> prompt_int8() const noexcept { return prompt_int8_; }

    // The policy a prompt's call gives an attention projection.
    [[nodiscard]] ops::LinearPolicy prompt_policy(const Projection& p) const noexcept {
        return prompt_int8_ == PromptInt8::Taken && marked_16(p) ? ops::LinearPolicy::AllowA8
                                                                 : p.policy;
    }
    [[nodiscard]] std::uint64_t device_bytes() const noexcept;
    [[nodiscard]] double upload_seconds() const noexcept;
    [[nodiscard]] std::uint64_t host_to_device_bytes() const noexcept;

private:
    Model() = default;

    // An NVFP4 matrix whose publisher marked it for 16-bit activations.
    [[nodiscard]] static bool marked_16(const Projection& p) noexcept {
        return p.weight.qtype == QType::NVFP4 && p.policy == ops::LinearPolicy::A16Only;
    }
    // load and describe: `device` null binds without the payload.
    static std::unique_ptr<Model> build(const artifact::Reader& reader, DeviceContext* device,
                                        ActivationProfile profile,
                                        const ExpertOffloadLoad& offload);
    std::unique_ptr<ArtifactBacking> backing_;
    Config config_;
    Weights weights_;
    std::optional<PromptInt8> prompt_int8_;
    ExpertOffloadLoad offload_;
    std::unique_ptr<ExpertCache> expert_cache_; // reads the backing: freed before it
};

} // namespace ninferno::models::dense
