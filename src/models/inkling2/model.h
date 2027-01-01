#pragma once

// The immutable loaded Inkling 2 model: its config and the parameters prepared from the artifact
// (docs/maintainer/inkling2-model.md). Execution state (KV planes, convolution states, workspace)
// lives in Target.

#include "core/device.h"
#include "core/tensor.h"
#include "models/common/expert_offload.h"
#include "models/common/prompt_activations.h"
#include "models/inkling2/config.h"
#include "ninferno/ops/moe.h"
#include "ninferno/ops/weight_input.h"

#include <array>
#include <filesystem>
#include <memory>
#include <optional>
#include <vector>

namespace ninferno::models {
struct ArtifactBacking;
} // namespace ninferno::models

namespace ninferno::artifact {
struct Directory;
class Reader;
} // namespace ninferno::artifact

namespace ninferno::models::inkling2 {

using Projection = ops::SingleProjectionWeight;

// A looped layer's controller for one of q, k, v, ffn: z = down [n(c); n(m)], gain = up_g z,
// forget = up_f z.
struct Controller {
    Projection down, gain, forget;
    std::optional<Projection> packed;
};

struct Layer {
    LayerKind kind = LayerKind::Sliding;
    // Sliding: input_norm feeds q, k and v; full: one norm each.
    Tensor input_norm, q_norm, k_norm, v_norm;
    Projection query, key, value, gate, relative, sink, output;
    Projection key_taps, value_taps;                    // full layers only
    Tensor query_clip, relative_clip, relative_bias;    // FP32 [Hq, D], [Hq, Dr], [extent, Dr]
    Tensor key_conv, value_conv, output_conv, ffn_conv; // FP32 [C, 4]
    Tensor attention_query;                             // FP32 [m, H] (m 1 or 3); absent on layer 0
    Tensor ffn_query;                                   // FP32 [1, H]
    Tensor ffn_norm;
    ops::MoeWeights moe;
    ops::MoeConfig moe_config;
    // Looped layers only.
    Tensor message_query; // FP32 [4, H]
    std::array<Controller, 4> control{};
};

struct Weights {
    Projection token_embedding; // read by ops::embedding
    Tensor embedding_norm, final_norm, output_query;
    Projection output_head;
    std::vector<Layer> layers;
};

// Which activation policy the projections and the experts run: each Use's recorded one, or BF16
// activations everywhere (--activations exact).
enum class ActivationProfile : std::uint8_t { Artifact, A16 };

class Model {
public:
    // `offload`: the routed experts in host memory and their Device cache.
    static std::unique_ptr<Model> load(const std::filesystem::path& path, DeviceContext& device,
                                       ActivationProfile profile,
                                       const ExpertOffloadLoad& offload = {});
    // The model an artifact's directory describes, without its payload or a device (the plan
    // without the weights, #615): the parameters load binds and prepares, each a view of its
    // object at an address that is never read (loading::Demands::describe), so what the start's
    // workspace planner reads (target_workspace_plan) is the start's. Throws where load would
    // refuse the bindings, or where one reads the payload.
    static std::unique_ptr<Model> describe(const artifact::Directory& directory,
                                           ActivationProfile profile);
    ~Model();

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] const Weights& weights() const noexcept { return weights_; }

    // The expert offload's cache; null without it.
    [[nodiscard]] ExpertCache* expert_cache() const noexcept { return expert_cache_.get(); }

    [[nodiscard]] const ExpertOffloadLoad& expert_offload() const noexcept { return offload_; }

    // What a prompt's calls do with experts the publisher marked for 16-bit activations
    // (models/common/prompt_activations.h); nullopt: the model has none, or runs
    // ActivationProfile::A16.
    [[nodiscard]] std::optional<PromptInt8> prompt_experts() const noexcept {
        return prompt_experts_;
    }

    // Device bytes the prepared parameters occupy, the upload's time and its host-to-device bytes.
    [[nodiscard]] std::uint64_t device_bytes() const noexcept;
    [[nodiscard]] double upload_seconds() const noexcept;
    [[nodiscard]] std::uint64_t host_to_device_bytes() const noexcept;

private:
    Model() = default;
    // load and describe: `device` null binds without the payload.
    static std::unique_ptr<Model> build(const artifact::Reader& reader, DeviceContext* device,
                                        ActivationProfile profile,
                                        const ExpertOffloadLoad& offload);
    std::optional<PromptInt8> prompt_experts_;
    Config config_;
    Weights weights_;
    std::unique_ptr<ArtifactBacking> backing_;
    ExpertOffloadLoad offload_;
    std::unique_ptr<ExpertCache> expert_cache_; // reads the backing: freed before it
};

} // namespace ninferno::models::inkling2
