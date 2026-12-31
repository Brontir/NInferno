#pragma once

#include "artifact/framing.h"
#include "artifact/materializer.h"
#include "core/arena.h"
#include "models/qwen3_5/config.h"
#include "models/qwen3_5/frontend/resources.h"
#include "models/qwen3_5/weights.h"
#include "ninferno/ops/weight_input.h"

#include <memory>
#include <span>
#include <string>

namespace ninferno::models::qwen3_5 {

struct InstanceInfo {
    std::string name;
    std::string provenance_json;
    artifact::ArtifactId artifact_id{};
};

class LoadPlan;

// What a linear reads of a bound weight's use `use_index` (Model::input): its view, the policy
// its artifact records at the run's activations (models::effective_policy; under
// --activations int8 a head or embedding recorded A16Only keeps BF16 activations) and its
// activation divisor. Without `use_index` the weight must have one use.
[[nodiscard]] ops::WeightInput
bound_weight_input(const BoundWeight& parameter, std::size_t use_index, const LoadOptions& options);
[[nodiscard]] ops::WeightInput bound_weight_input(const BoundWeight& parameter,
                                                  const LoadOptions& options);

// Hands a file's FP8 matrices (one multiplier a row) the policy of its NVFP4 ones where those read
// their activations in four bits: the generic path may then read theirs in eight at every shape
// (ops/generic/generic_fp8_block.h, fp8_row_a8_policy). It allows nothing coarser: no kernel reads
// an FP8 weight's activations in four bits. A file without such a matrix keeps its policies.
void share_four_bit_policy(std::span<BoundWeight> weights);

class Model {
public:
    ~Model();
    Model(const Model&)            = delete;
    Model& operator=(const Model&) = delete;
    Model(Model&&)                 = delete;
    Model& operator=(Model&&)      = delete;

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] const LoadOptions& options() const noexcept { return options_; }

    [[nodiscard]] const ModelWeights& weights() const noexcept { return weights_; }

    [[nodiscard]] const BoundWeight& weight(WeightId id) const { return bound_.at(id.index); }

    [[nodiscard]] ops::WeightInput input(WeightUseId id) const;
    [[nodiscard]] ops::WeightInput input(WeightId id) const;

    [[nodiscard]] std::span<const BoundWeight> weight_data() const noexcept { return bound_; }

    [[nodiscard]] const FrontendResources& resources() const noexcept { return resources_; }

    [[nodiscard]] const InstanceInfo& info() const noexcept { return info_; }

    [[nodiscard]] const artifact::MaterializationStats& storage_stats() const noexcept {
        return backing_.stats();
    }

    // After it the weights are on the device (artifact::MaterializedArtifact::finish_upload).
    void finish_upload() { backing_.finish_upload(); }

    // The artifact's materialized objects (a Residency::Remote object's place in the file).
    [[nodiscard]] const artifact::MaterializedArtifact& backing() const noexcept {
        return backing_;
    }

private:
    friend std::unique_ptr<Model> materialize_model(LoadPlan&&, DeviceContext&,
                                                    const StartupObserver*, artifact::Upload);
    Model(Config config, LoadOptions options, ModelWeights weights, std::vector<BoundWeight> bound,
          FrontendResources resources, InstanceInfo info, artifact::MaterializedArtifact backing,
          DeviceBuffer yarn_frequencies);

    // Destroy all borrowers before backing. The caller keeps DeviceContext alive through cleanup.
    artifact::MaterializedArtifact backing_;
    DeviceBuffer yarn_frequencies_; // RopeConfig::yarn_frequencies points into it
    Config config_;
    LoadOptions options_;
    ModelWeights weights_;
    std::vector<BoundWeight> bound_;
    FrontendResources resources_;
    InstanceInfo info_;
};

} // namespace ninferno::models::qwen3_5
