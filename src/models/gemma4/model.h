#pragma once

// The immutable loaded models of the family: a Gemma 4 target and its two kinds of drafter. Each
// owns its materialized artifact and the parameters prepared from it; nothing here is mutated by
// execution, which lives in Session.

#include "core/device.h"
#include "models/common/expert_cache.h"
#include "models/common/verify_head.h"
#include "models/gemma4/config.h"
#include "models/gemma4/weights.h"
#include "ninferno/types.h"
#include "models/speculation/dflash.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace ninferno::models {
// Everything a loaded model's weights point into (models/common/loading.h): its materialized
// artifact and the device buffers derived from it.
struct ArtifactBacking;
} // namespace ninferno::models

namespace ninferno::models::gemma4 {

using models::ArtifactBacking;

// Which activation profile the NVFP4 projections may use.
// - `Artifact` honours each Use's recorded policy (W4A4 where the checkpoint was calibrated for
//   it), the expert bank's prefill route included.
// - `A16` keeps the activations of every dense projection (attention, dense MLP, head) in BF16;
//   the 26B-A4B expert bank keeps its recorded W4A4 prefill route, so on that model this profile
//   is mixed.
// - `A16Full` is `A16` plus W4A16 experts: no activation is encoded to four bits anywhere.
// On a model without an expert bank `A16Full` equals `A16`. Decode and verify widths (T <= 16)
// already run the expert bank in BF16 under every profile.
enum class ActivationProfile : std::uint8_t { Artifact, A16, A16Full };

// Expert offload (EngineOptions::expert_offload): the routed experts bound in mapped pinned host
// memory and a Device cache of `cache_mib` of them (models/common/expert_cache.h); `cpu`: the CPU
// computes a share of each call's misses (EngineOptions::expert_cpu).
struct ExpertOffloadLoad {
    bool mapped             = false;
    std::uint32_t cache_mib = 0;
    bool cpu                = false;
    // The last file_layers layers' experts stay in the artifact's file: the host could not pin
    // them (LoadOptions::expert_file_layers, #1574).
    std::uint32_t file_layers = 0;
};

class Model {
public:
    // `vision`: also bind the artifact's vision tower (its "vision" component; refused when it
    // has none). Without it the tower is not loaded at all. `offload`: the routed experts in host
    // memory and their Device cache (an MoE model's generic expert Op only).
    static std::unique_ptr<Model> load(const std::filesystem::path& path, DeviceContext& device,
                                       ActivationProfile profile, bool vision = false,
                                       const ExpertOffloadLoad& offload = {});
    ~Model();

    [[nodiscard]] const Config& config() const noexcept { return config_; }

    [[nodiscard]] const Weights& weights() const noexcept { return weights_; }

    // The expert offload's cache (null without offload): between_rounds lands its counters.
    [[nodiscard]] ExpertCache* expert_cache() const noexcept { return expert_cache_.get(); }

    // The output head as a round's verify reads it.
    [[nodiscard]] VerifyHead* verify_head() const noexcept { return verify_head_.get(); }

    // The expert offload the model was loaded with (its load options name it, as the plan's do).
    [[nodiscard]] const ExpertOffloadLoad& expert_offload() const noexcept { return offload_; }
    [[nodiscard]] const std::optional<VisionConfig>& vision_config() const noexcept {
        return vision_config_;
    }
    [[nodiscard]] const std::optional<VisionWeights>& vision_weights() const noexcept {
        return vision_weights_;
    }

    // The token embedding of `ids` into BF16 [H, T]: the table rows, times the embedding scale
    // when the table does not carry it folded in.
    void embed(const Tensor& ids, Tensor& out, cudaStream_t stream) const;

    [[nodiscard]] std::uint64_t device_bytes() const noexcept;
    [[nodiscard]] double upload_seconds() const noexcept;
    [[nodiscard]] std::uint64_t host_to_device_bytes() const noexcept;

private:
    Model() = default;
    std::unique_ptr<ArtifactBacking> backing_;
    Config config_;
    Weights weights_;
    std::optional<VisionConfig> vision_config_;
    std::optional<VisionWeights> vision_weights_;
    ExpertOffloadLoad offload_;
    std::unique_ptr<ExpertCache> expert_cache_;
    std::unique_ptr<VerifyHead> verify_head_;
};

class Drafter {
public:
    // Binds a drafter artifact and checks it fits `target`: the backbone width, query and KV
    // heads, head size, rotary pairs and theta, vocabulary and window: the attention geometry it
    // reads from the target's cache.
    static std::unique_ptr<Drafter> load(const std::filesystem::path& path, DeviceContext& device,
                                         const Config& target);
    ~Drafter();

    [[nodiscard]] const DrafterConfig& config() const noexcept { return config_; }

    [[nodiscard]] const DrafterWeights& weights() const noexcept { return weights_; }

    // The rows of its head that score `tokens`: those of a restricted head's shortlist it has.
    [[nodiscard]] std::vector<TokenId> head_rows(std::span<const TokenId> tokens) const;

    [[nodiscard]] std::uint64_t device_bytes() const noexcept;

private:
    Drafter() = default;
    std::unique_ptr<ArtifactBacking> backing_;
    DrafterConfig config_;
    DrafterWeights weights_;
    std::vector<std::int32_t> shortlist_; // weights_.head_token_ids on the host
};

// z-lab's DFlash drafter: the one every target runs (models/speculation/dflash.h).
using speculation::DFlashConfig;
using speculation::DFlashDrafter;
using speculation::DFlashWeights;

} // namespace ninferno::models::gemma4
