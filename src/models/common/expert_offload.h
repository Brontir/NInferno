#pragma once
// The expert offload as a family's loader takes it: what the options ask, where each routed
// layer's banks are bound, and the Device cache over them (models/common/expert_cache.h).
#include "models/common/expert_cache.h"
#include "models/load_options.h"
#include "ninferno/types.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace ninferno::artifact {
enum class Residency; // artifact/binder.h
class MaterializedArtifact;
} // namespace ninferno::artifact

namespace ninferno::models {

// EngineOptions::expert_offload: the routed experts bound in mapped pinned host memory and a
// Device cache of `cache_mib` of them; `cpu`: the CPU computes a share of each call's misses
// (EngineOptions::expert_cpu). The last file_layers routed layers (an MTP block's last) stay in
// the artifact's file: the host could not pin them (LoadOptions::expert_file_layers, #1574).
struct ExpertOffloadLoad {
    bool mapped               = false;
    std::uint32_t cache_mib   = 0;
    bool cpu                  = false;
    std::uint32_t file_layers = 0;

    // Where the banks of routed layer `index` of `layers` are bound.
    [[nodiscard]] artifact::Residency residency(std::uint32_t index, std::uint32_t layers) const;

    // The options an execution reports back (LoadOptions).
    void write(LoadOptions& out) const {
        out.experts_mapped     = mapped;
        out.expert_cache_mib   = cache_mib;
        out.expert_file_layers = file_layers;
        out.expert_cpu         = cpu;
    }
};

[[nodiscard]] inline ExpertOffloadLoad expert_offload_load(const LoadOptions& options) {
    return {.mapped      = options.experts_mapped,
            .cache_mib   = options.expert_cache_mib,
            .cpu         = options.expert_cpu,
            .file_layers = options.expert_file_layers};
}

[[nodiscard]] inline ExpertOffloadLoad expert_offload_load(const EngineOptions& options) {
    return {.mapped      = options.expert_offload != ExpertOffload::Off,
            .cache_mib   = options.expert_cache_mib,
            .cpu         = options.expert_cpu,
            .file_layers = options.expert_file_layers};
}

// A family's experts as the CPU pool (ops/host_moe) would compute them: SwiGLU, or relu2 with its
// clamp. `absent` names an activation the pool lacks: its CPU experts stay off, with a line.
struct CpuExpertKind {
    bool relu2        = false;
    float relu2_clamp = 0.0F;
    std::string_view absent;
};

// The cache over `layers` (their banks bound at ExpertOffloadLoad::residency), of which the last
// `keys_only` compute no experts in a prompt's call (ExpertCache), logged; null without the
// offload.
[[nodiscard]] std::unique_ptr<ExpertCache>
make_expert_cache(std::vector<ops::MoeWeights*> layers, std::size_t keys_only,
                  const ExpertOffloadLoad& offload, const artifact::MaterializedArtifact& backing,
                  const CpuExpertKind& kind = {});

} // namespace ninferno::models
