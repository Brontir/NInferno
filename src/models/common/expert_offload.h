#pragma once
// The expert offload as a family's loader takes it: what the options ask, where each routed
// layer's banks are bound, and the Device cache over them (models/common/expert_cache.h).
#include "artifact/materializer.h"
#include "models/common/expert_cache.h"
#include "models/load_options.h"
#include "ninferno/types.h"

#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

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
    [[nodiscard]] artifact::Residency residency(std::uint32_t index, std::uint32_t layers) const {
        if (!mapped) { return artifact::Residency::Device; }
        return index + file_layers >= layers ? artifact::Residency::Remote
                                             : artifact::Residency::Mapped;
    }

    // The options an execution reports back (LoadOptions).
    void write(LoadOptions& out) const {
        out.experts_mapped     = mapped;
        out.expert_cache_mib   = cache_mib;
        out.expert_file_layers = file_layers;
        out.expert_cpu         = cpu;
    }
};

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

// The cache over `layers` (their banks bound at ExpertOffloadLoad::residency), logged; null without
// the offload. Throws for an NVFP4 bank, whose weight divisors are not relocated yet.
[[nodiscard]] std::unique_ptr<ExpertCache>
make_expert_cache(std::vector<ops::MoeWeights*> layers, const ExpertOffloadLoad& offload,
                  const artifact::MaterializedArtifact& backing, const CpuExpertKind& kind = {});

} // namespace ninferno::models
