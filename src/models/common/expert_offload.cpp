#include "models/common/expert_offload.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

namespace ninferno::models {

artifact::Residency ExpertOffloadLoad::residency(std::uint32_t index, std::uint32_t layers) const {
    if (!mapped) { return artifact::Residency::Device; }
    return index + file_layers >= layers ? artifact::Residency::Remote
                                         : artifact::Residency::Mapped;
}

std::unique_ptr<ExpertCache> make_expert_cache(std::vector<ops::MoeWeights*> layers,
                                               const ExpertOffloadLoad& offload,
                                               const artifact::MaterializedArtifact& backing,
                                               const CpuExpertKind& kind) {
    if (!offload.mapped) { return nullptr; }
    for (const ops::MoeWeights* w : layers) {
        if (w->gate_up.weight_divisors != nullptr || w->down.weight_divisors != nullptr) {
            throw std::invalid_argument("--expert-offload: NVFP4 expert banks are not offloaded "
                                        "yet: drop it, or use a GGUF");
        }
    }
    if (offload.cpu && !kind.absent.empty()) {
        std::fprintf(stderr, "expert cache | CPU experts off: %s experts are not in the CPU pool\n",
                     std::string(kind.absent).c_str());
    }
    auto cache = std::make_unique<ExpertCache>(
        std::move(layers), std::size_t{offload.cache_mib} << 20, offload.cpu && kind.absent.empty(),
        &backing, kind.relu2, kind.relu2_clamp);
    std::fprintf(stderr, "expert cache | %s\n", cache->describe().c_str());
    return cache;
}

} // namespace ninferno::models
