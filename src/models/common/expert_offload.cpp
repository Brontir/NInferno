#include "models/common/expert_offload.h"

#include "artifact/binder.h"
#include "artifact/materializer.h"

#include <cstdio>
#include <string>
#include <utility>

namespace ninferno::models {

artifact::Residency ExpertOffloadLoad::residency(std::uint32_t index, std::uint32_t layers) const {
    if (!mapped) { return artifact::Residency::Device; }
    return index + file_layers >= layers ? artifact::Residency::Remote
                                         : artifact::Residency::Mapped;
}

std::unique_ptr<ExpertCache> make_expert_cache(std::vector<ops::MoeWeights*> layers,
                                               std::size_t keys_only,
                                               const ExpertOffloadLoad& offload,
                                               const artifact::MaterializedArtifact& backing,
                                               const CpuExpertKind& kind) {
    if (!offload.mapped) { return nullptr; }
    if (offload.cpu && !kind.absent.empty()) {
        std::fprintf(stderr, "expert cache | CPU experts off: %s experts are not in the CPU pool\n",
                     std::string(kind.absent).c_str());
    }
    auto cache = std::make_unique<ExpertCache>(
        std::move(layers), keys_only, std::size_t{offload.cache_mib} << 20,
        offload.cpu && kind.absent.empty(), &backing, kind.relu2, kind.relu2_clamp);
    std::fprintf(stderr, "expert cache | %s\n", cache->describe().c_str());
    return cache;
}

} // namespace ninferno::models
