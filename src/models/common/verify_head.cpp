#include "models/common/verify_head.h"

namespace ninferno::models {

void VerifyHead::reserve_bound() {
    storage_ = DeviceBuffer(bound_bytes());
    bound_   = ops::head_bound_view(head_.n, head_.k, {storage_.p, storage_.bytes});
}

void VerifyHead::fill_bound(cudaStream_t stream) const {
    if (bound_) { ops::fill_head_bound(head_, *bound_, stream); }
}

bool VerifyHead::project(const Tensor& hidden, Tensor& logits, const ops::HeadReading& reading,
                         const WorkspaceArena& workspace, cudaStream_t stream) const {
    // Both families that own a VerifyHead read it in their verify (spec::EngineSupport::prunes).
    constexpr ops::HeadPhases family{.verify = true};
    return bound_ &&
           ops::head_read(family, ops::HeadPhase::Verify, head_.qtype, head_.n, head_.k,
                          hidden.ne[1], device_class().features.mma_bf16_native)
               .bound &&
           ops::pruned_head(hidden, head_, *bound_, logits, reading, workspace, stream);
}

} // namespace ninferno::models
