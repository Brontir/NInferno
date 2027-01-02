#include "models/common/verify_head.h"

#include "core/device_class.h"

namespace ninferno::models {
namespace {

// The widest call the bound is for. On RTX 30 the copy's kernel falls behind the whole head's past
// 24 columns: for 248,320 x 4,096 on an RTX 3090 it takes 1.98 ms at 24 and 2.46 at 32, the whole
// head 2.28 (decision 507).
std::int32_t widest_bounded_call() {
    const int cc = device_class().compute_capability();
    return cc >= 80 && cc < 89 ? 24 : ops::kPrunedHeadColumns;
}

} // namespace

void VerifyHead::reserve_bound() {
    storage_ = DeviceBuffer(bound_bytes());
    bound_   = ops::head_bound_view(head_.n, head_.k, {storage_.p, storage_.bytes});
}

void VerifyHead::fill_bound(cudaStream_t stream) const {
    if (bound_) { ops::fill_head_bound(head_, *bound_, stream); }
}

bool VerifyHead::project(const Tensor& hidden, Tensor& logits, const ops::HeadReading& reading,
                         const WorkspaceArena& workspace, cudaStream_t stream) const {
    return bound_ && hidden.ne[1] <= widest_bounded_call() &&
           ops::pruned_head(hidden, head_, *bound_, logits, reading, workspace, stream);
}

bool HeadRead::project(const Tensor& hidden, Tensor& logits, float softcap,
                       const WorkspaceArena& workspace, cudaStream_t stream) const {
    if (head == nullptr || reading == nullptr) { return false; }
    ops::HeadReading capped = *reading;
    capped.softcap          = softcap;
    return head->project(hidden, logits, capped, workspace, stream);
}

} // namespace ninferno::models
