// What of StateImageDevicePool launches kernels: beside state_image.cpp, which the plan without the
// weights links without the ops.
#include "models/qwen3_5/state/state_image.h"

namespace ninferno::models::qwen3_5 {

void StateImageDevicePool::leave_folds(DeviceSpan backing, const GdnOwedRecordLayout& layout,
                                       cudaStream_t stream) {
    folds_.emplace(backing, layout, linear().all_layers_view(), stream);
}

void StateImageDevicePool::settle_folds(std::int32_t slot, cudaStream_t stream) {
    if (folds_) { folds_->settle(slot, stream); }
}

} // namespace ninferno::models::qwen3_5
