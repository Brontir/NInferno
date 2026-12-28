#pragma once
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_gemv_launch.cuh"
#include "ops/linear/q8/q8_sliced_k_launch.cuh"

namespace ninferno::ops::detail {
// Restrict the private copy schedule to registered standalone projections.
// Each pipeline slot needs at least three visits to amortize filling it.
template <class S>
struct Q8WarpSlices : S {
    using WarpPrivate = void;
};

template <class S>
using Q8RegisteredSlice =
    std::conditional_t<S::kKWarps == 16 && S::kStages == 1 && S::kBlockTokens <= 16 &&
                           S::kActivationStage == Q8ActivationStage::RuntimeActive &&
                           S::kScaleAccess == Q8ScaleAccess::Shared &&
                           S::kStaticK / S::kBlockK >= 6,
                       Q8WarpSlices<std::conditional_t<S::template with_stages<2>::kFitsSharedLimit,
                                                       typename S::template with_stages<2>, S>>,
                       S>;

template <class Geometry, int Capacity, class Schedule>
void launch_q8_a16_sliced(const Tensor& x, const Weight& weight, Tensor& out, cudaStream_t stream) {
    using Instance = typename Schedule::template with_problem<Geometry::kInputRows, Capacity>;
    launch_q8_a16_sliced_k_mma<Q8RegisteredSlice<Instance>>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows},
        LinearIdentityEpilogue{}, stream);
}
// A registered shape's GEMV for up to Capacity tokens (decode, a drafter's verify batch).
template <class Geometry, int Capacity, class Tiling>
void launch_q8_a16_gemv_shape(const Tensor& x, const Weight& weight, Tensor& out,
                              cudaStream_t stream) {
    using Schedule = typename Tiling::template with_problem<Geometry::kInputRows, Capacity>;
    launch_q8_a16_gemv<Schedule>(
        q8_linear_operands(x, weight),
        LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), Geometry::kOutputRows},
        LinearIdentityEpilogue{}, stream);
}
} // namespace ninferno::ops::detail
