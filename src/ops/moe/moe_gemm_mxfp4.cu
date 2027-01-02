// Generic MoE grouped GEMM, mxfp4 weights: every compiled schedule and stage.
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_mxfp4(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                       cudaStream_t stream) {
    using Decoders             = StepDecoder<generic::Mxfp4RmmaDecoder>;
    constexpr unsigned kStages = kStepGateUp | kStepUp | kStepDown;
    if (launch_step_tile<Decoders, kStages>(stage, schedule, args, grid, stream)) return;
#if NINFERNO_BUILD_ARCH >= 80
    // Jobs of 16 slots (with_sixteens in moe.cpp).
    if (launch_step_tile<Decoders, kStages, false, 2>(stage, schedule, args, grid, stream)) return;
#endif
    launch_moe<generic::Mxfp4RmmaDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
