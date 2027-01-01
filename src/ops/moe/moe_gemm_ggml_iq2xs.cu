// Generic MoE grouped GEMM, ggml_iq2_xs weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq2xs_short.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq2xs(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                            cudaStream_t stream) {
#if NINFERNO_BUILD_ARCH >= 80
    using Half = Iq2Signs<generic::GgmlIq2XsDecoder, StepTile<8>::kThreads>;
    if (launch_step_half<Half, true, false>(stage, schedule, args, grid, stream)) return;
#endif
    if (launch_iq2xs_short(stage, schedule, args, grid, stream)) return;
    launch_iq2_moe<generic::GgmlIq2XsDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
