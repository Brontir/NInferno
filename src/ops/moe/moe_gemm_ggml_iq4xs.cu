// Generic MoE grouped GEMM, ggml_iq4_xs weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq4xs_down.cuh"
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq4xs(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
    // On an RTX 5090 its Up gains 1 % and loses 2 % at 64 columns.
    constexpr unsigned kStages =
        kStepGateUp | kStepDown | (NINFERNO_BUILD_ARCH < 120 ? kStepUp : 0U);
    if (launch_step_tile<StepDecoder<generic::GgmlIq4XsDecoder>, kStages>(stage, schedule, args,
                                                                          grid, stream))
        return;
    if (launch_iq4xs_down(stage, schedule, args, grid, stream)) return;
    launch_moe<generic::GgmlIq4XsDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
