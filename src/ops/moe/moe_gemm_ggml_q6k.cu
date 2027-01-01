// Generic MoE grouped GEMM, ggml_q6_k weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_q6k(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
    // Its Down loses 2 to 4 % on an RTX 4090 at K 2,048.
    if (launch_step_tile<StepDecoder<generic::GgmlQ6KDecoder>, kStepGateUp>(stage, schedule, args,
                                                                            grid, stream))
        return;
    launch_moe<generic::GgmlQ6KDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
