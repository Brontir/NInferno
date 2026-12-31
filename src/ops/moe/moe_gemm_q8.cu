// Generic MoE grouped GEMM, q8 weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_q8(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                    cudaStream_t stream) {
    if (launch_step_tile<StepDecoder<generic::Q8Decoder>, kStepGateUp | kStepUp | kStepDown>(
            stage, schedule, args, grid, stream))
        return;
    launch_moe<generic::Q8Decoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
