// Generic MoE grouped GEMM, fp8 weights: every compiled schedule and stage.
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_fp8(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                    cudaStream_t stream) {
    if (launch_step_tile<StepDecoder<generic::Fp8Decoder>, kStepGateUp | kStepUp | kStepDown>(
            stage, schedule, args, grid, stream))
        return;
    launch_moe<generic::Fp8Decoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
