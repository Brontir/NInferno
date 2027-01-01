// Generic MoE grouped GEMM, ggml_q4_0 banks in ggml_frag_v1: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_q40_frag(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                               cudaStream_t stream) {
    if (launch_step_tile<StepDecoder<generic::GgmlQ40FragDecoder>,
                         kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid, stream))
        return;
    launch_moe<generic::GgmlQ40FragDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
