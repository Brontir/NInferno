// Generic MoE grouped GEMM, ggml_iq4_xs weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_gate.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq4xs(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
    if (launch_step_gate<generic::GgmlIq4XsDecoder>(stage, schedule, args, grid, stream)) return;
    launch_moe<generic::GgmlIq4XsDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
