// Generic MoE grouped GEMM, ggml_iq1_s weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq1_gate.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq1s(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
    launch_iq1_moe<generic::GgmlIq1SDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
