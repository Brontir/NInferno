// Generic MoE grouped GEMM, ggml_q4_1 weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_gemm.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_q41(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
    launch_moe<generic::GgmlQ41Decoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
