// Generic MoE grouped GEMM, ggml_iq2_s weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq2_down.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq2s(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
    launch_iq2_moe<generic::GgmlIq2SDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
