// Generic MoE grouped GEMM, ggml_iq3_xxs weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq3_down.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq3xxs(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                        cudaStream_t stream) {
    launch_iq3xxs_moe<generic::GgmlIq3XxsDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
