// Generic MoE grouped GEMM, ggml_iq3_xxs banks in ggml_frag_v1: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq3_down.cuh"
#include "ops/moe/moe_iq_prompt_up.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq3xxs_frag(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                                  cudaStream_t stream) {
    if (launch_iq_prompt_up<Iq3DownSigns<generic::GgmlIq3XxsFragDecoder>>(stage, schedule, args,
                                                                          grid, stream))
        return;
    launch_iq3xxs_moe<generic::GgmlIq3XxsFragDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
