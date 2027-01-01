// Generic MoE grouped GEMM, ggml_iq2_s banks in ggml_frag_v1: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_iq2s_prompt.cuh"

namespace ninferno::ops::detail::moe {

void launch_gemm_ggml_iq2s_frag(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                                cudaStream_t stream) {
    if (launch_iq2s_prompt_gate_up(stage, schedule, args, grid, stream)) return;
    launch_iq2_moe<generic::GgmlIq2SFragDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
