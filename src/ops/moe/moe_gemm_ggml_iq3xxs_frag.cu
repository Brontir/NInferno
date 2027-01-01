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
#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 90
    // NINFERNO-SPECIAL(arch:sm80..sm89): Native BF16, before PDL. The two-CTA
    // bound spills on sm120a and the helper warps lose their advantage.
    // Eighteen 128-value steps over eight warps make two streams of three
    // steps and six of two. Split just the long pairs, reducing the peak
    // from six projection steps per warp to four, with the same 36 in total.
    using D               = Iq3Signs<generic::GgmlIq3XxsFragDecoder>;
    constexpr int helpers = 2;
    if (stage == Stage::GateUp && args.w.k == (2 * 8 + helpers) * kStepValues<D> &&
        args.sub_tiles == 1 && build_features().mma_bf16_native &&
        step_tile_fits<D, 8, false>(args.w.k, args.rows)) {
        const auto t = schedule_info(schedule);
        if (t.warps_m == 1 && t.warps_k == 8 && t.m_tiles == 1 && t.n_tiles == 1) {
            CUDA_CHECK(pdl::launch(
                {grid, dim3(32 * (8 + helpers)), 0, stream}, args.pdl != 0, false,
                args.expert_codes ? step_tile_kernel<D, 8, Stage::GateUp, true, false, helpers>
                                  : step_tile_kernel<D, 8, Stage::GateUp, false, false, helpers>,
                args));
            return;
        }
    }
#endif
    launch_iq3xxs_moe<generic::GgmlIq3XxsFragDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
