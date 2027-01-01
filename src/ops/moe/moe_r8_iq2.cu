// Generic MoE grouped R8 (W8A8 decode): IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M experts.
#include "ops/moe/moe_r8.cuh"

namespace ninferno::ops::detail::moe {

namespace {

// Keep the dedicated eight-slot kernels for the levels layouts.
template <class C>
void launch_two_scale_iq2(Stage stage, int schedule, int slots, const GemmArgs& args, dim3 grid,
                          cudaStream_t stream) {
#if NINFERNO_BUILD_ARCH >= 80
    // At eight slots the fragment kernel folds the four staged rows
    // and the tail separately. Instantiate only this width on SM120.
    if constexpr (std::is_same_v<C, W4a8Iq2SFrag>) {
        if (stage == Stage::GateUp && schedule == 0 && slots > kR8NearSlots &&
            slots <= kR8JobColumns && can_pair_moe_r8<C>(args)) {
            return launch_moe_r8_slots<R8GatePair<C>, generic::R8Schedule<4, 1>, kR8JobColumns,
                                       Stage::GateUp>(args, grid, stream);
        }
    }
#endif
    // At four slots the additional grid staging lost time on SM120
    // with a spread of active experts.
#if NINFERNO_BUILD_ARCH >= 80 && NINFERNO_BUILD_ARCH < 90
    if (slots <= kR8NearSlots) {
        return launch_paired_moe_r8<C>(stage, schedule, slots, args, grid, stream);
    }
#endif
    launch_moe_r8<C>(stage, schedule, slots, args, grid, stream);
}

} // namespace

bool launch_r8_gemm_iq2(generic::WeightCodec codec, bool frag, Stage stage, int schedule, int slots,
                        const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if (frag) {
        if (codec != generic::WeightCodec::GgmlIq2S) { return false; }
        launch_two_scale_iq2<W4a8Iq2SFrag>(stage, schedule, slots, args, grid, stream);
        return true;
    }
    switch (codec) {
    case generic::WeightCodec::GgmlIq2Xxs:
        launch_paired_moe_r8<W4a8Iq2XxsLevels>(stage, schedule, slots, args, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq2Xs:
        launch_two_scale_iq2<W4a8Iq2XsLevels>(stage, schedule, slots, args, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq2S:
        launch_two_scale_iq2<W4a8Iq2SLevels>(stage, schedule, slots, args, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq1S:
        launch_moe_r8<generic::W4a8Iq1S>(stage, schedule, slots, args, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq1M:
        launch_moe_r8<generic::W4a8Iq1M>(stage, schedule, slots, args, grid, stream);
        return true;
    default:
        return false;
    }
}

} // namespace ninferno::ops::detail::moe
