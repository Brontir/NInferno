// Generic MoE grouped R8 (W8A8 decode): IQ2_XXS, IQ2_XS, IQ2_S, IQ1_S and IQ1_M experts.
#include "ops/moe/moe_r8.cuh"

namespace ninferno::ops::detail::moe {

namespace {

// The two-scale codecs have separate eight-slot kernels. Pair only
// the short jobs for which every activation row is staged.
// Not on RTX 50: with IQ2_XS an RTX 5070 Ti gains 6 % at two columns
// and loses 1 and 4 % at three and four, and an RTX 5090 serves the same.
template <class C>
void launch_two_scale_iq2(Stage stage, int schedule, int slots, const GemmArgs& args, dim3 grid,
                          cudaStream_t stream) {
    if constexpr (NINFERNO_BUILD_ARCH < 120) {
        if (slots <= kR8NearSlots) {
            launch_paired_moe_r8<C>(stage, schedule, slots, args, grid, stream);
            return;
        }
    }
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
