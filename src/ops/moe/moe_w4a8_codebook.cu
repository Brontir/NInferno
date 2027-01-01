// Grouped MoE W4A8 (moe_w4a8.cuh): Q8 and the codebook i-quants.
#include "ops/moe/moe_iq2_parity.cuh"
#include "ops/moe/moe_iq3s_prompt.cuh"

namespace ninferno::ops::detail::moe {

bool launch_moe_w4a8_codebook(generic::WeightCodec codec, Stage stage, const GemmArgs& args,
                              const MoeW4a8Activation& act, dim3 grid, cudaStream_t stream) {
    switch (codec) {
    case generic::WeightCodec::Q8:
        moe_w4a8_launch_codec<generic::W4a8Q8>(stage, args, act, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq3Xxs:
        moe_w4a8_launch_codec<generic::W4a8Iq3Xxs>(stage, args, act, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq3S:
        if (launch_iq3s_prompt_gate_up(stage, args, act, grid, stream)) return true;
        if (launch_iq3s_prompt_down(stage, args, act, grid, stream)) return true;
        moe_w4a8_launch_codec<W4a8Iq3SHeld>(stage, args, act, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq2Xxs:
        if (launch_iq2_parity<W4a8Iq2XxsLevels>(stage, args, act, grid, stream)) return true;
        moe_w4a8_launch_codec<W4a8Iq2XxsLevels>(stage, args, act, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq2Xs:
        if (launch_iq2_parity<W4a8Iq2XsLevels>(stage, args, act, grid, stream)) return true;
        moe_w4a8_launch_codec<W4a8Iq2XsLevels>(stage, args, act, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq2S:
        moe_w4a8_launch_codec<W4a8Iq2SLevels>(stage, args, act, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq1S:
        moe_w4a8_launch_codec<generic::W4a8Iq1S>(stage, args, act, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq1M:
        moe_w4a8_launch_codec<generic::W4a8Iq1M>(stage, args, act, grid, stream);
        return true;
    default:
        return false;
    }
}

} // namespace ninferno::ops::detail::moe
