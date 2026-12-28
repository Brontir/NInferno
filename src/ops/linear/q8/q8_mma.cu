#include "ops/linear/q8/q8_mma_launch.cuh"
#include "ops/linear/q8/q8_instances.cuh"
#include "ops/linear/q8/q8_launch.h"

namespace ninferno::ops::detail {
#define NINFERNO_Q8_MMA_LAUNCHER(Name, Schedule)                                                   \
    void Name(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {                \
        launch_q8_a16_mma<q8_instances::Schedule>(                                                 \
            q8_linear_operands(x, w),                                                              \
            LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]},                    \
            LinearIdentityEpilogue{}, stream);                                                     \
    }

namespace {
struct RegisterTile : q8_instances::MmaR32T64 {
    using RegisterWeights = void;
    static constexpr int kSharedBytes =
        2 * (kBlockRows + kBlockTokens) * kBlockK * sizeof(__nv_bfloat16);
};
} // namespace

void launch_q8_a16_mma_r32_t64(const Tensor& x, const Weight& w, Tensor& out, cudaStream_t stream) {
    const auto operands = q8_linear_operands(x, w);
    const auto output   = LinearBf16Output{static_cast<__nv_bfloat16*>(out.data), out.ne[0]};
    // At most one CTA per SM leaves no second block to hide the copy wait.
    const auto blocks = std::int64_t(operands.rows / RegisterTile::kBlockRows) *
                        div_up(operands.tokens, RegisterTile::kBlockTokens);
    // Keep the original schedule for the FP32 FMA emulation of MMA.
    // Tensor cores can consume a tile while the next weights arrive.
    const auto& device = device_class();
    if (device.features.mma_tensor && operands.rows % RegisterTile::kBlockRows == 0 &&
        operands.k == operands.padded_k && operands.k % 256 == 0 && blocks <= device.sms)
        return launch_q8_a16_mma<RegisterTile>(operands, output, LinearIdentityEpilogue{}, stream);
    launch_q8_a16_mma<q8_instances::MmaR32T64>(operands, output, LinearIdentityEpilogue{}, stream);
}

NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r32_t96, MmaR32T96)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r32_t128, MmaR32T128)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r48_t64, MmaR48T64)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r64_t96, MmaR64T96)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r64_t128, MmaR64T128)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r96_t96, MmaR96T96)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r128_t64, MmaR128T64)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r128_t80, MmaR128T80)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r64x16_t48_k128_a1, MmaR64x16T48K128A1)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r64x32_t64_k128_a1, MmaR64x32T64K128A1)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r64x32_t128, MmaR64x32T128)
NINFERNO_Q8_MMA_LAUNCHER(launch_q8_a16_mma_r128x64_t256, MmaR128x64T256)

#undef NINFERNO_Q8_MMA_LAUNCHER

} // namespace ninferno::ops::detail
