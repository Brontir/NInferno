// Generic MoE grouped R8 (W8A8 decode): IQ3_XXS and IQ3_S experts.
#include "ops/moe/moe_r8.cuh"
#include "ops/common/arch_limits.h"

namespace ninferno::ops::detail::moe {

// A 32-lane IQ3 gate/up warp handles one output row. At each XOR step
// keep one operand of the pair and send the other to the partner lane.
// The first split separates gate and up, later splits distribute slots.
// This keeps the original addition tree for each value. The final XOR
// joins one gate sum with its up sum for the activation.
template <class C>
struct Iq3GatePair : C {
    static constexpr bool kIq3GatePair = true;

    template <int First, int M, int Near, int Far>
    __device__ static __forceinline__ void
    fold(const GemmArgs& a, int lane, int row, int gate_row, int up_row, int col, int count,
         const float (&acc)[2][1][Near], const float (&far_acc)[Far][2][1]) {
        static_assert(M == 1 || M == 2 || M == 4);
        static_assert((First == 0 && M <= Near) || (First == Near && M <= Far));
        constexpr unsigned mask = 0xffffffffU;
        float v[M];
        const bool high = (lane & 16) != 0;
#pragma unroll
        for (int j = 0; j < M; ++j) {
            float gate = 0.0F, up = 0.0F;
            if constexpr (First == 0) {
                gate = acc[0][0][j];
                up   = acc[1][0][j];
            } else if (First + j < count) {
                gate = far_acc[j][0][0];
                up   = far_acc[j][1][0];
            }
            const float mine = high ? up : gate, send = high ? gate : up;
            v[j] = mine + __shfl_xor_sync(mask, send, 16);
        }
#pragma unroll
        for (int size = M; size > 1; size >>= 1) {
            const int d      = 8 * size / M;
            const bool right = (lane & d) != 0;
#pragma unroll
            for (int j = 0; j < size / 2; ++j) {
                const float mine = right ? v[j + size / 2] : v[j];
                const float send = right ? v[j] : v[j + size / 2];
                v[j]             = mine + __shfl_xor_sync(mask, send, d);
            }
        }
#pragma unroll
        for (int d = 8 / M; d > 0; d >>= 1) v[0] += __shfl_xor_sync(mask, v[0], d);
        const float up      = __shfl_xor_sync(mask, v[0], 16);
        constexpr int width = 16 / M;
        const int n         = First + lane / width;
        if (lane < 16 && lane % width == 0 && n < count) {
            const float value =
                moe_activation(a, v[0] + moe_bias(a, gate_row), up + moe_bias(a, up_row));
            static_cast<__nv_bfloat16*>(
                a.out_bf16)[static_cast<std::int64_t>(col + n) * a.ldo + row] =
                __float2bfloat16_rn(value);
        }
    }
};

template <class C>
void launch_iq3(Stage stage, int schedule, int slots, const GemmArgs& args, dim3 grid,
                cudaStream_t stream) {
    // A one-slot call has no slots to distribute across lanes.
    // All four row warps reuse the small IQ3 codebook. Keep the existing
    // route when it would no longer fit next to the staged activations.
    constexpr auto table = sizeof(std::uint32_t) * generic::r8_grid_words<C>();
    if (stage == Stage::GateUp && slots > 1 && args.r8_lanes == 32 &&
        moe_r8_grid_offset<C>(kR8NearSlots, args.x_ld) + table <= kStaticSharedBytesPerBlock) {
        return launch_moe_r8_stage<Iq3GatePair<C>, Stage::GateUp>(schedule, slots, args, grid,
                                                                  stream);
    }
    launch_moe_r8<C>(stage, schedule, slots, args, grid, stream);
}

bool launch_r8_gemm_iq3(generic::WeightCodec codec, bool frag, Stage stage, int schedule, int slots,
                        const GemmArgs& args, dim3 grid, cudaStream_t stream) {
    if (frag) {
        if (codec != generic::WeightCodec::GgmlIq3Xxs) { return false; }
        launch_iq3<W4a8Iq3XxsFrag>(stage, schedule, slots, args, grid, stream);
        return true;
    }
    switch (codec) {
    case generic::WeightCodec::GgmlIq3Xxs:
        launch_iq3<generic::W4a8Iq3Xxs>(stage, schedule, slots, args, grid, stream);
        return true;
    case generic::WeightCodec::GgmlIq3S:
        launch_iq3<W4a8Iq3SHeld>(stage, schedule, slots, args, grid, stream);
        return true;
    default:
        return false;
    }
}

} // namespace ninferno::ops::detail::moe
