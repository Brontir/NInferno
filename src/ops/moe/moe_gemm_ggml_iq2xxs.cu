// Generic MoE grouped GEMM, ggml_iq2_xxs weights: every compiled schedule and stage.
#define NINFERNO_MOE_HALVES
#include "ops/moe/moe_step_tile.cuh"

namespace ninferno::ops::detail::moe {

#if NINFERNO_BUILD_ARCH >= 80
namespace {

// For IQ2_XXS the staged magnitude byte is 0x08, 0x19, or 0x2b.
// Convert each to the exact 0x40, 0x41, or 0x52 positive BF16 selector.
struct XxsSigns : generic::GgmlIq2XxsDecoder {
    static constexpr int kTableWords = 768;

    __device__ static __forceinline__ unsigned* table() {
        __shared__ unsigned words[kTableWords];
        return words;
    }

    __device__ static __forceinline__ unsigned signs(unsigned nibble) {
        return ((nibble * 0x00204081U) & 0x01010101U) << 5;
    }

    __device__ static __forceinline__ void stage() {
        const unsigned tid = threadIdx.x;
#    pragma unroll
        for (int i = 0; i < 2; i++) {
            const unsigned v = generic::ggml_iq::kIq2xxsGrid[tid + i * 256];
            table()[tid + i * 256] =
                0x40404040u | ((v >> 4) & 0x03030303u) | ((v & 0x20202020u) >> 1);
        }
        const unsigned bits = tid >> 1;
        const unsigned mask = bits | ((__popc(bits) & 1u) << 7);
        table()[512 + tid]  = signs((mask >> (4 * (tid & 1))) & 15u);
    }

    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        const unsigned side = threadIdx.x & 1u;
        const unsigned idx  = ((j < 4 ? r.idx.x : r.idx.y) >> (8 * (j & 3))) & 255u;
        const unsigned mask = (generic::uint4_word(r.ss, j >> 1) >> (14 * (j & 1))) & 127u;
        const unsigned sel  = table()[2 * idx + side] | table()[512 + 2 * mask + side];
        lo                  = __byte_perm(0x002cc800u, 0xc2c14241u, sel);
        hi                  = __byte_perm(0x002cc800u, 0xc2c14241u, sel >> 16);
    }
};

} // namespace
#endif

void launch_gemm_ggml_iq2xxs(Stage stage, int schedule, const GemmArgs& args, dim3 grid,
                             cudaStream_t stream) {
#if NINFERNO_BUILD_ARCH >= 80
    if (launch_step_half<XxsSigns, false, false>(stage, schedule, args, grid, stream)) return;
#endif
    if (launch_step_tile<StepDecoder<generic::GgmlIq2XxsDecoder>,
                         kStepGateUp | kStepUp | kStepDown>(stage, schedule, args, grid, stream))
        return;
    launch_moe<generic::GgmlIq2XxsDecoder>(stage, schedule, args, grid, stream);
}

} // namespace ninferno::ops::detail::moe
