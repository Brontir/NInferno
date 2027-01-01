// gemma4_attention_fp16_kernel: the attention kernel at the prompt tiles of heads of one warp
// column, its rows staged in FP16 and a tile's products summed in it, then added up in FP32
// (DECISIONS 376). The tensor cores of a GeForce board take a product that accumulates in FP32 at
// half the rate of one that does in FP16. A score is a sum of 4 or 8 products, an output of as many
// as the tile has steps of 16 keys. Its tiles, grids and shared memory are those of
// gemma4_attention_kernel, which --activations exact keeps.
#define NINFERNO_GEMMA4_FP16_SUMS
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/fp16_prompt.h"

namespace ninferno::ops::detail {

template <class Geo, int WR, int Bc, bool Fp8, bool Chain>
Gemma4AttentionKernel gemma4_fp16_prompt_kernel() {
    static_assert(WR >= kGemma4TallWarpRows ? kGemma4Fp16Full<Geo, kGemma4BuildArch>
                                            : kGemma4Fp16Sliding<Geo, kGemma4BuildArch>);
    return gemma4_attention_fp16_kernel<Geo, WR, Bc, false, Fp8, Chain>;
}

// Every group of with_group (launch.cu) at PrefillConfig's tile, a sliding layer's, and at the
// tall one, a full layer's; a tile it takes and this misses fails to link.
#define NINFERNO_INSTANCE(D, G, WR, Bc)                                                            \
    template Gemma4AttentionKernel                                                                 \
    gemma4_fp16_prompt_kernel<Gemma4Geometry<D, G>, WR, Bc, false>();                              \
    template Gemma4AttentionKernel gemma4_fp16_prompt_kernel<Gemma4Geometry<D, G>, WR, Bc, true>();
#define NINFERNO_INSTANCES(D, WR, Bc)                                                              \
    NINFERNO_INSTANCE(D, 0, WR, Bc)                                                                \
    NINFERNO_INSTANCE(D, 1, WR, Bc)                                                                \
    NINFERNO_INSTANCE(D, 2, WR, Bc)                                                                \
    NINFERNO_INSTANCE(D, 4, WR, Bc)                                                                \
    NINFERNO_INSTANCE(D, 8, WR, Bc)                                                                \
    NINFERNO_INSTANCE(D, 16, WR, Bc)
NINFERNO_INSTANCES(128, kGemma4TallWarpRows, kGemma4TallKeys)
#if NINFERNO_BUILD_ARCH == 75 || NINFERNO_BUILD_ARCH >= 89
NINFERNO_INSTANCES(64, kGemma4TallWarpRows, kGemma4TallKeys)
#endif
#if NINFERNO_BUILD_ARCH == 75 || NINFERNO_BUILD_ARCH >= 120
NINFERNO_INSTANCES(128, 4, 32)
NINFERNO_INSTANCES(64, 4, 32)
#endif
NINFERNO_INSTANCES(128, kGemma4TallerWarpRows, kGemma4TallKeys)
#if NINFERNO_BUILD_ARCH == 75 || NINFERNO_BUILD_ARCH >= 89
NINFERNO_INSTANCES(64, kGemma4TallerWarpRows, kGemma4TallKeys)
#endif
#undef NINFERNO_INSTANCE
#if NINFERNO_BUILD_ARCH >= 120 // gemma4_taller_chain
#    define NINFERNO_INSTANCE(D, G, WR, Bc)                                                        \
        template Gemma4AttentionKernel                                                             \
        gemma4_fp16_prompt_kernel<Gemma4Geometry<D, G>, WR, Bc, false, true>();                    \
        template Gemma4AttentionKernel                                                             \
        gemma4_fp16_prompt_kernel<Gemma4Geometry<D, G>, WR, Bc, true, true>();
NINFERNO_INSTANCES(128, kGemma4TallerWarpRows, kGemma4TallKeys)
NINFERNO_INSTANCES(64, kGemma4TallerWarpRows, kGemma4TallKeys)
#    undef NINFERNO_INSTANCE
#endif
#undef NINFERNO_INSTANCES

} // namespace ninferno::ops::detail
