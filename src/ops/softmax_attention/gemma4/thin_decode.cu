// gemma4_attention_thin_kernel: the attention kernel at the decode tiles of two warp rows, in at
// most 208 registers a thread.
//
// The CTAs of such a grid that an SM holds, one at D = 512 and two at D = 256, put two warps on
// each of its four register files (64 KB). ptxas takes 217 to 254 registers for them, which leaves
// 8 KB of a file at most, and a kernel of another stream that keeps one warp of up to 96 registers
// there (the decode graphs' weight walk: four warps on about half of the SMs) takes the place of a
// CTA: the grid runs in two waves or more. Microseconds a call, from the kernel as ptxas takes it,
// alone and beside such a kernel (Gemma 4 12B, T tokens over 3000 keys, 1024 of them in a window):
//
//                      D = 512, T = 6              D = 256, T = 12
//   RTX 5090           11.0 > 11.1   16.3 > 11.0    5.9 >  6.0    7.3 >  6.0
//   RTX 5070 Ti        16.9 > 17.0   30.3 > 17.0    7.8 >  8.0    9.6 >  8.0
//   RTX 4070 Ti SUPER  20.7 > 19.8   36.2 > 19.9   10.4 > 10.6   10.3 > 10.6
//
// and at 12000 keys, D = 512: RTX 5090 59.4 > 23.6 beside it, RTX 4070 Ti SUPER 170 > 58.
//
// The output bytes are the same, and so is the count of CTAs an SM holds, from which the decode
// plan takes its splits. No launch bound says 208 (they count threads by the 128: 255 registers or
// 168, where the call is up to 6 % slower), and __maxnreg__ excludes them: hence a kernel of its
// own.
#define NINFERNO_GEMMA4_THIN_DECODE
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/thin_decode.h"

namespace ninferno::ops::detail {
namespace {

// The keys of a tile, as launch.cu takes them (kGeoDecodeBc): 32 where the BF16 tile fits a block.
constexpr int kMostShared = gemma4_arch_facts(kGemma4BuildArch).max_shared_per_block;
template <class Geo>
inline constexpr int kBc = Gemma4Tile<Geo, 2, 32>::SmemBytes <= kMostShared ? 32 : 16;

} // namespace

template <class Geo, int Bc, bool Fp8>
Gemma4AttentionKernel gemma4_thin_decode_kernel() {
    static_assert(kGemma4ThinDecode<Geo, 2, true, kGemma4BuildArch>);
    return gemma4_attention_thin_kernel<Geo, 2, Bc, true, Fp8>;
}

// Every group of with_group (launch.cu); a tile it takes and this misses fails to link.
#define NINFERNO_INSTANCE(D, G)                                                                    \
    template Gemma4AttentionKernel                                                                 \
    gemma4_thin_decode_kernel<Gemma4Geometry<D, G>, kBc<Gemma4Geometry<D, G>>, false>();           \
    template Gemma4AttentionKernel                                                                 \
    gemma4_thin_decode_kernel<Gemma4Geometry<D, G>, kBc<Gemma4Geometry<D, G>>, true>();
#define NINFERNO_INSTANCES(D)                                                                      \
    NINFERNO_INSTANCE(D, 0)                                                                        \
    NINFERNO_INSTANCE(D, 1)                                                                        \
    NINFERNO_INSTANCE(D, 2)                                                                        \
    NINFERNO_INSTANCE(D, 4)                                                                        \
    NINFERNO_INSTANCE(D, 8)                                                                        \
    NINFERNO_INSTANCE(D, 16)
NINFERNO_INSTANCES(512)
NINFERNO_INSTANCES(256)
#undef NINFERNO_INSTANCES
#undef NINFERNO_INSTANCE

} // namespace ninferno::ops::detail
