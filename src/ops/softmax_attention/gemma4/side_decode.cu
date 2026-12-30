// gemma4_attention_side_kernel: the attention kernel at the decode tiles of D = 128, for calls with
// columns beside the chain (gemma4_attention's places). Its tiles, splits and sums are those of
// gemma4_attention_kernel, and a column of the chain has the same bytes in both, but in the later
// row groups of a sliding layer: a side draft there may stand at the call's first place, so they
// fold from its window on, and a tile that no row sees may round the last bit another way
// (kernel.cuh, range_lo).
#define NINFERNO_GEMMA4_SIDE_DECODE
#include "ops/softmax_attention/gemma4/kernel.cuh"
#include "ops/softmax_attention/gemma4/side_decode.h"

namespace ninferno::ops::detail {

template <class Geo, int WR, int Bc, bool Fp8>
void (*gemma4_side_decode_kernel())(Gemma4AttentionArgs) {
    static_assert(kGemma4SideDecode<Geo, true>);
    return gemma4_attention_side_kernel<Geo, WR, Bc, true, Fp8>;
}

// Every group of with_group and every warp row count of with_warp_rows (launch.cu), at the 32 keys
// a D = 128 tile has on every architecture; one it takes and this misses fails to link.
#define NINFERNO_INSTANCE(G, WR)                                                                   \
    template void (*gemma4_side_decode_kernel<Gemma4Geometry<128, G>, WR, 32, false>())(           \
        Gemma4AttentionArgs);                                                                      \
    template void (*gemma4_side_decode_kernel<Gemma4Geometry<128, G>, WR, 32, true>())(            \
        Gemma4AttentionArgs);
#define NINFERNO_INSTANCES(G)                                                                      \
    NINFERNO_INSTANCE(G, 1)                                                                        \
    NINFERNO_INSTANCE(G, 2)                                                                        \
    NINFERNO_INSTANCE(G, 4)
NINFERNO_INSTANCES(0)
NINFERNO_INSTANCES(1)
NINFERNO_INSTANCES(2)
NINFERNO_INSTANCES(4)
NINFERNO_INSTANCES(8)
NINFERNO_INSTANCES(16)
#undef NINFERNO_INSTANCES
#undef NINFERNO_INSTANCE

} // namespace ninferno::ops::detail
