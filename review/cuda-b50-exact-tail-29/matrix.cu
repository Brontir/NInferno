// Compile only. Exercise each exact multi-pass codec specialization.
#include "ops/generic/generic_ring_shape.h"
#include "ops/generic/generic_ring_launch.cuh"

namespace ninferno::ops::detail::generic {
template <class C, bool Gate, int K>
cudaError_t entry(cudaFuncAttributes* attr) {
    constexpr auto t = ring_schedule_tile(ring::shared_of<C>(), kRingExact, 64, K);
    return cudaFuncGetAttributes(
        attr,
        ring::ring_kernel<C, 64, t.rows, t.superblocks, 2, ring_direct(t), ring::PassArgs<Gate>>);
}

#define INSTANTIATE_CODEC(Tag, Type, RowBytes, Mins, TableBytes, Group, Decode)                    \
    template cudaError_t entry<Type, false, 4096>(cudaFuncAttributes*);                            \
    template cudaError_t entry<Type, true, 4096>(cudaFuncAttributes*);                             \
    template cudaError_t entry<Type, false, 17408>(cudaFuncAttributes*);                           \
    template cudaError_t entry<Type, true, 17408>(cudaFuncAttributes*);
NINFERNO_RING_CODECS(INSTANTIATE_CODEC)
#undef INSTANTIATE_CODEC
} // namespace ninferno::ops::detail::generic
