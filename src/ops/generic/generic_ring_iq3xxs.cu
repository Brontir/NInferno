// The int8 ring tile on IQ3_XXS weights: its kernels and their launch.
#include "ops/generic/generic_ring_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_ring_codec<WeightCodec::GgmlIq3Xxs>(Epilogue, const GemmArgs&,
                                                         const RingLaunch&, WorkspaceArena*,
                                                         cudaStream_t);

} // namespace ninferno::ops::detail::generic
