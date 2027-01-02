// The int8 ring tile on U4 weights with a zero point and a scale for 32 values: its
// kernels and their launch.
#include "ops/generic/generic_ring_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_ring_codec<WeightCodec::U4ZpG32>(Epilogue, const GemmArgs&, const RingLaunch&,
                                                      WorkspaceArena*, cudaStream_t);

} // namespace ninferno::ops::detail::generic
