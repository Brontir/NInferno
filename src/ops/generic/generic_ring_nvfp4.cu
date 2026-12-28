// The int8 ring tile on NVFP4 weights: its kernels and their launch.
#include "ops/generic/generic_ring_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_ring_codec<WeightCodec::Nvfp4>(Epilogue, const GemmArgs&, const RingLaunch&,
                                                    WorkspaceArena*, cudaStream_t);

} // namespace ninferno::ops::detail::generic
