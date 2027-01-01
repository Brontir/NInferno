// The wide tile on NVFP4 weights: its kernels and their launch.
#include "ops/generic/generic_wide_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_wide_codec<WeightCodec::Nvfp4>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                    cudaStream_t);

} // namespace ninferno::ops::detail::generic
