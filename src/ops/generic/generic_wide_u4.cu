// The wide tile on the published int4 weights with zero points: its kernels and their launch.
#include "ops/generic/generic_wide_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_wide_codec<WeightCodec::U4Zp>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                   cudaStream_t);
template void launch_wide_codec<WeightCodec::U4ZpG64>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);
template void launch_wide_codec<WeightCodec::U4ZpG32>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);

} // namespace ninferno::ops::detail::generic
