// The wide tile on weights of 32-value blocks, each with a scale of its own (IQ4_XS: in a
// superblock's scale): its kernels and their launch.
#include "ops/generic/generic_wide_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_wide_codec<WeightCodec::Q8>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                 cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlQ40>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq4Nl>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                        cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq4Xs>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                        cudaStream_t);

} // namespace ninferno::ops::detail::generic
