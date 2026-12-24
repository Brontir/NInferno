// The wide tile on the K-quants' weights: its kernels and their launch.
#include "ops/generic/generic_wide_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_wide_codec<WeightCodec::GgmlQ4K>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlQ5K>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlQ6K>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlQ3K>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlQ2K>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                      cudaStream_t);

} // namespace ninferno::ops::detail::generic
