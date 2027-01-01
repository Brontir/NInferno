// The wide tile on the weights whose codes are indices into a grid of ggml's: its kernels and their
// launch.
#include "ops/generic/generic_wide_launch.cuh"

namespace ninferno::ops::detail::generic {

template void launch_wide_codec<WeightCodec::GgmlIq3Xxs>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                         cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq3S>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                       cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq2S>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                       cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq2Xs>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                        cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq2Xxs>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                         cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq1S>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                       cudaStream_t);
template void launch_wide_codec<WeightCodec::GgmlIq1M>(Epilogue, const GemmArgs&, WorkspaceArena*,
                                                       cudaStream_t);

} // namespace ninferno::ops::detail::generic
