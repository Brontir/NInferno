#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"

#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"

namespace ninferno::ops::detail {
void launch_nvfp4_a4_tma_linear(const Nvfp4A4Operands& p, __nv_bfloat16* output,
                                cudaStream_t stream) {
    const LinearBf16Output y{output, p.rows};
    if (p.scale_layout == Nvfp4ScaleLayout::Tiled128)
        launch_nvfp4_a4_tma_mma<Nvfp4A4TmaMmaSchedule<128, 4, 1>>(p, y, LinearIdentityEpilogue{},
                                                                  stream);
    else
        launch_nvfp4_a4_tma_mma<Nvfp4A4TmaMmaSchedule<256, 3, 1>>(p, y, LinearIdentityEpilogue{},
                                                                  stream);
}
} // namespace ninferno::ops::detail
