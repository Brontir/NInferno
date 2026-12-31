#include "ops/linear_add/nvfp4/nvfp4_linear_add_a4_tma_launch.h"
#include "ops/linear/nvfp4/nvfp4_a4_tma.cuh"

namespace ninferno::ops::detail {
void launch_nvfp4_a4_tma_linear_add(const Nvfp4A4Operands& p, __nv_bfloat16* residual,
                                    cudaStream_t stream) {
    launch_nvfp4_a4_tma_mma<Nvfp4A4TmaMmaSchedule<256, 3, 1>>(
        p, LinearBf16Output{residual, p.rows}, LinearResidualAddEpilogue{{residual, p.rows}},
        stream);
}
} // namespace ninferno::ops::detail
