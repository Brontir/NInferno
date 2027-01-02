#pragma once

// Apart from warp.cuh, which the dense kernels include: their races are kept by its text
// (tools/bench/relative_fit_digest.py).

#include "ops/common/warp.cuh"

namespace ninferno::ops {

// The largest of the warp's magnitudes, 0 for a lane whose magnitude is NaN. The bits of numbers
// from +0 up order as unsigned integers do, whose maximum over a warp is one instruction from sm_80
// on.
__device__ __forceinline__ float warp_max_magnitude(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __uint_as_float(__reduce_max_sync(kFullWarpMask, __float_as_uint(fmaxf(x, 0.0f))));
#else
    return warp_max(x);
#endif
}

} // namespace ninferno::ops
