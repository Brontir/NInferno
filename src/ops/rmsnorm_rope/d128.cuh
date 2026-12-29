#pragma once

#include "ops/common/warp.cuh"

#include <cuda_bf16.h>

namespace ninferno::ops::detail {

struct RmsnormRopeD128Pair {
    __nv_bfloat162 first;
    __nv_bfloat162 second;
};

struct D128Scaled {
    float2 first;
    float2 second;
};

// The descending XOR tree gives every lane the sum that lane zero obtained with
// descending shfl_down. No intermediate BF16 rounding on this in-place path.
__device__ __forceinline__ D128Scaled d128_scale(__nv_bfloat162 input0, __nv_bfloat162 input1) {
    constexpr float kEpsilon = 1.0e-6F;
    const float2 a           = __bfloat1622float2(input0);
    const float2 b           = __bfloat1622float2(input1);
    const float sum          = a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y;
    const float inverse      = rsqrtf(warp_sum(sum) * (1.0F / 128.0F) + kEpsilon);
    return {make_float2(a.x * inverse, a.y * inverse), make_float2(b.x * inverse, b.y * inverse)};
}

__device__ __forceinline__ RmsnormRopeD128Pair
rmsnorm_rope_d128_head(D128Scaled scaled, __nv_bfloat162 weight0, __nv_bfloat162 weight1,
                       const float* cos_cache, const float* sin_cache, int lane) {
    const auto a    = __bfloat1622float2(weight0);
    const auto b    = __bfloat1622float2(weight1);
    const float2 lo = make_float2(scaled.first.x * a.x, scaled.first.y * a.y);
    const float2 hi = make_float2(scaled.second.x * b.x, scaled.second.y * b.y);
    const int i     = lane * 2;
    const float2 c  = make_float2(cos_cache[i], cos_cache[i + 1]);
    const float2 s  = make_float2(sin_cache[i], sin_cache[i + 1]);
    // Match the original in-place kernel. Both sine products round before the FMAs.
    return {
        __floats2bfloat162_rn(fmaf(lo.x, c.x, -(hi.x * s.x)), fmaf(lo.y, c.y, -(hi.y * s.y))),
        __floats2bfloat162_rn(fmaf(hi.x, c.x, lo.x * s.x), fmaf(hi.y, c.y, lo.y * s.y)),
    };
}

} // namespace ninferno::ops::detail
