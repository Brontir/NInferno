#pragma once

// Shared GELU formulas for the standalone and bias-fused Ops.
#include <cuda_bf16.h>

namespace ninferno::ops {

template <bool TanhApprox>
__device__ __forceinline__ float gelu_one(float value) {
    constexpr float kInvSqrt2 = 0.70710678118654752440f;
    constexpr float kSqrt2Pi  = 0.79788456080286535588f;
    if constexpr (TanhApprox) {
        return 0.5f * value *
               (1.0f + tanhf(kSqrt2Pi * (value + 0.044715f * value * value * value)));
    }
    return 0.5f * value * (1.0f + erff(value * kInvSqrt2));
}

template <bool TanhApprox>
__device__ __forceinline__ __nv_bfloat162 gelu_pair(__nv_bfloat162 input) {
    return __floats2bfloat162_rn(gelu_one<TanhApprox>(__low2float(input)),
                                 gelu_one<TanhApprox>(__high2float(input)));
}

} // namespace ninferno::ops
