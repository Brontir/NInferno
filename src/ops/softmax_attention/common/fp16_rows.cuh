#pragma once

// BF16 rows as the FP16 that the tensor cores before RTX 30 take.

#include <cuda_fp16.h>

namespace ninferno::ops {

// A bf16x2 register as f16x2, rounded toward zero: a finite value past f16's range stops at its
// last one by itself, without the two comparisons a value of bf16x2_to_f16x2 (mma.cuh). Differs
// from it under 2^-14 alone, where f16 has fewer bits.
__device__ __forceinline__ unsigned bf16x2_to_f16x2_rz(unsigned v) {
    const __half2 h = __halves2half2(__float2half_rz(__uint_as_float(v << 16)),
                                     __float2half_rz(__uint_as_float(v & 0xffff0000U)));
    return *reinterpret_cast<const unsigned*>(&h);
}

__device__ __forceinline__ float2 f16x2_floats(unsigned v) {
    return __half22float2(*reinterpret_cast<const __half2*>(&v));
}

} // namespace ninferno::ops
