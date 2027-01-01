#pragma once

// An NVFP4 scale's value on a board without the conversion from E4M3 (below sm_89), for the tiles
// that decode the scales themselves: the ring tile and the prompts' wide tile. The register MMA
// keeps e4m3_value (generic_gemm.cuh), by whose instructions its kernels are priced (kernel facts).

#include <cuda_runtime.h>

namespace ninferno::ops::detail::generic {

// The binary32 value of an E4M3 byte that is a scale: nonnegative and finite, the converter refuses
// any other. Its exponent and mantissa laid over binary32's are the value times 2^-120, a subnormal
// one's too (DECISIONS 472).
__device__ __forceinline__ float e4m3_scale(unsigned b) {
    return __uint_as_float(b << 20) * 0x1p120F;
}

} // namespace ninferno::ops::detail::generic
