#pragma once

// Apart from fp8_e4m3.cuh, which the dense kernels include: their races are kept by its text
// (tools/bench/relative_fit_digest.py).

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninferno::ops::detail {

// The E4M3 code nearest to x, ties to even, a magnitude past 448 as 448. Below sm_89 the toolkit
// goes through double; there the float's own bits are rounded, to the same code for every pattern.
__device__ __forceinline__ std::uint8_t float_to_e4m3(float x) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3);
#else
    const unsigned bits      = __float_as_uint(x);
    const unsigned sign      = (bits >> 24) & 0x80u;
    const unsigned magnitude = bits & 0x7fffffffu;
    // Under 2^-6 codes are multiples of 2^-9, the last place of a float at 2^14: the sum rounds,
    // up to the smallest normal (code 8) too.
    const unsigned tiny = __float_as_uint(__fadd_rn(__uint_as_float(magnitude), 0x1p14f)) & 15u;
    // Else 20 bits of the fraction go, ties to even, and the exponent's bias falls from 127 to 7.
    // Infinity saturates with the rest; a NaN has one code, whatever its sign.
    const unsigned rounded = (magnitude + 0x7ffffu + ((magnitude >> 20) & 1u)) >> 20;
    const unsigned code    = magnitude < 0x3c800000u ? tiny : min(rounded - (127u - 7u) * 8u, 126u);
    return static_cast<std::uint8_t>(magnitude > 0x7f800000u ? 0x7fu : sign | code);
#endif
}

} // namespace ninferno::ops::detail
