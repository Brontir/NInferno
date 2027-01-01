#pragma once

// An activation as the sum of two NVFP4 rows, f^-1 (q1 s1 + q2 s2): a power of two f for the whole
// row, and per sixteen values two E2M1 codes with an E4M3 scale each (decision 421). The second
// pair is of what the first left over, so the two keep about as much as eight bits keep.

#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"

#include <math_constants.h>

namespace ninferno::ops::detail {

inline constexpr int kNvfp4Terms = 2;

// E2M1 codes times two, by the code's low three bits.
constexpr unsigned kDoubled0 = 0x03020100U, kDoubled1 = 0x0c080604U;

__device__ __forceinline__ float e2m1_value(unsigned code) {
    const float v = 0.5F * static_cast<float>(__byte_perm(kDoubled0, kDoubled1, code & 7U) & 0xffU);
    return (code & 8U) != 0 ? -v : v;
}

// Sixteen values as codes and a scale, `part` of the largest; `values` keeps what they leave over.
__device__ __forceinline__ Nvfp4QuantizedK16 take_term(float2 (&values)[8], float part) {
    float most = 0.0F;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        most = fmaxf(most, fmaxf(fabsf(values[p].x), fabsf(values[p].y)));
    }
    Nvfp4QuantizedK16 out{};
    out.scale = __nv_cvt_float_to_fp8(most * part, __NV_SATFINITE, __NV_E4M3);
    if (out.scale == 0) { return out; }
    const float scale = decode_nvfp4_e4m3(out.scale), inverse = __frcp_rn(scale);
    float2 scaled[8];
#pragma unroll
    for (int p = 0; p < 8; ++p) { scaled[p] = {values[p].x * inverse, values[p].y * inverse}; }
    pack_nvfp4_e2m1x16(scaled, out.codes_lo, out.codes_hi);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        const unsigned codes = (p < 4 ? out.codes_lo : out.codes_hi) >> ((p & 3) * 8);
        values[p].x          = fmaf(-e2m1_value(codes & 15U), scale, values[p].x);
        values[p].y          = fmaf(-e2m1_value((codes >> 4) & 15U), scale, values[p].y);
    }
    return out;
}

// The scales tried for the first term and, for each of them, for the second, as parts of the
// largest value. E2M1 has few codes between 3 and 6, so a coarser first term often leaves values
// that the second one meets better.
constexpr int kFirstScales = 2, kSecondScales = 2;

__device__ __forceinline__ float scale_part(int i) { return i == 0 ? 1.0F / 6.0F : 1.0F / 4.0F; }

// Both terms of sixteen values: of all pairs of scales the one that leaves the least sum of
// squares, the earlier one in a tie.
__device__ __forceinline__ void take_terms(const float2 (&values)[8],
                                           Nvfp4QuantizedK16 (&best)[kNvfp4Terms]) {
    float least = CUDART_INF_F;
#pragma unroll 1
    for (int i = 0; i < kFirstScales; ++i) {
        float2 left[8];
#pragma unroll
        for (int p = 0; p < 8; ++p) { left[p] = values[p]; }
        const Nvfp4QuantizedK16 first = take_term(left, scale_part(i));
#pragma unroll
        for (int j = 0; j < kSecondScales; ++j) {
            float2 rest[8];
#pragma unroll
            for (int p = 0; p < 8; ++p) { rest[p] = left[p]; }
            const Nvfp4QuantizedK16 second = take_term(rest, scale_part(j));
            float error                    = 0.0F;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                error = fmaf(rest[p].y, rest[p].y, fmaf(rest[p].x, rest[p].x, error));
            }
            if ((i | j) == 0 || error < least) {
                least   = error;
                best[0] = first;
                best[1] = second;
            }
        }
    }
}

// What takes a row whose largest magnitude is `most` to [1024, 2048), and back: a scale, a sixth of
// that, stays below E4M3's 448.
struct Nvfp4TermFactor {
    float factor, inverse;
};

__device__ __forceinline__ Nvfp4TermFactor nvfp4_term_factor(float most) {
    const int exponent = static_cast<int>(__float_as_uint(most) >> 23);
    const int up       = most > 0.0F ? max(1, min(253, 127 + 10 + 127 - exponent)) : 127;
    return {__uint_as_float(static_cast<unsigned>(up) << 23),
            __uint_as_float(static_cast<unsigned>(254 - up) << 23)};
}

} // namespace ninferno::ops::detail
