#pragma once

#include "core/tensor.h"
#include "core/weight.h"
#include "core/weight_peak.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include <cuda_bf16.h>
#include <stdexcept>

namespace ninferno::ops::detail {
// A kernel's operands by the word the weight stores a row's multiplier in: __nv_bfloat16
// (fp8_e4m3fn_row_bf16) or float (fp8_e4m3fn_row_f32).
template <class Scale>
struct Fp8A16Operands {
    const __nv_bfloat16* x;
    const std::uint8_t* codes;
    const Scale* scales;
    int rows, k, tokens;
};

// How many products of 32 values an E4M3 tile sums in FP16 before it adds them in FP32: on an RTX
// 40 a product that adds to FP32 runs at half the rate. None where it does not (RTX 50's
// block-scaled form) or where there is no such product (before sm_89). One number for every tile,
// so a token's bytes do not depend on the call's width.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH == 89
inline constexpr int kFp8HalfSteps = 4;
#else
inline constexpr int kFp8HalfSteps = 0;
#endif

// The code of a token's largest activation. Where the tiles sum in FP16 no sum may pass that
// format's 65,504: `reach` is the largest sum of 128 of the matrix's codes (Weight::peak), and null
// stands for the largest there can be. Down to a code E4M3 has, so no activation rounds up past it.
__device__ __forceinline__ float fp8_largest_code(const float* reach) {
    if constexpr (kFp8HalfSteps == 0) return 448.0F;
    constexpr int kValues = 32 * kFp8HalfSteps;
    static_assert(kFp8HalfSteps == 0 || kValues == kWeightReachValues);
    const float code = fminf(448.0F, 65504.0F / fmaxf(reach ? *reach : 448.0F * kValues, 1.0F));
    return __uint_as_float(__float_as_uint(code) & 0xfff00000U);
}

// A row's multiplier as FP32, exact from either word.
__device__ __forceinline__ float fp8_row_scale(__nv_bfloat16 scale) {
    return __bfloat162float(scale);
}

__device__ __forceinline__ float fp8_row_scale(float scale) { return scale; }

template <class Scale>
struct Fp8A8Operands {
    const std::uint8_t* x;
    const float* x_scales;
    const std::uint8_t* codes;
    const Scale* scales;
    int rows, k, tokens;
};

// The same before a launcher picks the kernel of the weight's multipliers (with_fp8_scales).
struct Fp8A16Call {
    Fp8A16Operands<void> operands;
    bool f32_scales;

    template <class Scale>
    Fp8A16Operands<Scale> typed() const {
        const auto& p = operands;
        return {p.x, p.codes, static_cast<const Scale*>(p.scales), p.rows, p.k, p.tokens};
    }
};

struct Fp8A8Call {
    Fp8A8Operands<void> operands;
    bool f32_scales;

    template <class Scale>
    Fp8A8Operands<Scale> typed() const {
        const auto& p = operands;
        return {p.x,    p.x_scales, p.codes, static_cast<const Scale*>(p.scales),
                p.rows, p.k,        p.tokens};
    }
};

inline Fp8A16Call fp8_a16_operands(const Tensor& x, const Weight& w) {
    return {{static_cast<const __nv_bfloat16*>(x.data), static_cast<const std::uint8_t*>(w.qdata),
             w.scales, w.n, w.k, x.ne[1]},
            w.qtype == QType::FP8_E4M3FN_ROW_F32};
}

inline Fp8A8Call fp8_a8_operands(const Weight& w, Fp8A8Workspace x, int tokens) {
    return {
        {x.codes, x.scales, static_cast<const std::uint8_t*>(w.qdata), w.scales, w.n, w.k, tokens},
        w.qtype == QType::FP8_E4M3FN_ROW_F32};
}

// Calls `launch` with the operands typed by the weight's multipliers.
template <class Call, class Launch>
inline void with_fp8_scales(const Call& call, const Launch& launch) {
    if (call.f32_scales)
        launch(call.template typed<float>());
    else
        launch(call.template typed<__nv_bfloat16>());
}

// Private template admission is independent of the public finite shape registry.
template <class Schedule, class Operands>
inline void validate_fp8_operands(const Operands& p) {
    if (p.rows <= 0 || p.k <= 0 || p.tokens <= 0 || p.k % 32 || !aligned_to(p.x, 16) ||
        !aligned_to(p.codes, 16) || !aligned_to(p.scales, sizeof(*p.scales)))
        throw std::invalid_argument("FP8 templates require positive N/K/T and aligned operands");
    if constexpr (requires { p.x_scales; }) {
        // The A8 kernels read two rows' multipliers in one load.
        if (!aligned_to(p.x_scales, 4) || !aligned_to(p.scales, 2 * sizeof(*p.scales)))
            throw std::invalid_argument("FP8 A8 requires aligned token scales and scale pairs");
    }
    if constexpr (Schedule::kStaticK > 0) {
        if (p.k != Schedule::kStaticK)
            throw std::invalid_argument("FP8 template static K does not match operands");
    }
}
} // namespace ninferno::ops::detail
