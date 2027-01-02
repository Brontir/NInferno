#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
namespace ninferno::ops::detail::gemma4 {
constexpr int kHidden=2816,kExperts=128,kTopK=8;
__global__ __launch_bounds__(256) void quantize_per_expert_kernel(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ packed_expert, const float* __restrict__ divisors, int assignments,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    constexpr int kGroups = kHidden / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (task >= assignments * kGroups) { return; }
    const int packed                  = task / kGroups;
    const int group                   = task - packed * kGroups;
    const Nvfp4QuantizedK16 quantized = quantize_nvfp4_k16(
        x + static_cast<std::int64_t>(packed_token[packed]) * kHidden + group * 16,
        divisors[packed_expert[packed]]);
    store_vec(codes + static_cast<std::int64_t>(packed) * (kHidden / 2) + group * 8,
              make_uint2(quantized.codes_lo, quantized.codes_hi));
    scales[static_cast<std::int64_t>(packed) * kGroups + group] = quantized.scale;
}

// Only the E2M1 code is consumed. In [1/8,8] the quotient
// has a denominator dividing an odd integer <= 15 after binary
// scaling, since s is E4M3. Its distance from a binary32 midpoint
// is at least 1/30 ulp. A power-of-two divisor is an exact shift.
// With h rounded down, 1-s*h is exact and below 2^-23. Thus
// h + h*(1-s*h) misses 1/s by a relative error below 2^-46
// before rounding the two low products. Their extra error is
// below 2^-45. The final FMA gives the same rounded quotient.
// Outside this range both results round to zero or saturation.
// The nonnegative low term also preserves signed zeros.
__device__ __forceinline__ float split_quotient(float numerator, float high, float low) {
    return __fmaf_rn(numerator, high, __fmul_rn(numerator, low));
}

__device__ __forceinline__ Nvfp4QuantizedK16 expert_a4_group(const __nv_bfloat16* source, float d) {
    const auto a            = load_vec<uint4>(source);
    const auto b            = load_vec<uint4>(source + 8);
    const unsigned words[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float2 values[8];
    float peak = 0.f;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        values[p] = bf16x2_bits_to_float2(words[p]);
        peak      = fmaxf(peak, fmaxf(fabsf(values[p].x), fabsf(values[p].y)));
    }
    const float top = __fmul_rn(peak, d);
    // Exceptional products retain the ordinary division path.
    if (!(top >= 0.f && isfinite(top))) return quantize_nvfp4_k16_bits(words, d);
    Nvfp4QuantizedK16 out{};
    out.scale = __nv_cvt_float_to_fp8(__fdiv_rn(top, 6.f), __NV_SATFINITE, __NV_E4M3);
    if (!out.scale) return out;
    const float s    = decode_nvfp4_e4m3(out.scale);
    const float high = __frcp_rd(s);
    const float low  = __fmul_rn(high, __fmaf_rn(-s, high, 1.f));
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        values[p].x = split_quotient(__fmul_rn(values[p].x, d), high, low);
        values[p].y = split_quotient(__fmul_rn(values[p].y, d), high, low);
    }
    pack_nvfp4_e2m1x16(values, out.codes_lo, out.codes_hi);
    return out;
}
__global__ __launch_bounds__(256) void stock_dense(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ packed_expert, const float* __restrict__ divisors, int assignments,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    constexpr int kGroups = kHidden / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (task >= assignments * kGroups) { return; }
    const int packed                  = task / kGroups;
    const int group                   = task - packed * kGroups;
    const Nvfp4QuantizedK16 quantized = pack_a4_group(
        x + static_cast<std::int64_t>(packed_token[packed]) * kHidden + group * 16,
        divisors[packed_expert[packed]]);
    store_vec(codes + static_cast<std::int64_t>(packed) * (kHidden / 2) + group * 8,
              make_uint2(quantized.codes_lo, quantized.codes_hi));
    scales[static_cast<std::int64_t>(packed) * kGroups + group] = quantized.scale;
}

__global__ __launch_bounds__(128) void proposed_expert(
    const __nv_bfloat16* __restrict__ x, const int* __restrict__ packed_token,
    const int* __restrict__ packed_expert, const float* __restrict__ divisors, int assignments,
    std::uint8_t* __restrict__ codes, std::uint8_t* __restrict__ scales) {
    constexpr int kGroups = kHidden / 16;
    const int task =
        static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (task >= assignments * kGroups) { return; }
    const int packed                  = task / kGroups;
    const int group                   = task - packed * kGroups;
    const Nvfp4QuantizedK16 quantized = expert_a4_group(
        x + static_cast<std::int64_t>(packed_token[packed]) * kHidden + group * 16,
        divisors[packed_expert[packed]]);
    store_vec(codes + static_cast<std::int64_t>(packed) * (kHidden / 2) + group * 8,
              make_uint2(quantized.codes_lo, quantized.codes_hi));
    scales[static_cast<std::int64_t>(packed) * kGroups + group] = quantized.scale;
}

}
