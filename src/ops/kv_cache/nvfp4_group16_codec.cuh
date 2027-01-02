#pragma once

// D256 KV-cache NVFP4 codec. Unlike weight artifacts, cache rows have no matrix-level divisor:
// every represented value is exactly E2M1(code) * E4M3(scale) for its contiguous G16 group.

#include "ops/common/e2m1.cuh"
#include "ops/common/e4m3_encode.cuh"
#include "ops/common/memory.cuh"
#include "ops/kernel/paged_kv_address.cuh"
#include "ops/linear/nvfp4/nvfp4_codec.cuh"

#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninferno::ops {

inline constexpr int kKVCacheNvfp4HeadDim        = 256;
inline constexpr int kKVCacheNvfp4Group          = 16;
inline constexpr int kKVCacheNvfp4Groups         = 16;
inline constexpr int kKVCacheNvfp4CodeBytes      = 128;
inline constexpr float kKVCacheNvfp4MaxFinite    = 6.0F;
inline constexpr float kKVCacheNvfp4ScaleMinimum = 0x1p-9F;
inline constexpr float kKVCacheNvfp4ScaleMaximum = 448.0F;

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_code_index(int physical_page, int kv_head,
                                                                  int d, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4CodeBytes, Geometry::KVHeads>(
        physical_page, kv_head, page_offset, d >> 1);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_scale_index(int physical_page, int kv_head,
                                                                   int group, int page_offset) {
    return paged_kv_element_offset<kKVCacheNvfp4Groups, Geometry::KVHeads>(physical_page, kv_head,
                                                                           page_offset, group);
}

template <typename Geometry>
__device__ __forceinline__ std::int64_t kv_cache_nvfp4_src_index(int kv_head, int d, int token) {
    return static_cast<std::int64_t>(d) +
           static_cast<std::int64_t>(kKVCacheNvfp4HeadDim) *
               (static_cast<std::int64_t>(kv_head) +
                static_cast<std::int64_t>(Geometry::KVHeads) * token);
}

struct KVCacheNvfp4QuantizedGroup16 {
    std::uint32_t codes_lo = 0;
    std::uint32_t codes_hi = 0;
    std::uint8_t scale     = 0;
};

__device__ __forceinline__ KVCacheNvfp4QuantizedGroup16
kv_cache_nvfp4_quantize_group16(const float* source) {
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair] = make_float2(source[2 * pair], source[2 * pair + 1]);
        max_abs      = fmaxf(max_abs, fabsf(values[pair].x));
        max_abs      = fmaxf(max_abs, fabsf(values[pair].y));
    }

    KVCacheNvfp4QuantizedGroup16 result{};
    if (max_abs == 0.0F) return result;

    const float raw_scale = __fdiv_rn(max_abs, kKVCacheNvfp4MaxFinite);
    const float bounded =
        fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw_scale));
    result.scale                  = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
    const float represented_scale = detail::decode_nvfp4_e4m3(result.scale);
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        values[pair].x = __fdiv_rn(values[pair].x, represented_scale);
        values[pair].y = __fdiv_rn(values[pair].y, represented_scale);
    }
    detail::pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

#if NINFERNO_HAS_E2M1_CVT
// A plain reciprocal multiply can turn a halfway case into the next FP4 code.
// Correct the initial quotient with its FMA residual. Near every E2M1 midpoint
// the error after correction is below an FP32 rounding step. For tiny inputs
// the magnitude rounds to FP4 zero regardless, so restore the original sign.
__device__ __forceinline__ float kv_cache_nvfp4_normalize(float x, float scale, float inverse) {
    const float q = __fmul_rn(x, inverse);
    if (!isfinite(q)) return q;
    const float residual = __fmaf_rn(-scale, q, x);
    return copysignf(__fmaf_rn(inverse, residual, q), x);
}
#else
// The scale and every midpoint use at most four significant bits each. Their
// product is exact. Adjacent FP32 inputs differ by more than half an ulp of
// the midpoint after division, so the same comparisons and even ties apply.
__device__ __forceinline__ unsigned kv_cache_nvfp4_round_scaled(float x, float s,
                                                                float negative_zero_limit) {
    const float m       = fabsf(x);
    const unsigned low  = m >= 0.75F * s ? 2U : static_cast<unsigned>(m > 0.25F * s);
    const unsigned mid  = m >= 1.75F * s ? 4U + static_cast<unsigned>(m > 2.5F * s) : 3U;
    const unsigned high = 6U + static_cast<unsigned>(m > 5.0F * s);
    const unsigned code = m >= 3.5F * s ? high : (m > 1.25F * s ? mid : low);
    return code | (x < negative_zero_limit ? 8U : 0U);
}
#endif

__device__ __forceinline__ std::uint32_t
kv_cache_nvfp4_pack_scaled(float2 (&pairs)[4], float represented, [[maybe_unused]] float largest) {
#if NINFERNO_HAS_E2M1_CVT
    const float inverse = __frcp_rn(represented);
#    pragma unroll
    for (auto& pair : pairs) {
        pair.x = kv_cache_nvfp4_normalize(pair.x, represented, inverse);
        pair.y = kv_cache_nvfp4_normalize(pair.y, represented, inverse);
    }
    return detail::pack_nvfp4_e2m1x8(pairs);
#else
    // At very large magnitudes both final distances in the reference may
    // round to the same float, as for infinity. Keep those comparisons.
    if (largest >= 0x1p24F * represented) {
#    pragma unroll
        for (auto& pair : pairs) {
            pair.x = __fdiv_rn(pair.x, represented);
            pair.y = __fdiv_rn(pair.y, represented);
        }
        return detail::pack_nvfp4_e2m1x8(pairs);
    }
    // A quotient rounding to negative zero fails the original x < 0 test.
    // Measure the half-step threshold in units of the smallest subnormal.
    const float negative_zero_limit = -__uint_as_float(static_cast<unsigned>(0.5F * represented));
    std::uint32_t word              = 0;
#    pragma unroll
    for (int j = 0; j < 4; ++j) {
        word |= kv_cache_nvfp4_round_scaled(pairs[j].x, represented, negative_zero_limit)
                << (8 * j);
        word |= kv_cache_nvfp4_round_scaled(pairs[j].y, represented, negative_zero_limit)
                << (8 * j + 4);
    }
    return word;
#endif
}

// One lane holds a consecutive eight-element packet. Its neighbor owns the
// other half of the same G16 scale group.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_packet_nvfp4(float2 (&pairs)[4], float largest, std::uint8_t* codes,
                            std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                            int lane) {
    largest            = fmaxf(largest, __shfl_xor_sync(0xffffffffu, largest, 1));
    std::uint8_t scale = 0;
    std::uint32_t word = 0;
    if (largest != 0.0F) {
        const float raw = __fdiv_rn(largest, kKVCacheNvfp4MaxFinite);
        const float bounded =
            fminf(kKVCacheNvfp4ScaleMaximum, fmaxf(kKVCacheNvfp4ScaleMinimum, raw));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 890
        // Every scale is nonnegative and finite. Codes below eight
        // are multiples of 2^-9, normal codes need only rebiasing.
        scale = detail::float_to_e4m3(bounded);
        const float represented =
            scale < 8 ? static_cast<float>(scale) * 0x1p-9f
                      : __uint_as_float((static_cast<unsigned>(scale) + ((127U - 7U) << 3)) << 20);
#else
        scale                   = __nv_cvt_float_to_fp8(bounded, __NV_SATFINITE, __NV_E4M3);
        const float represented = detail::decode_nvfp4_e4m3(scale);
#endif
        word                    = kv_cache_nvfp4_pack_scaled(pairs, represented, largest);
    }
    const auto offset =
        kv_cache_nvfp4_code_index<Geometry>(physical_page, kv_head, lane * 8, page_offset);
    store_vec(codes + offset, word);
    if ((lane & 1) == 0) {
        scales[kv_cache_nvfp4_scale_index<Geometry>(physical_page, kv_head, lane / 2,
                                                    page_offset)] = scale;
    }
}

// Consecutive lanes own the two halves of one contiguous G16 group.
// XOR the row into its column so the 32 lanes reading element j of 32
// successive eight-value spans address 32 different shared-memory banks.
template <typename Geometry>
__device__ __forceinline__ void
kv_cache_store_rotated_nvfp4(const float (&values)[8], float* scratch, std::uint8_t* codes,
                             std::uint8_t* scales, int physical_page, int kv_head, int page_offset,
                             int lane) {
#pragma unroll
    for (int r = 0; r < 8; ++r) scratch[32 * r + (lane ^ r)] = values[r];
    __syncwarp();
    float2 pairs[4];
    float largest = 0.0F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int d   = 8 * lane + 2 * j;
        const float x = scratch[d ^ (lane >> 2)];
        const float y = scratch[(d + 1) ^ (lane >> 2)];
        pairs[j]      = make_float2(x, y);
        largest       = fmaxf(largest, fmaxf(fabsf(x), fabsf(y)));
    }
    kv_cache_store_packet_nvfp4<Geometry>(pairs, largest, codes, scales, physical_page, kv_head,
                                          page_offset, lane);
}

__device__ __forceinline__ int4 kv_cache_nvfp4_dequant_f16x8(const std::uint8_t* codes,
                                                             std::uint8_t scale_code) {
    // Every finite E2M1 value times a legal nonnegative E4M3 cache scale is exactly representable
    // in FP16 (at most four product fraction bits and magnitude <= 2688). Half2 multiplication is
    // therefore the exact FP16 expansion boundary, not an additional approximation.
    const std::uint32_t packed = load_vec<std::uint32_t>(codes);
    const std::uint8_t* bytes  = reinterpret_cast<const std::uint8_t*>(&packed);
    __nv_fp8_e4m3 encoded_scale;
    encoded_scale.__x    = scale_code;
    const __half scale   = static_cast<__half>(encoded_scale);
    const __half2 scale2 = __halves2half2(scale, scale);
    unsigned half_bits[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        const __half2 value = __hmul2(detail::e2m1x2_to_half2(bytes[pair]), scale2);
        half_bits[pair]     = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_int4(static_cast<int>(half_bits[0]), static_cast<int>(half_bits[1]),
                     static_cast<int>(half_bits[2]), static_cast<int>(half_bits[3]));
}

struct KVCacheNvfp4DequantizedF16x16 {
    int4 lo;
    int4 hi;
};

__device__ __forceinline__ KVCacheNvfp4DequantizedF16x16
kv_cache_nvfp4_dequant_f16x16(int2 packed, std::uint8_t scale_code) {
    const std::uint8_t* bytes = reinterpret_cast<const std::uint8_t*>(&packed);
    __nv_fp8_e4m3 encoded_scale;
    encoded_scale.__x    = scale_code;
    const __half scale   = static_cast<__half>(encoded_scale);
    const __half2 scale2 = __halves2half2(scale, scale);
    unsigned half_bits[8];
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const __half2 value = __hmul2(detail::e2m1x2_to_half2(bytes[pair]), scale2);
        half_bits[pair]     = *reinterpret_cast<const unsigned*>(&value);
    }
    return {
        make_int4(static_cast<int>(half_bits[0]), static_cast<int>(half_bits[1]),
                  static_cast<int>(half_bits[2]), static_cast<int>(half_bits[3])),
        make_int4(static_cast<int>(half_bits[4]), static_cast<int>(half_bits[5]),
                  static_cast<int>(half_bits[6]), static_cast<int>(half_bits[7])),
    };
}

__device__ __forceinline__ KVCacheNvfp4DequantizedF16x16
kv_cache_nvfp4_dequant_f16x16(const std::uint8_t* codes, std::uint8_t scale_code) {
    return kv_cache_nvfp4_dequant_f16x16(load_vec<int2>(codes), scale_code);
}

} // namespace ninferno::ops
