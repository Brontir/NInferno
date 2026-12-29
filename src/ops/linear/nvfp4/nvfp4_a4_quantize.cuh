#pragma once
#include "ops/linear/nvfp4/nvfp4_codec.cuh"
#include "ops/linear/nvfp4/nvfp4_layout.h"

namespace ninferno::ops::detail {
// The TMA route reads a whole [128 or 256 tokens, kNvfp4ScaleTileGroups groups] tile of
// activation scales per request. Row-major by token that tile is 16 bytes per row at the plane's
// row stride, so one stage would require a small request for each token. Writing the same bytes
// tile-contiguous makes the request wide. The byte order inside a tile is unchanged, so the shared
// image the MMA reads is identical.
//
// It addresses whole tiles, so a ragged token count is padded up to one and that padding is
// written with zeroes below. launch_nvfp4_a4_quantize checks that the plane was allocated
// for the padded count before this layout is selected.
template <Nvfp4ScaleLayout Layout>
__device__ __forceinline__ std::int64_t nvfp4_a4_scale_offset(int k, int token, int group) {
    if constexpr (Layout == Nvfp4ScaleLayout::RowMajor)
        return static_cast<std::int64_t>(token) * (k / 16) + group;
    constexpr int kGroupsPerTile = kNvfp4ScaleTileGroups;
    constexpr int kBlockTokens   = kNvfp4ScaleTileTokens<Layout>;
    const int tile =
        token / kBlockTokens * div_up(k, kNvfp4ScaleTileValues) + group / kGroupsPerTile;
    return static_cast<std::int64_t>(tile) * kBlockTokens * kGroupsPerTile +
           token % kBlockTokens * kGroupsPerTile + group % kGroupsPerTile;
}

// Only the E2M1 code is consumed. Outside [1/8, 8] in magnitude the
// estimate and quotient both round to signed zero or saturation.
// In that interval the residual correction leaves O(2^-46) relative
// error before the final FMA rounds. A nonzero E4M3 scale is a power
// of two times an integer <= 15. Near a rounding boundary the exact
// quotient is therefore at least 1/30 ulp from a binary32 midpoint
// (a power-of-two divisor gives an exact shift).
__device__ __forceinline__ float normalized_a4(float value, float scale, float inv) {
    const float q        = __fmul_rn(value, inv);
    const float r        = __fmaf_rn(-q, scale, value);
    const float adjusted = __fmaf_rn(r, inv, q);
    return fabsf(q) >= 0.125F && fabsf(q) <= 8.0F ? adjusted : q;
}

// One rounded reciprocal for all sixteen inputs. The original FP32
// divisor multiplication still rounds before the corrected quotient.
__device__ __forceinline__ Nvfp4QuantizedK16 pack_a4_group(const __nv_bfloat16* source,
                                                           float input_scale_divisor) {
    const uint4 a                 = load_vec<uint4>(source);
    const uint4 b                 = load_vec<uint4>(source + 8);
    const unsigned represented[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float2 values[8];
    float max_abs = 0.0F;
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        values[p] = bf16x2_bits_to_float2(represented[p]);
        max_abs   = fmaxf(max_abs, fabsf(values[p].x));
        max_abs   = fmaxf(max_abs, fabsf(values[p].y));
    }
    Nvfp4QuantizedK16 result{};
    const float scale = __fdiv_rn(input_scale_divisor * max_abs, 6.0F);
    result.scale      = __nv_cvt_float_to_fp8(scale, __NV_SATFINITE, __NV_E4M3);
    if (result.scale == 0) return result;
    const float decoded = decode_nvfp4_e4m3(result.scale);
    const float inverse = __frcp_rn(decoded);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        values[p].x = normalized_a4(values[p].x * input_scale_divisor, decoded, inverse);
        values[p].y = normalized_a4(values[p].y * input_scale_divisor, decoded, inverse);
    }
    pack_nvfp4_e2m1x16(values, result.codes_lo, result.codes_hi);
    return result;
}

// One thread a group of sixteen values. The tiled plane is addressed in whole tiles, so its launch
// covers the padding of the last ones, in tokens and in groups: such a group owns no input and no
// code byte, only the scale the consumer's tile reads, and that is zero.
template <int Threads, Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(Threads, 512 / Threads) void nvfp4_a4_quantize_kernel(
    const __nv_bfloat16* __restrict__ input, int ldx, int k, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, int tokens, int written_tokens, int written_groups,
    float input_scale_divisor) {
    const unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    const int token     = static_cast<int>(task / static_cast<unsigned>(written_groups));
    const int group     = static_cast<int>(task % static_cast<unsigned>(written_groups));
    if (token >= written_tokens) return;
    auto& scale = scales[nvfp4_a4_scale_offset<Layout>(k, token, group)];
    if (token >= tokens || group >= k / 16) {
        scale = 0;
        return;
    }
    const Nvfp4QuantizedK16 quantized = pack_a4_group(
        input + static_cast<std::int64_t>(token) * ldx + group * 16, input_scale_divisor);
    store_vec(codes + static_cast<std::int64_t>(token) * (k / 2) + group * 8,
              make_uint2(quantized.codes_lo, quantized.codes_hi));
    scale = quantized.scale;
}

} // namespace ninferno::ops::detail
