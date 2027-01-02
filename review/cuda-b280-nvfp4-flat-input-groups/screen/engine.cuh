#include "core/weight.h"
#include "ops/linear/nvfp4/nvfp4_a4_plan.h"

#include "core/device.h"
#include "ops/linear/nvfp4/nvfp4_a4_quantize.cuh"
#include "ops/linear/nvfp4/nvfp4_a4_tma_launch.h"

#include <cuda_bf16.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace ninferno::ops::detail {
namespace {

template <Nvfp4ScaleLayout Layout>
void launch_quantize(const __nv_bfloat16* x, int ldx, int k, int tokens, float input_scale_divisor,
                     Nvfp4A4Workspace workspace, cudaStream_t stream) {
    constexpr int kThreads = 256;
    constexpr bool kTiled  = Layout != Nvfp4ScaleLayout::RowMajor;
    const int groups       = kTiled ? round_up(k, kNvfp4ScaleTileValues) / 16 : k / 16;
    const int rows         = kTiled ? nvfp4_a4_padded_tokens(tokens, Layout) : tokens;
    if (workspace.scale_bytes < static_cast<std::size_t>(rows) * static_cast<std::size_t>(groups))
        throw std::invalid_argument("nvfp4 A4 scales need a plane allocated over whole tiles");
    nvfp4_a4_quantize_kernel<kThreads, Layout>
        <<<div_up(rows * groups, kThreads), kThreads, 0, stream>>>(x, ldx, k, workspace.codes,
                                                                   workspace.scales, tokens, rows,
                                                                   groups, input_scale_divisor);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_nvfp4_a4_quantize(const void* x, int ldx, int k, int tokens, float input_scale_divisor,
                              Nvfp4A4Workspace workspace, Nvfp4ScaleLayout layout,
                              cudaStream_t stream) {
    if (workspace.codes == nullptr || workspace.scales == nullptr)
        throw std::invalid_argument("nvfp4 A4 requires caller workspace");
    const auto run = [&]<Nvfp4ScaleLayout Layout>() {
        launch_quantize<Layout>(static_cast<const __nv_bfloat16*>(x), ldx, k, tokens,
                                input_scale_divisor, workspace, stream);
    };
    switch (layout) {
    case Nvfp4ScaleLayout::RowMajor:
        return run.template operator()<Nvfp4ScaleLayout::RowMajor>();
    case Nvfp4ScaleLayout::Tiled128:
        return run.template operator()<Nvfp4ScaleLayout::Tiled128>();
    case Nvfp4ScaleLayout::Tiled256:
        return run.template operator()<Nvfp4ScaleLayout::Tiled256>();
    }
}

} // namespace ninferno::ops::detail
namespace ninferno::ops::detail::generic {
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

__device__ __forceinline__ Nvfp4QuantizedK16 maximum(const __nv_bfloat16* source,
                                                     float input_scale_divisor) {
    const uint4 a                 = load_vec<uint4>(source);
    const uint4 b                 = load_vec<uint4>(source + 8);
    const unsigned represented[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float2 values[8];
    auto both = __float2bfloat162_rn(0.f);
#pragma unroll
    for (int p = 0; p < 8; ++p) {
        values[p] = bf16x2_bits_to_float2(represented[p]);
        both = __hmax2(both, __habs2(*reinterpret_cast<const __nv_bfloat162*>(&represented[p])));
    }
    const auto peak     = __bfloat1622float2(both);
    const float max_abs = fmaxf(peak.x, peak.y);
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

template <int Math, int Threads, Nvfp4ScaleLayout Layout>
__global__ __launch_bounds__(Threads, 512 / Threads) void compact(
    const __nv_bfloat16* __restrict__ input, int ldx, int k, std::uint8_t* __restrict__ codes,
    std::uint8_t* __restrict__ scales, int tokens, int written_tokens, int written_groups,
    float input_scale_divisor) {
    const unsigned task = blockIdx.x * blockDim.x + threadIdx.x;
    if (task >= static_cast<unsigned>(tokens) * written_groups) return;
    const auto* src = input + static_cast<std::int64_t>(task) * 16;
    Nvfp4QuantizedK16 y;
    if constexpr (Math == 0) y = pack_a4_group(src, input_scale_divisor);
    if constexpr (Math == 1) y = maximum(src, input_scale_divisor);
    if constexpr (Math == 2) y = expert_a4_group(src, input_scale_divisor);
    store_vec(codes + static_cast<std::int64_t>(task) * 8, make_uint2(y.codes_lo, y.codes_hi));
    scales[task] = y.scale;
}
}
