#include "core/weight.h"
#include "ops/linear/fp8/fp8_a8_plan.h"
#include "ops/linear/fp8/fp8_operands.h"

#include "core/device.h"
#include "ops/common/math.cuh"
#include "ops/common/warp.cuh"
#include "ops/linear/fp8/fp8_instances.cuh"
#include "ops/linear/fp8/fp8_schedule.cuh"
#include "ops/linear/common/epilogue.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdint>
#include <stdexcept>

namespace ninferno::ops::detail {
namespace {

template <class ActivationGeometry, int Threads = 256>
__global__ __launch_bounds__(Threads,
                             2) void fp8_a8_quantize_kernel(const __nv_bfloat16* __restrict__ input,
                                                            std::uint8_t* __restrict__ codes,
                                                            float* __restrict__ scales,
                                                            const float* reach) {
    static_assert((ActivationGeometry::kInputRows % (Threads * 2)) == 0);
    constexpr int pairs_per_token  = ActivationGeometry::kInputRows / 2;
    constexpr int pairs_per_thread = pairs_per_token / Threads;
    constexpr int warps            = Threads / 32;
    __shared__ float warp_maxima[warps];
    __shared__ float token_scale;

    const int token         = static_cast<int>(blockIdx.x);
    const int tid           = static_cast<int>(threadIdx.x);
    const int lane          = tid & 31;
    const int warp          = tid >> 5;
    const auto* input_pairs = reinterpret_cast<const std::uint32_t*>(
        input + static_cast<std::int64_t>(token) * ActivationGeometry::kInputRows);
    auto* output_pairs = reinterpret_cast<std::uint16_t*>(
        codes + static_cast<std::int64_t>(token) * ActivationGeometry::kInputRows);

    float2 values[pairs_per_thread];
    float maximum = 0.0F;
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair = tid + item * Threads;
        values[item]   = bf16x2_bits_to_float2(input_pairs[pair]);
        maximum        = fmaxf(maximum, fabsf(values[item].x));
        maximum        = fmaxf(maximum, fabsf(values[item].y));
    }
    maximum = warp_max(maximum);
    if (lane == 0) { warp_maxima[warp] = maximum; }
    __syncthreads();
    if (warp == 0) {
        maximum = lane < warps ? warp_maxima[lane] : 0.0F;
        maximum = warp_max(maximum);
        if (lane == 0) { token_scale = maximum > 0.0F ? maximum / fp8_largest_code(reach) : 0.0F; }
    }
    __syncthreads();

    const float scale   = token_scale;
    const float inverse = scale > 0.0F ? 1.0F / scale : 0.0F;
#pragma unroll
    for (int item = 0; item < pairs_per_thread; ++item) {
        const int pair      = tid + item * Threads;
        const float2 scaled = make_float2(values[item].x * inverse, values[item].y * inverse);
        output_pairs[pair]  = __nv_cvt_float2_to_fp8x2(scaled, __NV_SATFINITE, __NV_E4M3);
    }
    if (tid == 0) { scales[token] = scale; }
}

// Four inputs stay in two BF16 pairs until the token scale is known.
// On short grids the second CTA barrier costs more than having every
// warp reduce the same eight nonnegative maxima.
template <class ActivationGeometry, int Threads>
__global__
__launch_bounds__(Threads, 2) void fp8_a8_pack_row(const __nv_bfloat16* __restrict__ input,
                                                   std::uint8_t* __restrict__ codes,
                                                   float* __restrict__ scales, const float* reach) {
    constexpr int k = ActivationGeometry::kInputRows;
    static_assert(k % (Threads * 4) == 0 && Threads % 32 == 0 && Threads <= 1024);
    constexpr int items = k / (Threads * 4);
    constexpr int warps = Threads / 32;
    __shared__ unsigned maxima[warps];
    const int token   = static_cast<int>(blockIdx.x);
    const int tid     = static_cast<int>(threadIdx.x);
    const int lane    = tid & 31;
    const auto offset = static_cast<std::int64_t>(token) * k;
    const auto* src   = reinterpret_cast<const uint2*>(input + offset);
    auto* out         = reinterpret_cast<unsigned*>(codes + offset);

    uint2 values[items];
    auto vmax = __float2bfloat162_rn(0.0F);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const uint2 v = src[tid + i * Threads];
        values[i]     = v;
        // The numeric maximum ignores a single NaN, like fmaxf.
        vmax = __hmax2(vmax, __habs2(load_vec<__nv_bfloat162>(&v.x)));
        vmax = __hmax2(vmax, __habs2(load_vec<__nv_bfloat162>(&v.y)));
    }
    const auto pair   = __bfloat1622float2(vmax);
    const auto reduce = [](unsigned bits) {
// FP8 MMA is admitted from sm_89. Retain the shuffle for older compilation targets.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        return __reduce_max_sync(0xffffffffu, bits);
#else
        return __float_as_uint(warp_max(__uint_as_float(bits)));
#endif
    };
    const unsigned maximum = reduce(__float_as_uint(fmaxf(pair.x, pair.y)));
    if (lane == 0) maxima[tid >> 5] = maximum;
    __syncthreads();
    const float token_max = __uint_as_float(reduce(lane < warps ? maxima[lane] : 0U));
    const float scale     = token_max > 0.0F ? token_max / fp8_largest_code(reach) : 0.0F;
    const float inv       = scale > 0.0F ? 1.0F / scale : 0.0F;
    const auto encode     = [&](unsigned bits) {
        const auto v = bf16x2_bits_to_float2(bits);
        return static_cast<unsigned>(
            __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3));
    };
#pragma unroll
    for (int i = 0; i < items; ++i) {
        out[tid + i * Threads] = encode(values[i].x) | (encode(values[i].y) << 16);
    }
    if (tid == 0) scales[token] = scale;
}

bool compact_fp8_pack(const void* input, const void* codes, std::int64_t tokens, int width) {
    // Limit both the grid and the input volume. Longer rows reach
    // the bandwidth-dominated regime with fewer tokens.
    constexpr int kValues = 4 * 1024 * 1024 / sizeof(__nv_bfloat16);
    return tokens <= 256 && tokens <= kValues / width &&
           reinterpret_cast<std::uintptr_t>(input) % alignof(uint2) == 0 &&
           reinterpret_cast<std::uintptr_t>(codes) % alignof(unsigned) == 0;
}

template <class ActivationGeometry>
void launch_quantize_exact(const Tensor& x, const Weight& weight, Fp8A8Workspace workspace,
                           cudaStream_t stream) {
    constexpr int kThreads = 256;
    if (compact_fp8_pack(x.data, workspace.codes, x.ne[1], ActivationGeometry::kInputRows)) {
        fp8_a8_pack_row<ActivationGeometry, kThreads>
            <<<x.ne[1], kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data),
                                               workspace.codes, workspace.scales, weight.peak);
    } else {
        fp8_a8_quantize_kernel<ActivationGeometry, kThreads>
            <<<x.ne[1], kThreads, 0, stream>>>(static_cast<const __nv_bfloat16*>(x.data),
                                               workspace.codes, workspace.scales, weight.peak);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

void launch_fp8_a8_quantize(const Tensor& x, const Weight& weight, Fp8A8Workspace workspace,
                            cudaStream_t stream) {
    if (workspace.codes == nullptr || workspace.scales == nullptr) {
        throw std::invalid_argument("fp8 A8 requires caller workspace");
    }
    switch (weight.k) {
    case Fp8Activation5120Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation5120Geometry>(x, weight, workspace, stream);
        return;
    case Fp8Activation6144Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation6144Geometry>(x, weight, workspace, stream);
        return;
    case Fp8Activation17408Geometry::kInputRows:
        launch_quantize_exact<Fp8Activation17408Geometry>(x, weight, workspace, stream);
        return;
    default:
        throw std::invalid_argument("fp8 A8 quantize: unsupported K");
    }
}

} // namespace ninferno::ops::detail
