// The decomposed routes of the dynamic grouped convolution Ops for projection weights in any
// format Linear computes: RMSNorm and Linear produce BF16 intermediates (n, d or z), and these
// element-wise kernels apply the convolution exactly as the Op contracts state it.
#include "ops/dynamic_grouped_conv/generic/generic_dynamic_grouped_conv.h"

#include "core/device.h"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kGroupWidth = 16;

__device__ __forceinline__ float f(__nv_bfloat16 v) { return __bfloat162float(v); }

// base_kernel [channel, tap, side]; d rows (side * 2 + tap) * G + g, one column per token.
__global__ void
prepare_kernel(const __nv_bfloat16* __restrict__ n, const __nv_bfloat16* __restrict__ d,
               const __nv_bfloat16* __restrict__ base, __nv_bfloat16* __restrict__ prepared,
               __nv_bfloat16* __restrict__ finish_delta, int width, int columns, int hidden) {
    const int groups         = hidden / kGroupWidth;
    const std::int64_t total = static_cast<std::int64_t>(hidden) * columns;
    const std::int64_t delta = static_cast<std::int64_t>(groups) * 2 * columns;
    const std::int64_t index = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (index < total) {
        const int h      = static_cast<int>(index % hidden);
        const int column = static_cast<int>(index / hidden);
        const int i      = column % width;
        const int g      = h / kGroupWidth;
        const auto* dc   = d + static_cast<std::int64_t>(column) * (4 * groups);
        float value = (f(base[h]) + f(dc[g])) * f(n[index]);
        if (i > 0) value += (f(base[hidden + h]) + f(dc[groups + g])) * f(n[index - hidden]);
        prepared[index] = __float2bfloat16_rn(value);
    }
    if (index < delta) {
        const int g      = static_cast<int>(index % groups);
        const int t      = static_cast<int>((index / groups) % 2);
        const int column = static_cast<int>(index / (2 * groups));
        finish_delta[index] =
            d[static_cast<std::int64_t>(column) * (4 * groups) + (2 + t) * groups + g];
    }
}

__global__ void add_kernel(const __nv_bfloat16* __restrict__ z,
                           const __nv_bfloat16* __restrict__ base,
                           const __nv_bfloat16* __restrict__ finish_delta,
                           __nv_bfloat16* __restrict__ residual, int width, int hidden) {
    // All registered channel counts are whole groups of 16. One
    // aligned 4-channel word shares a coefficient and cannot cross a group.
    const int groups = hidden / kGroupWidth;
    const int pack   = blockIdx.x * blockDim.x + threadIdx.x;
    const int column = blockIdx.z * width + blockIdx.y;
    if (pack >= hidden / 4) return;
    const int index = column * (hidden / 4) + pack;
    const int g     = pack / (kGroupWidth / 4);
    const auto load = [](const __nv_bfloat16* p, int i) {
        return reinterpret_cast<const uint2*>(p)[i];
    };
    const auto at = [](const uint2& x, int j) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(&x)[j]);
    };
    const auto* fd = finish_delta + column * 2 * groups;
    const float a = f(fd[g]), b = f(fd[groups + g]);
    const auto z0 = load(z, index);
    const auto z1 = blockIdx.y > 0 ? load(z, index - hidden / 4) : uint2{};
    const auto b0 = load(base, pack + hidden / 2), b1 = load(base, pack + 3 * hidden / 4);
    const auto prior = load(residual, index);
    uint2 out;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float value = __fmul_rn(at(b0, j) + a, at(z0, j));
        if (blockIdx.y > 0) value = __fmaf_rn(at(b1, j) + b, at(z1, j), value);
        reinterpret_cast<__nv_bfloat16*>(&out)[j] = __float2bfloat16_rn(at(prior, j) + value);
    }
    reinterpret_cast<uint2*>(residual)[index] = out;
}

} // namespace

void generic_dynamic_grouped_conv_prepare_launch(const Tensor& n, const Tensor& d,
                                                 const Tensor& base_kernel, Tensor& prepared,
                                                 Tensor& finish_delta, int width, int columns,
                                                 cudaStream_t stream) {
    const int hidden         = n.ne[0];
    const std::int64_t total = static_cast<std::int64_t>(hidden) * columns;
    const int blocks         = static_cast<int>((total + 255) / 256);
    prepare_kernel<<<blocks, 256, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(n.data), static_cast<const __nv_bfloat16*>(d.data),
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<__nv_bfloat16*>(prepared.data), static_cast<__nv_bfloat16*>(finish_delta.data),
        width, columns, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void generic_linear_dynamic_grouped_conv_add_launch(const Tensor& z, const Tensor& base_kernel,
                                                    const Tensor& finish_delta, Tensor& residual,
                                                    int width, int columns, cudaStream_t stream) {
    const int hidden         = z.ne[0];
    const dim3 blocks((hidden + 511) / 512, width, columns / width);
    add_kernel<<<blocks, 128, 0, stream>>>(static_cast<const __nv_bfloat16*>(z.data),
                                           static_cast<const __nv_bfloat16*>(base_kernel.data),
                                           static_cast<const __nv_bfloat16*>(finish_delta.data),
                                           static_cast<__nv_bfloat16*>(residual.data), width,
                                           hidden);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
