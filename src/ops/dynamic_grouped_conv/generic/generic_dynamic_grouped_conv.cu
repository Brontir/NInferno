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
__global__ void prepare_kernel(const __nv_bfloat16* __restrict__ n,
                               const __nv_bfloat16* __restrict__ d,
                               const __nv_bfloat16* __restrict__ base,
                               __nv_bfloat16* __restrict__ prepared,
                               __nv_bfloat16* __restrict__ finish_delta, int width, int hidden) {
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
    const auto* dc = d + column * 4 * groups;
    const float a = f(dc[g]), b = f(dc[groups + g]);
    const auto n0 = load(n, index);
    const auto n1 = blockIdx.y > 0 ? load(n, index - hidden / 4) : uint2{};
    const auto b0 = load(base, pack), b1 = load(base, pack + hidden / 4);
    uint2 out;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float value = __fmul_rn(at(b0, j) + a, at(n0, j));
        if (blockIdx.y > 0) value = __fmaf_rn(at(b1, j) + b, at(n1, j), value);
        reinterpret_cast<__nv_bfloat16*>(&out)[j] = __float2bfloat16_rn(value);
    }
    reinterpret_cast<uint2*>(prepared)[index] = out;
    if (pack < groups / 2) {
        reinterpret_cast<uint2*>(finish_delta)[column * (groups / 2) + pack] =
            load(dc, groups / 2 + pack);
    }
}

__global__ void add_kernel(const __nv_bfloat16* __restrict__ z,
                           const __nv_bfloat16* __restrict__ base,
                           const __nv_bfloat16* __restrict__ finish_delta,
                           __nv_bfloat16* __restrict__ residual, int width, int columns,
                           int hidden) {
    const int groups         = hidden / kGroupWidth;
    const std::int64_t total = static_cast<std::int64_t>(hidden) * columns;
    const std::int64_t index = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (index >= total) return;
    const int h      = static_cast<int>(index % hidden);
    const int column = static_cast<int>(index / hidden);
    const int i      = column % width;
    const int g      = h / kGroupWidth;
    const auto* fd   = finish_delta + static_cast<std::int64_t>(column) * (2 * groups);
    float value      = (f(base[2 * hidden + h]) + f(fd[g])) * f(z[index]);
    if (i > 0) value += (f(base[3 * hidden + h]) + f(fd[groups + g])) * f(z[index - hidden]);
    residual[index] = __float2bfloat16_rn(f(residual[index]) + value);
}

} // namespace

void generic_dynamic_grouped_conv_prepare_launch(const Tensor& n, const Tensor& d,
                                                 const Tensor& base_kernel, Tensor& prepared,
                                                 Tensor& finish_delta, int width, int columns,
                                                 cudaStream_t stream) {
    const int hidden         = n.ne[0];
    const dim3 blocks((hidden + 511) / 512, width, columns / width);
    prepare_kernel<<<blocks, 128, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(n.data), static_cast<const __nv_bfloat16*>(d.data),
        static_cast<const __nv_bfloat16*>(base_kernel.data),
        static_cast<__nv_bfloat16*>(prepared.data), static_cast<__nv_bfloat16*>(finish_delta.data),
        width, hidden);
    CUDA_CHECK(cudaGetLastError());
}

void generic_linear_dynamic_grouped_conv_add_launch(const Tensor& z, const Tensor& base_kernel,
                                                    const Tensor& finish_delta, Tensor& residual,
                                                    int width, int columns, cudaStream_t stream) {
    const int hidden         = z.ne[0];
    const std::int64_t total = static_cast<std::int64_t>(hidden) * columns;
    const int blocks         = static_cast<int>((total + 255) / 256);
    add_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(z.data),
                                           static_cast<const __nv_bfloat16*>(base_kernel.data),
                                           static_cast<const __nv_bfloat16*>(finish_delta.data),
                                           static_cast<__nv_bfloat16*>(residual.data), width,
                                           columns, hidden);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
