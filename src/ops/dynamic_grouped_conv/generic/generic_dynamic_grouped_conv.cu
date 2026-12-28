// The decomposed routes of the dynamic grouped convolution Ops for projection weights in any
// format Linear computes: RMSNorm and Linear produce BF16 intermediates (n, d or z), and these
// element-wise kernels apply the convolution exactly as the Op contracts state it.
#include "ops/dynamic_grouped_conv/generic/generic_dynamic_grouped_conv.h"

#include "ops/common/warp.cuh"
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
    const std::int64_t total = static_cast<std::int64_t>(hidden) * columns;
    const int blocks         = static_cast<int>((total + 255) / 256);
    add_kernel<<<blocks, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(z.data),
                                           static_cast<const __nv_bfloat16*>(base_kernel.data),
                                           static_cast<const __nv_bfloat16*>(finish_delta.data),
                                           static_cast<__nv_bfloat16*>(residual.data), width,
                                           columns, hidden);
    CUDA_CHECK(cudaGetLastError());
}

// Column zero supplies a tap for the first output but never produces
// an output itself. Original 512-lane pair order, preserving the
// rounded BF16 residual before the normalized tail.
template <int Rows>
__global__ __launch_bounds__(512) void conv_tail_kernel(
    const __nv_bfloat162* __restrict__ projected, const __nv_bfloat162* __restrict__ base,
    const __nv_bfloat16* __restrict__ delta, const __nv_bfloat162* __restrict__ residual,
    const __nv_bfloat162* __restrict__ weight, __nv_bfloat162* __restrict__ output, int width) {
    constexpr int pairs = Rows / 2, groups = Rows / 16, stripes = pairs / 512;
    const int column = blockIdx.y * width + blockIdx.x + 1;
    const int first  = column * pairs;
    const auto* fd   = delta + column * groups * 2;
    __nv_bfloat162 vals[stripes], gains[stripes];
    float total = 0.f;
#pragma unroll
    for (int i = 0; i < stripes; i++) {
        const int c   = threadIdx.x + i * 512;
        const auto a  = __bfloat1622float2(projected[first + c]);
        const auto b  = __bfloat1622float2(projected[first + c - pairs]);
        const auto p  = __bfloat1622float2(base[2 * pairs + c]);
        const auto q  = __bfloat1622float2(base[3 * pairs + c]);
        const auto r  = __bfloat1622float2(residual[first + c]);
        const float d = __bfloat162float(fd[c / 8]), e = __bfloat162float(fd[groups + c / 8]);
        gains[i]      = weight[c];
        const float x = __fmaf_rn(q.x + e, b.x, __fmul_rn(p.x + d, a.x));
        const float y = __fmaf_rn(q.y + e, b.y, __fmul_rn(p.y + d, a.y));
        vals[i]       = __floats2bfloat162_rn(r.x + x, r.y + y);
        const auto v  = __bfloat1622float2(vals[i]);
        total += v.x * v.x + v.y * v.y;
    }
    const int lane = threadIdx.x & 31;
    __shared__ float sums[16];
    total = warp_reduce_sum(total);
    if (lane == 0) sums[threadIdx.x / 32] = total;
    __syncthreads();
    float sum       = lane < 16 ? sums[lane] : 0.f;
    sum             = warp_reduce_sum<16>(sum);
    const float inv = rsqrtf(__shfl_sync(0xffffffff, sum, 0) * (1.0F / Rows) + 1.0e-6F);
    const int out   = (column - blockIdx.y - 1) * pairs;
#pragma unroll
    for (int i = 0; i < stripes; i++) {
        const auto v = __bfloat1622float2(vals[i]);
        const auto w = __bfloat1622float2(gains[i]);
        output[out + threadIdx.x + i * 512] =
            __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}

void dynamic_grouped_conv_tail_launch(const Tensor& z, const Tensor& base, const Tensor& delta,
                                      const Tensor& residual, const Tensor& weight, Tensor& output,
                                      cudaStream_t stream) {
    const int width = residual.ne[1];
    const dim3 grid(width - 1, residual.ne[2]);
    const auto kernel = residual.ne[0] == 2048 ? conv_tail_kernel<2048> : conv_tail_kernel<5120>;
    kernel<<<grid, 512, 0, stream>>>(static_cast<const __nv_bfloat162*>(z.data),
                                     static_cast<const __nv_bfloat162*>(base.data),
                                     static_cast<const __nv_bfloat16*>(delta.data),
                                     static_cast<const __nv_bfloat162*>(residual.data),
                                     static_cast<const __nv_bfloat162*>(weight.data),
                                     static_cast<__nv_bfloat162*>(output.data), width);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
