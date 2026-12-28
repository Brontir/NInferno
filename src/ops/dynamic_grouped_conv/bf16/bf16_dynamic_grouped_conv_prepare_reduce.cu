#include "ops/dynamic_grouped_conv/bf16/bf16_dynamic_grouped_conv_prepare_kernels.h"
#include "core/device.h"
#include <cuda_bf16.h>

namespace ninferno::ops::detail {
namespace {
// A tile covers four adjacent groups. Its coefficient reads cover
// four consecutive FP32 values. Every normalized pair is staged
// before any in-place writes, including the previous position's taps.
constexpr int kTile = 4;

template <int Capacity, int Splits>
__global__ void
dynamic_grouped_conv_prepare_reduce_kernel(const __nv_bfloat16* base, const float* partial,
                                           __nv_bfloat16* prepared, __nv_bfloat16* finish,
                                           int width, int batch_size) {
    __shared__ float taps[2][Capacity][kTile];
    __shared__ __nv_bfloat162 normalized[Capacity][kTile * 8];
    const int tid    = threadIdx.x;
    const int group0 = blockIdx.x * kTile;
    const int col0   = blockIdx.y * width;
    const int tokens = width * batch_size;
    const int pos = tid / (8 * kTile), channel = tid % (8 * kTile);
    const int h   = group0 * 8 + channel;
    const int idx = (col0 + pos) * 2560 + h;
    if (pos < width) normalized[pos][channel] = reinterpret_cast<__nv_bfloat162*>(prepared)[idx];
    const int c = tid / (Capacity * kTile), p = tid / kTile % Capacity, g = tid % kTile;
    if (c < 4 && p < width) {
        float sum = 0;
#pragma unroll
        for (int s = 0; s < Splits; ++s)
            sum += partial[((s * tokens + col0 + p) * 4 + c) * 320 + group0 + g];
        if (c < 2)
            taps[c][p][g] = sum;
        else
            finish[((col0 + p) * 2 + c - 2) * 320 + group0 + g] = __float2bfloat16_rn(sum);
    }
    __syncthreads();
    if (pos >= width) return;
    const auto pair = [&](int i) {
        return __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(base)[i]);
    };
    const auto a = __bfloat1622float2(normalized[pos][channel]);
    const auto b = pair(h);
    const auto w = taps[0][pos][channel / 8];
    float x = (b.x + w) * a.x, y = (b.y + w) * a.y;
    if (pos > 0) {
        const auto prev = __bfloat1622float2(normalized[pos - 1][channel]);
        const auto z    = pair(h + 2560);
        const auto v    = taps[1][pos][channel / 8];
        x               = fmaf(z.x + v, prev.x, x);
        y               = fmaf(z.y + v, prev.y, y);
    }
    reinterpret_cast<__nv_bfloat162*>(prepared)[idx] = __floats2bfloat162_rn(x, y);
}

template <int Capacity>
void launch(DynamicConvPrepareRoute route, const Tensor& base, const float* partial,
            Tensor& prepared, Tensor& finish, cudaStream_t stream) {
    const dim3 grid(320 / kTile, prepared.ne[2]);
    const auto kernel = route.split_k == 4
                            ? dynamic_grouped_conv_prepare_reduce_kernel<Capacity, 4>
                            : dynamic_grouped_conv_prepare_reduce_kernel<Capacity, 8>;
    kernel<<<grid, Capacity * kTile * 8, 0, stream>>>(
        static_cast<const __nv_bfloat16*>(base.data), partial,
        static_cast<__nv_bfloat16*>(prepared.data), static_cast<__nv_bfloat16*>(finish.data),
        prepared.ne[1], prepared.ne[2]);
    CUDA_CHECK(cudaGetLastError());
}
} // namespace

void bf16_dynamic_grouped_conv_prepare_reduce_launch(DynamicConvPrepareRoute route,
                                                     const Tensor& base, const float* partial,
                                                     Tensor& prepared, Tensor& finish,
                                                     cudaStream_t stream) {
    // Capacity determines the CTA layout; width determines every public tensor address.
    if (prepared.ne[1] <= 8)
        launch<8>(route, base, partial, prepared, finish, stream);
    else
        launch<16>(route, base, partial, prepared, finish, stream);
}
} // namespace ninferno::ops::detail
