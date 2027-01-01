#pragma once

#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"

namespace ninferno::ops::detail::generic {

// A short sink has only a handful of query heads. With eight rows per
// block the second half of m16n8 is dead, including its shared partials.
// Keep the original K partition and fold the nonzero warps in order.
template <int WK>
__global__ __launch_bounds__(32 * WK) void sink_rows(const __nv_bfloat16* x, const void* weight,
                                                     __nv_bfloat16* out, int n, int k, int t) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, group = lane / 4, quad = lane % 4;
    const int row               = blockIdx.x * 8 + group;
    const __nv_bfloat16* col[1] = {group < t ? x + group * k : nullptr};
    GemmArgs a{};
    a.codes               = static_cast<const unsigned char*>(weight);
    a.k                   = k;
    float sum[1][1][1][4] = {};
#pragma unroll 2
    for (int step = warp; step < k / 32; step += WK) {
        Bf16Decoder::Run runs[1][1][2];
        runs[0][0][0] = Bf16Decoder::load(a, row, 32 * step + quad * 8);
        runs[0][0][1] = Bf16Decoder::zero();
        mma_step<Bf16Decoder, 1, 2, 1, 1>(sum, runs, col, step * 32, quad, k);
    }
    __shared__ float part[WK - 1][2][32];
    if (warp != 0) {
        part[warp - 1][0][lane] = sum[0][0][0][0];
        part[warp - 1][1][lane] = sum[0][0][0][1];
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < WK - 1; ++j) {
        sum[0][0][0][0] += part[j][0][lane];
        sum[0][0][0][1] += part[j][1][lane];
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int token = 2 * quad + i;
        if (token < t) out[token * n + row] = __float2bfloat16(sum[0][0][0][i]);
    }
}

inline void launch_sink(const void* input, const void* w, void* output, int n, int k, int t, int wk,
                        cudaStream_t stream) {
    const auto* x = static_cast<const __nv_bfloat16*>(input);
    auto* out     = static_cast<__nv_bfloat16*>(output);
    if (wk == 8) {
        sink_rows<8><<<n / 8, 256, 0, stream>>>(x, w, out, n, k, t);
    } else {
        sink_rows<16><<<n / 8, 512, 0, stream>>>(x, w, out, n, k, t);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::generic
