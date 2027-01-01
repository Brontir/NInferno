#include "ops/inkling2/control_down.h"

#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"

namespace ninferno::ops::detail::generic {

// A 16 x 8 BF16 store tile with 32 K values per step, the same fragments
// and increasing warp reduction as generic RMMA with one M and N tile.
// All three controllers have complete steps and complete sets of rows.
template <int WK>
__global__ __launch_bounds__(WK * 32) void down_triple(const __grid_constant__ ControlDown p) {
    const int j = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = lane / 4, quad = lane % 4, row = blockIdx.x * 16 + group;
    const auto* x               = static_cast<const __nv_bfloat16*>(p.input[j]);
    const __nv_bfloat16* col[1] = {group < p.tokens ? x + group * p.k : nullptr};
    GemmArgs a{};
    a.k                   = p.k;
    a.codes               = p.weight[j];
    float sum[1][1][1][4] = {};
#pragma unroll 2
    for (int k = 32 * warp; k < p.k; k += 32 * WK) {
        Bf16Decoder::Run runs[1][1][2];
        runs[0][0][0] = Bf16Decoder::load(a, row, k + quad * 8);
        runs[0][0][1] = Bf16Decoder::load(a, row + 8, k + quad * 8);
        mma_step<Bf16Decoder, 1, 2, 1, 1>(sum, runs, col, k, quad, p.k);
    }
    __shared__ float part[WK - 1][4][32];
    if (warp != 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) part[warp - 1][i][lane] = sum[0][0][0][i];
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 0; w < WK - 1; ++w) {
#pragma unroll
        for (int i = 0; i < 4; ++i) sum[0][0][0][i] += part[w][i][lane];
    }
    auto* out = static_cast<__nv_bfloat16*>(p.output[j]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * quad + (i & 1);
        if (t < p.tokens)
            out[t * p.rows + row + (i >= 2 ? 8 : 0)] = __float2bfloat16(sum[0][0][0][i]);
    }
}

void launch_control_down(const ControlDown& p, int warps, cudaStream_t stream) {
    const dim3 grid(p.rows / 16, 1, 3);
    if (warps == 8)
        down_triple<8><<<grid, 256, 0, stream>>>(p);
    else
        down_triple<16><<<grid, 512, 0, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::generic
