#include "ops/inkling2/control_down.h"

#include "core/device.h"
#include "ops/generic/generic_gemm.cuh"

namespace ninferno::ops::detail::generic {

// A band of eight rows doubles the grouped grid from 12 to 24 CTAs.
// With 4608 columns each warp issues exactly 18 or 9 full steps.
// Keep the original m16n8 fragments and ordered reduction. The dead
// half of each band needs neither a weight load nor shared partials.
constexpr int kControlPairWidth = 4608;

template <int WK, bool Band = false>
__global__ __launch_bounds__(WK * 32) void down_triple(const __grid_constant__ ControlDown p) {
    constexpr int Rows   = Band ? 8 : 16;
    constexpr int Values = Rows / 4;
    const int j = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int group = lane / 4, quad = lane % 4, row = blockIdx.x * Rows + group;
    const auto* x               = static_cast<const __nv_bfloat16*>(p.input[j]);
    const __nv_bfloat16* col[1] = {group < p.tokens ? x + group * (Band ? kControlPairWidth : p.k)
                                                    : nullptr};
    GemmArgs a{};
    a.k                   = Band ? kControlPairWidth : p.k;
    a.codes               = p.weight[j];
    float sum[1][1][1][4] = {};
    if constexpr (Band) {
        static_assert(kControlPairWidth % (32 * WK) == 0);
#pragma unroll
        for (int i = 0; i < kControlPairWidth / (32 * WK); ++i) {
            const int k = 32 * (warp + i * WK);
            Bf16Decoder::Run runs[1][1][2];
            runs[0][0][0] = Bf16Decoder::load(a, row, k + quad * 8);
            runs[0][0][1] = Bf16Decoder::zero();
            mma_step<Bf16Decoder, 1, 2, 1, 1>(sum, runs, col, k, quad, kControlPairWidth);
        }
    } else {
#pragma unroll 2
        for (int k = 32 * warp; k < p.k; k += 32 * WK) {
            Bf16Decoder::Run runs[1][1][2];
            runs[0][0][0] = Bf16Decoder::load(a, row, k + quad * 8);
            runs[0][0][1] = Bf16Decoder::load(a, row + 8, k + quad * 8);
            mma_step<Bf16Decoder, 1, 2, 1, 1>(sum, runs, col, k, quad, p.k);
        }
    }
    __shared__ float part[WK - 1][Values][32];
    if (warp != 0) {
#pragma unroll
        for (int i = 0; i < Values; ++i) part[warp - 1][i][lane] = sum[0][0][0][i];
    }
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int w = 0; w < WK - 1; ++w) {
#pragma unroll
        for (int i = 0; i < Values; ++i) sum[0][0][0][i] += part[w][i][lane];
    }
    auto* out = static_cast<__nv_bfloat16*>(p.output[j]);
#pragma unroll
    for (int i = 0; i < Values; ++i) {
        const int t = 2 * quad + (i & 1);
        if (t < p.tokens)
            out[t * p.rows + row + (i >= 2 ? 8 : 0)] = __float2bfloat16(sum[0][0][0][i]);
    }
}

void launch_control_down(const ControlDown& p, int warps, cudaStream_t stream) {
    if (p.k == kControlPairWidth && p.rows == 64) {
        const dim3 grid(p.rows / 8, 1, 3);
        if (warps == 8)
            down_triple<8, true><<<grid, 256, 0, stream>>>(p);
        else
            down_triple<16, true><<<grid, 512, 0, stream>>>(p);
    } else {
        const dim3 grid(p.rows / 16, 1, 3);
        if (warps == 8)
            down_triple<8><<<grid, 256, 0, stream>>>(p);
        else
            down_triple<16><<<grid, 512, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

// A 64-wide BF16 controller has exactly two K steps. Keep the two
// fragments and both partials in the same warp. The selected schedule
// still determines whether step two continues the first accumulator or
// starts from zero. A four-warp split has two empty positive-zero terms.
template <int WK>
__device__ __forceinline__ void expand_mma(GemmArgs& a, const __nv_bfloat16* const (&col)[1], int r,
                                           int quad, float (&sum)[1][1][1][4],
                                           float (&tail)[1][1][1][4]) {
    Bf16Decoder::Run runs[2][1][1][2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        runs[i][0][0][0] = Bf16Decoder::load(a, r, 32 * i + quad * 8);
        runs[i][0][0][1] = Bf16Decoder::load(a, r + 8, 32 * i + quad * 8);
    }
    mma_step<Bf16Decoder, 1, 2, 1, 1>(sum, runs[0], col, 0, quad, 64);
    if constexpr (WK == 1) {
        mma_step<Bf16Decoder, 1, 2, 1, 1>(sum, runs[1], col, 32, quad, 64);
    } else {
        mma_step<Bf16Decoder, 1, 2, 1, 1>(tail, runs[1], col, 32, quad, 64);
    }
}

template <int WK>
__device__ __forceinline__ void expand_fragment(const unsigned char* weights,
                                                const __nv_bfloat16* const (&col)[1], int r,
                                                int quad, float (&values)[4]) {
    GemmArgs a{};
    a.codes               = weights;
    a.k                   = 64;
    float sum[1][1][1][4] = {}, tail[1][1][1][4] = {};
    expand_mma<WK>(a, col, r, quad, sum, tail);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f = sum[0][0][0][i];
        if constexpr (WK > 1) f = __fadd_rn(f, tail[0][0][0][i]);
        if constexpr (WK == 4) f = __fadd_rn(__fadd_rn(f, 0.0F), 0.0F);
        values[i] = f;
    }
}

template <int WK>
__global__ __launch_bounds__(128) void expand_six(const __grid_constant__ ControlExpand p) {
    const int plane = blockIdx.z, j = plane / 2;
    const int lane = threadIdx.x & 31, group = lane / 4, quad = lane % 4;
    const int row               = blockIdx.x * 64 + (threadIdx.x / 32) * 16 + group;
    const auto* x               = static_cast<const __nv_bfloat16*>(p.input[j]);
    const __nv_bfloat16* col[1] = {group < p.tokens ? x + group * 64 : nullptr};
    const int r                 = row + (plane & 1) * p.rows;
    GemmArgs a{};
    a.codes               = p.weight[j];
    a.k                   = 64;
    float sum[1][1][1][4] = {}, tail[1][1][1][4] = {};
    expand_mma<WK>(a, col, r, quad, sum, tail);
    auto* out = static_cast<__nv_bfloat16*>(p.output[plane]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f = sum[0][0][0][i];
        if constexpr (WK > 1) f = __fadd_rn(f, tail[0][0][0][i]);
        if constexpr (WK == 4) f = __fadd_rn(__fadd_rn(f, 0.0F), 0.0F);
        const int t = 2 * quad + (i & 1);
        if (t < p.tokens) out[t * p.rows + row + 8 * (i / 2)] = __float2bfloat16(f);
    }
}

void launch_control_expand(const ControlExpand& p, int warps, cudaStream_t stream) {
    const dim3 grid(p.rows / 64, 1, 6);
    if (warps == 1) {
        expand_six<1><<<grid, 128, 0, stream>>>(p);
    } else if (warps == 2) {
        expand_six<2><<<grid, 128, 0, stream>>>(p);
    } else {
        expand_six<4><<<grid, 128, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

// A single FFN controller needs the rounded gain and forget only to
// update its current state. Consume both fragments before leaving the warp.
template <int WK>
__global__ __launch_bounds__(128) void update_ffn(const __grid_constant__ ControlUpdate p) {
    const int lane = threadIdx.x & 31, group = lane / 4, quad = lane % 4;
    const int row               = blockIdx.x * 64 + (threadIdx.x / 32) * 16 + group;
    const auto* x               = static_cast<const __nv_bfloat16*>(p.input);
    const __nv_bfloat16* col[1] = {group < p.tokens ? x + group * 64 : nullptr};
    float gain[4], forget[4];
    expand_fragment<WK>(p.weight, col, row, quad, gain);
    expand_fragment<WK>(p.weight, col, row + p.rows, quad, forget);
    const auto* cur = static_cast<const __nv_bfloat16*>(p.current);
    const auto* msg = static_cast<const __nv_bfloat16*>(p.message);
    auto* out       = static_cast<__nv_bfloat16*>(p.output);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * quad + (i & 1);
        if (t < p.tokens) {
            const int at  = t * p.rows + row + 8 * (i / 2);
            const float g = __bfloat162float(__float2bfloat16(gain[i]));
            const float f = __bfloat162float(__float2bfloat16(forget[i]));
            const float c = __bfloat162float(cur[at]), m = __bfloat162float(msg[at]);
            out[at] = __float2bfloat16(c - tanhf(f) * c + tanhf(g) * m);
        }
    }
}

void launch_control_update(const ControlUpdate& p, int warps, cudaStream_t stream) {
    const dim3 grid(p.rows / 64);
    if (warps == 1) {
        update_ffn<1><<<grid, 128, 0, stream>>>(p);
    } else if (warps == 2) {
        update_ffn<2><<<grid, 128, 0, stream>>>(p);
    } else {
        update_ffn<4><<<grid, 128, 0, stream>>>(p);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::generic
