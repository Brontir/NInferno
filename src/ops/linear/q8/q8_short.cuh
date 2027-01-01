#pragma once

#include "core/device.h"
#include "core/pdl.cuh"
#include "ops/generic/generic_gemm.cuh"

namespace ninferno::ops::detail::generic {

// Read the same planes as Q8Decoder. Split the whole word before
// interleaving the bytes, allowing both output pairs to use both masks.
// For a byte x the first BF16 value is 128 + (x & 127), the second is
// 128 or 256 according to the sign. Their difference is exact, even -128.
struct Q8ShortDecoder : Q8Decoder {
    __device__ static __forceinline__ void pair(const Run& r, int j, unsigned& lo, unsigned& hi) {
        if constexpr (kF16 || NINFERNO_FMA_MMA) {
            Q8Decoder::pair(r, j, lo, hi);
            return;
        }
        const unsigned x = j ? r.codes.y : r.codes.x;
        const auto half  = [&](unsigned selector) {
            const unsigned v = __byte_perm(x & 0x7f7f7f7fU, 0x43U, selector);
            const unsigned b = __byte_perm(x & 0x80808080U, 0x43U, selector);
            unsigned z;
            asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(z) : "r"(b), "r"(0xbf80bf80U), "r"(v));
            return z;
        };
        lo = half(0x4140U);
        hi = half(0x4342U);
    }
};

// All 16x8 tiles have complete rows and every group has 32 columns.
// A 16-warp split can end partway through its last set of K steps.
__global__ __launch_bounds__(512) void q8_short_store(const __grid_constant__ GemmArgs a) {
    constexpr int WK = 16;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int group = lane / 4, quad = lane % 4;
    const int row               = blockIdx.x * 16 + group;
    const auto* x               = static_cast<const __nv_bfloat16*>(a.x);
    const __nv_bfloat16* col[1] = {group < a.tokens ? x + group * a.k : nullptr};
    float sum[1][1][1][4]       = {};
    int first                   = warp;
#if NINFERNO_HAS_PDL
    // K >= 1024. Every warp has a full first step. Only weights are
    // available until the producer is done with its activations.
    Q8ShortDecoder::Run head[1][1][2];
    head[0][0][0] = Q8ShortDecoder::load(a, row, 32 * warp + quad * 8);
    head[0][0][1] = Q8ShortDecoder::load(a, row + 8, 32 * warp + quad * 8);
    pdl::wait_for_dependencies();
    if (threadIdx.x == 0) pdl::trigger_dependents();
    mma_step<Q8ShortDecoder, 1, 2, 1, 1>(sum, head, col, warp * 32, quad, a.k);
    first += WK;
#endif
#pragma unroll 2
    for (int step = first; step < a.groups_per_row; step += WK) {
        Q8ShortDecoder::Run runs[1][1][2];
        runs[0][0][0] = Q8ShortDecoder::load(a, row, 32 * step + quad * 8);
        runs[0][0][1] = Q8ShortDecoder::load(a, row + 8, 32 * step + quad * 8);
        mma_step<Q8ShortDecoder, 1, 2, 1, 1>(sum, runs, col, step * 32, quad, a.k);
    }
    // A lane transfers all four unrounded partials at once. Warp zero
    // starts from its own and keeps the selected increasing warp order.
    float* f = sum[0][0][0];
    __shared__ float4 part[WK - 1][32];
    if (warp != 0) part[warp - 1][lane] = make_float4(f[0], f[1], f[2], f[3]);
    __syncthreads();
    if (warp != 0) return;
#pragma unroll
    for (int j = 0; j < WK - 1; ++j) {
        const float4 v = part[j][lane];
        f[0] += v.x;
        f[1] += v.y;
        f[2] += v.z;
        f[3] += v.w;
    }
    auto* out = static_cast<__nv_bfloat16*>(a.out[0]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int t = 2 * quad + (i & 1);
        if (t < a.tokens) out[t * a.rows + row + 8 * (i / 2)] = __float2bfloat16(f[i]);
    }
}

inline void launch_q8_short(const GemmArgs& a, cudaStream_t stream) {
    if (pdl::supported()) {
        const pdl::LaunchConfig config{dim3(a.rows / 16), dim3(512), 0, stream};
        CUDA_CHECK(pdl::launch_dependent(config, q8_short_store, a));
    } else {
        q8_short_store<<<a.rows / 16, 512, 0, stream>>>(a);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail::generic
