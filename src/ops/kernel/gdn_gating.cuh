#pragma once

// ninferno::ops - gdn_gating kernel: elementwise GDN gate prep over [48,T].
// Transcendentals use fp32 CUDA math functions, not polynomial approximations.

#include "ops/common/math.cuh"

#include <cuda_bf16.h>

#include <cmath>
#include <cstdint>

namespace ninferno::ops {

__global__ void gdn_gating_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                  const float* A_log, const float* dt_bias, float* g, float* beta,
                                  std::int64_t n) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const int h    = static_cast<int>(i % 48);
        const float av = __bfloat162float(a[i]);
        const float bv = __bfloat162float(b[i]);
        const float sp = softplus(av + dt_bias[h]);
        g[i]           = -expf(A_log[h]) * sp;
        beta[i]        = sigmoid(bv);
    }
}

// A composed projection writes [a; b] for each token. Keep whole token
// groups in the CTA so a head is the x-coordinate, including at the tail.
__global__ void gdn_interleaved_kernel(const __nv_bfloat16* __restrict__ ab,
                                       const float* __restrict__ A_log,
                                       const float* __restrict__ dt_bias, float* __restrict__ g,
                                       float* __restrict__ beta, int tokens) {
    const int h = threadIdx.x, heads = blockDim.x;
    const auto t = static_cast<std::int64_t>(blockIdx.x) * blockDim.y + threadIdx.y;
    if (t >= tokens) return;
    const auto out = t * heads + h;
    const float av = __bfloat162float(ab[t * 2 * heads + h]);
    const float bv = __bfloat162float(ab[t * 2 * heads + heads + h]);
    g[out]         = -expf(A_log[h]) * softplus(av + dt_bias[h]);
    beta[out]      = sigmoid(bv);
}

} // namespace ninferno::ops
