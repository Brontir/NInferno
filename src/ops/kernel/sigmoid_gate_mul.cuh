#pragma once

// Implements: include/ninferno/ops/sigmoid_mul.h
// Match: contiguous BF16 inputs. Registered aligned/eight-element domains use
// one 16-byte pack per thread; BF16x2 and scalar routes preserve correctness for
// smaller alignments and odd tails. Sigmoid remains FP32 expf, not a fit.

#include "core/pdl.cuh"
#include "ops/common/bf16_vector.cuh"
#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

inline constexpr int kSigmoidGateMulPairsPerThread = 4;

__device__ __forceinline__ __nv_bfloat162 sigmoid_gate_mul_pair(__nv_bfloat162 gate,
                                                                __nv_bfloat162 x) {
    const float r0 = __low2float(x) * sigmoid(__low2float(gate));
    const float r1 = __high2float(x) * sigmoid(__high2float(gate));
    return __floats2bfloat162_rn(r0, r1);
}

__global__ void sigmoid_gate_mul_scalar_kernel(const __nv_bfloat16* gate, __nv_bfloat16* x,
                                               std::int64_t n) {
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * sigmoid(__bfloat162float(gate[i])));
    }
}

__launch_bounds__(256) __global__
    void sigmoid_gate_mul_bf16x8_kernel(const Bf16x8Pack* gate, Bf16x8Pack* x, std::int64_t packs) {
    // A programmatic dependent (the attention output projection at decode) may launch now: it
    // waits for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const Bf16x8Pack gv = load_vec<Bf16x8Pack>(gate + i);
        Bf16x8Pack xv       = load_vec<Bf16x8Pack>(x + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            xv.pair[pair] = sigmoid_gate_mul_pair(gv.pair[pair], xv.pair[pair]);
        }
        store_vec(x + i, xv);
    }
}

// A short grid fits all token columns along y. The CTA index supplies the
// column without dividing a 64-bit linear index in every lane.
__global__ void sigmoid_gate_mul_rows_short_kernel(const Bf16x8Pack* gate, std::int64_t gate_stride,
                                                   Bf16x8Pack* x, int row_packs) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= row_packs) { return; }
    const auto g = load_vec<Bf16x8Pack>(gate + blockIdx.y * gate_stride + row);
    auto* dst    = x + blockIdx.y * row_packs + row;
    auto v       = load_vec<Bf16x8Pack>(dst);
#pragma unroll
    for (int j = 0; j < 4; ++j) { v.pair[j] = sigmoid_gate_mul_pair(g.pair[j], v.pair[j]); }
    store_vec(dst, v);
}

// The gate's columns sit `gate_stride` packs apart (its rows a slice of a wider packed
// projection's output, [q; k; gate; v]); x is contiguous with `row_packs` packs per column.
__launch_bounds__(256) __global__
    void sigmoid_gate_mul_rows_bf16x8_kernel(const Bf16x8Pack* gate, std::int64_t gate_stride,
                                             Bf16x8Pack* x, std::int64_t row_packs,
                                             std::int64_t packs) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < packs; i += stride) {
        const std::int64_t column = i / row_packs;
        const Bf16x8Pack gv =
            load_vec<Bf16x8Pack>(gate + column * gate_stride + (i - column * row_packs));
        Bf16x8Pack xv = load_vec<Bf16x8Pack>(x + i);
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            xv.pair[pair] = sigmoid_gate_mul_pair(gv.pair[pair], xv.pair[pair]);
        }
        store_vec(x + i, xv);
    }
}

__launch_bounds__(256) __global__
    void sigmoid_gate_mul_bf16x2_kernel(const __nv_bfloat16* gate, __nv_bfloat16* x,
                                        std::int64_t n) {
    const std::int64_t tid = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride =
        static_cast<std::int64_t>(gridDim.x) * blockDim.x * kSigmoidGateMulPairsPerThread;
    const std::int64_t n2 = n / 2;

    const auto* gate2 = reinterpret_cast<const __nv_bfloat162*>(gate);
    auto* x2          = reinterpret_cast<__nv_bfloat162*>(x);
    for (std::int64_t j = tid * kSigmoidGateMulPairsPerThread; j < n2; j += stride) {
        const __nv_bfloat162 g0 = gate2[j];
        const __nv_bfloat162 x0 = x2[j];
        if (j + 3 < n2) {
            const __nv_bfloat162 g1  = gate2[j + 1];
            const __nv_bfloat162 x1  = x2[j + 1];
            const __nv_bfloat162 g2  = gate2[j + 2];
            const __nv_bfloat162 x2v = x2[j + 2];
            const __nv_bfloat162 g3  = gate2[j + 3];
            const __nv_bfloat162 x3  = x2[j + 3];
            x2[j]                    = sigmoid_gate_mul_pair(g0, x0);
            x2[j + 1]                = sigmoid_gate_mul_pair(g1, x1);
            x2[j + 2]                = sigmoid_gate_mul_pair(g2, x2v);
            x2[j + 3]                = sigmoid_gate_mul_pair(g3, x3);
        } else {
            x2[j] = sigmoid_gate_mul_pair(g0, x0);
            if (j + 1 < n2) { x2[j + 1] = sigmoid_gate_mul_pair(gate2[j + 1], x2[j + 1]); }
            if (j + 2 < n2) { x2[j + 2] = sigmoid_gate_mul_pair(gate2[j + 2], x2[j + 2]); }
        }
    }

    if (tid == 0 && (n & 1) != 0) {
        const std::int64_t i = n - 1;
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) * sigmoid(__bfloat162float(gate[i])));
    }
}

} // namespace ninferno::ops
