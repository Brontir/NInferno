#pragma once
#include "core/device.h"
#include "ops/common/warp.cuh"
#include "ops/linear/common/epilogue.cuh"

namespace ninferno::ops::detail {

// Split each row into two contiguous halves, just like the staged W2
// schedule. Each warp visits its phases and accumulates its FMAs in
// order. Only the right half's final sums need to cross warps.
template <int K, int T, class Decode, class Operands>
__global__ __launch_bounds__(128) void two_warp_projection_kernel(Operands a, LinearBf16Output y) {
    static_assert(K % 512 == 0);
    static_assert(T > 0 && T < 4);
    constexpr int phases    = K / 512;
    const int lane          = threadIdx.x & 31;
    const int local         = threadIdx.x >> 6;
    const int part          = (threadIdx.x >> 5) & 1;
    const int row           = blockIdx.x * 2 + local;
    const int first         = part * phases * 32 + lane;
    const std::int64_t code = std::int64_t(row) * (a.padded_k / 8) + first;
    float acc[T]            = {};
#pragma unroll
    for (int i = 0; i < phases; ++i) {
        float q[8];
        Decode::load(a, code + i * 32, q);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto v     = load_vec<uint4>(a.x + std::int64_t(t) * K + (first + i * 32) * 8);
            const float2 x[] = {bf16x2_bits_to_float2(v.x), bf16x2_bits_to_float2(v.y),
                                bf16x2_bits_to_float2(v.z), bf16x2_bits_to_float2(v.w)};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[t] = fmaf(q[j * 2], x[j].x, acc[t]);
                acc[t] = fmaf(q[j * 2 + 1], x[j].y, acc[t]);
            }
        }
    }
    __shared__ float right[2][T];
#pragma unroll
    for (int t = 0; t < T; ++t) {
        acc[t] = warp_reduce_sum(acc[t]);
        if (lane == 0 && part == 1) right[local][t] = acc[t];
    }
    __syncthreads();
    if (lane == 0 && part == 0) {
#pragma unroll
        for (int t = 0; t < T; ++t) y.store(row, t, acc[t] + right[local][t]);
    }
}

template <int K, int First, class Decode, class Operands>
bool try_two_warp_projection(const Operands& a, LinearBf16Output y, cudaStream_t stream) {
    static_assert(First == 1 || First == 2);
    if (a.k != K || a.rows % 2 != 0 || a.tokens < First || a.tokens >= 4) return false;
    auto run = [&]<int T>() {
        two_warp_projection_kernel<K, T, Decode><<<a.rows / 2, 128, 0, stream>>>(a, y);
        CUDA_CHECK(cudaGetLastError());
    };
    if constexpr (First == 1) {
        if (a.tokens == 1) {
            run.template operator()<1>();
            return true;
        }
    }
    if (a.tokens == 2)
        run.template operator()<2>();
    else
        run.template operator()<3>();
    return true;
}
} // namespace ninferno::ops::detail
