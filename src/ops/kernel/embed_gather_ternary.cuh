#pragma once

#include "ops/generic/generic_gemm.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops::detail {

// One warp expands an entire ternary superblock. Each successive
// digit occupies a contiguous plane, independent of the other lanes.
template <bool Tq1>
__global__ void embed_gather_ternary(const std::int32_t* ids, generic::GemmArgs a,
                                     __nv_bfloat16* out) {
    constexpr int width = 256;
    const int block     = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (block >= a.k / width) return;
    const auto t     = static_cast<std::int64_t>(blockIdx.y);
    const auto g     = static_cast<std::int64_t>(ids[t]) * a.groups_per_row + block;
    const int lane   = threadIdx.x % 32;
    const auto* src  = a.codes + g * (Tq1 ? 52 : 64);
    auto* dst        = out + t * a.k + block * width;
    const float d    = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[g]);
    const auto write = [&](int i, int digit) {
        dst[i] = __float2bfloat16_rn(__fmul_rn(static_cast<float>(digit - 1), d));
    };
    if constexpr (Tq1) {
        // TQ1 stores 32 and 16 bytes with five base-three digits,
        // followed by four bytes with four digits.
        const auto plane = [&]<int Stride, int Digits>(int start, int offset) {
            if (lane < Stride) {
                unsigned byte = src[offset + lane];
#pragma unroll
                for (int j = 0; j < Digits; j++) {
                    byte *= 3u;
                    write(start + j * Stride + lane, static_cast<int>(byte >> 8));
                    byte &= 255u;
                }
            }
        };
        plane.template operator()<32, 5>(0, 0);
        plane.template operator()<16, 5>(160, 32);
        plane.template operator()<4, 4>(240, 48);
    } else {
#pragma unroll
        for (int half = 0; half < 2; half++) {
            const unsigned byte = src[half * 32 + lane];
#pragma unroll
            for (int j = 0; j < 4; j++) write(half * 128 + 32 * j + lane, (byte >> (2 * j)) & 3u);
        }
    }
}

} // namespace ninferno::ops::detail
