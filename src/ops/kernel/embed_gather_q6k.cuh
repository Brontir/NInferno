#pragma once

#include "ops/generic/generic_gemm.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops::detail {

// Each byte in the high plane serves four low nibbles.
// A pair of adjacent offsets stays within one signed scale group.
__global__ void embed_gather_q6_planes(const std::int32_t* ids, generic::GemmArgs a,
                                       __nv_bfloat16* out) {
    constexpr int packet = 8;
    const int index      = blockIdx.x * blockDim.x + threadIdx.x;
    const int block      = index / (256 / packet);
    if (block >= a.k / 256) return;
    const auto token   = static_cast<std::int64_t>(blockIdx.y);
    const auto group   = static_cast<std::int64_t>(ids[token]) * a.groups_per_row + block;
    auto* dst          = out + token * a.k + block * 256;
    constexpr int step = packet / 4;
    const auto* src    = a.codes + group * 192;
    const int half     = (index * packet % 256) / 128;
    const int base     = index * step % 32;
    const float d    = generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[group]);
    const auto* high = a.high + group * 16 + half * 8;
    using Bytes      = unsigned short;
    const unsigned bits = *reinterpret_cast<const Bytes*>(src + 128 + half * 32 + base);
#pragma unroll
    for (int r = 0; r < 4; r++) {
        const unsigned lo = *reinterpret_cast<const Bytes*>(src + half * 64 + 32 * (r % 2) + base);
        const float scale =
            d * static_cast<float>(static_cast<signed char>(high[2 * r + base / 16]));
        const auto value = [&](int i) {
            const unsigned q = (lo >> (8 * i + 4 * (r / 2))) & 15u;
            const unsigned h = (bits >> (8 * i + 2 * r)) & 3u;
            return scale * static_cast<float>(static_cast<int>(q + 16 * h) - 32);
        };
#pragma unroll
        for (int k = 0; k < step; k += 2) {
            *reinterpret_cast<__nv_bfloat162*>(dst + half * 128 + 32 * r + base + k) =
                __floats2bfloat162_rn(value(k), value(k + 1));
        }
    }
}

} // namespace ninferno::ops::detail
