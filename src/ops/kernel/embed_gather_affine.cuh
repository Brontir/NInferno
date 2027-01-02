#pragma once

#include "ops/generic/generic_gemm.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops::detail {

// The two nibbles of a byte feed columns 32 apart.
// Decode both for each packed four-byte word.
template <bool Five>
__global__ void embed_gather_affine_planes(const std::int32_t* ids, generic::GemmArgs a,
                                           __nv_bfloat16* out) {
    constexpr int packet = 8;
    const int index      = blockIdx.x * blockDim.x + threadIdx.x;
    const int block      = index / (256 / packet);
    if (block >= a.k / 256) return;
    const auto token   = static_cast<std::int64_t>(blockIdx.y);
    const auto group   = static_cast<std::int64_t>(ids[token]) * a.groups_per_row + block;
    auto* dst          = out + token * a.k + block * 256;
    constexpr int step = packet / 2;
    const auto* src    = a.codes + group * (Five ? 176 : 144);
    const int pair     = index * packet % 256 / 64;
    const int base     = index * step % 32;
    const uint4 head   = *reinterpret_cast<const uint4*>(src);
    const float d      = generic::half_bits(head.x);
    const float m      = generic::half_bits(head.x >> 16);
#pragma unroll
    for (int offset = 0; offset < step; offset += 4) {
        const unsigned lo =
            *reinterpret_cast<const unsigned*>(src + (Five ? 48 : 16) + 32 * pair + base + offset);
        const unsigned hi =
            Five ? *reinterpret_cast<const unsigned*>(src + 16 + base + offset) : 0u;
#pragma unroll
        for (int r = 0; r < 2; r++) {
            const int sb = 2 * pair + r;
            float sc, minimum;
            generic::kq_scale_min(head, sb, sc, minimum);
            const auto value = [&](int i) {
                const unsigned low = (lo >> (8 * i + 4 * r)) & 15u;
                const unsigned q   = low | (((hi >> (8 * i + sb)) & 1u) << 4);
                return d * sc * static_cast<float>(q) - m * minimum;
            };
            const auto a0 = __floats2bfloat162_rn(value(0), value(1));
            const auto a1 = __floats2bfloat162_rn(value(2), value(3));
            *reinterpret_cast<uint2*>(dst + 32 * sb + base + offset) =
                make_uint2(load_vec<unsigned>(&a0), load_vec<unsigned>(&a1));
        }
    }
}

} // namespace ninferno::ops::detail
