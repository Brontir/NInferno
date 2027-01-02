#pragma once

#include "ops/generic/generic_gemm.cuh"

#include <cuda_bf16.h>
#include <cstdint>

namespace ninferno::ops::detail {


// One IQ1 grid word carries eight adjacent values and a single delta.
template <bool Small>
__global__ void embed_gather_iq1(const std::int32_t* ids, generic::GemmArgs a, __nv_bfloat16* out) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= a.k) return;
    const auto token       = static_cast<std::int64_t>(blockIdx.y);
    const int row          = ids[token];
    const std::int64_t blk = static_cast<std::int64_t>(row) * a.groups_per_row + (k >> 8);
    const int p            = k & 255;
    const int ib           = p >> 5;
    const int l            = (p & 31) >> 3;
    unsigned index         = a.codes[blk * 32 + 4 * ib + l];
    bool minus             = false;
    float dl               = 0.0F;
    if constexpr (Small) {
        const unsigned h = reinterpret_cast<const unsigned short*>(a.high + blk * 16)[ib];
        index |= ((h >> (3 * l)) & 7U) << 8;
        minus = (h & 0x8000U) != 0;
        dl = __fmul_rn(generic::half_bits(reinterpret_cast<const unsigned short*>(a.scales)[blk]),
                       static_cast<float>(2 * static_cast<int>((h >> 12) & 7U) + 1));
    } else {
        const unsigned n =
            (static_cast<unsigned>(a.high[blk * 16 + 2 * ib + (l >> 1)]) >> (4 * (l & 1))) & 0xfU;
        index |= (n & 7U) << 8;
        minus             = (n & 8U) != 0;
        const uint2 sw    = *reinterpret_cast<const uint2*>(a.scales + blk * 8);
        const unsigned sc = ((ib < 4 ? sw.x : sw.y) >> (16 * ((ib >> 1) & 1))) & 0xffffU;
        const unsigned ls = (sc >> (6 * (ib & 1) + 3 * (l >> 1))) & 7U;
        dl                = __fmul_rn(generic::half_bits(generic::GgmlIq1MDecoder::d_bits(sw)),
                                      static_cast<float>(2 * static_cast<int>(ls) + 1));
    }

    const unsigned word = generic::ggml_iq::kIq1sGrid[index];

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    } values;

#pragma unroll
    for (int q = 0; q < 2; q++) {
        unsigned lo, hi;
        generic::iq1_words<false>(word >> (16 * q), minus, lo, hi);
        const auto scale = [&](unsigned v) {
            return __floats2bfloat162_rn(__fmul_rn(dl, __uint_as_float(v << 16)),
                                         __fmul_rn(dl, __uint_as_float(v & 0xffff0000u)));
        };
        values.pairs[2 * q]     = scale(lo);
        values.pairs[2 * q + 1] = scale(hi);
    }
    *reinterpret_cast<Values*>(out + token * a.k + k) = values;
}

} // namespace ninferno::ops::detail
