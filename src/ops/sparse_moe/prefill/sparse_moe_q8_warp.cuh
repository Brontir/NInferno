#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/common/mma.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cstdint>

namespace ninferno::ops::detail {

// Compute two groups of 16 adjacent Q8 output rows for eight
// tokens. Each warp has private pipeline stages. The accumulator
// keeps the original K order and the BF16 weight boundary.
template <int K, int Step, int Warps, int Depth>
__device__ __forceinline__ void q8_warp_pair(const __nv_bfloat16* input, int tokens,
                                             const std::uint8_t* codes, const std::uint8_t* scales,
                                             int base, float (&a)[2][4]) {
    static_assert(K % 256 == 0 && Depth >= 2 && Depth <= 8);

    struct alignas(16) Block {
        std::uint8_t w[32][32];
        __nv_bfloat16 x[8][32];
    };

    __shared__ Block tiles[Warps][Depth];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int m = lane >> 2, p = lane & 3;
    const int start = blockIdx.y * 8, end = min(tokens, start + 8);
    constexpr int groups = K / 32;
    const int col        = start;
    auto load            = [&](int slot, int g) {
        auto& t = tiles[warp][slot];
#pragma unroll
        for (int q = 0; q < 2; q++) {
            const int r = base + q * Step + (lane >> 1);
            cp_async<16, Cache::cg>(&t.w[16 * q + (lane >> 1)][(lane & 1) * 16],
                                    codes + r * K + 32 * g + (lane & 1) * 16);
        }
        const int c = col + m < end ? col + m : col;
        cp_async<16, Cache::cg>(&t.x[m][p * 8], input + c * K + 32 * g + p * 8);
    };

#pragma unroll
    for (int i = 0; i < Depth - 1; i++) {
        load(i, i);
        cp_commit();
    }
    uint4 table{};
#pragma unroll 8
    for (int g = 0; g < groups; g++) {
        const int next = g + Depth - 1;
        if (next < groups) load(next % Depth, next);
        cp_commit();
        // One row per lane. Quad shuffles share the scales for
        // both halves of the output tiles without repeated half loads.
        if (!(g & 7)) {
            int row = base + (p / 2) * Step + (p & 1) * 8 + m;
            table   = load_vec<uint4>(scales + 2 * (row * groups + g));
        }
        const unsigned z     = ((g & 6) == 0   ? table.x
                                : (g & 6) == 2 ? table.y
                                : (g & 6) == 4 ? table.z
                                               : table.w);
        const unsigned scale = z >> (16 * (g & 1));
        float mul[2][2];
#pragma unroll
        for (int q = 0; q < 2; q++)
            for (int h = 0; h < 2; h++) {
                const unsigned picked = __shfl_sync(0xffffffffu, scale, 4 * m + q * 2 + h);
                mul[q][h] = __half2float(__ushort_as_half(static_cast<unsigned short>(picked)));
            }
        cp_wait<Depth - 1>();
        __syncwarp();
        auto& t = tiles[warp][g % Depth];
#pragma unroll
        for (int z = 0; z < 2; z++) {
            const unsigned x0 = load_vec<unsigned>(&t.x[m][16 * z + p * 2]);
            const unsigned x1 = load_vec<unsigned>(&t.x[m][16 * z + p * 2 + 8]);
#pragma unroll
            for (int q = 0; q < 2; q++) {
                unsigned w[4];
#pragma unroll
                for (int i = 0; i < 4; i++) {
                    const int r = 16 * q + 8 * (i & 1) + m;
                    const auto pair =
                        load_vec<std::uint16_t>(&t.w[r][16 * z + 8 * (i / 2) + 2 * p]);
                    const float scale = mul[q][i & 1];
                    w[i]              = pack_bf16x2(float(static_cast<std::int8_t>(pair)) * scale,
                                                    float(static_cast<std::int8_t>(pair >> 8)) * scale);
                }
                mma_bf16(a[q][0], a[q][1], a[q][2], a[q][3], w[0], w[1], w[2], w[3], x0, x1);
            }
        }
        __syncwarp();
    }
}

} // namespace ninferno::ops::detail
