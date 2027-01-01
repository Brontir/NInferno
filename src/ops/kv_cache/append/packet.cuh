#pragma once

#include "ops/common/math.cuh"
#include "ops/common/memory.cuh"
#include "ops/kv_cache/hadamard_d256.cuh"

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

// One lane reads eight adjacent BF16 elements. The public append operation
// accepts a contiguous view starting at any element.
template <bool Aligned = false>
__device__ __forceinline__ void load_cache_packet(const __nv_bfloat16* source, int lane,
                                                  float (&values)[8]) {
    if (Aligned || (reinterpret_cast<std::uintptr_t>(source) & 15u) == 0) {
        const uint4 data        = load_vec<uint4>(source + 8 * lane);
        const unsigned words[4] = {data.x, data.y, data.z, data.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const auto pair   = bf16x2_bits_to_float2(words[j]);
            values[j * 2]     = pair.x;
            values[j * 2 + 1] = pair.y;
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) values[i] = __bfloat162float(source[8 * lane + i]);
    }
}

// Contiguous lanes each own the eight inputs of a local H8. Their five
// cross-lane butterflies are exactly the remaining axes of the same H256.
template <bool Aligned = false>
__device__ __forceinline__ void load_rotated_packet(const __nv_bfloat16* source, int lane,
                                                    float (&values)[8]) {
    load_cache_packet<Aligned>(source, lane, values);
#pragma unroll
    for (int span = 1; span < 8; span <<= 1) {
#pragma unroll
        for (int base = 0; base < 8; base += 2 * span) {
#pragma unroll
            for (int j = 0; j < span; ++j) {
                const float lo = values[base + j], hi = values[base + j + span];
                values[base + j]        = __fadd_rn(lo, hi);
                values[base + j + span] = __fsub_rn(lo, hi);
            }
        }
    }
    hadamard_d32_columns_inplace(values, lane);
#pragma unroll
    for (auto& v : values) v = __fmul_rn(v, 0x1p-4f);
}

} // namespace ninferno::ops
