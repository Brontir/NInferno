#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninferno::ops {

enum class EmbeddingCodec { Q6, Q8, Fp8, Bf16 };

struct alignas(8) EmbeddingQuartet {
    __nv_bfloat162 lo, hi;
};

template <EmbeddingCodec Codec>
__device__ __forceinline__ EmbeddingQuartet decode_embedding_quartet(int id, int k, int stride,
                                                                     const std::uint8_t* codes,
                                                                     const std::uint8_t* high,
                                                                     const std::uint8_t* scales) {
    static_assert(Codec != EmbeddingCodec::Bf16);
    const auto offset = static_cast<std::int64_t>(id) * stride + k;
    if constexpr (Codec == EmbeddingCodec::Fp8) {
        const auto scale    = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[id]);
        const unsigned word = reinterpret_cast<const unsigned*>(codes)[offset / 4];
        __nv_fp8x2_e4m3 a, b;
        a.__x           = static_cast<std::uint16_t>(word);
        b.__x           = static_cast<std::uint16_t>(word >> 16);
        const float2 lo = static_cast<float2>(a), hi = static_cast<float2>(b);
        return {__floats2bfloat162_rn(lo.x * scale, lo.y * scale),
                __floats2bfloat162_rn(hi.x * scale, hi.y * scale)};
    } else {
        constexpr bool six = Codec == EmbeddingCodec::Q6;
        const auto group   = offset / (six ? 64 : 32);
        const auto bits =
            static_cast<std::uint16_t>(scales[2 * group] | (scales[2 * group + 1] << 8));
        const float scale = __half2float(__ushort_as_half(bits));
        int q[4];
        if constexpr (six) {
            const unsigned lo = reinterpret_cast<const std::uint16_t*>(codes)[offset / 4];
            const unsigned hi = high[offset / 4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const unsigned v = ((lo >> (4 * j)) & 15u) | (((hi >> (2 * j)) & 3u) << 4);
                q[j]             = static_cast<int>(v ^ 32u) - 32;
            }
        } else {
            const char4 v = reinterpret_cast<const char4*>(codes)[offset / 4];
            q[0]          = v.x;
            q[1]          = v.y;
            q[2]          = v.z;
            q[3]          = v.w;
        }
        return {__floats2bfloat162_rn(float(q[0]) * scale, float(q[1]) * scale),
                __floats2bfloat162_rn(float(q[2]) * scale, float(q[3]) * scale)};
    }
}

} // namespace ninferno::ops
