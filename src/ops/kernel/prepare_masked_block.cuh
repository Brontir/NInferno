#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninferno::ops {

__global__ void prepare_masked_block_kernel(const std::int32_t* anchors,
                                            const std::int32_t* lengths,
                                            const std::int32_t* valid_columns, std::int32_t mask_id,
                                            std::int32_t* ids, std::int32_t* positions,
                                            std::int32_t block_size) {
    const int i = static_cast<int>(threadIdx.x);
    const int b = static_cast<int>(blockIdx.x);
    if (i >= block_size) return;
    const int offset  = i + block_size * b;
    const int valid   = valid_columns[b];
    ids[offset]       = i == 0 ? anchors[b] : mask_id;
    positions[offset] = lengths[b] + min(i, valid - 1);
}

// A feature tile is independent of every other tile. Only the first tile
// writes the ID and position consumed by the rest of the draft round.
struct MaskedBlockRows {
    const std::int32_t* anchors;
    const std::int32_t* lengths;
    std::int32_t* valid;
    std::int32_t* ids;
    std::int32_t* positions;
    int mask;
    int width;

    template <bool Full>
    __device__ __forceinline__ void emit(int b, int column, int id) const {
        const int offset  = b * width + column;
        ids[offset]       = id;
        if constexpr (Full) {
            // Column zero has one writer. No other lane reads this output.
            if (column == 0) valid[b] = width;
            positions[offset] = lengths[b] + column;
        } else {
            positions[offset] = lengths[b] + min(column, valid[b] - 1);
        }
    }
};

template <bool Full>
__global__ void prepare_masked_dense_kernel(MaskedBlockRows rows, const uint4* table, uint4* out,
                                            int vectors) {
    const int batch = blockIdx.z, column = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const int id             = column == 0 ? rows.anchors[batch] : rows.mask;
    const std::int64_t token = batch * rows.width + column;
    out[token * vectors + j] = table[static_cast<std::int64_t>(id) * vectors + j];
    if (j == 0) rows.emit<Full>(batch, column, id);
}

enum class MaskedCodec { Q6, Q8, Fp8 };

struct alignas(8) MaskedQuartet {
    __nv_bfloat162 lo, hi;
};

template <MaskedCodec Codec>
__device__ __forceinline__ MaskedQuartet masked_decode(int id, int k, int stride,
                                                       const std::uint8_t* codes,
                                                       const std::uint8_t* high,
                                                       const std::uint8_t* scales) {
    const auto offset = static_cast<std::int64_t>(id) * stride + k;
    if constexpr (Codec == MaskedCodec::Fp8) {
        const auto scale    = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(scales)[id]);
        const unsigned word = reinterpret_cast<const unsigned*>(codes)[offset / 4];
        __nv_fp8x2_e4m3 a, b;
        a.__x           = static_cast<std::uint16_t>(word);
        b.__x           = static_cast<std::uint16_t>(word >> 16);
        const float2 lo = static_cast<float2>(a), hi = static_cast<float2>(b);
        return {__floats2bfloat162_rn(lo.x * scale, lo.y * scale),
                __floats2bfloat162_rn(hi.x * scale, hi.y * scale)};
    } else {
        constexpr bool six = Codec == MaskedCodec::Q6;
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

// Group zero reads the request's anchor. Each subsequent group decodes
// one mask quartet and writes it into up to four adjacent proposal columns.
inline constexpr int kMasksPerGroup = 4;

template <MaskedCodec Codec, bool Full>
__global__ void prepare_masked_quant_kernel(MaskedBlockRows rows, const std::uint8_t* codes,
                                            const std::uint8_t* high, const std::uint8_t* scales,
                                            MaskedQuartet* out, int dim, int stride) {
    const int batch = blockIdx.z, group = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim / 4) return;
    const int id      = group == 0 ? rows.anchors[batch] : rows.mask;
    const auto values = masked_decode<Codec>(id, j * 4, stride, codes, high, scales);
    const int start   = group == 0 ? 0 : 1 + (group - 1) * kMasksPerGroup;
    const int count   = group == 0 ? 1 : min(kMasksPerGroup, rows.width - start);
    for (int i = 0; i < count; ++i) {
        const std::int64_t token   = batch * rows.width + start + i;
        out[token * (dim / 4) + j] = values;
    }
    if (blockIdx.x == 0 && threadIdx.x < count) rows.emit<Full>(batch, start + threadIdx.x, id);
}

} // namespace ninferno::ops
