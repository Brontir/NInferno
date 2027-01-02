#pragma once

#include "ops/common/math.h"

// ninferno::ops - embedding kernels. Dense copies BF16 rows; quantized variants decode only the
// selected rows into contiguous BF16 output columns.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <cstdint>

namespace ninferno::ops {

inline constexpr std::int32_t kEmbedGatherQ6Group          = 64;
inline constexpr std::int32_t kEmbedGatherQ6NibbleBpr      = 32;
inline constexpr std::int32_t kEmbedGatherQ6HighBpr        = 16;
inline constexpr std::int32_t kEmbedGatherQ6GroupsPerBlock = 2;
inline constexpr std::int32_t kEmbedGatherQ8Group          = 32;
inline constexpr std::int32_t kEmbedGatherQ8D              = 2048;
inline constexpr std::int32_t kEmbedGatherQ8Groups         = kEmbedGatherQ8D / kEmbedGatherQ8Group;
inline constexpr std::int32_t kEmbedGatherFp8D             = 5120;

template <int BlocksPerToken, int Threads>
__launch_bounds__(Threads) __global__
    void embed_gather_fp8_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                 const __nv_bfloat16* scales, __nv_bfloat16* out) {
    static_assert(kEmbedGatherFp8D % BlocksPerToken == 0);
    constexpr int kValuesPerBlock = kEmbedGatherFp8D / BlocksPerToken;
    static_assert(kValuesPerBlock % 4 == 0);
    constexpr int kWordsPerBlock = kValuesPerBlock / 4;

    const int token   = static_cast<int>(blockIdx.x) / BlocksPerToken;
    const int split   = static_cast<int>(blockIdx.x) - token * BlocksPerToken;
    const int row     = ids[token];
    const float scale = __bfloat162float(scales[row]);

    const int split_offset = split * kValuesPerBlock;
    const auto* code_row   = codes + static_cast<std::int64_t>(row) * kEmbedGatherFp8D;
    auto* output_column    = out + static_cast<std::int64_t>(token) * kEmbedGatherFp8D;
    for (int word_index = static_cast<int>(threadIdx.x); word_index < kWordsPerBlock;
         word_index += Threads) {
        const int offset    = split_offset + word_index * 4;
        const unsigned word = *reinterpret_cast<const unsigned*>(code_row + offset);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            __nv_fp8x2_e4m3 values;
            values.__x           = static_cast<std::uint16_t>(word >> (pair * 16));
            const float2 decoded = static_cast<float2>(values);
            reinterpret_cast<__nv_bfloat162*>(output_column + offset + pair * 2)[0] =
                __floats2bfloat162_rn(decoded.x * scale, decoded.y * scale);
        }
    }
}

__device__ __forceinline__ int unpack_q6_code(const std::uint8_t* nibble, const std::uint8_t* high,
                                              int index) {
    const std::uint8_t low_byte   = nibble[index >> 1];
    const std::uint32_t low       = (index & 1) ? (low_byte >> 4) : (low_byte & 0x0fu);
    const int high_pos            = index * 2;
    const std::uint32_t high_bits = (high[high_pos >> 3] >> (high_pos & 7)) & 0x03u;
    const std::uint32_t u         = low | (high_bits << 4);
    return (u & 0x20u) ? static_cast<int>(u) - 64 : static_cast<int>(u);
}

__global__ void embed_gather_dense_kernel(const std::int32_t* ids, const __nv_bfloat16* table,
                                          __nv_bfloat16* out, std::int32_t d, std::int32_t T) {
    const std::int64_t n      = static_cast<std::int64_t>(d) * T;
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t t = static_cast<std::int32_t>(i / d);
        const std::int32_t k = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * d);
        out[i]               = table[static_cast<std::int64_t>(ids[t]) * d + k];
    }
}

__global__ void embed_gather_q6_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                       const std::uint8_t* high, const std::uint8_t* scales,
                                       __nv_bfloat16* out, std::int32_t d, std::int32_t T,
                                       std::int32_t padded_d) {
    const std::int32_t kg     = padded_d / kEmbedGatherQ6Group;
    const std::int64_t n      = static_cast<std::int64_t>(d) * T;
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;

    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t t    = static_cast<std::int32_t>(i / d);
        const std::int32_t k    = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * d);
        const std::int32_t row  = ids[t];
        const std::int32_t g    = k / kEmbedGatherQ6Group;
        const std::int32_t lane = k - g * kEmbedGatherQ6Group;
        const std::int64_t group_index = static_cast<std::int64_t>(row) * kg + g;
        const std::uint16_t scale_bits =
            static_cast<std::uint16_t>(scales[group_index * 2]) |
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(scales[group_index * 2 + 1])
                                       << 8);
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const int code    = unpack_q6_code(codes + group_index * kEmbedGatherQ6NibbleBpr,
                                           high + group_index * kEmbedGatherQ6HighBpr, lane);
        out[i]            = __float2bfloat16(static_cast<float>(code) * scale);
    }
}

__launch_bounds__(kEmbedGatherQ6Group* kEmbedGatherQ6GroupsPerBlock) __global__
    void embed_gather_q6_grouped_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                        const std::uint8_t* high, const std::uint8_t* scales,
                                        __nv_bfloat16* out, std::int32_t d, std::int32_t T) {
    const std::int32_t kg           = d / kEmbedGatherQ6Group;
    const std::int32_t group_blocks = div_up(kg, kEmbedGatherQ6GroupsPerBlock);
    const std::int32_t t            = static_cast<std::int32_t>(blockIdx.x) / group_blocks;
    const std::int32_t block_group  = static_cast<std::int32_t>(blockIdx.x) - t * group_blocks;
    const std::int32_t group_slot   = threadIdx.x / kEmbedGatherQ6Group;
    const std::int32_t lane         = threadIdx.x - group_slot * kEmbedGatherQ6Group;
    const std::int32_t g            = block_group * kEmbedGatherQ6GroupsPerBlock + group_slot;
    if (g >= kg) { return; }

    const std::int32_t row         = ids[t];
    const std::int64_t group_index = static_cast<std::int64_t>(row) * kg + g;

    int scale_bits = 0;
    if ((lane & 31) == 0) {
        scale_bits = static_cast<int>(scales[group_index * 2]) |
                     (static_cast<int>(scales[group_index * 2 + 1]) << 8);
    }
    scale_bits        = __shfl_sync(0xffffffffu, scale_bits, 0);
    const float scale = __half2float(__ushort_as_half(static_cast<std::uint16_t>(scale_bits)));
    const int code    = unpack_q6_code(codes + group_index * kEmbedGatherQ6NibbleBpr,
                                       high + group_index * kEmbedGatherQ6HighBpr, lane);
    const std::int64_t out_idx = static_cast<std::int64_t>(t) * d +
                                 static_cast<std::int64_t>(g) * kEmbedGatherQ6Group + lane;
    out[out_idx] = __float2bfloat16(static_cast<float>(code) * scale);
}

__global__ void embed_gather_q8_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                       const std::uint8_t* scales, __nv_bfloat16* out,
                                       std::int32_t d, std::int32_t T, std::int32_t padded_d) {
    const std::int32_t kg     = padded_d / kEmbedGatherQ8Group;
    const std::int64_t n      = static_cast<std::int64_t>(d) * T;
    const std::int64_t start  = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    const std::int64_t stride = static_cast<std::int64_t>(gridDim.x) * blockDim.x;
    for (std::int64_t i = start; i < n; i += stride) {
        const std::int32_t t    = static_cast<std::int32_t>(i / d);
        const std::int32_t k    = static_cast<std::int32_t>(i - static_cast<std::int64_t>(t) * d);
        const std::int32_t row  = ids[t];
        const std::int32_t g           = k / kEmbedGatherQ8Group;
        const std::int32_t lane        = k - g * kEmbedGatherQ8Group;
        const std::int64_t group_index = static_cast<std::int64_t>(row) * kg + g;
        const std::uint16_t scale_bits =
            static_cast<std::uint16_t>(scales[group_index * 2]) |
            static_cast<std::uint16_t>(static_cast<std::uint16_t>(scales[group_index * 2 + 1])
                                       << 8);
        const float scale = __half2float(__ushort_as_half(scale_bits));
        const auto code = static_cast<std::int8_t>(codes[group_index * kEmbedGatherQ8Group + lane]);
        out[i]          = __float2bfloat16(static_cast<float>(code) * scale);
    }
}

template <int Blocks, int Threads, bool PairStore>
__launch_bounds__(Threads) __global__
    void embed_gather_q8_packed_5120_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                            const std::uint8_t* scales, __nv_bfloat16* out) {
    constexpr int D = 5120, Values = D / Blocks, Words = Values / 4;
    static_assert(D % Blocks == 0 && Values % 32 == 0);
    const int token      = static_cast<int>(blockIdx.x) / Blocks;
    const int split      = static_cast<int>(blockIdx.x) % Blocks;
    const int row        = ids[token];
    const auto* code_row = codes + static_cast<std::int64_t>(row) * D;
    auto* output         = out + static_cast<std::int64_t>(token) * D;
#pragma unroll
    for (int item = threadIdx.x; item < Words; item += Threads) {
        const int d      = split * Values + item * 4;
        const auto group = static_cast<std::int64_t>(row) * (D / 32) + d / 32;
        const auto sb    = static_cast<std::uint16_t>(scales[group * 2]) |
                        (static_cast<std::uint16_t>(scales[group * 2 + 1]) << 8);
        const float scale = __half2float(__ushort_as_half(sb));
        const auto word   = *reinterpret_cast<const std::uint32_t*>(code_row + d);
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const auto q0    = static_cast<std::int8_t>((word >> (pair * 16)) & 255u);
            const auto q1    = static_cast<std::int8_t>((word >> (pair * 16 + 8)) & 255u);
            const auto value = __floats2bfloat162_rn(static_cast<float>(q0) * scale,
                                                     static_cast<float>(q1) * scale);
            if constexpr (PairStore)
                reinterpret_cast<__nv_bfloat162*>(output + d)[pair] = value;
            else {
                output[d + pair * 2]     = value.x;
                output[d + pair * 2 + 1] = value.y;
            }
        }
    }
}

__launch_bounds__(32) __global__
    void embed_gather_q8_grouped_2048_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                             const std::uint8_t* scales, __nv_bfloat16* out) {
    const std::int32_t t   = static_cast<std::int32_t>(blockIdx.x) / kEmbedGatherQ8Groups;
    const std::int32_t g   = static_cast<std::int32_t>(blockIdx.x) - t * kEmbedGatherQ8Groups;
    const std::int32_t row = ids[t];
    const std::int64_t group_index = static_cast<std::int64_t>(row) * kEmbedGatherQ8Groups + g;

    int scale_bits = 0;
    if (threadIdx.x == 0) {
        scale_bits = static_cast<int>(scales[group_index * 2]) |
                     (static_cast<int>(scales[group_index * 2 + 1]) << 8);
    }
    scale_bits        = __shfl_sync(0xffffffffu, scale_bits, 0);
    const float scale = __half2float(__ushort_as_half(static_cast<std::uint16_t>(scale_bits)));
    const auto code   = static_cast<std::int8_t>(
        codes[group_index * kEmbedGatherQ8Group + static_cast<std::int32_t>(threadIdx.x)]);
    const std::int64_t out_idx = static_cast<std::int64_t>(t) * kEmbedGatherQ8D +
                                 static_cast<std::int64_t>(g) * kEmbedGatherQ8Group + threadIdx.x;
    out[out_idx] = __float2bfloat16(static_cast<float>(code) * scale);
}

__launch_bounds__(256) __global__
    void embed_gather_q8_row_2048_kernel(const std::int32_t* ids, const std::uint8_t* codes,
                                         const std::uint8_t* scales, __nv_bfloat16* out) {
    const int tid = static_cast<int>(threadIdx.x);
    const int t   = static_cast<int>(blockIdx.x);
    const int row = ids[t];

    constexpr int kValuesPerThread = kEmbedGatherQ8D / 256;
    static_assert(kValuesPerThread == 8);
    const int k = tid * kValuesPerThread;
    const std::int64_t group_index =
        static_cast<std::int64_t>(row) * kEmbedGatherQ8Groups + k / kEmbedGatherQ8Group;
    const std::uint16_t scale_bits =
        static_cast<std::uint16_t>(scales[group_index * 2]) |
        static_cast<std::uint16_t>(static_cast<std::uint16_t>(scales[group_index * 2 + 1]) << 8);
    const float scale    = __half2float(__ushort_as_half(scale_bits));
    const auto* code_row = codes + static_cast<std::int64_t>(row) * kEmbedGatherQ8D;
    const uint2 packed   = *reinterpret_cast<const uint2*>(code_row + k);
    auto* out_pairs =
        reinterpret_cast<__nv_bfloat162*>(out + static_cast<std::int64_t>(t) * kEmbedGatherQ8D + k);
#pragma unroll
    for (int word_index = 0; word_index < 2; ++word_index) {
        const std::uint32_t word = word_index == 0 ? packed.x : packed.y;
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            const int shift = pair * 16;
            const auto q0   = static_cast<std::int8_t>((word >> shift) & 0xffu);
            const auto q1   = static_cast<std::int8_t>((word >> (shift + 8)) & 0xffu);
            out_pairs[word_index * 2 + pair] = __floats2bfloat162_rn(
                static_cast<float>(q0) * scale, static_cast<float>(q1) * scale);
        }
    }
}

__global__ void embed_gather_dense_vectors(const std::int32_t* ids, const uint4* table, uint4* out,
                                           int vectors) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= vectors) return;
    const auto t             = static_cast<std::int64_t>(blockIdx.y);
    out[t * vectors + index] = table[static_cast<std::int64_t>(ids[t]) * vectors + index];
}

// Two adjacent high bytes and one low word share an FP16 group scale.
__global__ void embed_gather_q6_octets(const std::int32_t* ids, const std::uint8_t* codes,
                                       const std::uint8_t* high, const std::uint8_t* scales,
                                       __nv_bfloat16* out, int width, int stride) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= width) return;
    const auto offset = static_cast<std::int64_t>(ids[blockIdx.y]) * stride + k;
    const auto group  = offset / 64;
    const auto bits = static_cast<std::uint16_t>(scales[2 * group] | (scales[2 * group + 1] << 8));
    const float scale = __half2float(__ushort_as_half(bits));
    const unsigned lo = reinterpret_cast<const unsigned*>(codes)[offset / 8];
    const unsigned hi = reinterpret_cast<const std::uint16_t*>(high)[offset / 8];

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values values;
    // One byte for each pair of high fields.
    unsigned h          = (hi | (hi << 8)) & 0x00ff00ffu;
    h                   = (h | (h << 4)) & 0x0f0f0f0fu;
    const unsigned even = ((lo & 0x0f0f0f0fu) | ((h << 4) & 0x30303030u)) ^ 0x20202020u;
    const unsigned odd  = (((lo >> 4) & 0x0f0f0f0fu) | ((h << 2) & 0x30303030u)) ^ 0x20202020u;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        // Half at 1024 has a unit ulp. Both signed codes are exact
        // after removing the 1024+32 offset. Keep the scale in FP32.
        const unsigned u  = __byte_perm(even, odd, 0x0400u + 257u * p);
        const auto v      = __halves2half2(__ushort_as_half(0x6400u | (u & 63u)),
                                           __ushort_as_half(0x6400u | ((u >> 16) & 63u)));
        const float2 pair = __half22float2(__hsub2(v, __float2half2_rn(1056.f)));
        values.pairs[p]   = __floats2bfloat162_rn(pair.x * scale, pair.y * scale);
    }
    auto* dest                       = out + static_cast<std::int64_t>(blockIdx.y) * width + k;
    *reinterpret_cast<Values*>(dest) = values;
}

// A signed eight-code packet stays inside one 32-value group.
__global__ void embed_gather_q8_octets(const std::int32_t* ids, const std::uint8_t* codes,
                                       const std::uint8_t* scales, __nv_bfloat16* out, int width,
                                       int stride) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (k >= width) return;
    const auto offset = static_cast<std::int64_t>(ids[blockIdx.y]) * stride + k;
    const auto group  = offset / 32;
    const auto bits = static_cast<std::uint16_t>(scales[2 * group] | (scales[2 * group + 1] << 8));
    const float scale = __half2float(__ushort_as_half(bits));

    struct alignas(16) Values {
        __nv_bfloat162 pairs[4];
    };

    Values values;
    const auto w = reinterpret_cast<const uint2*>(codes)[offset / 8];
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        // Toggle the sign bit before adding the half exponent. At
        // 1024 the interval between consecutive half values is one.
        const unsigned u = (p < 2 ? w.x : w.y) ^ 0x80808080u;
        const auto pair  = __byte_perm(u, 0x64646464u, 0x4140u + 514u * (p & 1));
        const auto v =
            __halves2half2(__ushort_as_half(pair & 0xffffu), __ushort_as_half(pair >> 16));
        const auto f    = __half22float2(__hsub2(v, __float2half2_rn(1152.f)));
        values.pairs[p] = __floats2bfloat162_rn(f.x * scale, f.y * scale);
    }
    auto* dest                       = out + static_cast<std::int64_t>(blockIdx.y) * width + k;
    *reinterpret_cast<Values*>(dest) = values;
}

// Ordered groups of four never straddle a scale. Q6 stores their
// two high bits in the same byte, Q8 stores four signed bytes inline.
template <bool Six>
__global__ void embed_gather_quartets(const std::int32_t* ids, const std::uint8_t* codes,
                                      const std::uint8_t* high, const std::uint8_t* scales,
                                      __nv_bfloat16* out, int width, int stride) {
    const int k = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (k >= width) return;
    const auto offset = static_cast<std::int64_t>(ids[blockIdx.y]) * stride + k;
    const auto group  = offset / (Six ? 64 : 32);
    const auto bits = static_cast<std::uint16_t>(scales[2 * group] | (scales[2 * group + 1] << 8));
    const float scale = __half2float(__ushort_as_half(bits));
    int q[4];
    if constexpr (Six) {
        const unsigned lo = reinterpret_cast<const std::uint16_t*>(codes)[offset / 4];
        const unsigned hi = high[offset / 4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
            const unsigned v = ((lo >> (4 * i)) & 15u) | (((hi >> (2 * i)) & 3u) << 4);
            q[i]             = static_cast<int>(v ^ 32u) - 32;
        }
    } else {
        const char4 v = reinterpret_cast<const char4*>(codes)[offset / 4];
        q[0]          = v.x;
        q[1]          = v.y;
        q[2]          = v.z;
        q[3]          = v.w;
    }
    const auto low   = __floats2bfloat162_rn(float(q[0]) * scale, float(q[1]) * scale);
    const auto upper = __floats2bfloat162_rn(float(q[2]) * scale, float(q[3]) * scale);
    auto* dest       = out + static_cast<std::int64_t>(blockIdx.y) * width + k;

    struct alignas(8) Pair {
        __nv_bfloat162 lo, hi;
    };

    *reinterpret_cast<Pair*>(dest) = Pair{low, upper};
}

} // namespace ninferno::ops
