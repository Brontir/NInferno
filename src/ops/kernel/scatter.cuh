#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

// The layer features may have a pitch at either end of the copy.
// Parallelize 16-byte packets within a column and across columns.
inline constexpr std::int32_t kPacketThreads = 128;

inline constexpr bool split_row_copy(int vectors, int columns) {
    return vectors >= kPacketThreads + 32 && columns <= 32 &&
           static_cast<std::int64_t>(vectors) * columns <= 65536;
}

__global__ void column_packets(const uint4* src, uint4* dst, std::int64_t src_stride,
                               std::int64_t dst_stride, int vectors) {
    const auto c = static_cast<int>(blockIdx.y * blockDim.x + threadIdx.x);
    if (c >= vectors) return;
    dst[blockIdx.x * dst_stride + c] = src[blockIdx.x * src_stride + c];
}

// The vectors of a column that a CTA of copy_bf16_rows_kernel copies.
inline constexpr std::int32_t kCopyRowsTile = 1024;

__global__ void copy_bf16_rows_kernel(const uint4* src, uint4* dst, std::int64_t src_stride,
                                      std::int64_t dst_stride, std::int32_t vectors_per_column) {
    const auto first = static_cast<std::int32_t>(blockIdx.y) * kCopyRowsTile;
    const std::int32_t end =
        first + kCopyRowsTile < vectors_per_column ? first + kCopyRowsTile : vectors_per_column;
    src += blockIdx.x * src_stride;
    dst += blockIdx.x * dst_stride;
    for (std::int32_t vector = first + static_cast<std::int32_t>(threadIdx.x); vector < end;
         vector += static_cast<std::int32_t>(blockDim.x)) {
        dst[vector] = src[vector];
    }
}

__global__ void scatter_bf16x8_kernel(const uint4* src, const std::int32_t* indices, uint4* dst,
                                      std::int32_t vectors_per_column) {
    const std::int32_t src_col  = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t dst_col  = indices[src_col];
    const std::int64_t src_base = static_cast<std::int64_t>(src_col) * vectors_per_column;
    const std::int64_t dst_base = static_cast<std::int64_t>(dst_col) * vectors_per_column;
    for (std::int32_t vector = static_cast<std::int32_t>(threadIdx.x); vector < vectors_per_column;
         vector += static_cast<std::int32_t>(blockDim.x)) {
        dst[dst_base + vector] = src[src_base + vector];
    }
}

__global__ void scatter_bf16x2_kernel(const __nv_bfloat162* src, const std::int32_t* indices,
                                      __nv_bfloat162* dst, std::int32_t pairs) {
    const std::int32_t src_col = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t dst_col = indices[src_col];

    const std::int64_t src_base = static_cast<std::int64_t>(src_col) * pairs;
    const std::int64_t dst_base = static_cast<std::int64_t>(dst_col) * pairs;
    for (std::int32_t pair = static_cast<std::int32_t>(threadIdx.x); pair < pairs;
         pair += static_cast<std::int32_t>(blockDim.x)) {
        dst[dst_base + pair] = src[src_base + pair];
    }
}

__global__ void scatter_scalar_kernel(const __nv_bfloat16* src, const std::int32_t* indices,
                                      __nv_bfloat16* dst, std::int32_t d) {
    const std::int32_t src_col = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t dst_col = indices[src_col];

    const std::int64_t src_base = static_cast<std::int64_t>(src_col) * d;
    const std::int64_t dst_base = static_cast<std::int64_t>(dst_col) * d;
    for (std::int32_t row = static_cast<std::int32_t>(threadIdx.x); row < d;
         row += static_cast<std::int32_t>(blockDim.x)) {
        dst[dst_base + row] = src[src_base + row];
    }
}

inline constexpr int kScatterBatchThreads = 128;

// A 2 KiB feature tile exposes parallelism even when the block has few columns.
__launch_bounds__(kScatterBatchThreads) __global__
    void scatter_bf16_batch_kernel(const uint4* __restrict__ source,
                                   const std::int32_t* __restrict__ lanes,
                                   const std::int32_t* __restrict__ valid_columns,
                                   uint4* __restrict__ destination, std::int32_t vectors_per_column,
                                   std::int32_t width, std::int64_t destination_column_stride,
                                   std::int64_t destination_lane_stride) {
    const std::int32_t column = static_cast<std::int32_t>(blockIdx.x);
    const std::int32_t batch  = static_cast<std::int32_t>(blockIdx.y);
    if (column >= valid_columns[batch]) return;
    const std::int64_t source_base =
        (static_cast<std::int64_t>(batch) * width + column) * vectors_per_column;
    const std::int64_t destination_base =
        static_cast<std::int64_t>(lanes[batch]) * destination_lane_stride +
        static_cast<std::int64_t>(column) * destination_column_stride;
    // Keep the tile loop CTA-uniform; only the store has a per-thread tail.
    for (std::int64_t base = static_cast<std::int64_t>(blockIdx.z) * kScatterBatchThreads;
         base < vectors_per_column;
         base += static_cast<std::int64_t>(gridDim.z) * kScatterBatchThreads) {
#pragma unroll
        for (int offset = threadIdx.x; offset < kScatterBatchThreads;
             offset += kScatterBatchThreads) {
            const std::int64_t vector = base + offset;
            if (vector < vectors_per_column)
                destination[destination_base + vector] = source[source_base + vector];
        }
    }
}

// Destination [key head, group] reads [group, key head]. Use the launch
// coordinates to avoid dividing the flattened tensor offset by runtime strides.
__global__ void regroup_head_tiles(const uint4* src, uint4* dst, int per, int groups) {
    const int j = blockIdx.z * blockDim.y + threadIdx.y;
    if (j >= per) return;
    const int g     = blockIdx.y;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * per * groups;
    dst[(base + j * groups + g) * blockDim.x + threadIdx.x] =
        src[(base + g * per + j) * blockDim.x + threadIdx.x];
}

template <bool Copy = false>
__global__ void scatter_vector_tiles(const uint4* src, const std::int32_t* indices, uint4* dst,
                                     int vectors, uint4* frame = nullptr) {
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (j >= vectors) return;
    const auto t = static_cast<std::int64_t>(blockIdx.x);
    const auto value = src[t * vectors + j];
    if constexpr (Copy) frame[t * vectors + j] = value;
    dst[static_cast<std::int64_t>(indices[t]) * vectors + j] = value;
}

} // namespace ninferno::ops
