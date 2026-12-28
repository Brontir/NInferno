#pragma once

#include <cuda_bf16.h>

#include <cstdint>

namespace ninferno::ops {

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

// A verified anchor and its repeated padding are all initialized. Issue
// the packet read alongside the lane lookup. Only the store depends on
// the count. The launcher limits this form to one packet per lane.
__global__ void scatter_initialized_kernel(const uint4* __restrict__ source,
                                           const std::int32_t* __restrict__ lanes,
                                           const std::int32_t* __restrict__ valid_columns,
                                           uint4* __restrict__ destination, int vectors, int width,
                                           std::int64_t column_stride, std::int64_t lane_stride) {
    const int v = blockIdx.z * blockDim.x + threadIdx.x;
    if (v >= vectors) return;
    const int col        = blockIdx.x;
    const int batch      = blockIdx.y;
    const std::int64_t t = static_cast<std::int64_t>(batch) * width + col;
    const uint4 value    = source[t * vectors + v];
    const auto at        = lanes[batch] * lane_stride + col * column_stride + v;
    if (col < valid_columns[batch]) destination[at] = value;
}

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

} // namespace ninferno::ops
