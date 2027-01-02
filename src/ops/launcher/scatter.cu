#include "ops/launcher/scatter.h"

#include "ops/kernel/scatter.cuh"
#include "ops/common/arch_limits.h"
#include "ops/common/math.h"
#include "core/device.h"

#include <cstdint>
#include <algorithm>

namespace ninferno::ops::detail {

void scatter_launch(const Tensor& src, const Tensor& indices, Tensor& dst, cudaStream_t stream) {
    constexpr int block        = 256;
    constexpr int vector_block = 128;
    const int d                = src.ne[0];
    const int vision           = src.ne[1];
    const auto src_addr        = reinterpret_cast<std::uintptr_t>(src.data);
    const auto dst_addr        = reinterpret_cast<std::uintptr_t>(dst.data);
    if ((d % 8) == 0 && ((src_addr | dst_addr) & 0xfu) == 0) {
        // BD06: spread a few wide columns across SMs. A wide grid of
        // columns already saturates the memory path with one CTA per column.
        const int tiles = div_up(d / 8, vector_block);
        if (vision <= 128 && tiles > 1 && tiles <= kMaxGridYZ) {
            scatter_vector_tiles<><<<dim3(vision, tiles), vector_block, 0, stream>>>(
                static_cast<const uint4*>(src.data), static_cast<const std::int32_t*>(indices.data),
                static_cast<uint4*>(dst.data), d / 8);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        scatter_bf16x8_kernel<<<vision, vector_block, 0, stream>>>(
            static_cast<const uint4*>(src.data), static_cast<const std::int32_t*>(indices.data),
            static_cast<uint4*>(dst.data), d / 8);
    } else if ((d & 1) == 0 && ((src_addr | dst_addr) & 0x3u) == 0) {
        scatter_bf16x2_kernel<<<vision, block, 0, stream>>>(
            static_cast<const __nv_bfloat162*>(src.data),
            static_cast<const std::int32_t*>(indices.data), static_cast<__nv_bfloat162*>(dst.data),
            d / 2);
    } else {
        scatter_scalar_kernel<<<vision, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(src.data),
            static_cast<const std::int32_t*>(indices.data), static_cast<__nv_bfloat16*>(dst.data),
            d);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool scatter_copy_launch(const Tensor& src, const Tensor& indices, Tensor& dst, Tensor& frame,
                         cudaStream_t stream) {
    constexpr int threads = 128;
    const int d = src.ne[0], columns = src.ne[1];
    const auto pointers = reinterpret_cast<std::uintptr_t>(src.data) |
                          reinterpret_cast<std::uintptr_t>(dst.data) |
                          reinterpret_cast<std::uintptr_t>(frame.data);
    if (d % 8 || pointers % 16 || columns > 128) return false;
    const int tiles = div_up(d / 8, threads);
    if (tiles > kMaxGridYZ) return false;
    scatter_vector_tiles<true><<<dim3(columns, tiles), threads, 0, stream>>>(
        static_cast<const uint4*>(src.data), static_cast<const std::int32_t*>(indices.data),
        static_cast<uint4*>(dst.data), d / 8, static_cast<uint4*>(frame.data));
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void copy_bf16_rows_launch(const Tensor& source, const Tensor& destination, cudaStream_t stream) {
    const std::size_t row = static_cast<std::size_t>(source.ne[0]) * sizeof(__nv_bfloat16);
    const auto whole      = reinterpret_cast<std::uintptr_t>(source.data) |
                       reinterpret_cast<std::uintptr_t>(destination.data) | source.nb[1] |
                       destination.nb[1] | row;
    if (whole % sizeof(uint4) != 0) {
        CUDA_CHECK(cudaMemcpy2DAsync(destination.data, destination.nb[1], source.data, source.nb[1],
                                     row, static_cast<std::size_t>(source.ne[1]),
                                     cudaMemcpyDeviceToDevice, stream));
        return;
    }
    const auto vectors = static_cast<std::int32_t>(row / sizeof(uint4));
    const auto* src    = static_cast<const uint4*>(source.data);
    auto* dst          = static_cast<uint4*>(destination.data);
    const auto sp      = static_cast<std::int64_t>(source.nb[1] / sizeof(uint4));
    const auto dp      = static_cast<std::int64_t>(destination.nb[1] / sizeof(uint4));
    // A multi-packet lane serializes reads and writes in a short feature tap. Keep
    // wider CTA ownership for large transfers and one-tile columns.
    if (split_row_copy(vectors, source.ne[1])) {
        const dim3 grid(source.ne[1], div_up(vectors, kPacketThreads));
        column_packets<<<grid, kPacketThreads, 0, stream>>>(src, dst, sp, dp, vectors);
    } else {
        const dim3 grid(source.ne[1], div_up(vectors, kCopyRowsTile));
        copy_bf16_rows_kernel<<<grid, 128, 0, stream>>>(src, dst, sp, dp, vectors);
    }
    CUDA_CHECK(cudaGetLastError());
}

void scatter_bf16_batch_launch(const Tensor& source, const Tensor& lanes,
                               const Tensor& valid_columns, Tensor& destination,
                               cudaStream_t stream) {
    constexpr int block = kScatterBatchThreads;
    // Keep a grid-stride feature loop beyond CUDA's z-dimension limit.
    const int feature_tiles = std::min((source.ne[0] / 8 + block - 1) / block, kMaxGridYZ);
    const dim3 grid(source.ne[1], source.ne[2], feature_tiles);
    scatter_bf16_batch_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint4*>(source.data), static_cast<const std::int32_t*>(lanes.data),
        static_cast<const std::int32_t*>(valid_columns.data), static_cast<uint4*>(destination.data),
        source.ne[0] / 8, source.ne[1],
        destination.nb[1] / static_cast<std::int64_t>(sizeof(uint4)),
        destination.nb[2] / static_cast<std::int64_t>(sizeof(uint4)));
    CUDA_CHECK(cudaGetLastError());
}

namespace {

// Destination head hs = j * groups + g of token t is source head g * per + j; one thread moves
// eight BF16 values.
__global__ void regroup_bf16_heads_kernel(const uint4* __restrict__ source,
                                          uint4* __restrict__ destination, std::int64_t total,
                                          int chunks, int heads, int groups) {
    const std::int64_t i =
        static_cast<std::int64_t>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    if (i >= total) { return; }
    const std::int64_t row = i / chunks;
    const int c            = static_cast<int>(i - row * chunks);
    const std::int64_t t   = row / heads;
    const int hs           = static_cast<int>(row - t * heads);
    const int j            = hs / groups;
    const int g            = hs - j * groups;
    const int from         = g * (heads / groups) + j;
    destination[i]         = source[(t * heads + from) * chunks + c];
}

} // namespace

void regroup_bf16_heads_launch(const Tensor& source, std::int32_t groups, Tensor& destination,
                               cudaStream_t stream) {
    constexpr int block      = 256;
    const int chunks         = source.ne[0] / 8;
    const int heads          = source.ne[1];
    const std::int64_t total = static_cast<std::int64_t>(chunks) * heads * source.ne[2] * source.ne[3];
    // BD04: avoid the runtime divisions while the original flat grid
    // has at most 512 CTAs. Above that the copy is bandwidth limited.
    if (total <= 512 * block && chunks >= 8 && chunks <= block && groups <= kMaxGridYZ) {
        const int per  = heads / groups;
        const int rows = std::min(per, block / chunks);
        const dim3 grid(source.ne[2] * source.ne[3], groups, div_up(per, rows));
        regroup_head_tiles<<<grid, dim3(chunks, rows), 0, stream>>>(
            static_cast<const uint4*>(source.data), static_cast<uint4*>(destination.data), per,
            groups);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    regroup_bf16_heads_kernel<<<static_cast<unsigned>((total + block - 1) / block), block, 0,
                                stream>>>(static_cast<const uint4*>(source.data),
                                          static_cast<uint4*>(destination.data), total, chunks,
                                          heads, groups);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
