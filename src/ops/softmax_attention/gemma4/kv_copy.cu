// Implements: include/ninferno/ops/gemma4_attention.h (gemma4_kv_copy)
// Grid (blocks of rows, KV heads, k and v). A thread copies 16 bytes.
#include "ops/softmax_attention/gemma4/launch.h"

#include "core/device.h" // CUDA_CHECK

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kCopyBlock = 256;

struct CopySide {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    Gemma4KvAddress address;
};

struct CopyArgs {
    CopySide from, to;
    const std::int32_t* positions;
    std::int32_t tokens;
    std::int32_t rows; // the newest first
    std::int32_t row_bytes;
    std::int32_t heads;
};

template <bool Paged>
__global__
__launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const __grid_constant__ CopyArgs args) {
    // All supported row widths are powers of two in 16-byte chunks.
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4));
    const int shift  = __ffs(chunks) - 1;
    const int head = blockIdx.y, plane = blockIdx.z;
    const int row = static_cast<int>(blockIdx.x) * (kCopyBlock >> shift) + (threadIdx.x >> shift);
    if (row >= args.rows) return;
    const int chunk  = threadIdx.x & (chunks - 1);
    const int newest = args.positions[args.tokens - 1];
    // Where the row lies, in rows from the start of a plane.
    // The source is always slot storage (gemma4_kv_copy).
    const auto slot = [&](const Gemma4KvAddress& at) {
        const int binding = gemma4_kv_binding(at, 0);
        return (static_cast<std::int64_t>(binding) * args.heads + head) * at.capacity +
               (newest - row) % at.capacity;
    };
    const auto from = slot(args.from.address);
    const auto& at  = args.to.address;
    const auto to =
        Paged ? static_cast<std::int64_t>(head) * at.capacity +
                    gemma4_kv_page_slot(gemma4_kv_table(at, gemma4_kv_binding(at, 0)), newest - row)
              : slot(at);
    reinterpret_cast<uint4*>(args.to.planes[plane])[to * chunks + chunk] =
        reinterpret_cast<const uint4*>(args.from.planes[plane])[from * chunks + chunk];
    if (chunk == 0 && args.from.scales[plane]) {
        args.to.scales[plane][to] = args.from.scales[plane][from];
    }
}

CopySide copy_side(const Gemma4KvMove& side) {
    const Gemma4KvLayer& cache = *side.cache;
    const bool codes           = side.binding.fp8;
    return {{static_cast<char*>(cache.k.data), static_cast<char*>(cache.v.data)},
            {codes ? static_cast<float*>(cache.k_scale.data) : nullptr,
             codes ? static_cast<float*>(cache.v_scale.data) : nullptr},
            side.binding.address};
}

} // namespace

void gemma4_kv_copy_launch(const Gemma4KvMove& from, const Gemma4KvMove& to,
                           const Tensor& positions, std::int32_t rows, cudaStream_t stream) {
    const std::int32_t head_dim = from.cache->k.ne[0];
    CopyArgs args{};
    args.from      = copy_side(from);
    args.to        = copy_side(to);
    args.positions = static_cast<const std::int32_t*>(positions.data);
    args.tokens    = positions.ne[0];
    args.rows      = rows;
    args.row_bytes = from.binding.fp8 ? head_dim : 2 * head_dim;
    args.heads     = from.kv_heads;
    // A row is a power of two of words, at most 64 of them: a block's words are whole rows.
    const std::int32_t block_rows =
        kCopyBlock * static_cast<std::int32_t>(sizeof(uint4)) / args.row_bytes;
    const dim3 grid(1 + (rows - 1) / block_rows, args.heads, 2);
    const auto kernel =
        args.to.address.tables ? gemma4_kv_copy_kernel<true> : gemma4_kv_copy_kernel<false>;
    kernel<<<grid, kCopyBlock, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
