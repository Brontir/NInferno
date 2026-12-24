// Implements: include/ninferno/ops/gemma4_attention.h (gemma4_kv_copy)
// Grid (blocks of rows, KV heads, k and v). A thread copies kCopyWords words in one round trip.
#include "ops/softmax_attention/gemma4/launch.h"

#include "core/device.h" // CUDA_CHECK

#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kCopyBlock = 256;
constexpr int kCopyWords = 4; // of a thread, 16 bytes each

struct CopySide {
    char* planes[2];  // k, v
    float* scales[2]; // null for BF16 planes
    const std::int32_t* bindings;
    std::int32_t capacity;
};

struct CopyArgs {
    CopySide from, to;
    const std::int32_t* positions;
    std::int32_t tokens;
    std::int32_t rows; // the newest first
    std::int32_t row_bytes;
    std::int32_t heads;
};

__global__ __launch_bounds__(kCopyBlock) void gemma4_kv_copy_kernel(const CopyArgs args) {
    const int chunks = args.row_bytes / static_cast<int>(sizeof(uint4)); // of a row
    const int head = static_cast<int>(blockIdx.y), plane = static_cast<int>(blockIdx.z);
    const int first  = static_cast<int>(blockIdx.x) * kCopyBlock * kCopyWords;
    const int newest = args.positions[args.tokens - 1];
    const int from_head =
        (args.from.bindings != nullptr ? args.from.bindings[0] : 0) * args.heads + head;
    const int to_head = (args.to.bindings != nullptr ? args.to.bindings[0] : 0) * args.heads + head;
    // The place of a position's row in a plane, as the scale planes count rows.
    const auto row_of = [](const CopySide& side, int plane_head, int position) {
        return static_cast<std::int64_t>(plane_head) * side.capacity + position % side.capacity;
    };

    uint4 words[kCopyWords];
#pragma unroll
    for (int i = 0; i < kCopyWords; ++i) {
        const int word = first + i * kCopyBlock + static_cast<int>(threadIdx.x),
                  row  = word / chunks;
        if (row < args.rows) {
            words[i] = reinterpret_cast<const uint4*>(args.from.planes[plane] +
                                                      row_of(args.from, from_head, newest - row) *
                                                          args.row_bytes)[word % chunks];
        }
    }
#pragma unroll
    for (int i = 0; i < kCopyWords; ++i) {
        const int word = first + i * kCopyBlock + static_cast<int>(threadIdx.x),
                  row  = word / chunks;
        if (row < args.rows) {
            reinterpret_cast<uint4*>(args.to.planes[plane] +
                                     row_of(args.to, to_head, newest - row) *
                                         args.row_bytes)[word % chunks] = words[i];
        }
    }
    const int row = first / chunks + static_cast<int>(threadIdx.x);
    if (args.from.scales[plane] != nullptr &&
        static_cast<int>(threadIdx.x) < kCopyBlock * kCopyWords / chunks && row < args.rows) {
        args.to.scales[plane][row_of(args.to, to_head, newest - row)] =
            args.from.scales[plane][row_of(args.from, from_head, newest - row)];
    }
}

CopySide copy_side(const Gemma4KvMove& side) {
    const Gemma4KvLayer& cache = *side.cache;
    const bool codes           = side.binding.fp8;
    return {{static_cast<char*>(cache.k.data), static_cast<char*>(cache.v.data)},
            {codes ? static_cast<float*>(cache.k_scale.data) : nullptr,
             codes ? static_cast<float*>(cache.v_scale.data) : nullptr},
            side.binding.address.bindings,
            side.binding.address.capacity};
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
        kCopyBlock * kCopyWords * static_cast<std::int32_t>(sizeof(uint4)) / args.row_bytes;
    const dim3 grid((rows + block_rows - 1) / block_rows, args.heads, 2);
    gemma4_kv_copy_kernel<<<grid, kCopyBlock, 0, stream>>>(args);
    CUDA_CHECK(cudaGetLastError());
}

} // namespace ninferno::ops::detail
