// Implements: include/ninferno/ops/softmax_attention.h (causal_kv_move)
// One block per layer: its threads copy the rows of all planes and heads. All layers go in one
// launch, their planes in the kernel's own parameters, so a graph replays it whatever the rows
// move.
#include "ops/softmax_attention/dense/causal_cache/kv_move.h"

#include "core/device.h" // CUDA_CHECK
#include "core/paged_kv_storage.h"
#include "ops/kernel/paged_kv_address.cuh"

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ninferno::ops::detail {
namespace {

constexpr int kMoveBlock = 256;

// A layer's keys, values and their scales, as many of these as its storage has.
struct MovePlanes {
    char* plane[4];
};

// What the 4 KiB of parameters every architecture takes leave room for.
constexpr int kLayersPerLaunch = 112;

struct MoveArgs {
    MovePlanes layers[kLayersPerLaunch];
    std::int32_t row_bytes[4]; // of one position of one head; 0: no such plane
    const std::int32_t* tables;
    const std::int32_t* table_rows;
    const std::int32_t* from;
    const std::int32_t* to;
    std::int32_t table_stride;
    std::int32_t heads;
    std::int32_t batch;
};

static_assert(sizeof(MoveArgs) <= 4096);

// Every head's row of a plane, from storage row `from` of head 0 to `to`: a page holds a head's
// rows together.
template <class Word>
__device__ __forceinline__ void copy_heads(char* plane, int row_bytes, int heads, std::int64_t from,
                                           std::int64_t to) {
    const int words = row_bytes / static_cast<int>(sizeof(Word));
    for (int i = threadIdx.x; i < heads * words; i += kMoveBlock) {
        const std::int64_t head = static_cast<std::int64_t>(i / words) * kPagedKVPageSize;
        reinterpret_cast<Word*>(plane + (to + head) * row_bytes)[i % words] =
            reinterpret_cast<const Word*>(plane + (from + head) * row_bytes)[i % words];
    }
}

__global__ __launch_bounds__(kMoveBlock) void causal_kv_move_kernel(const MoveArgs args) {
    const MovePlanes& layer = args.layers[blockIdx.x];
    for (int b = 0; b < args.batch; ++b) {
        if (args.from[b] < 0) { continue; }
        const std::int32_t* const table =
            args.tables + static_cast<std::int64_t>(args.table_rows[b]) * args.table_stride;
        // Of head 0, counted in rows: every plane has the same.
        const auto row_of = [&](std::int32_t position) {
            return static_cast<std::int64_t>(paged_kv_physical_page(table, position)) * args.heads *
                       kPagedKVPageSize +
                   (position & kPagedKVPageMask);
        };
        const std::int64_t from = row_of(args.from[b]), to = row_of(args.to[b]);
        for (int p = 0; p < 4; ++p) {
            const int bytes = args.row_bytes[p];
            if (bytes % 16 == 0) {
                copy_heads<uint4>(layer.plane[p], bytes, args.heads, from, to);
            } else {
                copy_heads<std::uint16_t>(layer.plane[p], bytes, args.heads, from, to);
            }
        }
    }
}

} // namespace

void causal_kv_move_launch(std::span<const PagedKVBatchLayerView> layers,
                           const Tensor& kv_table_rows, const Tensor& from, const Tensor& to,
                           cudaStream_t stream) {
    const PagedKVBatchLayerView& first = layers.front();
    const PagedKVStorageLayout layout  = paged_kv_storage_layout(first.storage, first.head_dim);
    const auto bytes                   = [](DType dtype, std::int32_t extent) {
        return static_cast<std::int32_t>(static_cast<std::size_t>(extent) * dtype_size(dtype));
    };
    MoveArgs args{};
    args.row_bytes[0] = bytes(layout.key.data_dtype, layout.key.data_leading_extent);
    args.row_bytes[1] = bytes(layout.value.data_dtype, layout.value.data_leading_extent);
    args.row_bytes[2] = bytes(layout.key.scale_dtype, layout.key.scale_leading_extent);
    args.row_bytes[3] = bytes(layout.value.scale_dtype, layout.value.scale_leading_extent);
    args.tables       = static_cast<const std::int32_t*>(first.block_tables.data);
    args.table_rows   = static_cast<const std::int32_t*>(kv_table_rows.data);
    args.from         = static_cast<const std::int32_t*>(from.data);
    args.to           = static_cast<const std::int32_t*>(to.data);
    args.table_stride = first.block_tables.ne[0];
    args.heads        = first.num_kv_heads;
    args.batch        = from.ne[0];
    for (std::size_t begin = 0; begin < layers.size(); begin += kLayersPerLaunch) {
        const std::size_t count = std::min<std::size_t>(kLayersPerLaunch, layers.size() - begin);
        for (std::size_t i = 0; i < count; ++i) {
            const PagedKVBatchLayerView& layer = layers[begin + i];
            args.layers[i]                     = {{static_cast<char*>(layer.k_pages.data),
                                                   static_cast<char*>(layer.v_pages.data),
                                                   static_cast<char*>(layer.k_scale_pages.data),
                                                   static_cast<char*>(layer.v_scale_pages.data)}};
        }
        causal_kv_move_kernel<<<static_cast<unsigned int>(count), kMoveBlock, 0, stream>>>(args);
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninferno::ops::detail
