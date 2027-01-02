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
#include <type_traits>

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

template <int K, int V, int KS, int VS>
__global__ __launch_bounds__(kMoveBlock) void causal_kv_move_one_kernel(
    const __grid_constant__ MoveArgs args) {
    const int first = args.from[0];
    if (first < 0) return;
    const auto& layer = args.layers[blockIdx.x];
    const auto* table =
        args.tables + static_cast<std::int64_t>(args.table_rows[0]) * args.table_stride;
    const auto offset = [&](int position) {
        return static_cast<std::int64_t>(paged_kv_physical_page(table, position)) * args.heads *
                   kPagedKVPageSize +
               (position & kPagedKVPageMask);
    };
    const auto from = offset(first), to = offset(args.to[0]);
    copy_heads<uint4>(layer.plane[0], K, args.heads, from, to);
    copy_heads<uint4>(layer.plane[1], V, args.heads, from, to);
    if constexpr (KS != 0) {
        copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(layer.plane[2], KS,
                                                                       args.heads, from, to);
        copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(layer.plane[3], VS,
                                                                       args.heads, from, to);
    }
}

// Fixed power-of-two plane widths fold both the head division and the word
// remainder into shifts and masks. Unknown geometries keep the generic loop.
template <int K, int V, int KS, int VS>
__global__ __launch_bounds__(kMoveBlock) void causal_kv_move_kernel(const MoveArgs args) {
    int first = 0;
    if constexpr (K > 0) {
        while (first < args.batch && args.from[first] < 0) { ++first; }
        if (first == args.batch) { return; }
    }
    const MovePlanes& layer = args.layers[blockIdx.x];
    for (int b = first; b < args.batch; ++b) {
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
        if constexpr (K > 0) {
            copy_heads<uint4>(layer.plane[0], K, args.heads, from, to);
            copy_heads<uint4>(layer.plane[1], V, args.heads, from, to);
            if constexpr (KS != 0) {
                copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(
                    layer.plane[2], KS, args.heads, from, to);
                copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(
                    layer.plane[3], VS, args.heads, from, to);
            }
        } else {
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
}

template <bool Single, class Word>
__device__ __forceinline__ void copy_stripe(char* p, int bytes, int heads, std::int64_t from,
                                            std::int64_t to) {
    if constexpr (!Single) {
        copy_heads<Word>(p, bytes, heads, from, to);
        return;
    }
    const int words = bytes / static_cast<int>(sizeof(Word));
    const int i     = threadIdx.x;
    if (i >= heads * words) return;
    const auto h = static_cast<std::int64_t>(i / words) * kPagedKVPageSize;
    reinterpret_cast<Word*>(p + (to + h) * bytes)[i % words] =
        reinterpret_cast<const Word*>(p + (from + h) * bytes)[i % words];
}

template <int K, int V, int KS, int VS, bool Single = false>
__global__ __launch_bounds__(kMoveBlock) void causal_kv_move_batch_kernel(const MoveArgs args) {
    // All four planes keep the same copier for a word across successive moves. Hoist only the
    // table lookups: an accepted row may overwrite a later row's source in the same page.
    static_assert(K >= V && K / 16 >= KS / 2 && K / 16 >= VS / 2);
    const MovePlanes& layer = args.layers[blockIdx.x];
    constexpr unsigned full = 0xffffffffU;
    for (unsigned base = 0; base < static_cast<unsigned>(args.batch); base += 32) {
        const unsigned b = base + (threadIdx.x & 31);
        const int source = b < static_cast<unsigned>(args.batch) ? args.from[b] : -1;
        unsigned active  = __ballot_sync(full, source >= 0);
        std::int64_t src = 0, dst = 0;
        if (source >= 0) {
            const std::int32_t* const table =
                args.tables + static_cast<std::int64_t>(args.table_rows[b]) * args.table_stride;
            const auto row_of = [&](std::int32_t position) {
                return static_cast<std::int64_t>(paged_kv_physical_page(table, position)) *
                           args.heads * kPagedKVPageSize +
                       (position & kPagedKVPageMask);
            };
            src = row_of(source);
            dst = row_of(args.to[b]);
        }
        for (; active; active &= active - 1) {
            const int lane  = __ffs(active) - 1;
            const auto from = __shfl_sync(full, src, lane);
            const auto to   = __shfl_sync(full, dst, lane);
            const int heads = args.heads;
            copy_stripe<Single, uint4>(layer.plane[0], K, heads, from, to);
            copy_stripe<Single, uint4>(layer.plane[1], V, heads, from, to);
            if constexpr (KS != 0) {
                copy_stripe<Single, std::conditional_t<KS == 16, uint4, std::uint16_t>>(
                    layer.plane[2], KS, heads, from, to);
                copy_stripe<Single, std::conditional_t<VS == 16, uint4, std::uint16_t>>(
                    layer.plane[3], VS, heads, from, to);
            }
        }
        if constexpr (Single) break;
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
        const auto blocks  = static_cast<unsigned>(count);
        const auto matches = [&](int k, int v, int ks, int vs) {
            return args.row_bytes[0] == k && args.row_bytes[1] == v && args.row_bytes[2] == ks &&
                   args.row_bytes[3] == vs;
        };
        // Resolve table entries one warp at a time. Fewer than four moves do
        // not repay the ballot and shuffles when every row is suppressed.
        const auto fixed = [&]<int K, int V, int KS, int VS>() {
            if (args.batch == 1) {
                const int words   = static_cast<int>(std::min<std::int64_t>(
                    kMoveBlock, static_cast<std::int64_t>(args.heads) * (K / 16)));
                const int threads = (words + 31) & ~31;
                causal_kv_move_one_kernel<K, V, KS, VS><<<blocks, threads, 0, stream>>>(args);
                return;
            }
            if (args.batch >= 4) {
                // A fixed-width key plane is at least as wide in words as every
                // other plane. Keep complete warps and the original copier stride.
                const int words   = static_cast<int>(std::min<std::int64_t>(
                    kMoveBlock, static_cast<std::int64_t>(args.heads) * (K / 16)));
                const int threads = (words + 31) & ~31;
                auto kernel       = args.batch <= 32 && args.heads <= kMoveBlock / (K / 16)
                                        ? causal_kv_move_batch_kernel<K, V, KS, VS, true>
                                        : causal_kv_move_batch_kernel<K, V, KS, VS>;
                kernel<<<blocks, threads, 0, stream>>>(args);
            } else {
                causal_kv_move_kernel<K, V, KS, VS><<<blocks, kMoveBlock, 0, stream>>>(args);
            }
        };
        if (matches(512, 512, 0, 0)) {
            fixed.template operator()<512, 512, 0, 0>();
        } else if (matches(256, 256, 0, 0)) {
            fixed.template operator()<256, 256, 0, 0>();
        } else if (matches(256, 256, 8, 8)) {
            fixed.template operator()<256, 256, 8, 8>();
        } else if (matches(128, 128, 4, 4)) {
            fixed.template operator()<128, 128, 4, 4>();
        } else if (matches(256, 256, 2, 2)) {
            fixed.template operator()<256, 256, 2, 2>();
        } else if (matches(128, 128, 16, 16)) {
            fixed.template operator()<128, 128, 16, 16>();
        } else if (matches(256, 128, 2, 16)) {
            fixed.template operator()<256, 128, 2, 16>();
        } else {
            causal_kv_move_kernel<0, 0, 0, 0><<<blocks, kMoveBlock, 0, stream>>>(args);
        }
        CUDA_CHECK(cudaGetLastError());
    }
}

} // namespace ninferno::ops::detail
