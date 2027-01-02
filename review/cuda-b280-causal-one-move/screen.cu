#include "bench.h"
#include <type_traits>
namespace moves {
constexpr int kPagedKVPageSize=64,kPagedKVPageShift=6,kPagedKVPageMask=63;
__device__ __forceinline__ std::int32_t paged_kv_physical_page(const std::int32_t* block_table,
                                                               std::int32_t position) {
    return block_table[position >> kPagedKVPageShift];
}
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

namespace master {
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

template <int K, int V, int KS, int VS>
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
            copy_heads<uint4>(layer.plane[0], K, heads, from, to);
            copy_heads<uint4>(layer.plane[1], V, heads, from, to);
            if constexpr (KS != 0) {
                copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(layer.plane[2], KS,
                                                                               heads, from, to);
                copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(layer.plane[3], VS,
                                                                               heads, from, to);
            }
        }
    }
}

}
namespace u17 {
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

// Fixed power-of-two plane widths fold both the head division and the word
// remainder into shifts and masks. Unknown geometries keep the generic loop.
template <int K, int V, int KS, int VS>
__global__ __launch_bounds__(kMoveBlock) void causal_kv_move_short_kernel(
    const __grid_constant__ MoveArgs args) {
    const auto& layer = args.layers[blockIdx.x];
    std::int64_t src[3], dst[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        src[i] = -1;
        if (i >= args.batch || args.from[i] < 0) continue;
        const auto* table =
            args.tables + static_cast<std::int64_t>(args.table_rows[i]) * args.table_stride;
        const auto offset = [&](int position) {
            return static_cast<std::int64_t>(paged_kv_physical_page(table, position)) * args.heads *
                       kPagedKVPageSize +
                   (position & kPagedKVPageMask);
        };
        src[i] = offset(args.from[i]);
        dst[i] = offset(args.to[i]);
    }
    // Keep a given word on the same thread if a destination becomes a source.
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        const auto from = src[i];
        if (from < 0) continue;
        const auto to = dst[i];
        copy_heads<uint4>(layer.plane[0], K, args.heads, from, to);
        copy_heads<uint4>(layer.plane[1], V, args.heads, from, to);
        if constexpr (KS != 0) {
            copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(layer.plane[2], KS,
                                                                           args.heads, from, to);
            copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(layer.plane[3], VS,
                                                                           args.heads, from, to);
        }
    }
}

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

template <int K, int V, int KS, int VS>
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
            copy_heads<uint4>(layer.plane[0], K, heads, from, to);
            copy_heads<uint4>(layer.plane[1], V, heads, from, to);
            if constexpr (KS != 0) {
                copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(layer.plane[2], KS,
                                                                               heads, from, to);
                copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(layer.plane[3], VS,
                                                                               heads, from, to);
            }
        }
    }
}

}
namespace u18 {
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

template <int K, int V, int KS, int VS>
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
            copy_heads<uint4>(layer.plane[0], K, heads, from, to);
            copy_heads<uint4>(layer.plane[1], V, heads, from, to);
            if constexpr (KS != 0) {
                copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(layer.plane[2], KS,
                                                                               heads, from, to);
                copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(layer.plane[3], VS,
                                                                               heads, from, to);
            }
        }
    }
}

}
namespace u19 {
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
    }
}

}
namespace u20 {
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

template <int K, int V, int KS, int VS>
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
            copy_heads<uint4>(layer.plane[0], K, heads, from, to);
            copy_heads<uint4>(layer.plane[1], V, heads, from, to);
            if constexpr (KS != 0) {
                copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(layer.plane[2], KS,
                                                                               heads, from, to);
                copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(layer.plane[3], VS,
                                                                               heads, from, to);
            }
        }
    }
}

template <int K, int V, int KS, int VS>
__global__ __launch_bounds__(kMoveBlock) void causal_kv_move_first_kernel(
    const __grid_constant__ MoveArgs args) {
    const auto& layer = args.layers[blockIdx.x];
    std::int64_t src[8], dst[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        src[i] = -1;
        if (i >= args.batch || args.from[i] < 0) continue;
        const auto* table =
            args.tables + static_cast<std::int64_t>(args.table_rows[i]) * args.table_stride;
        const auto offset = [&](int position) {
            return static_cast<std::int64_t>(paged_kv_physical_page(table, position)) * args.heads *
                       kPagedKVPageSize +
                   (position & kPagedKVPageMask);
        };
        src[i] = offset(args.from[i]);
        dst[i] = offset(args.to[i]);
    }
    // Keep a given word on the same thread if a destination becomes a source.
#pragma unroll 1
    for (int i = 0; i < args.batch; ++i) {
        const auto from = src[i];
        if (from < 0) continue;
        const auto to = dst[i];
        copy_heads<uint4>(layer.plane[0], K, args.heads, from, to);
        copy_heads<uint4>(layer.plane[1], V, args.heads, from, to);
        if constexpr (KS != 0) {
            copy_heads<std::conditional_t<KS == 16, uint4, std::uint16_t>>(layer.plane[2], KS,
                                                                           args.heads, from, to);
            copy_heads<std::conditional_t<VS == 16, uint4, std::uint16_t>>(layer.plane[3], VS,
                                                                           args.heads, from, to);
        }
    }
}

}

template<int K,int V,int KS,int VS>
void trial(int layers,int heads,int batch,int mode,int pattern){
 const int rows=heads*128, step=(K+V+KS+VS)*rows;
 const int bytes[4]={K,V,KS,VS};
 std::vector<char> initial(layers*step);
 unsigned seed=rng();
 for(unsigned i=0;i<initial.size();++i)initial[i]=char(((i*214013u+seed)*0x9e3779b9u)>>23);
 auto out=initial;
 std::vector<int> src(batch),dst(batch),bindings(batch),table={0,1,1,0};
 for(int z=0;z<batch;++z){
  bindings[z]=pattern==3?z%2:1;
  src[z]=pattern==2||(pattern==1&&!(z%2))?-1:pattern==3?21+z:63+z;
  dst[z]=64+z;
  if(src[z]<0)continue;
  for(int l=0;l<layers;++l)for(int h=0;h<heads;++h){
    int base=l*step;
    auto row=[&](int p){return (table[2*bindings[z]+p/64]*heads+h)*64+p%64;};
    for(int p:bytes){
     if(p)memmove(out.data()+base+p*row(dst[z]),out.data()+base+p*row(src[z]),p);
     base+=rows*p;
    }
  }
 }
 Buf<char> cache(initial.size());
 Buf<int> f(batch),t(batch),a(batch),tab(table.size());
 f.up(src);t.up(dst);a.up(bindings);tab.up(table);cache.up(initial);
 MoveArgs args{};
 for(int i=0;i<4;i++)args.row_bytes[i]=bytes[i];
 for(int l=0;l<layers;++l){
   int base=l*step;
   for(int i=0;i<4;i++){
    args.layers[l].plane[i]=bytes[i]?cache.p+base:nullptr;
    base+=bytes[i]*rows;
   }
 }
 args.tables=tab.p;args.table_rows=a.p;args.from=f.p;args.to=t.p;
 args.table_stride=2;args.heads=heads;args.batch=batch;
 const int threads=(std::min(256,heads*(K/16))+31)&~31;
 for(int op:{17,18,19,20}){
   if(op==17&&(batch<2||batch>3))continue;
   if(op==18&&batch!=1)continue;
   if(op==19&&(batch<4||heads*(K/16)>256))continue;
   if(op==20&&(batch<4||batch>8))continue;
   auto launch=[&](bool cand){
    if(cand&&op==17)u17::causal_kv_move_short_kernel<K,V,KS,VS><<<layers,threads,0,s>>>(args);
    else if(cand&&op==18)u18::causal_kv_move_one_kernel<K,V,KS,VS><<<layers,threads,0,s>>>(args);
    else if(cand&&op==19)u19::causal_kv_move_batch_kernel<K,V,KS,VS,true><<<layers,threads,0,s>>>(args);
    else if(cand&&op==20)u20::causal_kv_move_first_kernel<K,V,KS,VS><<<layers,threads,0,s>>>(args);
    else if(batch<4)master::causal_kv_move_kernel<K,V,KS,VS><<<layers,256,0,s>>>(args);
    else master::causal_kv_move_batch_kernel<K,V,KS,VS><<<layers,threads,0,s>>>(args);
   };
   check(launch,[&](bool){compare(cache.get(),out);cache.up(initial);});
   auto name="u"+std::to_string(op);
   bench(name.c_str(),layers,batch,heads,mode,pattern,33,launch);
 }
}
void run(){
 for(int layers:{12,32})for(int heads:{2,4,8})for(int batch:{1,2,3,4,6,8,16})for(int p:{0,1,2,3}){
  if(batch==1&&p%2)continue;
  if(heads==8&&layers>12)continue;
  trial<512,512,0,0>(layers,heads,batch,0,p);
  trial<256,256,0,0>(layers,heads,batch,1,p);
  trial<256,256,2,2>(layers,heads,batch,2,p);
  trial<256,256,8,8>(layers,heads,batch,3,p);
  trial<128,128,4,4>(layers,heads,batch,4,p);
  trial<256,128,2,16>(layers,heads,batch,5,p);
  trial<128,128,16,16>(layers,heads,batch,6,p);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");moves::run();CK(cudaStreamDestroy(s));return 0;}
