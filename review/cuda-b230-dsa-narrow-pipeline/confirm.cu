#include "bench.h"
#include <math_constants.h>
namespace score {
#define NINFERNO_FMA_MMA 0
#define NINFERNO_SM75_MMA 0
#define NINFERNO_HAS_CP_ASYNC 1
inline constexpr int kWarpSize          = 32;
inline constexpr unsigned kFullWarpMask = 0xffffffffu;

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize, class T>
__device__ __forceinline__ T warp_reduce_sum(T x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x += __shfl_down_sync(mask, x, offset, Width);
    }
    return x;
}

template <int Width = kWarpSize>
__device__ __forceinline__ float warp_max(float x, unsigned mask = kFullWarpMask) {
    static_assert(Width > 0 && Width <= kWarpSize && (Width & (Width - 1)) == 0);
#pragma unroll
    for (int offset = Width / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor_sync(mask, x, offset, Width));
    }
    return x;
}

inline constexpr int kGemma4PageTokensLog2 = 6; // kPagedKVPageSize = 64

struct Gemma4KvAddress {
    std::int32_t capacity        = 0; // rows of one head plane (a page pool: 64 * pages)
    std::int64_t image_elements  = 0; // slot storage: elements of one image, D * capacity * Hkv
    const std::int32_t* tables   = nullptr; // paged: I32 [pages_per_row, table rows]
    std::int32_t pages_per_row   = 0;
    const std::int32_t* bindings = nullptr; // per batch row: its table row or image; null: 0
    const std::int32_t* stored   = nullptr; // per batch row: tokens that write; null: all
};

#ifdef __CUDACC__
// The table row or image of batch row b.
__device__ __forceinline__ int gemma4_kv_binding(const Gemma4KvAddress& a, int b) {
    return a.bindings != nullptr ? a.bindings[b] : 0;
}

// Whether token j of batch row b writes its keys and values (Gemma4KvLayer::stored).
__device__ __forceinline__ bool gemma4_kv_stores(const Gemma4KvAddress& a, int b, int j) {
    return a.stored == nullptr || j < a.stored[b];
}

// Element offset of a binding's planes from the start of the layer's k (or v) tensor.
__device__ __forceinline__ std::int64_t gemma4_kv_plane_offset(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? 0 : static_cast<std::int64_t>(binding) * a.image_elements;
}

// The table row of a paged binding, or null for slot storage.
__device__ __forceinline__ const std::int32_t* gemma4_kv_table(const Gemma4KvAddress& a,
                                                               int binding) {
    return a.tables != nullptr ? a.tables + static_cast<std::int64_t>(binding) * a.pages_per_row
                               : nullptr;
}

// Pool row of absolute position p through one table row.
__device__ __forceinline__ int gemma4_kv_page_slot(const std::int32_t* table, int p) {
    return (table[p >> kGemma4PageTokensLog2] << kGemma4PageTokensLog2) +
           (p & ((1 << kGemma4PageTokensLog2) - 1));
}

// A row's scale sits at (element offset of the row) / D in the scale plane: the scale planes
// are the code planes without their D axis.

// Row of absolute position p inside one head plane of the binding.
__device__ __forceinline__ int gemma4_kv_slot(const Gemma4KvAddress& a, int binding, int p) {
    const std::int32_t* table = gemma4_kv_table(a, binding);
    return table != nullptr ? gemma4_kv_page_slot(table, p) : p % a.capacity;
}
#endif

constexpr int kDim=128;
__device__ __forceinline__ const __nv_bfloat16*
row_at(const __nv_bfloat16* base, const Gemma4KvAddress& a, int binding, int p, int dim) {
    return base + gemma4_kv_plane_offset(a, binding) +
           static_cast<std::int64_t>(gemma4_kv_slot(a, binding, p)) * dim;
}
enum class Cache{ca,cg};
__device__ __forceinline__ unsigned smem_addr(const void* ptr) {
    return static_cast<unsigned>(__cvta_generic_to_shared(ptr));
}

// A copy past the L1 asks the L2 for the whole 128-byte line (.L2::128B, here and wherever else a
// kernel writes cp.async.cg itself): its neighbours want the rest of it, and the L2 otherwise
// fetches 64 bytes at a time (DECISIONS 278).
template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async(void* smem_dst, const void* gmem_src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16, "cp_async supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg)
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if !NINFERNO_HAS_CP_ASYNC
    copy_sync<Bytes>(smem_dst, gmem_src);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes));
    }
#endif
}

template <int Bytes, Cache Policy = Cache::ca>
__device__ __forceinline__ void cp_async_zfill(void* smem_dst, const void* gmem_src,
                                               int src_bytes) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16,
                  "cp_async_zfill supports 4, 8, or 16 bytes");
    if constexpr (Policy == Cache::cg)
        static_assert(Bytes == 16, "cp.async.cg requires a 16-byte copy");
#if !NINFERNO_HAS_CP_ASYNC
    copy_sync_zfill<Bytes>(smem_dst, gmem_src, src_bytes);
#else
    if constexpr (Policy == Cache::cg) {
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "r"(src_bytes));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                     :
                     : "r"(smem_addr(smem_dst)), "l"(gmem_src), "n"(Bytes), "r"(src_bytes));
    }
#endif
}

__device__ __forceinline__ void cp_commit() {
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.commit_group;\n");
#endif
}

template <int Groups>
__device__ __forceinline__ void cp_wait() {
    static_assert(Groups >= 0 && Groups <= 7, "cp_wait group count must fit the PTX immediate");
#if NINFERNO_HAS_CP_ASYNC
    asm volatile("cp.async.wait_group %0;\n" : : "n"(Groups));
#endif
}

__device__ __forceinline__ void ldmatrix_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3,
                                            unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_fma(addr, 0);
    r1 = ldmatrix_fma(addr, 1);
    r2 = ldmatrix_fma(addr, 2);
    r3 = ldmatrix_fma(addr, 3);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
#endif
}
__device__ __forceinline__ void mma_bf16(float& c0, float& c1, float& c2, float& c3, unsigned a0,
                                         unsigned a1, unsigned a2, unsigned a3, unsigned b0,
                                         unsigned b1) {
#if NINFERNO_FMA_MMA
    mma_fma_store(c0, c1, c2, c3,
                  mma_bf16_fma_call(make_float4(c0, c1, c2, c3), make_uint4(a0, a1, a2, a3),
                                    make_uint2(b0, b1)));
#elif NINFERNO_SM75_MMA
    mma_f16(c0, c1, c2, c3, bf16x2_to_f16x2(a0), bf16x2_to_f16x2(a1), bf16x2_to_f16x2(a2),
            bf16x2_to_f16x2(a3), bf16x2_to_f16x2(b0), bf16x2_to_f16x2(b1));
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
namespace master {
constexpr int kMmaRows     = 64;
constexpr int kMmaKeys     = 64;
constexpr int kMmaKeyTiles = 8;
constexpr int kMmaStride   = kDim + 8; // BF16 values a staged row: 68 words, conflict-free reads

template <int FixedHeads, int RowTiles, int Tiles = kMmaKeyTiles>
__global__ __launch_bounds__(128) void score_mma_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* head_weights, float weight_scale, int head_count,
    const std::int32_t* positions, int width, int column0, int row_columns, int groups,
    Gemma4KvAddress a, const __nv_bfloat16* keys, int top_k, float* scores, int stride) {
    const int heads    = FixedHeads ? FixedHeads : head_count;
    constexpr int Rows = 16 * RowTiles;
    constexpr int Keys = kMmaKeys * RowTiles / 4; // of a warp
    __shared__ __align__(16) __nv_bfloat16 sa[Rows * kMmaStride];
    __shared__ __align__(16) __nv_bfloat16 sb[kMmaKeys * kMmaStride];
    __shared__ float sw[kMmaRows];
    __shared__ int s_n[kMmaRows];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int per_group = Rows / heads; // columns a block
    const int r = blockIdx.y / groups, grp = blockIdx.y % groups;
    const int first = column0 + r * width + grp * per_group;
    const int cols  = min(per_group, row_columns - grp * per_group);
    // All four warps can check the complete panel before any block barrier.
    if constexpr (RowTiles < 4 && Tiles == 2) {
        const int end = lane < cols ? positions[first + lane] + 1 : 0;
        if (!__any_sync(0xffffffffU,
                        end > top_k && end > static_cast<int>(blockIdx.x) * (Tiles * kMmaKeys)))
            return;
    }
    if (tid < per_group) {
        int n = 0;
        if (tid < cols) {
            n = positions[first + tid] + 1;
            if (n <= top_k) n = 0;
        }
        s_n[tid] = n;
    }
    __syncthreads();
    int reach = 0;
    for (int c = 0; c < per_group; ++c) reach = max(reach, s_n[c]);
    const int s_begin = blockIdx.x * kMmaKeys * Tiles;
    if (s_begin >= reach) return;
    const int b       = first / width;
    const int binding = gemma4_kv_binding(a, b);
    // The queries (rows c * H + h) and their weights; rows of absent columns are zero.
    for (int i = tid; i < Rows * (kDim / 8); i += blockDim.x) {
        const int row = i / (kDim / 8), part = i % (kDim / 8);
        const int c = row / heads;
        uint4 v     = make_uint4(0, 0, 0, 0);
        if (c < cols) {
            v = *reinterpret_cast<const uint4*>(q +
                                                static_cast<std::int64_t>(first) * heads * kDim +
                                                static_cast<std::int64_t>(row) * kDim + part * 8);
        }
        *reinterpret_cast<uint4*>(sa + row * kMmaStride + part * 8) = v;
    }
    if (tid < Rows) {
        const int c = tid / heads;
        sw[tid] =
            c < cols
                ? weight_scale *
                      __bfloat162float(head_weights[static_cast<std::int64_t>(first) * heads + tid])
                : 0.0F;
    }
    const int row0 = warp % RowTiles * 16;
    const int key0 = warp / RowTiles * Keys;
    // A wide panel holds 64 query rows, exactly the size of one key page.
    // Once each warp has read its query fragments, use that storage as the
    // other side of a two-page key pipeline.
    constexpr bool Pipeline =
        NINFERNO_HAS_CP_ASYNC && RowTiles == 4 && (FixedHeads == 4 || FixedHeads == 8);
    static_assert(kMmaKeys == (1 << kGemma4PageTokensLog2));
    const auto issue = [&](int s0, __nv_bfloat16* dst) {
        const auto* start = row_at(keys, a, binding, s0, kDim);
        const int valid   = min(kMmaKeys, reach - s0);
        // With flat storage a wrapped row still needs its own slot.
        const bool ring = a.tables == nullptr && reach > a.capacity;
#pragma unroll
        for (int i = tid; i < kMmaKeys * (kDim / 8); i += 128) {
            const int row = i / (kDim / 8), part = i % (kDim / 8);
            const auto* ptr = row >= valid ? start
                              : ring       ? row_at(keys, a, binding, s0 + row, kDim)
                                           : start + row * kDim;
            cp_async_zfill<16, Cache::cg>(dst + row * kMmaStride + part * 8, ptr + part * 8,
                                          row < valid ? 16 : 0);
        }
        cp_commit();
    };
    unsigned af[kDim / 16][4];
    if constexpr (Pipeline) {
        issue(s_begin, sb);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kDim; k += 16) {
            auto* frag = af[k / 16];
            ldmatrix_x4(frag[0], frag[1], frag[2], frag[3],
                        smem_addr(sa + (row0 + (lane & 15)) * kMmaStride + k + (lane >> 4) * 8));
        }
    }
    for (int tile = 0; tile < Tiles; ++tile) {
        const int s0 = s_begin + tile * kMmaKeys;
        if (s0 >= reach) break;
        if constexpr (Pipeline) {
            cp_wait<0>();
            __syncthreads(); // current keys are ready and previous reads are complete
            if (tile + 1 < Tiles && reach - s0 > kMmaKeys) {
                issue(s0 + kMmaKeys, (tile & 1) ? sb : sa);
            }
        } else {
            __syncthreads(); // the previous tile's keys are read
            for (int i = tid; i < kMmaKeys * (kDim / 8); i += blockDim.x) {
                const int row = i / (kDim / 8), part = i % (kDim / 8);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (s0 + row < reach) {
                    v = *reinterpret_cast<const uint4*>(row_at(keys, a, binding, s0 + row, kDim) +
                                                        part * 8);
                }
                *reinterpret_cast<uint4*>(sb + row * kMmaStride + part * 8) = v;
            }
            __syncthreads();
        }
        float acc[Keys / 8][4];
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
        if constexpr (Pipeline) {
            const auto* current = (tile & 1) ? sa : sb;
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto* qfrag = af[k / 16];
#pragma unroll
                for (int n = 0; n < Keys / 8; n += 2) {
                    unsigned bf[4];
                    const auto* ptr = current +
                                      (n * 8 + (lane & 7) + 8 * (lane >> 4)) * kMmaStride + k +
                                      (lane & 8);
                    ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], smem_addr(ptr));
#pragma unroll
                    for (int pair = 0; pair < 2; pair++) {
                        auto* z = acc[n + pair];
                        mma_bf16(z[0], z[1], z[2], z[3], qfrag[0], qfrag[1], qfrag[2], qfrag[3],
                                 bf[2 * pair], bf[2 * pair + 1]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto ld = [&](const __nv_bfloat16* base, int row, int col) {
                    return *reinterpret_cast<const unsigned*>(base + row * kMmaStride + col);
                };
                const unsigned a0 = ld(sa, row0 + g, k + 2 * t4);
                const unsigned a1 = ld(sa, row0 + g + 8, k + 2 * t4);
                const unsigned a2 = ld(sa, row0 + g, k + 2 * t4 + 8);
                const unsigned a3 = ld(sa, row0 + g + 8, k + 2 * t4 + 8);
#pragma unroll
                for (int n = 0; n < Keys / 8; ++n) {
                    const unsigned b0 = ld(sb, key0 + n * 8 + g, k + 2 * t4);
                    const unsigned b1 = ld(sb, key0 + n * 8 + g, k + 2 * t4 + 8);
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        // Rows row0 + g and row0 + g + 8: weight times ReLU, summed over each column's H rows
        // (lanes whose g differ in the low log2(H) bits).
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = row0 + g + half * 8;
            const float w = sw[row];
            const int c   = row / heads;
#pragma unroll
            for (int n = 0; n < Keys / 8; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = w * fmaxf(acc[n][half * 2 + j], 0.0F);
                    for (int o = 4; o < 4 * heads && o < 32; o <<= 1) {
                        v += __shfl_xor_sync(0xFFFFFFFFU, v, o);
                    }
                    const int s = s0 + key0 + n * 8 + 2 * t4 + j;
                    if (row % heads == 0 && c < cols && s < s_n[c]) {
                        scores[static_cast<std::int64_t>(first + c - column0) * stride + s] = v;
                    }
                }
            }
        }
    }
}

}
namespace r14f {
constexpr int kMmaRows     = 64;
constexpr int kMmaKeys     = 64;
constexpr int kMmaKeyTiles = 8;
constexpr int kMmaStride   = kDim + 8; // BF16 values a staged row: 68 words, conflict-free reads

template <int FixedHeads, int RowTiles, int Tiles = kMmaKeyTiles, bool StagePair = false>
__global__ __launch_bounds__(128) void score_mma_kernel(
    const __nv_bfloat16* q, const __nv_bfloat16* head_weights, float weight_scale, int head_count,
    const std::int32_t* positions, int width, int column0, int row_columns, int groups,
    Gemma4KvAddress a, const __nv_bfloat16* keys, int top_k, float* scores, int stride) {
    const int heads    = FixedHeads ? FixedHeads : head_count;
    constexpr int Rows = 16 * RowTiles;
    constexpr int Keys = kMmaKeys * RowTiles / 4; // of a warp
    // A partitioned query panel is shorter than a key page. Use
    // a full page here when the panel becomes the other key buffer.
    constexpr bool Pipeline = NINFERNO_HAS_CP_ASYNC && (FixedHeads == 4 || FixedHeads == 8) &&
                              (RowTiles == 4 || StagePair);
    __shared__ __align__(16) __nv_bfloat16 sa[(Pipeline ? kMmaKeys : Rows) * kMmaStride];
    __shared__ __align__(16) __nv_bfloat16 sb[kMmaKeys * kMmaStride];
    __shared__ float sw[kMmaRows];
    __shared__ int s_n[kMmaRows];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int g = lane >> 2, t4 = lane & 3;
    const int per_group = Rows / heads; // columns a block
    const int r = blockIdx.y / groups, grp = blockIdx.y % groups;
    const int first = column0 + r * width + grp * per_group;
    const int cols  = min(per_group, row_columns - grp * per_group);
    // All four warps can check the complete panel before any block barrier.
    if constexpr (RowTiles < 4 && Tiles == 2) {
        const int end = lane < cols ? positions[first + lane] + 1 : 0;
        if (!__any_sync(0xffffffffU,
                        end > top_k && end > static_cast<int>(blockIdx.x) * (Tiles * kMmaKeys)))
            return;
    }
    if (tid < per_group) {
        int n = 0;
        if (tid < cols) {
            n = positions[first + tid] + 1;
            if (n <= top_k) n = 0;
        }
        s_n[tid] = n;
    }
    __syncthreads();
    int reach = 0;
    for (int c = 0; c < per_group; ++c) reach = max(reach, s_n[c]);
    const int s_begin = blockIdx.x * kMmaKeys * Tiles;
    if (s_begin >= reach) return;
    const int b       = first / width;
    const int binding = gemma4_kv_binding(a, b);
    // The queries (rows c * H + h) and their weights; rows of absent columns are zero.
    for (int i = tid; i < Rows * (kDim / 8); i += blockDim.x) {
        const int row = i / (kDim / 8), part = i % (kDim / 8);
        const int c = row / heads;
        uint4 v     = make_uint4(0, 0, 0, 0);
        if (c < cols) {
            v = *reinterpret_cast<const uint4*>(q +
                                                static_cast<std::int64_t>(first) * heads * kDim +
                                                static_cast<std::int64_t>(row) * kDim + part * 8);
        }
        *reinterpret_cast<uint4*>(sa + row * kMmaStride + part * 8) = v;
    }
    if (tid < Rows) {
        const int c = tid / heads;
        sw[tid] =
            c < cols
                ? weight_scale *
                      __bfloat162float(head_weights[static_cast<std::int64_t>(first) * heads + tid])
                : 0.0F;
    }
    const int row0 = warp % RowTiles * 16;
    const int key0 = warp / RowTiles * Keys;
    // The widened storage holds 64 rows, exactly the size of one key page.
    // Once each warp has read its query fragments, use that storage as the
    // other side of a two-page key pipeline.
    static_assert(kMmaKeys == (1 << kGemma4PageTokensLog2));
    const auto issue = [&](int s0, __nv_bfloat16* dst) {
        const auto* start = row_at(keys, a, binding, s0, kDim);
        const int valid   = min(kMmaKeys, reach - s0);
        // With flat storage a wrapped row still needs its own slot.
        const bool ring = a.tables == nullptr && reach > a.capacity;
#pragma unroll
        for (int i = tid; i < kMmaKeys * (kDim / 8); i += 128) {
            const int row = i / (kDim / 8), part = i % (kDim / 8);
            const auto* ptr = row >= valid ? start
                              : ring       ? row_at(keys, a, binding, s0 + row, kDim)
                                           : start + row * kDim;
            cp_async_zfill<16, Cache::cg>(dst + row * kMmaStride + part * 8, ptr + part * 8,
                                          row < valid ? 16 : 0);
        }
        cp_commit();
    };
    unsigned af[kDim / 16][4];
    if constexpr (Pipeline) {
        issue(s_begin, sb);
        __syncthreads();
#pragma unroll
        for (int k = 0; k < kDim; k += 16) {
            auto* frag = af[k / 16];
            ldmatrix_x4(frag[0], frag[1], frag[2], frag[3],
                        smem_addr(sa + (row0 + (lane & 15)) * kMmaStride + k + (lane >> 4) * 8));
        }
    }
    for (int tile = 0; tile < Tiles; ++tile) {
        const int s0 = s_begin + tile * kMmaKeys;
        if (s0 >= reach) break;
        if constexpr (Pipeline) {
            cp_wait<0>();
            __syncthreads(); // current keys are ready and previous reads are complete
            if (tile + 1 < Tiles && reach - s0 > kMmaKeys) {
                issue(s0 + kMmaKeys, (tile & 1) ? sb : sa);
            }
        } else {
            __syncthreads(); // the previous tile's keys are read
            for (int i = tid; i < kMmaKeys * (kDim / 8); i += blockDim.x) {
                const int row = i / (kDim / 8), part = i % (kDim / 8);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (s0 + row < reach) {
                    v = *reinterpret_cast<const uint4*>(row_at(keys, a, binding, s0 + row, kDim) +
                                                        part * 8);
                }
                *reinterpret_cast<uint4*>(sb + row * kMmaStride + part * 8) = v;
            }
            __syncthreads();
        }
        float acc[Keys / 8][4];
#pragma unroll
        for (int n = 0; n < Keys / 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0F;
        if constexpr (Pipeline) {
            const auto* current = (tile & 1) ? sa : sb;
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto* qfrag = af[k / 16];
#pragma unroll
                for (int n = 0; n < Keys / 8; n += 2) {
                    unsigned bf[4];
                    const auto* ptr = current +
                                      (key0 + n * 8 + (lane & 7) + 8 * (lane >> 4)) * kMmaStride +
                                      k + (lane & 8);
                    ldmatrix_x4(bf[0], bf[1], bf[2], bf[3], smem_addr(ptr));
#pragma unroll
                    for (int pair = 0; pair < 2; pair++) {
                        auto* z = acc[n + pair];
                        mma_bf16(z[0], z[1], z[2], z[3], qfrag[0], qfrag[1], qfrag[2], qfrag[3],
                                 bf[2 * pair], bf[2 * pair + 1]);
                    }
                }
            }
        } else {
#pragma unroll
            for (int k = 0; k < kDim; k += 16) {
                const auto ld = [&](const __nv_bfloat16* base, int row, int col) {
                    return *reinterpret_cast<const unsigned*>(base + row * kMmaStride + col);
                };
                const unsigned a0 = ld(sa, row0 + g, k + 2 * t4);
                const unsigned a1 = ld(sa, row0 + g + 8, k + 2 * t4);
                const unsigned a2 = ld(sa, row0 + g, k + 2 * t4 + 8);
                const unsigned a3 = ld(sa, row0 + g + 8, k + 2 * t4 + 8);
#pragma unroll
                for (int n = 0; n < Keys / 8; ++n) {
                    const unsigned b0 = ld(sb, key0 + n * 8 + g, k + 2 * t4);
                    const unsigned b1 = ld(sb, key0 + n * 8 + g, k + 2 * t4 + 8);
                    mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a0, a1, a2, a3, b0, b1);
                }
            }
        }
        // Rows row0 + g and row0 + g + 8: weight times ReLU, summed over each column's H rows
        // (lanes whose g differ in the low log2(H) bits).
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int row = row0 + g + half * 8;
            const float w = sw[row];
            const int c   = row / heads;
#pragma unroll
            for (int n = 0; n < Keys / 8; ++n) {
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float v = w * fmaxf(acc[n][half * 2 + j], 0.0F);
                    for (int o = 4; o < 4 * heads && o < 32; o <<= 1) {
                        v += __shfl_xor_sync(0xFFFFFFFFU, v, o);
                    }
                    const int s = s0 + key0 + n * 8 + 2 * t4 + j;
                    if (row % heads == 0 && c < cols && s < s_n[c]) {
                        scores[static_cast<std::int64_t>(first + c - column0) * stride + s] = v;
                    }
                }
            }
        }
    }
}

}
template<int H,int R>
void trial(int T,int batch,int N,int layout){
 constexpr int D=128,k=2048;
 int rows=T*batch,groups=(T+64/H-1)/(64/H),pages=(N+63)/64,cap=layout==1?pages*batch*64:layout==2?N-249:N;
 Buf<B> q(rows*H*D),weight(rows*H),keys(layout==1?cap*D:cap*batch*D);
 Buf<int> pos(rows),idx(batch),table(pages*batch);
 Buf<float> dst(rows*N);
 auto qa=vals<B>(q.n),wa=vals<B>(weight.n,1.f),ka=vals<B>(keys.n);
 std::vector<int> pp(rows),ii(batch),tt(table.n);
 for(int j=0;j<rows;j++)pp[j]=N-T+j%T-(j/T)*17;
 for(int j=0;j<batch;j++)ii[j]=batch-1-j;
 for(int j=0;j<table.n;j++)tt[j]=int(table.n)-1-j;
 pos.up(pp);idx.up(ii);table.up(tt);q.up(qa);keys.up(ka);weight.up(wa);
 Gemma4KvAddress a{cap,int64_t(cap)*D,layout==1?table.p:nullptr,pages,idx.p,nullptr};
 int full=(N+511)/512*groups*batch;
 bool short0=R<4&&full<=16;
 for(int variant:{14,15}){
    if(variant==14&&R==4)continue;
    bool target=variant==14?(!short0&&full>sms&&full<=2*sms):(!short0&&full<=sms);
    if(!target&&layout!=1)continue;
    auto launch=[&](bool cand){
       const bool compact=short0||(cand&&target&&variant==15);
       auto fn=compact?master::score_mma_kernel<H,R,2>:master::score_mma_kernel<H,R,8>;
       if(cand&&variant==14){
          if(target)fn=r14f::score_mma_kernel<H,R,8,true>;
          else fn=compact?r14f::score_mma_kernel<H,R,2>:r14f::score_mma_kernel<H,R,8>;
       }
       int t=compact?128:512;
       dim3 grid((N+t-1)/t,groups*batch);
       fn<<<grid,128,0,s>>>(q.p,weight.p,.125f,H,pos.p,T,0,T,groups,a,keys.p,k,dst.p,N);
    };
    std::vector<float> gold;
    check(launch,[&](bool cand){
       auto y=dst.get();if(!cand)gold=y;else compare(y,gold);dst.reset();
    });
    for(int col=0;col<rows;col++){
       int binding=ii[col/T],end=pp[col]+1;
       if(end<=k)end=0;
       for(int j=0;j<end;j++){
          if(j>2&&j+2<end&&j%137!=0&&j%511!=0)continue;
          int slot=layout==1?tt[binding*pages+j/64]*64+j%64:binding*cap+j%cap;
          double want=0;
          for(int h=0;h<H;h++){
             double dot=0;
             for(int d=0;d<D;d++)dot+=double(float(qa[(col*H+h)*D+d]))*float(ka[slot*D+d]);
             want+=.125*double(float(wa[col*H+h]))*std::max(0.,dot);
          }
          VALID(std::abs(want-gold[col*N+j])<.000005);
       }
       for(int j=end;j<N;j++)VALID(!memcmp(&gold[col*N+j],"ZZZZ",4));
    }
    auto name="r"+std::to_string(variant)+"f";
    bench(name.c_str(),T,batch,H,N,layout+(target?4:0),rows*N>100000?6:15,launch);
 }
}
void run(){
 for(int layout:{0,1,2})for(int b:{1,3}){
   int i=0;
   for(int blocks:{12,16,17,sms/2,sms-1,sms,sms+1,3*sms/2,2*sms-1,2*sms,2*sms+1}){
     int n=std::max(2051,(blocks/b)*512-73-i++);
     if(n>101000)continue;
     trial<4,1>(2,b,n,layout);
     trial<8,1>(1,b,n,layout);
     trial<4,2>(8,b,n,layout);
     if(blocks>sms+1)continue;
     trial<4,4>(16,b,n,layout);
     trial<8,4>(6,b,n,layout);
     if(n<24000&&blocks<sms/2)trial<8,4>(13,b,n,layout);
   }
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");score::run();CK(cudaStreamDestroy(s));return 0;}
