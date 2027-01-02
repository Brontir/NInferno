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

constexpr int kDim=128;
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
__device__ __forceinline__ void ldmatrix_x2(unsigned& r0, unsigned& r1, unsigned addr) {
#if NINFERNO_FMA_MMA
    r0 = ldmatrix_fma(addr, 0);
    r1 = ldmatrix_fma(addr, 1);
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r0), "=r"(r1)
                 : "r"(addr));
#endif
}
template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
constexpr int kHeads=4,kPagePools=16,kTopPools=512,kQwen4QsaRotaryDim=64;
constexpr int kPool=4,kQwen4QsaMaxSparseRows=16;
struct RowsView {
    const std::int32_t* positions;
    const std::int32_t* rope;
    const std::int32_t* valid; // null: every row live
    const std::int32_t* table_rows;
    int width;
    int batch;
    int axes;
    int group = 0; // rows a group of the union-sparse attention (0: min(width, 16))
    int first_group = 0; // the group a launch starts at (its grid counts from there)
};

struct SelectionView {
    float* scores;
    std::uint32_t* row_blocks;
    int pools;
    int blocks;
    int words;
    int score_rows; // rows the scores hold: rows [row0, row0 + score_rows) of every sequence
    int row0 = 0;   // the tile the index Op scores and selects (#1577)
};

__device__ __forceinline__ int live_rows(const RowsView& rows, int b) {
    return rows.valid ? max(0, min(rows.width, rows.valid[b])) : rows.width;
}

__device__ __forceinline__ int rope_position(const RowsView& rows, int i, int b, int axis) {
    return rows.rope[(axis * rows.batch + b) * rows.width + i];
}
constexpr float kInvSqrtDim    = 0.08838834764831845F; // 1 / sqrt(128)
constexpr int kMaxCommitLayers = 16;

struct CacheView {
    __nv_bfloat16* pooled;
    const std::int32_t* tables;
    __nv_bfloat16* tail_keys;
    std::int32_t* tail_positions;
    int table_stride;
};

__device__ __forceinline__ const std::int32_t* table_of(const CacheView& cache, int table_row) {
    return cache.tables + static_cast<std::int64_t>(table_row) * cache.table_stride;
}

__device__ __forceinline__ std::int64_t pooled_row(const std::int32_t* table, int pool) {
    return (static_cast<std::int64_t>(table[pool / kPagePools]) * kPagePools + pool % kPagePools) *
           kDim;
}

struct RopeFrequencies {
    double inverse[kQwen4QsaRotaryDim / 2]; // theta^(-2i/64), formed on the host in FP64
};

// Lane i holds the NeoX pair (i, i+32). Reduce the phase before converting to FP32.
__device__ __forceinline__ void qsa_phase(int position, const RopeFrequencies& freq, int lane,
                                          float& s, float& c) {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double angle      = static_cast<double>(position) * freq.inverse[lane];
    const double reduced    = fma(-rint(angle * (1.0 / kTwoPi)), kTwoPi, angle);
    sincosf(static_cast<float>(reduced), &s, &c);
}
// Sum of one value per thread over a 128-thread block; every thread gets the total.
__device__ __forceinline__ float block128_sum(float x, float* scratch) {
    x              = warp_sum(x);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    return scratch[0] + scratch[1] + scratch[2] + scratch[3];
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__==1200
#define NINFERNO_BUILD_ARCH 120
#else
#define NINFERNO_BUILD_ARCH 80
#endif
inline constexpr int kScorePools = 64; // pools a step

// The scores on tensor cores: pooled keys and queries in BF16, FP32 sums over the 128 values in
// one order, so a score's bytes follow its row and pool alone. Grid (ceil(blocks / (64 Steps)),
// ceil(W / R), B): a CTA scores R rows against Steps tiles of 64 pools, one tile ahead in flight;
// a warp takes 16 pools of a tile. The keys are the MMA's rows, two rows' four heads its columns.
template <int R, bool Split = false, bool Slab = false>
__global__ void __launch_bounds__(kScorePools * 2)
    qsa_score_kernel(const float* __restrict__ query, RowsView rows, CacheView cache,
                     SelectionView sel, int steps) {
    static_assert(R % 2 == 0);
    // The short launches always take one step. Each warp scores exactly
    // one physical page, so it can also stage that page with one lookup.
#    if NINFERNO_BUILD_ARCH == 120
    constexpr bool single = R <= 8;
#    else
    constexpr bool single = false;
#    endif
    static_assert(kPagePools == 16 && kDim == 128);
    if constexpr (single) steps = 1;
    __shared__ __align__(16) uint4 qs[R * kHeads][kDim / 8],
        ks[single ? 1 : 2][kScorePools][kDim / 8];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, b = blockIdx.z;
    const int in = lane & 7, matrix = lane >> 3, gid = lane >> 2, lid = lane & 3;
    const int i0 = sel.row0 + blockIdx.y * R, first = rows.positions[b * rows.width];
#    if NINFERNO_BUILD_ARCH == 120
    const int stop = min(live_rows(rows, b), sel.row0 + sel.score_rows);
    const int here = min(R, stop - i0);
    // Keep the original tile's score footprint even across the all-pools boundary.
    const int visible = (first + (Split ? stop : i0 + here)) / kPool;
#    else
    const int here    = min(R, min(live_rows(rows, b), sel.row0 + sel.score_rows) - i0);
    const int visible = (first + i0 + here) / kPool; // by the tile's last live row
#    endif
    int j0            = blockIdx.x * steps * kScorePools;
    // Up to 512 pools every one is selected.
    if (here <= 0 || visible <= kTopPools || j0 >= visible) return;
    const int end             = min(visible, j0 + steps * kScorePools);
    const std::int32_t* table = table_of(cache, rows.table_rows[b]);
    // The rows of an ldmatrix fragment on the eight 16-byte columns of the banks.
    // Eight steps of four pages fit in one warp. Clamp the table
    // addresses even for lanes outside a partial final stage.
    int page_base = 0;
    if constexpr (Slab) page_base = table[min(j0 / kPagePools + lane, (end - 1) / kPagePools)];
    const int initial = j0;
    const auto issue  = [&](int stage, int from) {
        if constexpr (Slab) {
            const int first_pool = from + warp * kPagePools;
            // A trailing warp may have no live pools. Keep the table access
            // inside the live prefix and finish the page with its last key.
            const int physical =
                __shfl_sync(0xffffffffU, page_base, (first_pool - initial) / kPagePools);
            const auto* page =
                cache.pooled + static_cast<std::int64_t>(physical) * kPagePools * kDim;
            const int last = max(0, end - 1 - first_pool);
#    pragma unroll
            for (int i = 0; i < kPagePools / 2; ++i) {
                const int p = 2 * i + (lane >> 4), c = lane & 15;
                cp_async<16>(&ks[stage][warp * kPagePools + p][c ^ (p & 7)],
                             page + min(p, last) * kDim + c * 8);
            }
        } else {
            for (int e = tid; e < kScorePools * (kDim / 8); e += kScorePools * 2) {
                const int p = e / (kDim / 8), c = e % (kDim / 8);
                cp_async<16>(&ks[stage][p][c ^ (p & 7)],
                             cache.pooled + pooled_row(table, min(from + p, end - 1)) + c * 8);
            }
        }
    };
    if constexpr (single) {
        const int from = j0 + warp * kPagePools;
        // A trailing warp may have no live pools. Keep the table access
        // inside the live prefix and finish the page with its last key.
        const auto* page = cache.pooled + pooled_row(table, min(from, end - 1) & ~(kPagePools - 1));
        const int last   = max(0, end - 1 - from);
#    pragma unroll
        for (int i = 0; i < kPagePools / 2; ++i) {
            const int p = 2 * i + (lane >> 4), c = lane & 15;
            cp_async<16>(&ks[0][warp * kPagePools + p][c ^ (p & 7)],
                         page + min(p, last) * kDim + c * 8);
        }
        cp_commit();
    } else {
        issue(0, j0);
        cp_commit();
        if (j0 + kScorePools < end) issue(1, j0 + kScorePools);
        cp_commit();
    }
    const float* q = query + (static_cast<std::int64_t>(b) * rows.width + i0) * kHeads * kDim;
    for (int e = tid; e < R * kHeads * (kDim / 8); e += kScorePools * 2) {
        const int h = e / (kDim / 8), c = e % (kDim / 8);
        const bool live = h < here * kHeads;
        const float4 lo = live ? load_vec<float4>(q + e * 8) : float4{},
                     hi = live ? load_vec<float4>(q + e * 8 + 4) : float4{};
        const __nv_bfloat162 v[4]{
            __floats2bfloat162_rn(lo.x, lo.y), __floats2bfloat162_rn(lo.z, lo.w),
            __floats2bfloat162_rn(hi.x, hi.y), __floats2bfloat162_rn(hi.z, hi.w)};
        qs[h][c ^ (h & 7)] = make_uint4(load_vec<unsigned>(v), load_vec<unsigned>(v + 1),
                                        load_vec<unsigned>(v + 2), load_vec<unsigned>(v + 3));
    }
    for (int stage = 0; j0 < end; j0 += kScorePools, stage ^= 1) {
        cp_wait<single ? 0 : 1>();
        __syncthreads();
        float acc[R / 2][4]{};
#    pragma unroll
        for (int k = 0; k < kDim / 16; ++k) {
            unsigned a[4], x[2];
            const int key = warp * 16 + (matrix & 1) * 8 + in;
            ldmatrix_x4(a[0], a[1], a[2], a[3],
                        smem_addr(&ks[stage][key][(k * 2 + (matrix >> 1)) ^ in]));
#    pragma unroll
            for (int n = 0; n < R / 2; ++n) {
                ldmatrix_x2(x[0], x[1], smem_addr(&qs[n * 8 + in][(k * 2 + (matrix & 1)) ^ in]));
                mma_bf16(acc[n][0], acc[n][1], acc[n][2], acc[n][3], a[0], a[1], a[2], a[3], x[0],
                         x[1]);
            }
        }
        // Two lanes hold a row's four heads for pools gid and gid + 8, and store one each.
        const int j = j0 + warp * 16 + gid + (lid & 1) * 8;
#    pragma unroll
        for (int n = 0; n < R / 2; ++n) {
            const auto part = [](float dot0, float dot1) {
                // Splitting the original eight-row tile must preserve its contraction.
                // The two-row kernel can round the other product first on sm_120.
                if constexpr (Split)
                    return fmaf(fmaxf(dot0, 0.0F), kInvSqrtDim,
                                __fmul_rn(fmaxf(dot1, 0.0F), kInvSqrtDim));
                return fmaxf(dot0, 0.0F) * kInvSqrtDim + fmaxf(dot1, 0.0F) * kInvSqrtDim;
            };
            const float near = part(acc[n][0], acc[n][1]), far = part(acc[n][2], acc[n][3]);
            const float own = lid & 1 ? far : near;
            const float s   = own + __shfl_xor_sync(0xffffffffU, lid & 1 ? near : far, 1);
            const int r = n * 2 + (lid >> 1), rank = first + i0 + r;
            if (r < here && j < end)
                sel.scores[(static_cast<std::int64_t>(b) * sel.score_rows + i0 - sel.row0 + r) *
                               sel.pools +
                           j] = j < (rank + 1) / kPool ? s : -INFINITY;
        }
        if constexpr (single) break;
        __syncthreads();
        if (j0 + 2 * kScorePools < end) issue(stage, j0 + 2 * kScorePools);
        cp_commit();
    }
}

constexpr int kSelectThreads = 1024;
constexpr int kSelectWarps   = kSelectThreads / 32;
constexpr int kRadixBins     = 4096;

// The CTA has exactly 32 warps. Each warp scans the same vector of 32 warp totals.
// The callers separate successive uses of warp_totals with a block barrier.
template <bool RegisterRows = false>
__device__ __forceinline__ int block_inclusive_scan(int x, int* warp_totals, int& total) {
    static_assert(kSelectWarps == 32);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#pragma unroll
    for (int d = 1; d < 32; d *= 2) {
        const int y = __shfl_up_sync(0xffffffffU, x, d);
        if (lane >= d) x += y;
    }
    if (lane == 31) warp_totals[warp] = x;
    __syncthreads();
    int t = warp_totals[lane];
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        total = __reduce_add_sync(0xffffffffU, t);
        return x + __reduce_add_sync(0xffffffffU, lane < warp ? t : 0);
    } else
#endif
    {
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, t, d);
            if (lane >= d) t += y;
        }
        total            = __shfl_sync(0xffffffffU, t, 31);
        const int before = __shfl_sync(0xffffffffU, t, (warp + 31) & 31);
        return x + (warp ? before : 0);
    }
}

// Adjacent bins form a single vector load per thread. Only the owner of the
// boundary inspects individual counts. If there are fewer votes than k the
// caller handles zero scores without reading result.
template <bool RegisterRows>
__device__ __forceinline__ int find_bin(const int* hist, int bins, int k, int* warp_totals,
                                        int* result) {
    const int tid = threadIdx.x;
    if (bins == 256) {
        if (tid < 32) {
            const int top   = bins - 8 * tid;
            const int4 a    = *reinterpret_cast<const int4*>(hist + top - 8);
            const int4 b    = *reinterpret_cast<const int4*>(hist + top - 4);
            const int local = (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
            int incl        = local;
#pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (tid >= d) incl += y;
            }
            int above = incl - local;
            if (above < k && k <= incl) {
                for (int e = 1; e <= 8; ++e) {
                    const int c = hist[top - e];
                    if (above + c >= k) {
                        result[0] = top - e;
                        result[1] = k - above;
                        result[2] = c;
                        break;
                    }
                    above += c;
                }
            }
        }
        __syncthreads();
        return 0; // No vote total is needed after the first digit.
    }
    const int per = bins / kSelectThreads;
    const int top = bins - tid * per;
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    if constexpr (RegisterRows) {
        int4 v;
        if (per == 4) {
            v = *reinterpret_cast<const int4*>(hist + top - 4);
        } else {
            const int2 z = *reinterpret_cast<const int2*>(hist + top - 2);
            v            = make_int4(0, 0, z.x, z.y);
        }
        const int local = (v.x + v.y) + (v.z + v.w);
        // Only the warp containing the requested rank needs its lane prefixes.
        const int lane = tid & 31, warp = tid >> 5;
        const int group = __reduce_add_sync(0xffffffffU, local);
        if (lane == 0) warp_totals[warp] = group;
        __syncthreads();
        const int votes  = warp_totals[lane];
        const int before = __reduce_add_sync(0xffffffffU, lane < warp ? votes : 0);
        const int total  = __reduce_add_sync(0xffffffffU, votes);
        if (before < k && k <= before + group) {
            int incl = local;
#    pragma unroll
            for (int d = 1; d < 32; d *= 2) {
                const int y = __shfl_up_sync(0xffffffffU, incl, d);
                if (lane >= d) incl += y;
            }
            const int above = before + incl - local;
            if (above < k && k <= before + incl) {
                // Counts run from high to low as w, z, y, x.
                // A two-bin load always resolves in the first pair.
                int rem        = k - above;
                const bool low = rem > v.w + v.z;
                rem -= low ? v.w + v.z : 0;
                const int hi_count = low ? v.y : v.w;
                const int lo_count = low ? v.x : v.z;
                const bool tail    = rem > hi_count;
                result[0]          = top - 1 - int(tail) - 2 * int(low);
                result[1]          = rem - (tail ? hi_count : 0);
                result[2]          = tail ? lo_count : hi_count;
            }
        }
        __syncthreads();
        return total;
    }
#endif
    int local = 0;
    if (per == 4) {
        const int4 v = *reinterpret_cast<const int4*>(hist + top - 4);
        local        = (v.x + v.y) + (v.z + v.w);
    } else if (per == 2) {
        const int2 v = *reinterpret_cast<const int2*>(hist + top - 2);
        local        = v.x + v.y;
    } else if (top > 0) {
        local = hist[top - 1];
    }
    int total        = 0;
    const int inclus = block_inclusive_scan(local, warp_totals, total);
    int above        = inclus - local;
    if (above < k && k <= inclus) {
        for (int e = 1; e <= per; ++e) {
            const int c = hist[top - e];
            if (above + c >= k) {
                result[0] = top - e;
                result[1] = k - above;
                result[2] = c;
                break;
            }
            above += c;
        }
    }
    __syncthreads();
    return total;
}

// The histogram is dead. Use its first 1024 words to hold the equality bitmap
// for one chunk of 32768 keys. bits already holds the strict winners.
template <bool RegisterRows>
__device__ __forceinline__ int fill_equal(unsigned* bits, const unsigned* equal, int words, int k,
                                          int* warp_totals) {
    const int tid = threadIdx.x, lane = tid & 31;
    __syncthreads();
    const unsigned mask = tid < words ? equal[tid] : 0U;
    const int count     = __popc(mask);
    int total           = 0;
    const int end       = block_inclusive_scan<RegisterRows>(count, warp_totals, total);
    const int take      = k - (end - count);
    unsigned selected   = take >= count ? mask : 0U;
    // At most one word needs clipping. Its warp ranks that word's bits in parallel.
    const bool split      = take > 0 && take < count;
    const unsigned owners = __ballot_sync(0xffffffffU, split);
    if (owners) {
        const int owner     = __ffs(owners) - 1;
        const unsigned word = __shfl_sync(0xffffffffU, mask, owner);
        const int need      = __shfl_sync(0xffffffffU, take, owner);
        const int before    = __popc(word & ((1U << lane) - 1U));
        const unsigned kept = __ballot_sync(0xffffffffU, before < need);
        if (split) selected = mask & kept;
    }
    if (tid < words) bits[tid] |= selected;
    return k - total;
}

// Scores are finite and >= 0 for visible pools (+0 for none positive), so their bits order them.
__device__ __forceinline__ unsigned score_key(float s) { return __float_as_uint(s); }

// One CTA selects one row. The register capacity bounds the number of keys held by
// a thread. Larger rows use the streaming path when the capacity is exhausted.
// Ties are resolved in pool order, even when the equality bitmap needs several chunks.
template <int kHeld, bool TieBallots = false, bool RegisterRows = (kHeld < 16)>
__global__ void __launch_bounds__(kSelectThreads)
    qsa_select_kernel(RowsView rows, SelectionView sel) {
    extern __shared__ __align__(16) unsigned char select_smem[];
    auto* hist = reinterpret_cast<int*>(select_smem);
    auto* bits = reinterpret_cast<std::uint32_t*>(hist + kRadixBins);
    __shared__ int warp_totals[kSelectWarps];
    __shared__ int found[3];
    const int tid = threadIdx.x, i = sel.row0 + blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width];
    std::uint32_t* row_out =
        sel.row_blocks + (static_cast<std::int64_t>(b) * width + i) * sel.words;
    const int end = i < live ? first + i + 1 : 0;
    const int nv  = end / kPool;
    if (nv <= kTopPools) {
        const int visible = nv + (end % kPool != 0);
        for (int w = tid; w < sel.words; w += kSelectThreads) {
            const int count = min(32, max(0, visible - w * 32));
            row_out[w]      = count == 32 ? 0xffffffffU : (1U << count) - 1U;
        }
        return;
    }
    const float* s =
        sel.scores + (static_cast<std::int64_t>(b) * sel.score_rows + i - sel.row0) * sel.pools;
    // Up to three radix passes (12, 11, 8 bits) find T, the 512th largest key, and how many
    // of the keys equal to T the selection takes. Up to kHeld keys per thread, the row's
    // keys stay in registers, loaded once for the passes.
    // A register-only launch is bounded by the selection's full capacity.
#if defined(NINFERNO_BUILD_ARCH) && NINFERNO_BUILD_ARCH >= 80
    const bool held = RegisterRows || nv <= kSelectThreads * kHeld;
#else
    const bool held = nv <= kSelectThreads * kHeld;
#endif
    unsigned keys[kHeld];
    if (held) {
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j = e * kSelectThreads + tid;
            keys[e]     = j < nv ? score_key(__ldcg(s + j)) : 0U;
        }
    }
    unsigned prefix = 0;
    int k           = kTopPools;
    int equal_total = 0;
    // Scores are >= 0: bit 31 is clear. 12 bits of exponent and mantissa first, so the
    // scores (a few binades) spread over many bins and the shared atomics rarely collide.
    constexpr int kShift[3] = {19, 8, 0};
    constexpr int kBits[3]  = {12, 11, 8};
#pragma unroll
    for (int pass = 0; pass < 3; ++pass) {
        const int bins = 1 << kBits[pass];
        for (int e = tid; e < bins; e += kSelectThreads) hist[e] = 0;
        __syncthreads();
        const unsigned high_mask = pass == 0 ? 0U : ~0U << (kShift[pass] + kBits[pass]);
        const auto count         = [&](int j, unsigned key) {
            if (j < nv && (pass != 0 || key != 0) && (key & high_mask) == prefix)
                atomicAdd(&hist[(key >> kShift[pass]) & (bins - 1)], 1);
        };
        if (held) {
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                if (e * kSelectThreads >= nv) break;
                count(e * kSelectThreads + tid, keys[e]);
            }
        } else {
            // Separate loads from their dependent votes. The last stripe
            // is predicated like the register-resident version.
            for (int base = 0; base < nv; base += 4 * kSelectThreads) {
                unsigned tile[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int j = base + r * kSelectThreads + tid;
                    tile[r]     = j < nv ? score_key(__ldcg(s + j)) : 0U;
                }
#pragma unroll
                for (int r = 0; r < 4; ++r) count(base + r * kSelectThreads + tid, tile[r]);
            }
        }
        __syncthreads();
        const int votes = find_bin<RegisterRows>(hist, bins, k, warp_totals, found);
        if (pass == 0 && votes <= kTopPools) {
            // Exactly k positives means that even subnormals win. Otherwise
            // the zero bucket fills the remaining places in pool order.
            prefix      = votes == kTopPools ? 1U : 0U;
            k           = kTopPools - votes;
            equal_total = votes == kTopPools ? 0 : nv - votes;
            break;
        }
        prefix |= static_cast<unsigned>(found[0]) << kShift[pass];
        k           = found[1];
        equal_total = found[2];
        // The next pass clears only hist. Its barriers precede reuse of found.
        // When the boundary bucket is exhausted its lower bound suffices.
        if (k == equal_total) break;
    }
    if (held && k == equal_total) {
        // Every key equal to T is taken: the selection is the keys >= T, in any order.
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j         = e * kSelectThreads + tid;
            const unsigned word = __ballot_sync(0xffffffffU, j < nv && keys[e] >= prefix);
            if ((tid & 31) == 0 && j < nv) bits[j >> 5] = word;
        }
    } else if (k == equal_total) {
        // A long row spills out of the register tile. A warp re-reads one consecutive
        // word of pools, with no first pass to count ties and no per-pool atomics.
        const int lane = tid & 31;
        for (int base = tid - lane; base < nv; base += kSelectThreads) {
            const int j         = base + lane;
            const bool take     = j < nv && score_key(__ldcg(s + j)) >= prefix;
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0) bits[base >> 5] = word;
        }
    } else if (TieBallots && held) {
        // In the small kernels each warp contributes one word per
        // register. Resolve ties in increasing word and lane order.
        const int lane     = tid & 31;
        const int warp     = tid >> 5;
        const unsigned eq0 = __ballot_sync(0xffffffffU, tid < nv && keys[0] == prefix);
        unsigned eq1       = 0;
        if constexpr (kHeld == 2) {
            eq1 = __ballot_sync(0xffffffffU, tid + kSelectThreads < nv && keys[1] == prefix);
        }
        // Two independent counts. Neither can exceed 1024.
        if (lane == 31) warp_totals[warp] = __popc(eq0) | (__popc(eq1) << 16);
        __syncthreads();
        int incl = warp_totals[lane];
#pragma unroll
        for (int d = 1; d < 32; d *= 2) {
            const int y = __shfl_up_sync(0xffffffffU, incl, d);
            if (lane >= d) incl += y;
        }
        int prior = __shfl_sync(0xffffffffU, incl, (warp + 31) & 31);
        if (warp == 0) prior = 0;
        const int all = __shfl_sync(0xffffffffU, incl, 31);
#pragma unroll
        for (int e = 0; e < kHeld; ++e) {
            const int j     = e * kSelectThreads + tid;
            const int base  = e == 0 ? prior & 65535 : (all & 65535) + (prior >> 16);
            const int local = __popc((e == 0 ? eq0 : eq1) & ((1U << lane) - 1));
            const bool take =
                j < nv && (keys[e] > prefix || (keys[e] == prefix && base + local < k));
            const unsigned word = __ballot_sync(0xffffffffU, take);
            if (lane == 0 && j < nv) bits[j >> 5] = word;
        }
    } else {
        auto* equal     = reinterpret_cast<unsigned*>(hist);
        const int lane  = tid & 31;
        const int warp  = tid >> 5;
        const int words = (nv + 31) >> 5;
        const auto mark = [&](int w, int j, unsigned key, unsigned* dst) {
            const unsigned gt = __ballot_sync(0xffffffffU, j < nv && key > prefix);
            const unsigned eq = __ballot_sync(0xffffffffU, j < nv && key == prefix);
            if (lane == 0) {
                dst[w]   = gt;
                equal[w] = eq;
            }
        };
        if (held) {
            static_assert(kHeld <= 32);
#pragma unroll
            for (int e = 0; e < kHeld; ++e) {
                const int w = e * kSelectWarps + warp;
                if (w < words) mark(w, e * kSelectThreads + tid, keys[e], bits);
            }
            fill_equal<RegisterRows>(bits, equal, words, k, warp_totals);
        } else {
            for (int base = 0; base < words; base += kSelectThreads) {
                const int len = min(kSelectThreads, words - base);
                for (int w = warp; w < len; w += kSelectWarps) {
                    const int j = (base + w) * 32 + lane;
                    mark(w, j, j < nv ? score_key(__ldcg(s + j)) : 0U, bits + base);
                }
                k = fill_equal<RegisterRows>(bits + base, equal, len, k, warp_totals);
                __syncthreads();
            }
        }
    }
    // Every visible word has one writer. Publish the unfinished pool and the
    // invisible tail here rather than initializing and correcting shared bits.
    __syncthreads();
    for (int w = tid; w < sel.words; w += kSelectThreads) {
        unsigned word = w * 32 < nv ? bits[w] : 0U;
        if (end % kPool != 0 && w == (nv >> 5)) word |= 1U << (nv & 31);
        row_out[w] = word;
    }
}

namespace v10 {
// A QSA row of at most 8192 pools cannot carry between the two
// 16-bit counts of a packed histogram word, even after aggregating
// any subset of its bins. A single thread then resolves the final pair.
template<int Keys>
__global__ void __launch_bounds__(256) qsa_halfcount_kernel(RowsView rows,SelectionView sel){
 constexpr int threads=256,warps=threads/32,words=warps*Keys;
 static_assert(threads*Keys==4096||threads*Keys==8192);
 __shared__ unsigned hist[1<<(11-1)];
 __shared__ int totals[warps],found[3];
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 const int row=sel.row0+blockIdx.x,b=blockIdx.y;
 const int end=row<live_rows(rows,b)?rows.positions[b*rows.width]+row+1:0;
 const int nv=end/kPool;
 auto* out=sel.row_blocks+(std::int64_t(b)*rows.width+row)*sel.words;
 const auto* src=sel.scores+(std::int64_t(b)*sel.score_rows+blockIdx.x)*sel.pools;
 if(nv<=kTopPools){
    for(int w=tid;w<sel.words;w+=threads){
       const int n=min(32,max(0,nv+(end%kPool!=0)-32*w));
       out[w]=n==32?~0U:(1U<<n)-1;
    }
    return;
 }
 unsigned keys[Keys];
#pragma unroll
 for(int r=0;r<Keys;++r){
   int j=tid+r*threads;
   keys[r]=j<nv?score_key(__ldcg(src+j)):0;
 }
 int rank=kTopPools,eq=0;
 unsigned prefix=0;
#pragma unroll
 for(int pass=0;pass<3;++pass){
   constexpr int topbits=11;
   const int shift=pass==0?31-topbits:pass==1?10:0;
   const int width=pass==0?topbits:pass==1?21-topbits:10;
   const unsigned mask=pass==0?0U:~0U<<(width+shift);
   const int pairs=1<<(width-1);
#pragma unroll
   for(int i=tid;i<pairs;i+=threads)hist[i]=0;
   __syncthreads();
#pragma unroll
   for(int r=0;r<Keys;++r){
     unsigned key=keys[r];
     if(key!=0&&(key&mask)==prefix){
       unsigned index=(key>>shift)&(2*pairs-1);
       const unsigned lanes=__activemask();
       const unsigned members=__match_any_sync(lanes,index);
       if(lane==__ffs(members)-1)atomicAdd(hist+(index>>1),unsigned(__popc(members))<<((index&1)*16));
     }
   }
   __syncthreads();
   const int count=pairs/threads;
   const int top=pairs-tid*count;
   unsigned pair=0;
#pragma unroll
   for(int i=1;i<=8;++i)if(i<=count)pair+=hist[top-i];
   int local=(pair&65535)+(pair>>16);
   int votes=__reduce_add_sync(0xffffffffU,local);
   if(!lane)totals[warp]=votes;
   __syncthreads();
   int x=lane<warps?totals[lane]:0;
   const int before=__reduce_add_sync(0xffffffffU,lane<warp?x:0);
   if(pass==0){
      int positive=__reduce_add_sync(0xffffffffU,x);
      if(positive<=rank){
       rank-=positive; prefix=rank?0U:1U;eq=rank?nv-positive:0;break;
      }
   }
   if(before<rank&&rank<=before+votes){
      int sum=local;
#pragma unroll
      for(int d=1;d<32;d*=2){int inc=__shfl_up_sync(0xffffffffU,sum,d);if(lane>=d)sum+=inc;}
      int need=rank-before-sum+local;
      if(need>0&&need<=local){
#pragma unroll
       for(int i=1;i<=8;++i){
         if(i>count)break;
         unsigned v=hist[top-i];
         int high=v>>16,low=v&65535;
         if(need<=high+low){
            found[0]=2*(top-i)+(need<=high);
            found[1]=need<=high?need:need-high;
            found[2]=need<=high?high:low;
            break;
         }
         need-=high+low;
       }
      }
   }
   __syncthreads();
   prefix|=unsigned(found[0])<<shift;rank=found[1];eq=found[2];
   if(eq==rank)break;
 }
 // Only complete-pool equality enters the ordered prefix. A partial
 // final pool may need one more word beyond the complete pool capacity.
 __shared__ unsigned win[words],ties[words];
#pragma unroll
 for(int r=0;r<Keys;++r){
    const int j=tid+threads*r,word=warp+warps*r;
    const unsigned bits=__ballot_sync(0xffffffffU,j<nv&&(keys[r]>prefix||(rank==eq&&keys[r]==prefix)));
    const unsigned tied=__ballot_sync(0xffffffffU,j<nv&&keys[r]==prefix);
    if(!lane){win[word]=bits;ties[word]=tied;}
 }
 __syncthreads();
 unsigned bits=tid<words?win[tid]:0U;
 unsigned mask=0;
 int n=0,inclusive=0;
 if(eq!=rank&&tid<words){
   mask=ties[tid];
   n=__popc(mask);
   inclusive=n;
#pragma unroll
   for(int d=1;d<32;d*=2){int x=__shfl_up_sync(0xffffffffU,inclusive,d);if(lane>=d)inclusive+=x;}
   if(lane==31)totals[warp]=inclusive;
 }
 if(eq!=rank){
   __syncthreads();
   if(tid<words){
     int x=lane<warp?totals[lane]:0;
     int before=__reduce_add_sync(0xffffffffU,x)+inclusive-n;
     int keep=rank-before;
     if(keep>=n)bits|=mask;
     else if(keep>0){
       unsigned left=mask;
       for(int i=0;i<keep;++i)left&=left-1;
       bits|=mask^left;
     }
   }
 }
 if(end%kPool&&tid==nv/32)bits|=1U<<(nv%32);
 if(tid<sel.words)out[tid]=bits;
 if(!tid&&sel.words>threads)out[threads]=nv==threads*32&&end%kPool?1U:0U;
}

}
namespace v11 {
// A QSA row of at most 8192 pools cannot carry between the two
// 16-bit counts of a packed histogram word, even after aggregating
// any subset of its bins. A single thread then resolves the final pair.
template<int Keys>
__global__ void __launch_bounds__(256) qsa_halfcount_kernel(RowsView rows,SelectionView sel){
 constexpr int threads=256,warps=threads/32,words=warps*Keys;
 static_assert(threads*Keys==4096||threads*Keys==8192);
 __shared__ unsigned hist[1<<(11-1)];
 __shared__ int totals[warps],found[3];
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 const int row=sel.row0+blockIdx.x,b=blockIdx.y;
 const int end=row<live_rows(rows,b)?rows.positions[b*rows.width]+row+1:0;
 const int nv=end/kPool;
 auto* out=sel.row_blocks+(std::int64_t(b)*rows.width+row)*sel.words;
 const auto* src=sel.scores+(std::int64_t(b)*sel.score_rows+blockIdx.x)*sel.pools;
 if(nv<=kTopPools){
    for(int w=tid;w<sel.words;w+=threads){
       const int n=min(32,max(0,nv+(end%kPool!=0)-32*w));
       out[w]=n==32?~0U:(1U<<n)-1;
    }
    return;
 }
 unsigned keys[Keys];
#pragma unroll
 for(int r=0;r<Keys;++r){
   int j=tid+r*threads;
   keys[r]=j<nv?score_key(__ldcg(src+j)):0;
 }
 int rank=kTopPools,eq=0;
 unsigned prefix=0;
#pragma unroll
 for(int pass=0;pass<3;++pass){
   constexpr int topbits=11;
   const int shift=pass==0?31-topbits:pass==1?10:0;
   const int width=pass==0?topbits:pass==1?21-topbits:10;
   const unsigned mask=pass==0?0U:~0U<<(width+shift);
   const int pairs=1<<(width-1);
#pragma unroll
   for(int i=tid;i<pairs;i+=threads)hist[i]=0;
   __syncthreads();
#pragma unroll
   for(int r=0;r<Keys;++r){
     unsigned key=keys[r];
     if(key!=0&&(key&mask)==prefix){
       unsigned index=(key>>shift)&(2*pairs-1);
       const unsigned lanes=__activemask();
       int same;
       __match_all_sync(lanes,index,&same);
       if(!same||lane==__ffs(lanes)-1)
         atomicAdd(hist+(index>>1),(same?unsigned(__popc(lanes)):1U)<<((index&1)*16));
     }
   }
   __syncthreads();
   const int count=pairs/threads;
   const int top=pairs-tid*count;
   unsigned pair=0;
#pragma unroll
   for(int i=1;i<=8;++i)if(i<=count)pair+=hist[top-i];
   int local=(pair&65535)+(pair>>16);
   int votes=__reduce_add_sync(0xffffffffU,local);
   if(!lane)totals[warp]=votes;
   __syncthreads();
   int x=lane<warps?totals[lane]:0;
   const int before=__reduce_add_sync(0xffffffffU,lane<warp?x:0);
   if(pass==0){
      int positive=__reduce_add_sync(0xffffffffU,x);
      if(positive<=rank){
       rank-=positive; prefix=rank?0U:1U;eq=rank?nv-positive:0;break;
      }
   }
   if(before<rank&&rank<=before+votes){
      int sum=local;
#pragma unroll
      for(int d=1;d<32;d*=2){int inc=__shfl_up_sync(0xffffffffU,sum,d);if(lane>=d)sum+=inc;}
      int need=rank-before-sum+local;
      if(need>0&&need<=local){
#pragma unroll
       for(int i=1;i<=8;++i){
         if(i>count)break;
         unsigned v=hist[top-i];
         int high=v>>16,low=v&65535;
         if(need<=high+low){
            found[0]=2*(top-i)+(need<=high);
            found[1]=need<=high?need:need-high;
            found[2]=need<=high?high:low;
            break;
         }
         need-=high+low;
       }
      }
   }
   __syncthreads();
   prefix|=unsigned(found[0])<<shift;rank=found[1];eq=found[2];
   if(eq==rank)break;
 }
 // Only complete-pool equality enters the ordered prefix. A partial
 // final pool may need one more word beyond the complete pool capacity.
 __shared__ unsigned win[words],ties[words];
#pragma unroll
 for(int r=0;r<Keys;++r){
    const int j=tid+threads*r,word=warp+warps*r;
    const unsigned bits=__ballot_sync(0xffffffffU,j<nv&&(keys[r]>prefix||(rank==eq&&keys[r]==prefix)));
    const unsigned tied=__ballot_sync(0xffffffffU,j<nv&&keys[r]==prefix);
    if(!lane){win[word]=bits;ties[word]=tied;}
 }
 __syncthreads();
 unsigned bits=tid<words?win[tid]:0U;
 unsigned mask=0;
 int n=0,inclusive=0;
 if(eq!=rank&&tid<words){
   mask=ties[tid];
   n=__popc(mask);
   inclusive=n;
#pragma unroll
   for(int d=1;d<32;d*=2){int x=__shfl_up_sync(0xffffffffU,inclusive,d);if(lane>=d)inclusive+=x;}
   if(lane==31)totals[warp]=inclusive;
 }
 if(eq!=rank){
   __syncthreads();
   if(tid<words){
     int x=lane<warp?totals[lane]:0;
     int before=__reduce_add_sync(0xffffffffU,x)+inclusive-n;
     int keep=rank-before;
     if(keep>=n)bits|=mask;
     else if(keep>0){
       unsigned left=mask;
       for(int i=0;i<keep;++i)left&=left-1;
       bits|=mask^left;
     }
   }
 }
 if(end%kPool&&tid==nv/32)bits|=1U<<(nv%32);
 if(tid<sel.words)out[tid]=bits;
 if(!tid&&sel.words>threads)out[threads]=nv==threads*32&&end%kPool?1U:0U;
}

}
namespace v12 {
// A QSA row of at most 8192 pools cannot carry between the two
// 16-bit counts of a packed histogram word, even after aggregating
// any subset of its bins. A single thread then resolves the final pair.
template<int Keys>
__global__ void __launch_bounds__(512) qsa_halfcount_kernel(RowsView rows,SelectionView sel){
 constexpr int threads=512,warps=threads/32,words=warps*Keys;
 static_assert(threads*Keys==4096||threads*Keys==8192);
 __shared__ unsigned hist[1<<(11-1)];
 __shared__ int totals[warps],found[3];
 const int tid=threadIdx.x,warp=tid>>5,lane=tid&31;
 const int row=sel.row0+blockIdx.x,b=blockIdx.y;
 const int end=row<live_rows(rows,b)?rows.positions[b*rows.width]+row+1:0;
 const int nv=end/kPool;
 auto* out=sel.row_blocks+(std::int64_t(b)*rows.width+row)*sel.words;
 const auto* src=sel.scores+(std::int64_t(b)*sel.score_rows+blockIdx.x)*sel.pools;
 if(nv<=kTopPools){
    for(int w=tid;w<sel.words;w+=threads){
       const int n=min(32,max(0,nv+(end%kPool!=0)-32*w));
       out[w]=n==32?~0U:(1U<<n)-1;
    }
    return;
 }
 unsigned keys[Keys];
#pragma unroll
 for(int r=0;r<Keys;++r){
   int j=tid+r*threads;
   keys[r]=j<nv?score_key(__ldcg(src+j)):0;
 }
 int rank=kTopPools,eq=0;
 unsigned prefix=0;
#pragma unroll
 for(int pass=0;pass<3;++pass){
   constexpr int topbits=11;
   const int shift=pass==0?31-topbits:pass==1?10:0;
   const int width=pass==0?topbits:pass==1?21-topbits:10;
   const unsigned mask=pass==0?0U:~0U<<(width+shift);
   const int pairs=1<<(width-1);
#pragma unroll
   for(int i=tid;i<pairs;i+=threads)hist[i]=0;
   __syncthreads();
#pragma unroll
   for(int r=0;r<Keys;++r){
     unsigned key=keys[r];
     if(key!=0&&(key&mask)==prefix){
       unsigned index=(key>>shift)&(2*pairs-1);
       const unsigned lanes=__activemask();
       int same;
       __match_all_sync(lanes,index,&same);
       if(!same||lane==__ffs(lanes)-1)
         atomicAdd(hist+(index>>1),(same?unsigned(__popc(lanes)):1U)<<((index&1)*16));
     }
   }
   __syncthreads();
   const int count=pairs/threads;
   const int top=pairs-tid*count;
   unsigned pair=0;
#pragma unroll
   for(int i=1;i<=8;++i)if(i<=count)pair+=hist[top-i];
   int local=(pair&65535)+(pair>>16);
   int votes=__reduce_add_sync(0xffffffffU,local);
   if(!lane)totals[warp]=votes;
   __syncthreads();
   int x=lane<warps?totals[lane]:0;
   const int before=__reduce_add_sync(0xffffffffU,lane<warp?x:0);
   if(pass==0){
      int positive=__reduce_add_sync(0xffffffffU,x);
      if(positive<=rank){
       rank-=positive; prefix=rank?0U:1U;eq=rank?nv-positive:0;break;
      }
   }
   if(before<rank&&rank<=before+votes){
      int sum=local;
#pragma unroll
      for(int d=1;d<32;d*=2){int inc=__shfl_up_sync(0xffffffffU,sum,d);if(lane>=d)sum+=inc;}
      int need=rank-before-sum+local;
      if(need>0&&need<=local){
#pragma unroll
       for(int i=1;i<=8;++i){
         if(i>count)break;
         unsigned v=hist[top-i];
         int high=v>>16,low=v&65535;
         if(need<=high+low){
            found[0]=2*(top-i)+(need<=high);
            found[1]=need<=high?need:need-high;
            found[2]=need<=high?high:low;
            break;
         }
         need-=high+low;
       }
      }
   }
   __syncthreads();
   prefix|=unsigned(found[0])<<shift;rank=found[1];eq=found[2];
   if(eq==rank)break;
 }
 // Only complete-pool equality enters the ordered prefix. A partial
 // final pool may need one more word beyond the complete pool capacity.
 __shared__ unsigned win[words],ties[words];
#pragma unroll
 for(int r=0;r<Keys;++r){
    const int j=tid+threads*r,word=warp+warps*r;
    const unsigned bits=__ballot_sync(0xffffffffU,j<nv&&(keys[r]>prefix||(rank==eq&&keys[r]==prefix)));
    const unsigned tied=__ballot_sync(0xffffffffU,j<nv&&keys[r]==prefix);
    if(!lane){win[word]=bits;ties[word]=tied;}
 }
 __syncthreads();
 unsigned bits=tid<words?win[tid]:0U;
 unsigned mask=0;
 int n=0,inclusive=0;
 if(eq!=rank&&tid<words){
   mask=ties[tid];
   n=__popc(mask);
   inclusive=n;
#pragma unroll
   for(int d=1;d<32;d*=2){int x=__shfl_up_sync(0xffffffffU,inclusive,d);if(lane>=d)inclusive+=x;}
   if(lane==31)totals[warp]=inclusive;
 }
 if(eq!=rank){
   __syncthreads();
   if(tid<words){
     int x=lane<warp?totals[lane]:0;
     int before=__reduce_add_sync(0xffffffffU,x)+inclusive-n;
     int keep=rank-before;
     if(keep>=n)bits|=mask;
     else if(keep>0){
       unsigned left=mask;
       for(int i=0;i<keep;++i)left&=left-1;
       bits|=mask^left;
     }
   }
 }
 if(end%kPool&&tid==nv/32)bits|=1U<<(nv%32);
 if(tid<sel.words)out[tid]=bits;
 if(!tid&&sel.words>threads)out[threads]=nv==threads*32&&end%kPool?1U:0U;
}

}

void trial(int pools,int W,int batch,int kind){
 const int row0=kind==1?13:0;
 const int cols=row0+W,words=(pools+32)/32;
 const int n=batch*cols,pages=(pools+15)/16;
 const bool active=W*batch>=3*sms;
 Buf<int> pos(n),valid(batch),indices(batch),table(batch*pages);
 Buf<float> scores(size_t(W)*pools*batch),queries(size_t(n)*512);
 Buf<unsigned> out(n*words);
 Buf<B> keys(size_t(batch)*pages*16*128);
 std::vector<int> p(n),v(batch,cols),tab(table.n),id(batch);
 std::vector<unsigned> gold=blank<unsigned>(out.n);
 for(int b=0;b<batch;b++){
   id[b]=batch-1-b;
   for(int j=0;j<pages;++j)tab[id[b]*pages+j]=b*pages+pages-j-1;
   if(kind==2||kind==1)v[b]=row0+(b==0&&batch>1?W/3:W-1);
   for(int j=0;j<cols;++j)p[b*cols+j]=pools*4+(kind%4)-cols+j-b*2;
 }
 pos.up(p);valid.up(v);indices.up(id);table.up(tab);
 RowsView rows{pos.p,nullptr,(kind==1||kind==2)?valid.p:nullptr,indices.p,cols,batch,1};
 SelectionView sel{scores.p,out.p,pools,pools+1,words,W,row0};
 std::vector<float> x;
 if(kind==0||kind==1){
   auto q=vals<float>(queries.n,1.f);auto kv=vals<B>(keys.n,.8f);
   keys.up(kv);queries.up(q);
   CacheView cache{keys.p,table.p,nullptr,nullptr,pages};
   int blocks=(pools+64)/64,groups=(W+15)/16;
   int steps=std::clamp(blocks*groups*batch/(2*sms),1,8);
   cudaDeviceProp props{};CK(cudaGetDeviceProperties(&props,0));
   auto score=props.major==8&&props.minor==9&&steps>=4?qsa_score_kernel<16,false,true>:qsa_score_kernel<16>;
   score<<<dim3((blocks+steps-1)/steps,groups,batch),128,0,s>>>(queries.p,rows,cache,sel,steps);
   CK(cudaGetLastError());CK(cudaStreamSynchronize(s));x=scores.get();
   for(int b=0;b<batch;b++)for(int j=row0;j<v[b];j+=59){
     int live=(p[b*cols+j]+1)/4;if(live<=512)continue;
     int pool=(b*193+j*57)%live;
     double expected=0;
     int addr=(tab[pages*id[b]+pool/16]*16+pool%16)*128;
     for(int h=0;h<4;++h){
       double z=0;
       for(int d=0;d<128;++d)z+=double(float(B(q[(b*cols+j)*512+h*128+d])))*float(kv[addr+d]);
       expected+=std::max(0.,z)/sqrt(128.);
     }
     VALID(std::abs(x[(b*W+j-row0)*pools+pool]-expected)<.0001+.00001*expected);
   }
 }else{
   x.resize(scores.n);
   for(size_t i=0;i<x.size();++i){
     if(kind==2)x[i]=0;
     if(kind==3)x[i]=1;
     if(kind==4)x[i]=(rng()&7)?float(rng()&31):0;
     if(kind==6)x[i]=i%29!=0?1.f:2.f;
     if(kind==7)x[i]=1.f+float(rng()&31)*0x1p-22f;
     if(kind==5)x[i]=(rng()&7)?std::ldexp(float(1+rng()%1023),-148):0.f;
   }
   scores.up(x);
 }
 for(int b=0;b<batch;++b)for(int j=0;j<W;++j){
   const int r=row0+j,off=(b*cols+r)*words;
   std::fill_n(gold.data()+off,words,0U);
   if(r>=v[b])continue;
   const int end=p[b*cols+r]+1,nv=end/4;
   auto row=x.data()+(b*W+j)*pools;
   std::vector<int> idx(nv);
   for(int i=0;i<nv;++i)idx[i]=i;
   if(nv>512){
    std::stable_sort(idx.begin(),idx.end(),[&](int a,int b){return row[a]>row[b];});
    idx.resize(512);
   }
   if(end%4)idx.push_back(nv);
   for(int i:idx)gold[off+i/32]|=1U<<(i&31);
 }
 for(int variant:{10,11,12}){
 if(variant==10&&pools>4096)continue;
 auto launch=[&](bool cand){
   dim3 grid(W,batch);
   if(cand&&active){
      if(variant==10)v10::qsa_halfcount_kernel<16><<<grid,256,0,s>>>(rows,sel);
      else if(variant==11&&pools<=4096)v11::qsa_halfcount_kernel<16><<<grid,256,0,s>>>(rows,sel);
      else{
       auto fn=pools<=4096?v12::qsa_halfcount_kernel<8>:v12::qsa_halfcount_kernel<16>;
       fn<<<grid,512,0,s>>>(rows,sel);
      }
   }else{
    auto fn=pools<=4096?qsa_select_kernel<4>:qsa_select_kernel<8>;
    fn<<<grid,1024,(4096+words)*4,s>>>(rows,sel);
   }
 };
 check(launch,[&](bool){compare(gold,out.get());out.reset();});
 if(kind!=5)bench(("v"+std::to_string(variant)).c_str(),W,batch,sms,pools,kind,8,launch);
 }
}
void run(){
 for(int W:{3*sms,5*sms+2})for(int pools:{2049,3067,4096,4097,6621,8192})
  for(int kind:{0,1,2,3,4,5,6,7})trial(pools,W,1,kind);
 }
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");score::run();CK(cudaStreamDestroy(s));return 0;}
