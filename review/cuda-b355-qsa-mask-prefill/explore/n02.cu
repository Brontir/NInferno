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
template <int R, bool Split = false>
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
    const auto issue = [&](int stage, int from) {
        for (int e = tid; e < kScorePools * (kDim / 8); e += kScorePools * 2) {
            const int p = e / (kDim / 8), c = e % (kDim / 8);
            cp_async<16>(&ks[stage][p][c ^ (p & 7)],
                         cache.pooled + pooled_row(table, min(from + p, end - 1)) + c * 8);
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

struct CommitLayers {
    const __nv_bfloat16* index_k[kMaxCommitLayers];
    __nv_bfloat16* tail_keys[kMaxCommitLayers];
    std::int32_t* tail_positions[kMaxCommitLayers];
};

// Grid (layers, B), 128 threads.
template <int Anchor>
__global__ void __launch_bounds__(128)
    qsa_commit_kernel(CommitLayers layers, RowsView rows, const std::int32_t* committed) {
    const int layer = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int width = rows.width, first = rows.positions[b * width];
    const int next      = first + committed[b] + Anchor;
    const int head      = max(next - 1, 0) / kPool * kPool; // first member of the last pool begun
    const int table_row = rows.table_rows[b];
    for (int rank = max(first, head); rank < next; ++rank) {
        layers
            .tail_keys[layer]
                      [(static_cast<std::int64_t>(table_row) * kPool + rank % kPool) * kDim + tid] =
            layers
                .index_k[layer][(static_cast<std::int64_t>(b) * width + rank - first) * kDim + tid];
    }
    if (head >= first && head < next && tid < rows.axes)
        layers.tail_positions[layer][table_row * rows.axes + tid] =
            rope_position(rows, head - first, b, tid);
}

// Grid (layers, B), 128 threads.
template <int Anchor>
__global__ void __launch_bounds__(128)
    qsa_commit_warps_kernel(CommitLayers layers, RowsView rows, const std::int32_t* committed) {
    const int layer = blockIdx.x, b = blockIdx.y, tid = threadIdx.x;
    const int width = rows.width, first = rows.positions[b * width];
    const int next      = first + committed[b] + Anchor;
    const int head      = (next - 1) & ~(kPool - 1); // first member of the last pool begun
    const int table_row = rows.table_rows[b];
    static_assert(kPool == 4 && kDim == 128);
    // One warp per rank. Only warp zero owns the pool position.
    const int part = tid >> 5, lane = tid & 31;
    const int rank = head + part;
    if (rank < first || rank >= next) return;
    {
        const auto* in =
            layers.index_k[layer] + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
        auto* out =
            layers.tail_keys[layer] + (static_cast<std::int64_t>(table_row) * kPool + part) * kDim;
        reinterpret_cast<uint2*>(out)[lane] = reinterpret_cast<const uint2*>(in)[lane];
    }
    if (tid < rows.axes)
        layers.tail_positions[layer][table_row * rows.axes + tid] =
            rope_position(rows, head - first, b, tid);
}

template <int Lanes>
__global__ void qsa_all_pools_kernel(RowsView rows, SelectionView sel) {
    const int b    = blockIdx.y;
    const int i    = blockIdx.x * (128 / Lanes) + threadIdx.x / Lanes;
    const int word = threadIdx.x & (Lanes - 1);
    if (i >= rows.width || word >= sel.words) return;
    const int blocks =
        i < live_rows(rows, b) ? (rows.positions[b * rows.width] + i) / kPool + 1 : 0;
    const int n            = min(32, max(0, blocks - 32 * word));
    const auto offset      = (static_cast<std::int64_t>(b) * rows.width + i) * sel.words + word;
    sel.row_blocks[offset] = n == 32 ? 0xffffffffU : (1U << n) - 1U;
}

namespace master {
// Grid (W + ceil(W / 4), B), 128 threads. Items below W are rows (the four query heads), the
// others the pools this call completes, in order. Serves the joint calls of a large grid.
__global__ void __launch_bounds__(128)
    qsa_prepare_kernel(const __nv_bfloat16* __restrict__ index_q,
                       const __nv_bfloat16* __restrict__ index_k, const float* __restrict__ q_norm,
                       const float* __restrict__ k_norm, float eps, RopeFrequencies freq,
                       RowsView rows, CacheView cache, float* __restrict__ query) {
    __shared__ float sums[kHeads][4], high[kHeads][32];
    __shared__ float upper[32];
    __shared__ float scratch[4];
    const int tid = threadIdx.x, item = blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width]; // L_b
    if (item < width) {
        float* out = query + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        if (item >= live) {
            for (int h = 0; h < kHeads; ++h) out[h * kDim + tid] = 0.0F;
            return;
        }
        const __nv_bfloat16* in =
            index_q + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        float s, c;
        if (tid < 32) {
            const int axis = rows.axes == 3 ? tid % 3 : 0;
            qsa_phase(rope_position(rows, item, b, axis), freq, tid, s, c);
        }
        const float w = q_norm[tid];
        float v[kHeads];
        for (int h = 0; h < kHeads; ++h) v[h] = __bfloat162float(in[h * kDim + tid]);
        // The four heads' sums of squares in one reduction.
        float sq[kHeads];
        for (int h = 0; h < kHeads; ++h) sq[h] = warp_sum(v[h] * v[h]);
        if ((tid & 31) == 0)
            for (int h = 0; h < kHeads; ++h) sums[h][tid >> 5] = sq[h];
        __syncthreads();
        float total[kHeads];
        for (int h = 0; h < kHeads; ++h)
            total[h] = sums[h][0] + sums[h][1] + sums[h][2] + sums[h][3];
        // Separate scratch keeps the totals intact. Exchange only the upper rotary
        // half and issue the untouched columns directly from registers.
        for (int h = 0; h < kHeads; ++h) {
            v[h] = v[h] * (1.0F / sqrtf(total[h] / kDim + eps)) * w;
            if (tid >= 64) out[h * kDim + tid] = v[h];
            if (tid >= 32 && tid < 64) high[h][tid - 32] = v[h];
        }
        __syncthreads();
        if (tid < 32) {
            for (int h = 0; h < kHeads; ++h) {
                const float hi           = high[h][tid];
                out[h * kDim + tid]      = v[h] * c - hi * s;
                out[h * kDim + tid + 32] = fmaf(v[h], s, hi * c);
            }
        }
        return;
    }
    // Pool j = floor(L / 4) + (item - W) completes in this call when 4j + 3 < L + live.
    const int pool = first / kPool + (item - width);
    const int last = pool * kPool + kPool - 1;
    if (last >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum           = 0.0F;
    for (int m = 0; m < kPool; ++m) {
        const int rank = pool * kPool + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
        sum += __bfloat162float(key[tid]);
    }
    const float mean    = sum * (1.0F / kPool);
    const int head_rank = pool * kPool;
    float s, c;
    if (tid < 32) {
        const int axis     = rows.axes == 3 ? tid % 3 : 0;
        const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                               : rope_position(rows, head_rank - first, b, axis);
        qsa_phase(position, freq, tid, s, c);
    }
    const float total = block128_sum(mean * mean, scratch);
    const float value = mean * (1.0F / sqrtf(total / kDim + eps)) * k_norm[tid];
    auto* out         = cache.pooled + pooled_row(table_of(cache, table_row), pool);
    if (tid >= 64) out[tid] = __float2bfloat16_rn(value);
    if (tid >= 32 && tid < 64) upper[tid - 32] = value;
    __syncthreads();
    if (tid < 32) {
        const float hi = upper[tid];
        out[tid]       = __float2bfloat16_rn(value * c - hi * s);
        out[tid + 32]  = __float2bfloat16_rn(hi * c + value * s);
    }
}

// Each lane owns columns lane + 32*j. Form the same four XOR trees and add
// their lane zeros in order, as in the original four-warp reduction.
__device__ __forceinline__ void normalize_index(float (&v)[4], const float* norm, float eps,
                                                int lane) {
    float weight[4], square[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) weight[j] = norm[j * 32 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) square[j] = warp_sum(v[j] * v[j]);
    const float sum   = square[0] + square[1] + square[2] + square[3];
    const float total = __shfl_sync(0xffffffffu, sum, 0);
    const float scale = 1.0F / sqrtf(total / kDim + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * scale * weight[j];
}

constexpr int kPrepareThreads = 32 * kHeads;
static_assert(kDim == 128 && kQwen4QsaRotaryDim == 64);

// The grid starts with ceil(width / kPool) pool items. Even with kPool - 1
// retained keys, no call can complete more pools. The queries follow.
// One warp per head. Warp zero shares the phase with the other heads.
// Pool-only calls launch a single warp per block and skip the query items.
// Group packs the pool prefix of a large joint grid into four warps per CTA.
template <bool Group = false>
__global__ void __launch_bounds__(kPrepareThreads)
    qsa_prepare_warp_kernel(const __nv_bfloat16* __restrict__ index_q,
                            const __nv_bfloat16* __restrict__ index_k,
                            const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                            float eps, RopeFrequencies freq, RowsView rows, CacheView cache,
                            float* __restrict__ query) {
    const int width = rows.width, b = blockIdx.y, live = live_rows(rows, b);
    const int block = static_cast<int>(blockIdx.x);
    const int pools = 1 + (width - 1) / kPool;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int axis = rows.axes == 3 ? lane % 3 : 0;
    const int groups = Group ? 1 + (pools - 1) / 4 : pools;
    if (block >= groups) {
        const int item    = block - groups;
        const auto row    = static_cast<std::int64_t>(b) * width + item;
        const auto offset = (row * kHeads + h) * kDim;
        if (item >= live) {
#pragma unroll
            for (int j = 0; j < 4; ++j) query[offset + j * 32 + lane] = 0.0F;
            return;
        }
        __shared__ float sine[32], cosine[32];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(index_q[offset + j * 32 + lane]);
        if (h == 0) {
            float s, c;
            qsa_phase(rope_position(rows, item, b, axis), freq, lane, s, c);
            sine[lane]   = s;
            cosine[lane] = c;
        }
        normalize_index(v, q_norm, eps, lane);
        query[offset + 64 + lane] = v[2];
        query[offset + 96 + lane] = v[3];
        __syncthreads();
        const float s = sine[lane], c = cosine[lane];
        query[offset + lane]      = v[0] * c - v[1] * s;
        query[offset + 32 + lane] = fmaf(v[0], s, v[1] * c);
        return;
    }
    // A warp can read all four keys of a completed pool directly in
    // rank order. Its first ranks may still belong to the previous call.
    if (Group ? block * 4 + h >= pools : h != 0) return;
    const int first     = rows.positions[b * width];
    const int pool      = first / kPool + (Group ? block * 4 + h : block);
    const int head_rank = pool * kPool;
    if (head_rank + kPool - 1 >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum[4]        = {};
#pragma unroll
    for (int m = 0; m < kPool; ++m) {
        const int rank = head_rank + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += __bfloat162float(key[j * 32 + lane]);
    }
    const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                           : rope_position(rows, head_rank - first, b, axis);
    float s, c;
    qsa_phase(position, freq, lane, s, c);
    auto* out = cache.pooled + pooled_row(table_of(cache, table_row), pool);
#pragma unroll
    for (float& x : sum) x *= 1.0F / kPool;
    normalize_index(sum, k_norm, eps, lane);
    out[lane] = __float2bfloat16_rn(sum[0] * c - sum[1] * s);
    // Keep the original contraction: round the high product before the add.
    out[32 + lane] = __float2bfloat16_rn(fmaf(sum[0], s, __fmul_rn(sum[1], c)));
    out[64 + lane] = __float2bfloat16_rn(sum[2]);
    out[96 + lane] = __float2bfloat16_rn(sum[3]);
}

}
namespace w5 {
// Grid (W + ceil(W / 4), B), 128 threads. Items below W are rows (the four query heads), the
// others the pools this call completes, in order. Serves the joint calls of a large grid.
__global__ void __launch_bounds__(128)
    qsa_prepare_kernel(const __nv_bfloat16* __restrict__ index_q,
                       const __nv_bfloat16* __restrict__ index_k, const float* __restrict__ q_norm,
                       const float* __restrict__ k_norm, float eps, RopeFrequencies freq,
                       RowsView rows, CacheView cache, float* __restrict__ query) {
    __shared__ float sums[kHeads][4], high[kHeads][32];
    __shared__ float upper[32];
    __shared__ float scratch[4];
    const int tid = threadIdx.x, item = blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width]; // L_b
    if (item < width) {
        float* out = query + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        if (item >= live) {
            for (int h = 0; h < kHeads; ++h) out[h * kDim + tid] = 0.0F;
            return;
        }
        const __nv_bfloat16* in =
            index_q + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        float s, c;
        if (tid < 32) {
            const int axis = rows.axes == 3 ? tid % 3 : 0;
            qsa_phase(rope_position(rows, item, b, axis), freq, tid, s, c);
        }
        const float w = q_norm[tid];
        float v[kHeads];
        for (int h = 0; h < kHeads; ++h) v[h] = __bfloat162float(in[h * kDim + tid]);
        // The four heads' sums of squares in one reduction.
        float sq[kHeads];
        for (int h = 0; h < kHeads; ++h) sq[h] = warp_sum(v[h] * v[h]);
        if ((tid & 31) == 0)
            for (int h = 0; h < kHeads; ++h) sums[h][tid >> 5] = sq[h];
        __syncthreads();
        float total[kHeads];
        for (int h = 0; h < kHeads; ++h)
            total[h] = sums[h][0] + sums[h][1] + sums[h][2] + sums[h][3];
        // Separate scratch keeps the totals intact. Exchange only the upper rotary
        // half and issue the untouched columns directly from registers.
        for (int h = 0; h < kHeads; ++h) {
            v[h] = v[h] * (1.0F / sqrtf(total[h] / kDim + eps)) * w;
            if (tid >= 64) out[h * kDim + tid] = v[h];
            if (tid >= 32 && tid < 64) high[h][tid - 32] = v[h];
        }
        __syncthreads();
        if (tid < 32) {
            for (int h = 0; h < kHeads; ++h) {
                const float hi           = high[h][tid];
                out[h * kDim + tid]      = v[h] * c - hi * s;
                out[h * kDim + tid + 32] = fmaf(v[h], s, hi * c);
            }
        }
        return;
    }
    // Pool j = floor(L / 4) + (item - W) completes in this call when 4j + 3 < L + live.
    const int pool = first / kPool + (item - width);
    const int last = pool * kPool + kPool - 1;
    if (last >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum           = 0.0F;
    for (int m = 0; m < kPool; ++m) {
        const int rank = pool * kPool + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
        sum += __bfloat162float(key[tid]);
    }
    const float mean    = sum * (1.0F / kPool);
    const int head_rank = pool * kPool;
    float s, c;
    if (tid < 32) {
        const int axis     = rows.axes == 3 ? tid % 3 : 0;
        const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                               : rope_position(rows, head_rank - first, b, axis);
        qsa_phase(position, freq, tid, s, c);
    }
    const float total = block128_sum(mean * mean, scratch);
    const float value = mean * (1.0F / sqrtf(total / kDim + eps)) * k_norm[tid];
    auto* out         = cache.pooled + pooled_row(table_of(cache, table_row), pool);
    if (tid >= 64) out[tid] = __float2bfloat16_rn(value);
    if (tid >= 32 && tid < 64) upper[tid - 32] = value;
    __syncthreads();
    if (tid < 32) {
        const float hi = upper[tid];
        out[tid]       = __float2bfloat16_rn(value * c - hi * s);
        out[tid + 32]  = __float2bfloat16_rn(hi * c + value * s);
    }
}

// Each lane owns columns lane + 32*j. Form the same four XOR trees and add
// their lane zeros in order, as in the original four-warp reduction.
__device__ __forceinline__ void normalize_index(float (&v)[4], const float* norm, float eps,
                                                int lane) {
    float weight[4], square[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) weight[j] = norm[j * 32 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) square[j] = warp_sum(v[j] * v[j]);
    const float sum   = square[0] + square[1] + square[2] + square[3];
    const float total = __shfl_sync(0xffffffffu, sum, 0);
    const float scale = 1.0F / sqrtf(total / kDim + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * scale * weight[j];
}

constexpr int kPrepareThreads = 32 * kHeads;
static_assert(kDim == 128 && kQwen4QsaRotaryDim == 64);

// The grid starts with ceil(width / kPool) pool items. Even with kPool - 1
// retained keys, no call can complete more pools. The queries follow.
// One warp per head. Warp zero shares the phase with the other heads.
// Pool-only calls launch a single warp per block and skip the query items.
// Group packs the pool prefix of a large joint grid into four warps per CTA.
struct AllPoolsCache : CacheView {
    SelectionView selection;
};

template <bool Group=false, class View=CacheView>
__global__ void __launch_bounds__(kPrepareThreads)
    qsa_prepare_warp_kernel(const __nv_bfloat16* __restrict__ index_q,
                            const __nv_bfloat16* __restrict__ index_k,
                            const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                            float eps, RopeFrequencies freq, RowsView rows, View cache,
                            float* __restrict__ query) {
    const int width = rows.width, b = blockIdx.y, live = live_rows(rows, b);
    const int block = static_cast<int>(blockIdx.x);
    const int pools = 1 + (width - 1) / kPool;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int axis = rows.axes == 3 ? lane % 3 : 0;
    const int groups = Group ? 1 + (pools - 1) / 4 : pools;
    if constexpr(requires {cache.selection;}){
        const auto sel=cache.selection;
        const int base=rows.positions[b*width];
        const int task=Group?block*4+h:block;
        if(lane<sel.words){
#pragma unroll
            for(int j=0;j<4;++j){
                const int item=task*4+j;
                if(item<width){
                   const int blocks=item<live?(base+item)/kPool+1:0;
                   const int n=min(32,max(0,blocks-32*lane));
                   const auto word=(std::int64_t(b)*width+item)*sel.words+lane;
                   sel.row_blocks[word]=n==32?0xffffffffU:(1U<<n)-1U;
                }
            }
        }
    }else if(block>=groups){
        const int item    = block - groups;
        const auto row    = static_cast<std::int64_t>(b) * width + item;
        const auto offset = (row * kHeads + h) * kDim;
        if (item >= live) {
#pragma unroll
            for (int j = 0; j < 4; ++j) query[offset + j * 32 + lane] = 0.0F;
            return;
        }
        __shared__ float sine[32], cosine[32];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(index_q[offset + j * 32 + lane]);
        if (h == 0) {
            float s, c;
            qsa_phase(rope_position(rows, item, b, axis), freq, lane, s, c);
            sine[lane]   = s;
            cosine[lane] = c;
        }
        normalize_index(v, q_norm, eps, lane);
        query[offset + 64 + lane] = v[2];
        query[offset + 96 + lane] = v[3];
        __syncthreads();
        const float s = sine[lane], c = cosine[lane];
        query[offset + lane]      = v[0] * c - v[1] * s;
        query[offset + 32 + lane] = fmaf(v[0], s, v[1] * c);
        return;
    }
    // A warp can read all four keys of a completed pool directly in
    // rank order. Its first ranks may still belong to the previous call.
    if (Group ? block * 4 + h >= pools : h != 0) return;
    const int first     = rows.positions[b * width];
    const int pool      = first / kPool + (Group ? block * 4 + h : block);
    const int head_rank = pool * kPool;
    if (head_rank + kPool - 1 >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum[4]        = {};
#pragma unroll
    for (int m = 0; m < kPool; ++m) {
        const int rank = head_rank + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += __bfloat162float(key[j * 32 + lane]);
    }
    const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                           : rope_position(rows, head_rank - first, b, axis);
    float s, c;
    qsa_phase(position, freq, lane, s, c);
    auto* out = cache.pooled + pooled_row(table_of(cache, table_row), pool);
#pragma unroll
    for (float& x : sum) x *= 1.0F / kPool;
    normalize_index(sum, k_norm, eps, lane);
    out[lane] = __float2bfloat16_rn(sum[0] * c - sum[1] * s);
    // Keep the original contraction: round the high product before the add.
    out[32 + lane] = __float2bfloat16_rn(fmaf(sum[0], s, __fmul_rn(sum[1], c)));
    out[64 + lane] = __float2bfloat16_rn(sum[2]);
    out[96 + lane] = __float2bfloat16_rn(sum[3]);
}

}
namespace w6 {
// Grid (W + ceil(W / 4), B), 128 threads. Items below W are rows (the four query heads), the
// others the pools this call completes, in order. Serves the joint calls of a large grid.
__global__ void __launch_bounds__(128)
    qsa_prepare_kernel(const __nv_bfloat16* __restrict__ index_q,
                       const __nv_bfloat16* __restrict__ index_k, const float* __restrict__ q_norm,
                       const float* __restrict__ k_norm, float eps, RopeFrequencies freq,
                       RowsView rows, CacheView cache, float* __restrict__ query) {
    __shared__ float sums[kHeads][4], high[kHeads][32];
    __shared__ float upper[32];
    __shared__ float scratch[4];
    const int tid = threadIdx.x, item = blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width]; // L_b
    if (item < width) {
        float* out = query + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        if (item >= live) {
            for (int h = 0; h < kHeads; ++h) out[h * kDim + tid] = 0.0F;
            return;
        }
        const __nv_bfloat16* in =
            index_q + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        float s, c;
        if (tid < 32) {
            const int axis = rows.axes == 3 ? tid % 3 : 0;
            qsa_phase(rope_position(rows, item, b, axis), freq, tid, s, c);
        }
        const float w = q_norm[tid];
        float v[kHeads];
        for (int h = 0; h < kHeads; ++h) v[h] = __bfloat162float(in[h * kDim + tid]);
        // The four heads' sums of squares in one reduction.
        float sq[kHeads];
        for (int h = 0; h < kHeads; ++h) sq[h] = warp_sum(v[h] * v[h]);
        if ((tid & 31) == 0)
            for (int h = 0; h < kHeads; ++h) sums[h][tid >> 5] = sq[h];
        __syncthreads();
        float total[kHeads];
        for (int h = 0; h < kHeads; ++h)
            total[h] = sums[h][0] + sums[h][1] + sums[h][2] + sums[h][3];
        // Separate scratch keeps the totals intact. Exchange only the upper rotary
        // half and issue the untouched columns directly from registers.
        for (int h = 0; h < kHeads; ++h) {
            v[h] = v[h] * (1.0F / sqrtf(total[h] / kDim + eps)) * w;
            if (tid >= 64) out[h * kDim + tid] = v[h];
            if (tid >= 32 && tid < 64) high[h][tid - 32] = v[h];
        }
        __syncthreads();
        if (tid < 32) {
            for (int h = 0; h < kHeads; ++h) {
                const float hi           = high[h][tid];
                out[h * kDim + tid]      = v[h] * c - hi * s;
                out[h * kDim + tid + 32] = fmaf(v[h], s, hi * c);
            }
        }
        return;
    }
    // Pool j = floor(L / 4) + (item - W) completes in this call when 4j + 3 < L + live.
    const int pool = first / kPool + (item - width);
    const int last = pool * kPool + kPool - 1;
    if (last >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum           = 0.0F;
    for (int m = 0; m < kPool; ++m) {
        const int rank = pool * kPool + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
        sum += __bfloat162float(key[tid]);
    }
    const float mean    = sum * (1.0F / kPool);
    const int head_rank = pool * kPool;
    float s, c;
    if (tid < 32) {
        const int axis     = rows.axes == 3 ? tid % 3 : 0;
        const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                               : rope_position(rows, head_rank - first, b, axis);
        qsa_phase(position, freq, tid, s, c);
    }
    const float total = block128_sum(mean * mean, scratch);
    const float value = mean * (1.0F / sqrtf(total / kDim + eps)) * k_norm[tid];
    auto* out         = cache.pooled + pooled_row(table_of(cache, table_row), pool);
    if (tid >= 64) out[tid] = __float2bfloat16_rn(value);
    if (tid >= 32 && tid < 64) upper[tid - 32] = value;
    __syncthreads();
    if (tid < 32) {
        const float hi = upper[tid];
        out[tid]       = __float2bfloat16_rn(value * c - hi * s);
        out[tid + 32]  = __float2bfloat16_rn(hi * c + value * s);
    }
}

// Each lane owns columns lane + 32*j. Form the same four XOR trees and add
// their lane zeros in order, as in the original four-warp reduction.
__device__ __forceinline__ void normalize_index(float (&v)[4], const float* norm, float eps,
                                                int lane) {
    float weight[4], square[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) weight[j] = norm[j * 32 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) square[j] = warp_sum(v[j] * v[j]);
    const float sum   = square[0] + square[1] + square[2] + square[3];
    const float total = __shfl_sync(0xffffffffu, sum, 0);
    const float scale = 1.0F / sqrtf(total / kDim + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * scale * weight[j];
}

constexpr int kPrepareThreads = 32 * kHeads;
static_assert(kDim == 128 && kQwen4QsaRotaryDim == 64);

// The grid starts with ceil(width / kPool) pool items. Even with kPool - 1
// retained keys, no call can complete more pools. The queries follow.
// One warp per head. Warp zero shares the phase with the other heads.
// Pool-only calls launch a single warp per block and skip the query items.
// Group packs the pool prefix of a large joint grid into four warps per CTA.
struct AllPoolsCache : CacheView {
    SelectionView selection;
};

template <bool Group=false, class View=CacheView>
__global__ void __launch_bounds__(kPrepareThreads)
    qsa_prepare_warp_kernel(const __nv_bfloat16* __restrict__ index_q,
                            const __nv_bfloat16* __restrict__ index_k,
                            const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                            float eps, RopeFrequencies freq, RowsView rows, View cache,
                            float* __restrict__ query) {
    const int width = rows.width, b = blockIdx.y, live = live_rows(rows, b);
    const int block = static_cast<int>(blockIdx.x);
    const int pools = 1 + (width - 1) / kPool;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int axis = rows.axes == 3 ? lane % 3 : 0;
    const int groups = Group ? 1 + (pools - 1) / 4 : pools;
    if constexpr(requires {cache.selection;}){
        const auto sel=cache.selection;
        const int base=rows.positions[b*width];
        const int task=Group?block*4+h:block;
        if(lane<sel.words){
#pragma unroll
            for(int j=0;j<4;++j){
                const int item=task*4+j;
                if(item<width){
                   const int blocks=item<live?(base+item)/kPool+1:0;
                   const int n=min(32,max(0,blocks-32*lane));
                   const auto word=(std::int64_t(b)*width+item)*sel.words+lane;
                   sel.row_blocks[word]=n==32?0xffffffffU:(1U<<n)-1U;
                }
            }
        }
    }else if(block>=groups){
        const int item    = block - groups;
        const auto row    = static_cast<std::int64_t>(b) * width + item;
        const auto offset = (row * kHeads + h) * kDim;
        if (item >= live) {
#pragma unroll
            for (int j = 0; j < 4; ++j) query[offset + j * 32 + lane] = 0.0F;
            return;
        }
        __shared__ float sine[32], cosine[32];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(index_q[offset + j * 32 + lane]);
        if (h == 0) {
            float s, c;
            qsa_phase(rope_position(rows, item, b, axis), freq, lane, s, c);
            sine[lane]   = s;
            cosine[lane] = c;
        }
        normalize_index(v, q_norm, eps, lane);
        query[offset + 64 + lane] = v[2];
        query[offset + 96 + lane] = v[3];
        __syncthreads();
        const float s = sine[lane], c = cosine[lane];
        query[offset + lane]      = v[0] * c - v[1] * s;
        query[offset + 32 + lane] = fmaf(v[0], s, v[1] * c);
        return;
    }
    // A warp can read all four keys of a completed pool directly in
    // rank order. Its first ranks may still belong to the previous call.
    if (Group ? block * 4 + h >= pools : h != 0) return;
    const int first     = rows.positions[b * width];
    const int pool      = first / kPool + (Group ? block * 4 + h : block);
    const int head_rank = pool * kPool;
    if (head_rank + kPool - 1 >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum[4]        = {};
#pragma unroll
    for (int m = 0; m < kPool; ++m) {
        const int rank = head_rank + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += __bfloat162float(key[j * 32 + lane]);
    }
    const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                           : rope_position(rows, head_rank - first, b, axis);
    float s, c;
    qsa_phase(position, freq, lane, s, c);
    auto* out = cache.pooled + pooled_row(table_of(cache, table_row), pool);
#pragma unroll
    for (float& x : sum) x *= 1.0F / kPool;
    normalize_index(sum, k_norm, eps, lane);
    out[lane] = __float2bfloat16_rn(sum[0] * c - sum[1] * s);
    // Keep the original contraction: round the high product before the add.
    out[32 + lane] = __float2bfloat16_rn(fmaf(sum[0], s, __fmul_rn(sum[1], c)));
    out[64 + lane] = __float2bfloat16_rn(sum[2]);
    out[96 + lane] = __float2bfloat16_rn(sum[3]);
}

}
namespace w7 {
// Grid (W + ceil(W / 4), B), 128 threads. Items below W are rows (the four query heads), the
// others the pools this call completes, in order. Serves the joint calls of a large grid.
__global__ void __launch_bounds__(128)
    qsa_prepare_kernel(const __nv_bfloat16* __restrict__ index_q,
                       const __nv_bfloat16* __restrict__ index_k, const float* __restrict__ q_norm,
                       const float* __restrict__ k_norm, float eps, RopeFrequencies freq,
                       RowsView rows, CacheView cache, float* __restrict__ query) {
    __shared__ float sums[kHeads][4], high[kHeads][32];
    __shared__ float upper[32];
    __shared__ float scratch[4];
    const int tid = threadIdx.x, item = blockIdx.x, b = blockIdx.y;
    const int width = rows.width, live = live_rows(rows, b);
    const int first = rows.positions[b * width]; // L_b
    if (item < width) {
        float* out = query + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        if (item >= live) {
            for (int h = 0; h < kHeads; ++h) out[h * kDim + tid] = 0.0F;
            return;
        }
        const __nv_bfloat16* in =
            index_q + (static_cast<std::int64_t>(b) * width + item) * kHeads * kDim;
        float s, c;
        if (tid < 32) {
            const int axis = rows.axes == 3 ? tid % 3 : 0;
            qsa_phase(rope_position(rows, item, b, axis), freq, tid, s, c);
        }
        const float w = q_norm[tid];
        float v[kHeads];
        for (int h = 0; h < kHeads; ++h) v[h] = __bfloat162float(in[h * kDim + tid]);
        // The four heads' sums of squares in one reduction.
        float sq[kHeads];
        for (int h = 0; h < kHeads; ++h) sq[h] = warp_sum(v[h] * v[h]);
        if ((tid & 31) == 0)
            for (int h = 0; h < kHeads; ++h) sums[h][tid >> 5] = sq[h];
        __syncthreads();
        float total[kHeads];
        for (int h = 0; h < kHeads; ++h)
            total[h] = sums[h][0] + sums[h][1] + sums[h][2] + sums[h][3];
        // Separate scratch keeps the totals intact. Exchange only the upper rotary
        // half and issue the untouched columns directly from registers.
        for (int h = 0; h < kHeads; ++h) {
            v[h] = v[h] * (1.0F / sqrtf(total[h] / kDim + eps)) * w;
            if (tid >= 64) out[h * kDim + tid] = v[h];
            if (tid >= 32 && tid < 64) high[h][tid - 32] = v[h];
        }
        __syncthreads();
        if (tid < 32) {
            for (int h = 0; h < kHeads; ++h) {
                const float hi           = high[h][tid];
                out[h * kDim + tid]      = v[h] * c - hi * s;
                out[h * kDim + tid + 32] = fmaf(v[h], s, hi * c);
            }
        }
        return;
    }
    // Pool j = floor(L / 4) + (item - W) completes in this call when 4j + 3 < L + live.
    const int pool = first / kPool + (item - width);
    const int last = pool * kPool + kPool - 1;
    if (last >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum           = 0.0F;
    for (int m = 0; m < kPool; ++m) {
        const int rank = pool * kPool + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
        sum += __bfloat162float(key[tid]);
    }
    const float mean    = sum * (1.0F / kPool);
    const int head_rank = pool * kPool;
    float s, c;
    if (tid < 32) {
        const int axis     = rows.axes == 3 ? tid % 3 : 0;
        const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                               : rope_position(rows, head_rank - first, b, axis);
        qsa_phase(position, freq, tid, s, c);
    }
    const float total = block128_sum(mean * mean, scratch);
    const float value = mean * (1.0F / sqrtf(total / kDim + eps)) * k_norm[tid];
    auto* out         = cache.pooled + pooled_row(table_of(cache, table_row), pool);
    if (tid >= 64) out[tid] = __float2bfloat16_rn(value);
    if (tid >= 32 && tid < 64) upper[tid - 32] = value;
    __syncthreads();
    if (tid < 32) {
        const float hi = upper[tid];
        out[tid]       = __float2bfloat16_rn(value * c - hi * s);
        out[tid + 32]  = __float2bfloat16_rn(hi * c + value * s);
    }
}

// Each lane owns columns lane + 32*j. Form the same four XOR trees and add
// their lane zeros in order, as in the original four-warp reduction.
__device__ __forceinline__ void normalize_index(float (&v)[4], const float* norm, float eps,
                                                int lane) {
    float weight[4], square[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) weight[j] = norm[j * 32 + lane];
#pragma unroll
    for (int j = 0; j < 4; ++j) square[j] = warp_sum(v[j] * v[j]);
    const float sum   = square[0] + square[1] + square[2] + square[3];
    const float total = __shfl_sync(0xffffffffu, sum, 0);
    const float scale = 1.0F / sqrtf(total / kDim + eps);
#pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = v[j] * scale * weight[j];
}

constexpr int kPrepareThreads = 32 * kHeads;
static_assert(kDim == 128 && kQwen4QsaRotaryDim == 64);

// The grid starts with ceil(width / kPool) pool items. Even with kPool - 1
// retained keys, no call can complete more pools. The queries follow.
// One warp per head. Warp zero shares the phase with the other heads.
// Pool-only calls launch a single warp per block and skip the query items.
// Group packs the pool prefix of a large joint grid into four warps per CTA.
struct AllPoolsCache : CacheView {
    SelectionView selection;
};

template <bool Group=false, class View=CacheView>
__global__ void __launch_bounds__(kPrepareThreads)
    qsa_prepare_warp_kernel(const __nv_bfloat16* __restrict__ index_q,
                            const __nv_bfloat16* __restrict__ index_k,
                            const float* __restrict__ q_norm, const float* __restrict__ k_norm,
                            float eps, RopeFrequencies freq, RowsView rows, View cache,
                            float* __restrict__ query) {
    const int width = rows.width, b = blockIdx.y, live = live_rows(rows, b);
    const int block = static_cast<int>(blockIdx.x);
    const int pools = 1 + (width - 1) / kPool;
    const int h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int axis = rows.axes == 3 ? lane % 3 : 0;
    const int groups = Group ? 1 + (pools - 1) / 4 : pools;
    if constexpr(requires {cache.selection;}){
        const auto sel=cache.selection;
        const int base=rows.positions[b*width];
        const int task=Group?block*4+h:block;
        if(lane<sel.words){
            {
                const int item=task*4+h;
                if(item<width){
                   const int blocks=item<live?(base+item)/kPool+1:0;
                   const int n=min(32,max(0,blocks-32*lane));
                   const auto word=(std::int64_t(b)*width+item)*sel.words+lane;
                   sel.row_blocks[word]=n==32?0xffffffffU:(1U<<n)-1U;
                }
            }
        }
    }else if(block>=groups){
        const int item    = block - groups;
        const auto row    = static_cast<std::int64_t>(b) * width + item;
        const auto offset = (row * kHeads + h) * kDim;
        if (item >= live) {
#pragma unroll
            for (int j = 0; j < 4; ++j) query[offset + j * 32 + lane] = 0.0F;
            return;
        }
        __shared__ float sine[32], cosine[32];
        float v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = __bfloat162float(index_q[offset + j * 32 + lane]);
        if (h == 0) {
            float s, c;
            qsa_phase(rope_position(rows, item, b, axis), freq, lane, s, c);
            sine[lane]   = s;
            cosine[lane] = c;
        }
        normalize_index(v, q_norm, eps, lane);
        query[offset + 64 + lane] = v[2];
        query[offset + 96 + lane] = v[3];
        __syncthreads();
        const float s = sine[lane], c = cosine[lane];
        query[offset + lane]      = v[0] * c - v[1] * s;
        query[offset + 32 + lane] = fmaf(v[0], s, v[1] * c);
        return;
    }
    // A warp can read all four keys of a completed pool directly in
    // rank order. Its first ranks may still belong to the previous call.
    if (Group ? block * 4 + h >= pools : h != 0) return;
    const int first     = rows.positions[b * width];
    const int pool      = first / kPool + (Group ? block * 4 + h : block);
    const int head_rank = pool * kPool;
    if (head_rank + kPool - 1 >= first + live) return;
    const int table_row = rows.table_rows[b];
    float sum[4]        = {};
#pragma unroll
    for (int m = 0; m < kPool; ++m) {
        const int rank = head_rank + m;
        const __nv_bfloat16* key =
            rank < first
                ? cache.tail_keys + (static_cast<std::int64_t>(table_row) * kPool + m) * kDim
                : index_k + (static_cast<std::int64_t>(b) * width + (rank - first)) * kDim;
#pragma unroll
        for (int j = 0; j < 4; ++j) sum[j] += __bfloat162float(key[j * 32 + lane]);
    }
    const int position = head_rank < first ? cache.tail_positions[table_row * rows.axes + axis]
                                           : rope_position(rows, head_rank - first, b, axis);
    float s, c;
    qsa_phase(position, freq, lane, s, c);
    auto* out = cache.pooled + pooled_row(table_of(cache, table_row), pool);
#pragma unroll
    for (float& x : sum) x *= 1.0F / kPool;
    normalize_index(sum, k_norm, eps, lane);
    out[lane] = __float2bfloat16_rn(sum[0] * c - sum[1] * s);
    // Keep the original contraction: round the high product before the add.
    out[32 + lane] = __float2bfloat16_rn(fmaf(sum[0], s, __fmul_rn(sum[1], c)));
    out[64 + lane] = __float2bfloat16_rn(sum[2]);
    out[96 + lane] = __float2bfloat16_rn(sum[3]);
}

}
void trial(int W,int batch,int first,int axes,bool mask){
 constexpr int D=128,H=4;
 const int cols=W*batch,pools=(W+3)/4;
 cudaDeviceProp card;CK(cudaGetDeviceProperties(&card,0));
 const bool warp=(W+pools)*batch<=sms*(card.maxThreadsPerMultiProcessor/128)/2;
 const bool dense=first+W<=2051;
 const int pages=(std::max(2052,first+W)+63)/64;
 Buf<B> keys(cols*D),inputs(cols*D*H),tail(batch*D*4),slots(batch*pages*16*D);
 Buf<int> pos(cols),rope(cols*axes),idx(batch),table(pages*batch),valid(batch),prev(batch*axes);
 Buf<float> weights(2*D),query(cols*D*H);
 std::vector<int> pp(cols),rr(cols*axes),ii(batch),tt(table.n),vv(batch),tp(prev.n);
 auto position=[&](int a,int r){return (a+1)*r+517*a;};
 for(int b=0;b<batch;b++){
   int start=first-std::min(b,first);
   ii[b]=batch-1-b;
   vv[b]=mask&&b==batch-1?0:mask&&b?W/2:W;
   for(int a=0;a<axes;++a)tp[ii[b]*axes+a]=position(a,start/4*4);
   for(int j=0;j<W;++j){
     pp[b*W+j]=start+j;
     for(int a=0;a<axes;++a)rr[a*cols+b*W+j]=position(a,start+j);
   }
 }
 for(int i=0;i<int(tt.size());++i)tt[i]=int(tt.size())-1-i;
 auto wb=vals<float>(2*D,1.3f);weights.up(wb);
 auto seed=vals<B>(4093,1.f);
 auto data=[&](Buf<B>& dest){
  std::vector<B> v(dest.n);
  unsigned start=rng();
  for(size_t i=0;i<dest.n;++i)v[i]=seed[(i+start)%seed.size()];
  dest.up(v);return v;
 };
 auto key=data(keys),input=data(inputs),retained=data(tail),original=data(slots);
 pos.up(pp);rope.up(rr);idx.up(ii);table.up(tt);valid.up(vv);prev.up(tp);
 RowsView rows{pos.p,rope.p,mask?valid.p:nullptr,idx.p,W,batch,axes};
 CacheView cache{slots.p,table.p,tail.p,prev.p,pages};
 RopeFrequencies freq{};
 for(int i=0;i<32;++i)freq.inverse[i]=pow(1.e7,-double(i)/32.);
 Buf<float> cq(batch*512),scores(batch*513);
 Buf<unsigned> bits(batch*17);
 Buf<int> next(batch);
 auto cqv=vals<float>(cq.n,.25f);cq.up(cqv);next.up(std::vector<int>(batch,2051));
 RowsView row2{next.p,nullptr,nullptr,idx.p,1,batch,1};
 SelectionView sel{scores.p,bits.p,513,514,17,1,0};
 std::vector<float> gscore;std::vector<unsigned> gbits;
 const int complete=(first+W)/4,words=(complete+32)/32;
 Buf<unsigned> maskout(words*cols);
 SelectionView result{nullptr,maskout.p,complete,complete+1,words,W,0};
 std::vector<unsigned> expected(words*cols);
 for(int b=0;b<batch;b++)for(int j=0;j<vv[b];j++){
  int count=(pp[b*W+j]/4)+1;
  for(int i=0;i<count;i++)expected[(b*W+j)*words+i/32]|=1u<<(i%32);
 }
 const bool packed=!warp&&!mask&&cols>=16*sms;
 for(int op:{5,6,7}){
  auto launch=[&](bool cand){
   if(!cand){
    auto fn=packed?master::qsa_prepare_warp_kernel<true>:warp?master::qsa_prepare_warp_kernel<false>:master::qsa_prepare_kernel;
    int size=W+(packed?(pools+3)/4:pools);
    fn<<<dim3(size,batch),128,0,s>>>(inputs.p,keys.p,weights.p,weights.p+D,1.e-6f,freq,rows,cache,query.p);
    if(W>=128&&words<=8)qsa_all_pools_kernel<8><<<dim3((W+15)/16,batch),128,0,s>>>(rows,result);
    else qsa_all_pools_kernel<32><<<dim3((W+3)/4,batch),128,0,s>>>(rows,result);
   }else{
        if(op==5){
        w5::AllPoolsCache both{cache,result};
        w5::qsa_prepare_warp_kernel<false,w5::AllPoolsCache><<<dim3(pools,batch),32,0,s>>>(nullptr,keys.p,nullptr,weights.p+D,1.e-6f,freq,rows,both,nullptr);
    }
    if(op==6){
        w6::AllPoolsCache both{cache,result};
        w6::qsa_prepare_warp_kernel<true,w6::AllPoolsCache><<<dim3((pools+3)/4,batch),128,0,s>>>(nullptr,keys.p,nullptr,weights.p+D,1.e-6f,freq,rows,both,nullptr);
    }
    if(op==7){
        w7::AllPoolsCache both{cache,result};
        w7::qsa_prepare_warp_kernel<false,w7::AllPoolsCache><<<dim3(pools,batch),128,0,s>>>(nullptr,keys.p,nullptr,weights.p+D,1.e-6f,freq,rows,both,nullptr);
    }

   }
  };
  std::vector<float> gquery;std::vector<B> gslot;
  auto validate=[&](int b,int head,int item,const B* x,const float* w,const auto& y,bool pool,int offset){
   double v[D],sq=0;
   int tag=ii[b],start=pp[b*W],r=pool?item:item+start;
   for(int i=0;i<D;++i){
    double val=0;
    for(int m=0;m<(pool?4:1);++m){
     if(pool)val+=.25*float(r+m<start?retained[(4*tag+m)*D+i]:x[(b*W+r+m-start)*D+i]);
     else val=float(x[((b*W+item)*H+head)*D+i]);
    }
    v[i]=val;sq+=val*val;
   }
   for(int i=0;i<D;++i)v[i]*=w[i]/sqrt(sq/D+1.e-6);
   for(int i=0;i<32;++i){
    double angle=freq.inverse[i]*position(i%axes,r);
    double a=v[i],b1=v[i+32];
    v[i]=a*cos(angle)-b1*sin(angle);
    v[i+32]=a*sin(angle)+b1*cos(angle);
   }
   for(int i=0;i<D;++i){
    double want=v[i],actual=float(y[offset+i]);
    VALID(std::abs(want-actual)<(pool?.0001+.005*std::abs(want):.00001+.00001*std::abs(want)));
   }
  };
  check(launch,[&](bool cand){
   compare(expected,maskout.get());maskout.reset();
   auto y=slots.get();
   if(!cand)gslot=y;else compare(gslot,y);
   if(op==27||op==29){
    auto z=query.get();
    if(!cand)gquery=z;else compare(gquery,z);
    for(int b=0;b<batch;++b)for(int j=0;j<W;++j){
     if(j>=vv[b]){for(int i=0;i<512;++i)VALID(z[512*(b*W+j)+i]==0.f);continue;}
     if(j>2&&j+2<vv[b]&&j!=W/2)continue;
     for(int h=0;h<H;++h)validate(b,h,j,input.data(),wb.data(),z,false,((b*W+j)*H+h)*D);
    }
   }
   std::vector<bool> used(slots.n/D,false);
   for(int b=0;b<batch;++b){
    int start=pp[b*W],last=(start+vv[b])/4;
    for(int p=start/4;p<last;++p){
     int slot=tt[ii[b]*pages+p/16]*16+p%16;used[slot]=true;
     if(p>start/4+2&&p+2<last&&p%47)continue;
     validate(b,0,p*4,key.data(),wb.data()+D,y,true,slot*D);
    }
   }
   for(int i=0;i<int(used.size());++i)if(!used[i])VALID(!memcmp(&y[D*i],&original[D*i],D*sizeof(B)));
   if(true){
    qsa_score_kernel<2><<<dim3(9,1,batch),128,0,s>>>(cq.p,row2,cache,sel,1);
    qsa_select_kernel<1,true><<<dim3(1,batch),1024,(4096+17)*4,s>>>(row2,sel);
    CK(cudaGetLastError());CK(cudaStreamSynchronize(s));
    auto sc=scores.get();auto words=bits.get();
    if(!cand){gscore=sc;gbits=words;}
    else {compare(gscore,sc);compare(gbits,words);}
    for(int b=0;b<batch;++b){
     std::vector<int> order(513);
     for(int p=0;p<513;++p){
      order[p]=p;double val=0;
      int slot=tt[ii[b]*pages+p/16]*16+p%16;
      for(int h=0;h<H;++h){
       double dot=0;
       for(int d=0;d<D;++d)dot+=double(float(B(cqv[(b*H+h)*D+d])))*float(y[slot*D+d]);
       val+=std::max(0.,dot)*double(kInvSqrtDim);
      }
      VALID(std::abs(val-sc[b*513+p])<.000015+.000005*std::abs(val));
     }
     std::sort(order.begin(),order.end(),[&](int i,int j){float a=sc[b*513+i],b1=sc[b*513+j];return a==b1?i<j:a>b1;});
     unsigned mask2[17]={};for(int i=0;i<512;++i)mask2[order[i]/32]|=1u<<(order[i]%32);
     VALID(!memcmp(mask2,words.data()+b*17,17*4));
    }
   }
   slots.up(original);query.reset();
  });
  auto tag="w"+std::to_string(op);
  bench(tag.c_str(),W,batch,axes,first,int(mask)+2*int(warp),cols>768?12:33,launch);
 }
}
void run(){
 for(int b:{1,3})for(int a:{1,3})for(int w:{1,7,32,63,128,255,512,769,1024,1535,1986,2048}){
   for(int first:{3,65})if(first+w<=2051&&w*b<=4400)trial(w,b,first,a,b>1&&first==3);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");score::run();CK(cudaStreamDestroy(s));return 0;}
