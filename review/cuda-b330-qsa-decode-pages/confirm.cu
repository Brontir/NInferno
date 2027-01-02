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

// One warp stages and scores exactly one pooled-key page.
// The query pairs are already in the MMA column order.
__global__ void __launch_bounds__(64)
    qsa_decode_page_kernel(const float* __restrict__ query, RowsView rows, CacheView cache,
                           SelectionView sel) {
    constexpr int Warps = 2;
    static_assert(kPagePools == 16 && kDim == 128 && kHeads == 4);
    __shared__ __align__(16) uint4 ks[Warps][16][16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, b = blockIdx.z, gid = lane >> 2,
              lid = lane & 3;
    const int i0 = sel.row0, first = rows.positions[b * rows.width];
    const int here = min(live_rows(rows, b), i0 + sel.score_rows) - i0;
    const int from = (blockIdx.x * Warps + warp) * 16, end = (first + i0 + here) / kPool;
    if (here <= 0 || end <= kTopPools || from >= end) return;
    const auto* table = table_of(cache, rows.table_rows[b]);
    const auto* page  = cache.pooled + pooled_row(table, from);
    const auto* q     = query + ((static_cast<std::int64_t>(b) * rows.width + i0) * kHeads +
                             min(gid, here * kHeads - 1)) *
                                kDim;
#        pragma unroll
    for (int i = 0; i < 8; i++) {
        const int key = 2 * i + (lane >> 4), c = lane & 15;
        cp_async<16>(&ks[warp][key][c ^ (key & 7)], page + min(key, end - 1 - from) * kDim + c * 8);
    }
    cp_commit();
    unsigned x[16];
#        pragma unroll
    for (int i = 0; i < 16; ++i) {
        const auto a    = load_vec<float2>(q + i * 8 + 2 * lid);
        const auto pair = __floats2bfloat162_rn(a.x, a.y);
        x[i]            = load_vec<unsigned>(&pair);
    }
    cp_wait<0>();
    __syncwarp();
    const int in = lane & 7, matrix = lane >> 3;
    float c[4]{};
#        pragma unroll
    for (int k = 0; k < 8; ++k) {
        unsigned a[4];
        const int key = 8 * (matrix & 1) + in;
        ldmatrix_x4(a[0], a[1], a[2], a[3],
                    smem_addr(&ks[warp][key][(k * 2 + (matrix >> 1)) ^ in]));
        mma_bf16(c[0], c[1], c[2], c[3], a[0], a[1], a[2], a[3], x[2 * k], x[2 * k + 1]);
    }
    const auto pair = [](float a, float b) {
        a = fmaxf(a, 0.f);
        b = fmaxf(b, 0.f);
        return fmaf(a, kInvSqrtDim, __fmul_rn(b, kInvSqrtDim));
    };
    const float x0 = pair(c[0], c[1]), x1 = pair(c[2], c[3]);
    const float value = (lid & 1 ? x1 : x0) + __shfl_xor_sync(0xffffffffU, lid & 1 ? x0 : x1, 1);
    const int r = lid >> 1, j = from + gid + 8 * (lid & 1);
    if (r < here && j < end)
        sel.scores[(static_cast<std::int64_t>(b) * sel.score_rows + r) * sel.pools + j] =
            j < (first + i0 + r + 1) / kPool ? value : -INFINITY;
}

void trial(int T,int batch,int N,int style){ bool masked=style!=0;
 constexpr int D=128,H=4;
 const int row0=masked?T:0,W=T+row0;
 int pages=(N+15)/16;
 Buf<float> queries(H*D*W*batch),dst(T*batch*N);
 Buf<B> keys(pages*batch*16*D);
 Buf<int> pos(W*batch),idx(batch),table(pages*batch),valid(batch);
 auto qa=vals<float>(queries.n);auto ka=vals<B>(keys.n);
 std::vector<int> pp(pos.n),ii(batch),tt(table.n),vv(batch);
 for(int j=0;j<W*batch;j++)pp[j]=4*N-W+j%W-(j/W)*17;
 for(int j=0;j<batch;j++)ii[j]=batch-1-j,vv[j]=masked?std::max(row0,W-(style==1?j*7:j%2)):W;
 for(int j=0;j<table.n;j++)tt[j]=int(table.n)-1-j;
 pos.up(pp);idx.up(ii);table.up(tt);queries.up(qa);keys.up(ka);valid.up(vv);
 RowsView rows{pos.p,nullptr,masked?valid.p:nullptr,idx.p,W,batch,1};
 SelectionView sel{dst.p,nullptr,N,N+1,(N+32)/32,T,row0};
 CacheView cache{keys.p,table.p,nullptr,nullptr,pages};
 const int tiles=(N+64)/64,groups=(T+15)/16;
 const int steps=std::min(8,std::max(1,tiles*groups*batch/(2*sms)));
 cudaDeviceProp props{};CK(cudaGetDeviceProperties(&props,0));
 {
    const int pairs=(N+31)/32;
    const bool target=props.major==8&&pairs>=4*sms;
    auto launch=[&](bool cand){
      if(!cand||!target)qsa_score_kernel<2><<<dim3(tiles,groups,batch),128,0,s>>>(queries.p,rows,cache,sel,1);
      else qsa_decode_page_kernel<<<dim3(pairs,1,batch),64,0,s>>>(queries.p,rows,cache,sel);
    };
    std::vector<float> gold;
    check(launch,[&](bool cand){
       auto y=dst.get();if(!cand)gold=y;else compare(y,gold);dst.reset();
    });
    for(int col=0;col<T*batch;col++){
       int b=col/T,r=col%T,binding=ii[b],end=(pp[b*W]+std::min(vv[b],row0+(r/16+1)*16))/4;
       int maxp=(pp[b*W+row0+r]+1)/4;
       if(end<=512||r+row0>=vv[b])end=0;
       for(int j=0;j<end;j++){
          if(j>=maxp){VALID(gold[col*N+j]==-INFINITY);continue;}
          if(j>2&&j+2<maxp&&j%137!=0&&j%511!=0)continue;
          int slot=tt[binding*pages+j/16]*16+j%16;
          double want=0;
          for(int h=0;h<H;h++){
             double dot=0;
             for(int d=0;d<D;d++)dot+=double(float(B(qa[((b*W+row0+r)*H+h)*D+d])))*float(ka[slot*D+d]);
             want+=double(kInvSqrtDim)*std::max(0.,dot);
          }
          VALID(std::abs(want-gold[col*N+j])<.000005+.00001*want);
       }
       for(int j=end;j<N;j++)VALID(!memcmp(&gold[col*N+j],"ZZZZ",4));
    }
    std::string name="v24g";
    bench(name.c_str(),T,batch,N,target,style,T*batch*N>100000?6:15,launch);
 }
}
void run(){
 for(int n:{1017,3579,5023,128*sms-11,128*sms+2,11641,20667,30717}){
    for(int b:{1,2,5}){
      for(int t:{1,2}){
        if(t*b*n>4000000)continue;
        for(int k:{0,1,2})if(b>1||k==0)trial(t,b,n,k);
      }
    }
 }
}
}


int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");score::run();CK(cudaStreamDestroy(s));return 0;}
