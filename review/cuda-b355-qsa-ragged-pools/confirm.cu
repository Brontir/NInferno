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
namespace joint {
using namespace master;
struct JointPoolRow {
    RowsView rows;
    int first;
};
struct JointPoolArgs {
    JointPoolRow row[8];
};

__device__ __forceinline__ void qsa_write_pool(const __nv_bfloat16* index_k,const float* k_norm,
       float eps,const RopeFrequencies& freq,RowsView rows,CacheView cache,int b,int live,int block){
    const int width=rows.width,lane=threadIdx.x&31,axis=rows.axes==3?lane%3:0;
    const int first     = rows.positions[b * width];
    const int pool      = first / kPool + block;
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

template<int Warps>
__global__ void qsa_joint_pools_kernel(const __nv_bfloat16* index_k,const float* k_norm,float eps,
                         RopeFrequencies freq,CacheView cache,const __grid_constant__ JointPoolArgs args){
    const auto& row=args.row[blockIdx.y];
    const int pool=blockIdx.x*Warps+threadIdx.x/32;
    if(pool>(row.rows.width-1)/kPool)return;
    qsa_write_pool(index_k+row.first*kDim,k_norm,eps,freq,row.rows,cache,0,row.rows.width,pool);
}

}
using joint::JointPoolArgs;
void trial(int W,int batch,int first,bool ragged){
 const bool mask=false;constexpr int axes=1;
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
 JointPoolArgs args{}; int total=0;
 for(int b=0;b<batch;b++){
   int start=first-std::min(b,first);
   ii[b]=batch-1-b;
   vv[b]=ragged?std::max(1,W-(b*61%W)):W;
   args.row[b]={RowsView{pos.p+total,rope.p+total,nullptr,idx.p+b,vv[b],1,1},total};
   total+=vv[b];
   for(int a=0;a<axes;++a)tp[ii[b]*axes+a]=position(a,start/4*4);
   for(int j=0;j<vv[b];++j){
     pp[args.row[b].first+j]=start+j;
     for(int a=0;a<axes;++a)rr[a*cols+args.row[b].first+j]=position(a,start+j);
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
 for(int op:{31})for(int only:{0,1}){
    auto launch=[&](bool cand){
      if(cand){
        auto launch_one=[&]<int k>(){joint::qsa_joint_pools_kernel<k><<<dim3((pools+k-1)/k,batch),32*k,0,s>>>(keys.p,weights.p+D,1.e-6f,freq,cache,args);};
        launch_one.template operator()<1>();
      }else{
        for(int i=0;i<batch;i++){
          int n=vv[i],base=args.row[i].first,pools1=(n+3)/4;
          bool warp1=only||n+pools1<=sms*(card.maxThreadsPerMultiProcessor/128)/2;
          bool packed=!warp1&&n>=16*sms;
          auto fn=packed?master::qsa_prepare_warp_kernel<true>:warp1?master::qsa_prepare_warp_kernel<false>:master::qsa_prepare_kernel;
          int size=(only?0:n)+(packed?(pools1+3)/4:pools1);
          fn<<<size,only?32:128,0,s>>>(only?nullptr:inputs.p+D*H*base,keys.p+base*D,only?nullptr:weights.p,weights.p+D,1.e-6f,freq,args.row[i].rows,cache,only?nullptr:query.p);
        }
      }
    };
  std::vector<float> gquery;std::vector<B> gslot;
  auto validate=[&](int b,int head,int item,const B* x,const float* w,const auto& y,bool pool,int offset){
   double v[D],sq=0;
   int tag=ii[b],start=pp[args.row[b].first],r=pool?item:item+start;
   for(int i=0;i<D;++i){
    double val=0;
    for(int m=0;m<(pool?4:1);++m){
     if(pool)val+=.25*float(r+m<start?retained[(4*tag+m)*D+i]:x[(args.row[b].first+r+m-start)*D+i]);
     else val=float(x[((args.row[b].first+item)*H+head)*D+i]);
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
   auto y=slots.get();
   if(!cand)gslot=y;else compare(gslot,y);
   std::vector<bool> used(slots.n/D,false);
   for(int b=0;b<batch;++b){
    int start=pp[args.row[b].first],last=(start+vv[b])/4;
    for(int p=start/4;p<last;++p){
     int slot=tt[ii[b]*pages+p/16]*16+p%16;used[slot]=true;

     validate(b,0,p*4,key.data(),wb.data()+D,y,true,slot*D);
    }
   }
   for(int i=0;i<int(used.size());++i)if(!used[i])VALID(!memcmp(&y[D*i],&original[D*i],D*sizeof(B)));

   slots.up(original);query.reset();
  });
  auto tag="w"+std::to_string(op)+"f";
  bench(tag.c_str(),W,batch,4,first,int(ragged)+2*only,W>256?3:9,launch);
 }
}
void run(){
 for(int b:{2,3,4,5,7,8})for(int w:{2,14,47,70,89,132,192,256,512,1025,1687,2050})for(int f:{1,126})if(w+f<=2051)trial(w,b,f,f==1);
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");score::run();CK(cudaStreamDestroy(s));return 0;}
