#include "shared.h"


#include <cuda_runtime.h>

namespace ninferno::ops {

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

template <int BlockSize>
__device__ __forceinline__ float block_reduce_sum(float x, float* sums) {
    static_assert(BlockSize >= kWarpSize && BlockSize <= 1024);
    static_assert((BlockSize & (BlockSize - 1)) == 0);
    constexpr int Warps = BlockSize / kWarpSize;

    x = warp_reduce_sum(x);
    if constexpr (Warps == 1) { return x; }

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int warp = threadIdx.x / kWarpSize;
    if (lane == 0) { sums[warp] = x; }
    __syncthreads();

    x = threadIdx.x < Warps ? sums[lane] : 0.0f;
    if (warp == 0) { x = warp_reduce_sum<Warps>(x); }
    return x;
}

// Sum over a block of Threads threads (a multiple of 32); `scratch` holds one float per warp. Every
// thread returns the total; the trailing barrier lets the caller reuse `scratch` at once.
template <int Threads>
__device__ __forceinline__ float block_sum(float value, float* scratch) {
    static_assert(Threads % kWarpSize == 0);
    constexpr int kWarps = Threads / kWarpSize;
    const int lane       = threadIdx.x & (kWarpSize - 1);
    const int warp       = threadIdx.x / kWarpSize;
    value                = warp_sum(value);
    if (lane == 0) { scratch[warp] = value; }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) { total += scratch[w]; }
    __syncthreads();
    return total;
}

} // namespace ninferno::ops

using namespace ninferno::ops;
constexpr int kDim=128,kHeads=4,kPool=4,kTopPools=512,kPagePools=16,kQwen4QsaRotaryDim=64;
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

struct JointPoolRow {
    RowsView rows;
    int first;
};

struct JointPoolArgs {
    JointPoolRow row[8];
};

__device__ __forceinline__ void qsa_write_pool(const __nv_bfloat16* index_k, const float* k_norm,
                                               float eps, const RopeFrequencies& freq,
                                               RowsView rows, CacheView cache, int b, int live,
                                               int block) {
    const int width = rows.width, lane = threadIdx.x & 31, axis = rows.axes == 3 ? lane % 3 : 0;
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

template <int Warps>
__global__ void qsa_joint_pools_kernel(const __nv_bfloat16* index_k, const float* k_norm, float eps,
                                       RopeFrequencies freq, CacheView cache,
                                       const __grid_constant__ JointPoolArgs args) {
    const auto& row = args.row[blockIdx.y];
    const int pool  = blockIdx.x * Warps + threadIdx.x / 32;
    if (pool > (row.rows.width - 1) / kPool) return;
    qsa_write_pool(index_k + row.first * kDim, k_norm, eps, freq, row.rows, cache, 0,
                   row.rows.width, pool);
}

constexpr int kPrepareThreads = 32 * kHeads;
static_assert(kDim == 128 && kQwen4QsaRotaryDim == 64);

struct SuffixCache : CacheView {
    int begin;
};

struct AllPoolsCache : CacheView {
    SelectionView selection;
};

// The grid starts with ceil(width / kPool) pool items. Even with kPool - 1
// retained keys, no call can complete more pools. The queries follow.
// One warp per head. Warp zero shares the phase with the other heads.
// Pool-only calls launch a single warp per block and skip the query items.
// If given a selection too, each warp writes one row of the mask.
// Group packs the pool prefix of a large joint grid into four warps per CTA.
template <bool Group = false, class View = CacheView>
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
    if constexpr (requires { cache.selection; }) {
        // Four independent row masks per pool block. Warp zero still
        // produces the pooled key below, in the original order.
        static_assert(!Group && kPool == kHeads);
        const auto sel = cache.selection;
        const int item = block * kPool + h;
        if (item < width && lane < sel.words) {
            const int blocks     = item < live ? (rows.positions[b * width] + item) / kPool + 1 : 0;
            const int n          = min(32, max(0, blocks - 32 * lane));
            const auto word      = (std::int64_t(b) * width + item) * sel.words + lane;
            sel.row_blocks[word] = n == 32 ? 0xffffffffU : (1U << n) - 1U;
        }
    } else if (block >= groups) {
        int item = block - groups;
        if constexpr (requires { cache.begin; }) item += cache.begin;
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
    qsa_write_pool(index_k, k_norm, eps, freq, rows, cache, b, live, Group ? block * 4 + h : block);
}


static void test(int w,int d,int axes,int mode){
    int L=2051-d,groups=(w+3)/4,npage=(L+w+63)/64;
    vector<int> pos(w),rope(w*axes),tbl(3*npage),row{1},tp(3*axes);
    vector<float> qn(128),kn(128);
    vector<bf> q(w*512),k(w*128),tail(3*4*128);
    std::iota(pos.begin(),pos.end(),L);std::iota(tbl.begin(),tbl.end(),0);
    std::shuffle(tbl.begin(),tbl.end(),gen);
    for(int ax=0;ax<axes;ax++){
        auto coord=[&](int i){return (i+ax*1234)*7;};
        tp[axes+ax]=coord(L/4*4);
        for(int i=0;i<w;i++)rope[ax*w+i]=coord(L+i);
    }
    std::uniform_real_distribution<float> val(-2,2);
    for(auto& x:q)x=__float2bfloat16_rn(val(gen));for(auto& x:k)x=__float2bfloat16_rn(val(gen));
    for(auto& x:tail)x=__float2bfloat16_rn(val(gen));
    for(auto& x:qn)x=val(gen);for(auto& x:kn)x=val(gen);
    Buf<int>P(pos),R(rope),Tb(tbl),tr(row),Pt(tp);
    Buf<bf>IQ(q),IK(k),Tk(tail),p1(tbl.size()*16*128),p2(p1.n);
    Buf<float>Qn(qn),Kn(kn),a(w*512),b(a.n);
    RowsView rv{P.p,R.p,nullptr,tr.p,w,1,axes};
    CacheView c{p1.p,Tb.p,Tk.p,Pt.p,npage};
    SuffixCache dst{{p2.p,Tb.p,Tk.p,Pt.p,npage},d};
    RopeFrequencies f{};
    for(int j=0;j<32;j++)f.inverse[j]=std::pow(10000000.,-j/32.);
    auto old=[&](cudaStream_t s){
        if(w+groups<=1020)qsa_prepare_warp_kernel<false><<<w+groups,128,0,s>>>(IQ.p,IK.p,Qn.p,Kn.p,1e-6f,f,rv,c,a.p);
        else qsa_prepare_kernel<<<w+groups,128,0,s>>>(IQ.p,IK.p,Qn.p,Kn.p,1e-6f,f,rv,c,a.p);
    };
    auto now=[&](cudaStream_t s){
        if(mode==1)qsa_prepare_warp_kernel<false,SuffixCache><<<w-d+groups,128,0,s>>>(IQ.p,IK.p,Qn.p,Kn.p,1e-6f,f,rv,dst,b.p);
        else qsa_prepare_warp_kernel<true,SuffixCache><<<w-d+(groups+3)/4,128,0,s>>>(IQ.p,IK.p,Qn.p,Kn.p,1e-6f,f,rv,dst,b.p);
    };
    old(nullptr);now(nullptr);ok(cudaDeviceSynchronize());
    auto A=a.get(),B=b.get();auto U=p1.get(),V=p2.get();
    vector<float> canary(d*512);memset(canary.data(),0x55,canary.size()*4);
    check(memcmp(B.data(),canary.data(),canary.size()*4)==0,"overwrote query prefix");
    check(memcmp(U.data(),V.data(),U.size()*2)==0,"pool bytes mismatch "+to_string(w)+" "+to_string(d));
    check(memcmp(A.data()+d*512,B.data()+d*512,(w-d)*512*4)==0,"query byte mismatch "+to_string(w)+" "+to_string(d));
    auto ref=[&](bool ispool,int i,int h){
        const auto& weight=ispool?kn:qn;
        double v[128]={},sum=0;
        for(int j=0;j<128;j++){
            if(!ispool)v[j]=__bfloat162float(q[(i*4+h)*128+j]);
            else for(int t=0;t<4;t++){
                int rank=4*i+t;
                v[j]+=0.25*__bfloat162float(rank<L?tail[(4+t)*128+j]:k[(rank-L)*128+j]);
            }
            sum+=v[j]*v[j];
        }
        for(int j=0;j<128;j++)v[j]*=weight[j]/std::sqrt(sum/128.+1e-6);
        for(int j=0;j<32;j++){
            int t=ispool?i*4-L:i;
            int coord=t<0?tp[axes+j%axes]:rope[(j%axes)*w+t];
            double theta=coord*std::pow(10000000.,-j/32.);
            double u=v[j],z=v[j+32];
            v[j]=u*std::cos(theta)-z*std::sin(theta);
            v[j+32]=z*std::cos(theta)+u*std::sin(theta);
        }
        for(int j=0;j<128;j++){
            auto actual=ispool?double(__bfloat162float(V[(tbl[npage+i/16]*16+i%16)*128+j])):double(B[(i*4+h)*128+j]);
            auto tol=(ispool?0.0040:0.)*std::abs(v[j])+0.000015;
            check(std::abs(actual-v[j])<tol,"FP64 mismatch "+to_string(actual)+" vs "+to_string(v[j]));
        }
    };
    for(int i=L/4;i<(L+w)/4;i++)ref(true,i,0);
    for(int i=d;i<w;i++)for(int h=0;h<4;h++)ref(false,i,h);
    bench(old,now,to_string(mode)+","+to_string(w)+","+to_string(d)+","+to_string(axes)+","+to_string(w>=1024&&8*d>=7*w),4);
}
int main(int argc,char**argv){
    init(argc,argv);int mode=argc>3?atoi(argv[3]):0;
    puts("variant,width,dense,axes,target,mode,before_us,after_us,ratio,samples");
    for(int n:{1,4})if(!mode||mode==n)
    for(int w:{512,1024,1280,1536,1792,1920,2048,2052,2112,2304})
    for(int rest:{1,2,7,32,w/8,w/4,w/2}){
        if(w-rest>2051)continue;
        for(int axes:{1,3})test(w,w-rest,axes,n);
    }
}
