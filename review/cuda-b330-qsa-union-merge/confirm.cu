#include "bench.h"
namespace qm {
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

__host__ __device__ __forceinline__ int row_tile_stride(int width, int group = 0) {
    const int g = group > 0 ? group : kQwen4QsaMaxSparseRows;
    return width < g ? width : g;
}

__host__ __device__ __forceinline__ int row_tiles(int width, int group = 0) {
    const int stride = row_tile_stride(width, group);
    return (width + stride - 1) / stride;
}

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

template <class V, class T>
__device__ __forceinline__ V load_vec(const T* ptr) {
    static_assert(sizeof(V) == 1 || sizeof(V) == 2 || sizeof(V) == 4 || sizeof(V) == 8 ||
                  sizeof(V) == 16);
    return *reinterpret_cast<const V*>(ptr);
}
constexpr int kHeadDim = 256;
constexpr int kKvHeads = 2;

// The query heads a KV head serves: 8 (Qwen4-35B-A3B's 16 heads) or 12 (Qwen3.8-Flash-Next's 24).
// The kernel's MMA rows are a tile's (token, head) pairs in order, row = token * Group + head, 16
// a row group: at Group 8 a row group is two tokens' heads, at 12 the tokens straddle row groups.
constexpr bool supported_group(int group) { return group == 8 || group == 12; }
constexpr int kTileBlocks   = 8;
constexpr int kTileKeys     = kTileBlocks * kPool; // 32
constexpr int kPrefillGroup = 8;                   // rows a group when W > 16
// Under the invariant route profile (--activations exact) a row is a group of its own, its blocks
// in this many splits whatever the call's width, batch, key capacity and card: its tiles, and so
// its bytes, then follow its own selection alone. A launch takes this many rows, so that their
// partials (up to 24 heads x 16 splits x 1 KiB a row) stay within 24 MiB in a prefill chunk of any
// width.
constexpr int kInvariantSplits = 16;
constexpr int kInvariantRows   = 64;

struct Partials {
    float* acc;     // [256, 16, W, S, B]
    float* maximum; // [16, W, S, B], log2 units
    float* sum;     // [16, W, S, B]
};

// The selection's row bitmaps (I32 [words, W, B]); each CTA forms the union of its sequence's rows
// from them, and the CTA of split 0, KV head 0 stores its size for the merge.
struct UnionView {
    const std::uint32_t* row_blocks;
    std::int32_t* count; // [groups]
    int words;
};

struct SplitRange {
    int live_splits, begin, end;
};

__device__ __forceinline__ SplitRange split_range(int union_count, int live, int split_cap,
                                                  int split) {
    const int tiles = (union_count + kTileBlocks - 1) / kTileBlocks;
    if (tiles == 0) return {0, 0, 0};
    const int min_tiles = live <= 2 ? 1 : max(4, live / 2);
    const int splits    = min(split_cap, (tiles + min_tiles - 1) / min_tiles);
    const int per       = (tiles + splits - 1) / splits;
    const int begin     = split * per;
    return {splits, begin, min(tiles, begin + per)};
}

template <bool Short>
__device__ __forceinline__ void
qsa_merge_partials(Partials partials, RowsView rows, UnionView uni, int split_cap,
                   const __nv_bfloat16* __restrict__ gate, __nv_bfloat16* __restrict__ out) {
    const int width = rows.width, row = rows.first_group + blockIdx.z * width + blockIdx.y;
    const int h = blockIdx.x, i = row % width, b = row / width, d = threadIdx.x;
    const int kQueryHeads = gridDim.x, live_all = live_rows(rows, b);
    const int stride = row_tile_stride(width, rows.group), t = i / stride, li = i % stride;
    const int z    = b * row_tiles(width, rows.group) + t - rows.first_group;
    const int live = min(stride, live_all - t * stride);
    const std::int64_t o =
        ((static_cast<std::int64_t>(b) * width + i) * kQueryHeads + h) * kHeadDim + d;
    if (i >= live_all) {
        out[o] = __float2bfloat16_rn(0.0F);
        return;
    }
    // The splits' weights once in shared memory (at most kHeadDim splits), then the columns.
    __shared__ float weight[kHeadDim];
    const int splits = split_range(uni.count[z], live, split_cap, 0).live_splits;
    const std::int64_t row0 =
        (static_cast<std::int64_t>(z) * split_cap * stride + li) * kQueryHeads + h;
    const std::int64_t split_stride = static_cast<std::int64_t>(stride) * kQueryHeads;
    float den, num;
    // Short verification grids can reserve several splits even when the
    // live union has only one. Its sole weight is one for a finite maximum.
    if (Short && splits == 1) {
        const float l = partials.sum[row0];
        den           = isfinite(partials.maximum[row0]) ? l : 0.0F;
        num           = 0.0F + partials.acc[row0 * kHeadDim + d];
    } else {
        float m = -INFINITY, l = 0.0F;
        if (d < splits) {
            const auto r = split_range(uni.count[z], live, split_cap, d);
            if (r.begin < r.end) {
                const auto idx = row0 + d * split_stride;
                if constexpr (Short) {
                    const float m0 = partials.maximum[idx];
                    l              = partials.sum[idx];
                    if (l > 0.0F) m = m0;
                } else {
                    l = partials.sum[idx];
                    if (l > 0.0F) m = partials.maximum[idx];
                }
            }
        }
        // For a short reduction the first warp has every valid term.
        // Larger reductions publish one maximum per warp in separate storage.
        float top = warp_max(m);
        if (splits > 32) {
            __shared__ float maxima[kHeadDim / 32];
            if ((d & 31) == 0) maxima[d >> 5] = top;
            __syncthreads();
            top = -INFINITY;
#pragma unroll
            for (int w = 0; w < kHeadDim / 32; ++w) top = fmaxf(top, maxima[w]);
        }
        const float wgt = l > 0.0F ? exp2f(m - top) : 0.0F;
        __shared__ float den_parts[kHeadDim];
        den_parts[d] = wgt * l;
        weight[d]    = wgt;
        __syncthreads();
        den = 0.0F;
        num = 0.0F;
        // Every thread forms the denominator from the weights' products in split order.
#pragma unroll 8
        for (int sp = 0; sp < splits; ++sp) {
            // Overlap unconditional loads. Empty splits have zero weight.
            const float a = partials.acc[(row0 + sp * split_stride) * kHeadDim + d];
            const float w = weight[sp];
            num += w != 0.0F ? w * a : 0.0F;
        }
        for (int sp = 0; sp < splits; ++sp) den += den_parts[sp];
    }
    float y = den > 0.0F ? num / den : 0.0F;
    if (gate) y *= 1.0F / (1.0F + expf(-__bfloat162float(gate[o])));
    out[o] = __float2bfloat16_rn(y);
}

__global__ void __launch_bounds__(kHeadDim)
    qsa_sparse_merge_kernel(Partials partials, RowsView rows, UnionView uni, int split_cap,
                            const __nv_bfloat16* __restrict__ gate,
                            __nv_bfloat16* __restrict__ out) {
    qsa_merge_partials<false>(partials, rows, uni, split_cap, gate, out);
}

__global__ void __launch_bounds__(kHeadDim, 4)
    qsa_short_merge_kernel(Partials partials, RowsView rows, UnionView uni, int split_cap,
                           const __nv_bfloat16* __restrict__ gate,
                           __nv_bfloat16* __restrict__ out) {
    qsa_merge_partials<true>(partials, rows, uni, split_cap, gate, out);
}

// Invariant calls hold exactly one row per group, at most 16 partials.
// Reproduce both sequential FP32 sums, including the rounding of the
// weighted denominators before addition. Do not fetch an absent split.
__global__ void __launch_bounds__(128)
    qsa_invariant_merge_kernel(Partials partials, RowsView rows, UnionView uni,
                               const __nv_bfloat16* __restrict__ gate,
                               __nv_bfloat16* __restrict__ out) {
    const int z = blockIdx.y, row = rows.first_group + z, h = blockIdx.x;
    const int heads = gridDim.x, lane = threadIdx.x & 31;
    const auto dst = (static_cast<std::int64_t>(row) * heads + h) * kHeadDim + 2 * threadIdx.x;
    if (rows.valid && row % rows.width >= live_rows(rows, row / rows.width)) {
        out[dst] = out[dst + 1] = __float2bfloat16_rn(0.0F);
        return;
    }
    const int tiles  = (uni.count[z] + kTileBlocks - 1) / kTileBlocks;
    const int per    = max(1, (tiles + kInvariantSplits - 1) / kInvariantSplits);
    const auto first = static_cast<std::int64_t>(z) * kInvariantSplits * heads + h;
    float den = 0.0F, x = 0.0F, y = 0.0F;
    // A one-tile row already has its final weight. Preserve the signed-zero
    // addition used in the short kernel.
    if (tiles == 1) {
        const auto v = load_vec<float2>(partials.acc + first * kHeadDim + 2 * threadIdx.x);
        den          = isfinite(partials.maximum[first]) ? partials.sum[first] : 0.0F;
        x            = 0.0F + v.x;
        y            = 0.0F + v.y;
    } else {
        const auto idx  = first + lane * heads;
        const bool live = lane < kInvariantSplits && lane * per < tiles;
        const float l   = live ? partials.sum[idx] : 0.0F;
        const float m   = l > 0.0F ? partials.maximum[idx] : -INFINITY;
        float2 values[kInvariantSplits]{};
#pragma unroll
        for (int sp = 0; sp < kInvariantSplits; ++sp) {
            if (sp * per < tiles) {
                const auto o = (first + sp * heads) * kHeadDim + 2 * threadIdx.x;
                values[sp]   = load_vec<float2>(partials.acc + o);
            }
        }
        const float top  = warp_max(m);
        const float wgt  = l > 0.0F ? exp2f(m - top) : 0.0F;
        const float part = __fmul_rn(wgt, l);
#pragma unroll
        for (int sp = 0; sp < kInvariantSplits; ++sp) {
            const float w = __shfl_sync(kFullWarpMask, wgt, sp);
            den += __shfl_sync(kFullWarpMask, part, sp);
            x += w != 0.0F ? w * values[sp].x : 0.0F;
            y += w != 0.0F ? w * values[sp].y : 0.0F;
        }
    }
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float a = den > 0.0F ? (j ? y : x) / den : 0.0F;
        if (gate) a *= 1.0F / (1.0F + expf(-__bfloat162float(gate[dst + j])));
        out[dst + j] = __float2bfloat16_rn(a);
    }
}

// The last live tile of a union may reserve more split slots than it
// actually writes. Consume only its contiguous prefix of written slots.
template <int Max>
__global__
__launch_bounds__(128) void qsa_union_packet_kernel(Partials p, RowsView rows, UnionView u, int cap,
                                                    const __nv_bfloat16* __restrict__ gate,
                                                    __nv_bfloat16* __restrict__ out) {
    constexpr int Threads = 64, N = 4, heads_per_cta = 2;
    static_assert(kHeadDim == Threads * N);
    const int h     = blockIdx.x * heads_per_cta + threadIdx.x / Threads;
    const int heads = gridDim.x * heads_per_cta;
    const int t = blockIdx.y, b = blockIdx.z, lane = threadIdx.x & 31;
    const int width = rows.width, live = live_rows(rows, b);
    const int row  = threadIdx.x % Threads;
    const auto dst = ((std::int64_t(b) * width + t) * heads + h) * kHeadDim + row * N;
    if (t >= live) {
#pragma unroll
        for (int k = 0; k < N; ++k) out[dst + k] = __float2bfloat16_rn(0.f);
        return;
    }
    const int stride = row_tile_stride(width, rows.group), tile = t / stride;
    const int group         = b * row_tiles(width, rows.group) + tile;
    const std::int64_t step = stride * heads;
    const auto first        = (std::int64_t(group) * cap * stride + t - tile * stride) * heads + h;
    const int count         = u.count[group];
    const auto split        = split_range(count, min(stride, live - tile * stride), cap, 0);
    // Split zero ends at the number of tiles assigned to each split.
    // The final assigned split may be short, the others are empty.
    const int records =
        split.end > 0 ? ((count + kTileBlocks - 1) / kTileBlocks + split.end - 1) / split.end : 0;
    const float l        = lane < records ? p.sum[first + lane * step] : 0.f;
    const float m        = l > 0.f ? p.maximum[first + lane * step] : -INFINITY;
    float values[Max][N] = {};
#pragma unroll
    for (int r = 0; r < Max; ++r)
        if (r < records) {
            auto src     = p.acc + (first + r * step) * kHeadDim + row * N;
            const auto v = load_vec<float4>(src);
            values[r][0] = v.x;
            values[r][1] = v.y;
            values[r][2] = v.z;
            values[r][3] = v.w;
        }
    const float top  = warp_max(m);
    const float w    = l > 0.f ? exp2f(m - top) : 0.f;
    const float term = __fmul_rn(w, l);
    float den = 0.f, num[N] = {};
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r >= records) break;
        float wt = __shfl_sync(0xffffffffU, w, r);
        den += __shfl_sync(0xffffffffU, term, r);
#pragma unroll
        for (int j = 0; j < N; ++j) num[j] += wt != 0.f ? wt * values[r][j] : 0.f;
    }
#pragma unroll
    for (int j = 0; j < N; ++j) {
        float x = den > 0.f ? num[j] / den : 0.f;
        if (gate) x *= 1.f / (1.f + expf(-__bfloat162float(gate[dst + j])));
        out[dst + j] = __float2bfloat16_rn(x);
    }
}

void trial(int W,int batch,int H,int kind){
 int stride=W>16?8:W,ng=(W+stride-1)/stride,groups=batch*ng;
 int cap=std::min(256,(2*sms+groups-1)/groups);
 if(cap<=1||cap>25||(batch>2&&W>350))return;
 int T=W*batch,N=groups*stride*cap*H;
 Buf<float> acc(size_t(N)*256),mx(N),den(N);
 Buf<int> count(groups),valid(batch);
 Buf<B> out(T*H*256),gate(out.n);
 auto a=vals<float>(acc.n),m=vals<float>(N,4),l=vals<float>(N,3);auto g=vals<B>(gate.n,2);
 for(float& x:l)x=std::abs(x)+1.f;
 std::vector<int> cnt(groups,513),v(batch,W),n(groups);
 for(int b=0;b<batch;b++){
    if(kind==2)v[b]=std::max(0,W-3*(b+1));
    for(int q=0;q<ng;q++){
       int z=b*ng+q,live=std::min(stride,v[b]-q*stride);
       cnt[z]=live<=0?0:kind==1?std::min(4096,513*live):kind==2?(z%5==1?0:z%5==2?7:151+z%53):401+(z*173)%113;
       int tiles=(cnt[z]+7)/8;
       int lo=live<=2?1:std::max(4,live/2);
       int splits=std::min(cap,(tiles+lo-1)/lo);
       int step=splits?(tiles+splits-1)/splits:1;
       n[z]=(tiles+step-1)/step;
       for(int r=0;r<cap;r++)for(int j=0;j<stride*H;j++){
          int id=((z*cap+r)*stride)*H+j;
          if(r>=n[z]||j/H>=live){m[id]=l[id]=NAN;std::fill_n(a.data()+id*256,256,NAN);}
          else if(kind==2&&id%9==0){m[id]=-INFINITY;l[id]=0;std::fill_n(a.data()+id*256,256,NAN);}
       }
    }
 }
 acc.up(a);mx.up(m);den.up(l);count.up(cnt);valid.up(v);gate.up(g);
 Partials partial{acc.p,mx.p,den.p}; RowsView rows{nullptr,nullptr,kind==2?valid.p:nullptr,nullptr,W,batch,1,W>16?8:0,0};
 UnionView uni{nullptr,count.p,128};
 bool gated=kind!=1;
 auto oldfn=W<=8?qsa_short_merge_kernel:qsa_sparse_merge_kernel;
 std::vector<B> prior;
 {
  auto launch=[&](bool cand){
    if(!cand||W<=16||cap>16)oldfn<<<dim3(H,W,batch),256,0,s>>>(partial,rows,uni,cap,gated?gate.p:nullptr,out.p);
    else{
     auto fn=cap<=4?qsa_union_packet_kernel<4>:cap<=8?qsa_union_packet_kernel<8>:qsa_union_packet_kernel<16>;
     fn<<<dim3(H/2,W,batch),128,0,s>>>(partial,rows,uni,cap,gated?gate.p:nullptr,out.p);
    }
  };
  check(launch,[&](bool cand){auto y=out.get();if(cand)compare(prior,y);else prior=y;out.reset();});
  for(int t=0;t<T;t+=1+T/28)for(int h:{0,H/2,H-1}){
    int i=t%W,b=t/W,z=b*ng+i/stride;
    for(int d=0;d<256;d++){
      double x=0,l0=0;
      if(i<v[b])for(int j=0;j<n[z];j++){
         int p=((z*cap+j)*stride+i%stride)*H+h;
         if(l[p]>0){double ww=std::exp2(double(m[p]));x+=ww*a[p*256+d];l0+=ww*l[p];}
      }
      int at=(t*H+h)*256+d;
      double want=l0>0?x/l0:0;
      if(gated)want/=1+std::exp(-double(float(g[at])));
      VALID(std::abs(want-float(prior[at]))<.000003+.004*std::abs(want));
    }
  }
  bench("v2f",W,batch,H,cap,kind,8,launch);
 }
}
void run(){
 for(int width:{8,16,19,31,45,79,103,127,162,271,489,801})for(int b:{1,2,5,7})for(int h:{16,24})for(int k:{0,1,2})
    trial(width,b,h,k);
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");qm::run();CK(cudaStreamDestroy(s));return 0;}
