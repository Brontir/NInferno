#include "bench.h"
namespace panels {
constexpr int kAttnDim=256;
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

// Multi-head calls give each head its own block along Y. A single
// head keeps the original loop and its one-dimensional grid.
template <bool Parallel>
__global__ __launch_bounds__(kAttnDim) void combine_kernel(const float* partial, int splits,
                                                           int heads, __nv_bfloat16* out) {
    const int t = blockIdx.x, d = threadIdx.x;
    const float* rec = partial + static_cast<std::int64_t>(t) * splits * heads * (2 + kAttnDim);
    const int begin  = Parallel ? static_cast<int>(blockIdx.y) : 0;
    const int end    = Parallel ? begin + 1 : heads;
    for (int h = begin; h < end; ++h) {
        float m = -INFINITY;
        for (int p = 0; p < splits; ++p) m = fmaxf(m, rec[(p * heads + h) * (2 + kAttnDim)]);
        float l = 0.0F, y = 0.0F;
        if (m != -INFINITY) {
            for (int p = 0; p < splits; ++p) {
                const float* r = rec + (p * heads + h) * (2 + kAttnDim);
                if (r[0] == -INFINITY) continue;
                const float w = __expf(r[0] - m);
                l += r[1] * w;
                y += r[2 + d] * w;
            }
        }
        out[(static_cast<std::int64_t>(t) * heads + h) * kAttnDim + d] =
            __float2bfloat16(l > 0.0F ? y / l : 0.0F);
    }
}

// Multiple heads at intermediate query widths. Each pair of output
// features can issue all of its loads before the coefficient chain.
// The producer writes a full pair even for an empty split. Suppress
// its arithmetic here, retaining the merge order of combine_kernel.
template <int Max>
__global__ __launch_bounds__(128) void combine_local_kernel(const float* partial, int splits,
                                                            int heads, __nv_bfloat16* out) {
    constexpr int pairs = (kAttnDim + 2) / 2;
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const auto* row =
        reinterpret_cast<const float2*>(partial) + (std::int64_t(t) * splits * heads + h) * pairs;
    float2 stats[Max], vals[Max];
    float m = -INFINITY;
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r < splits) {
            stats[r] = row[r * heads * pairs];
            vals[r]  = row[r * heads * pairs + 1 + d];
            m        = fmaxf(m, stats[r].x);
        }
    }
    float l = 0.f, x = 0.f, y = 0.f;
#pragma unroll
    for (int r = 0; r < Max; ++r) {
        if (r < splits && stats[r].x != -INFINITY) {
            const float w = __expf(stats[r].x - m);
            l += stats[r].y * w;
            x += vals[r].x * w;
            y += vals[r].y * w;
        }
    }
    auto* dst = out + (std::int64_t(t) * heads + h) * kAttnDim + 2 * d;
    dst[0]    = __float2bfloat16(l > 0 ? x / l : 0.f);
    dst[1]    = __float2bfloat16(l > 0 ? y / l : 0.f);
}

// Sixteen partials fit in half a warp. The producer stores a float pair per
// lane even in an empty split, and both the record and its pitch are pair-aligned.
__global__ __launch_bounds__(128) void combine_sixteen_kernel(const float* partial, int heads,
                                                              __nv_bfloat16* out) {
    constexpr int kSplits = 16;
    constexpr int kPairs  = (2 + kAttnDim) / 2;
    const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, lane = d & 31;
    const auto* row = reinterpret_cast<const float2*>(partial) +
                      (static_cast<std::int64_t>(t) * kSplits * heads + h) * kPairs;
    const auto stat = row[(lane & 15) * heads * kPairs];
    float2 values[kSplits];
#pragma unroll
    for (int p = 0; p < kSplits; ++p) values[p] = row[p * heads * kPairs + d + 1];
    const float m        = warp_max<kSplits>(fmaxf(stat.x, -INFINITY));
    const bool live      = stat.x != -INFINITY;
    const float w        = live ? __expf(stat.x - m) : 0.0F;
    const unsigned valid = __ballot_sync(0xffffffffU, live);
    float l = 0.0F, x = 0.0F, y = 0.0F;
#pragma unroll
    for (int p = 0; p < kSplits; ++p) {
        const float wp = __shfl_sync(0xffffffffU, w, p);
        const float lp = __shfl_sync(0xffffffffU, stat.y, p);
        if ((valid >> p) & 1U) {
            l += lp * wp;
            x += values[p].x * wp;
            y += values[p].y * wp;
        }
    }
    auto* dst = out + (static_cast<std::int64_t>(t) * heads + h) * kAttnDim + 2 * d;
    dst[0]    = __float2bfloat16(l > 0.0F ? x / l : 0.0F);
    dst[1]    = __float2bfloat16(l > 0.0F ? y / l : 0.0F);
}

void trial(int T,int H,int mask){
 int cap=std::min(16,(2*sms+T-1)/T);
 if(cap<=1||cap>=16)return;
 Buf<float> rec(T*cap*H*258);Buf<B> out(T*H*256);
 auto data=vals<float>(rec.n,2.f);
 for(int j=0;j<T*H*cap;++j){
  auto p=data.data()+j*258;
  if(mask==1&&(j%2==1||((j/H)/cap)%4==0)){p[0]=-INFINITY;p[1]=0.f;std::fill_n(p+2,256,NAN);}
  else p[1]=std::abs(p[1])+1.5f;
 }
 rec.up(data);
 std::vector<B> gold;
 {
  auto launch=[&](bool cand){
   if(H==1)combine_kernel<false><<<T,256,0,s>>>(rec.p,cap,H,out.p);
   else if(!cand)combine_kernel<true><<<dim3(T,H),256,0,s>>>(rec.p,cap,H,out.p);
   else {
    auto fn=cap<=2?combine_local_kernel<2>:cap<=4?combine_local_kernel<4>:cap<=8?combine_local_kernel<8>:combine_local_kernel<15>;
    fn<<<dim3(T,H),128,0,s>>>(rec.p,cap,H,out.p);
   }
  };
  check(launch,[&](bool cand){auto v=out.get();if(cand)compare(v,gold);else gold=v;out.reset();});
  for(int t=0;t<T;t+=1+T/13)for(int h:{0,H/2,H-1}){
    auto at=[&](int r){return data.data()+((t*cap+r)*H+h)*258;};
    double m=-INFINITY,l=0;
    for(int r=0;r<cap;++r)m=std::max(m,double(at(r)[0]));
    for(int r=0;r<cap;++r)if(at(r)[1]>0)l+=at(r)[1]*exp(at(r)[0]-m);
    for(int d=0;d<256;d++){
      double z=0;
      for(int r=0;r<cap;++r)if(at(r)[1]>0)z+=at(r)[d+2]*exp(at(r)[0]-m);
      double want=l>0?z/l:0;
      VALID(std::abs(want-float(gold[(t*H+h)*256+d]))<.00001+.004*std::abs(want));
    }
  }
  bench("u52f",T,1,H,cap,mask,12,launch);
 }
}
void run(){
 std::vector<int> cases={7,14,20,24,31,43,59,61,83,91,119,123,137,156,182,217,310};
 for(int cap=2;cap<16;++cap)cases.push_back((2*sms+cap-1)/cap+1);
 std::sort(cases.begin(),cases.end());cases.erase(std::unique(cases.begin(),cases.end()),cases.end());
 for(int t:cases)for(int h:{1,3,4,9,12,15,16})for(int mask:{0,1})trial(t,h,mask);
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");panels::run();CK(cudaStreamDestroy(s));return 0;}
