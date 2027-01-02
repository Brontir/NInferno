#include "bench.h"
namespace ink {
constexpr int kInkling2MaxMixStates=12,kInkling2MaxMixQueries=4;
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v = fmaxf(v, __shfl_xor_sync(0xffffffffU, v, o)); }
    return v;
}

// Sum over a block of blockDim.x (a multiple of 32, <= 1024) threads; every thread gets it.
__device__ float block_sum(float v, float* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) { scratch[warp] = v; }
    __syncthreads();
    float total = 0;
    for (int w = 0; w < warps; ++w) { total += scratch[w]; }
    return total;
}

__device__ __forceinline__ float bf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}

struct MixParams {
    const __nv_bfloat16* states[kInkling2MaxMixStates];
    __nv_bfloat16* out[kInkling2MaxMixQueries];
    const float* query;
    int count, queries, hidden;
};

constexpr int kMixThreads = 256;
constexpr int kMixSums    = kInkling2MaxMixStates * (kInkling2MaxMixQueries + 1);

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

struct ControllerPairs {
    const __nv_bfloat16* cur[3];
    const __nv_bfloat16* msg[3];
    __nv_bfloat16* out[3];
};
struct ControllerNorm {
    const __nv_bfloat162 *cur, *msg, *gain, *forget, *weight;
    __nv_bfloat162* out;
};
namespace base {
constexpr int kNormThreads = 256;
constexpr int kFullPairItems = 9;

// Full controller rows have a private set of eight warp sums. Nothing
// reads it before the reduction, so only the publication needs a barrier.
// Keep the original accumulation order even when copying the row.
template <int Items>
__device__ __forceinline__ float norm_pair_sum(float v, float* scratch) {
    if constexpr (Items != kFullPairItems) return block_sum(v, scratch);
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (int w = 0; w < kNormThreads / 32; ++w) total += scratch[w];
    return total;
}

template <int kNormItems>
__global__ void norm_pair_resident_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                          __nv_bfloat16* out, int width) {
    constexpr bool full = kNormItems == kFullPairItems;
    const int hidden    = full ? kNormItems * kNormThreads : width;
    __shared__ __align__(kNormItems == kFullPairItems ? 16 : 4) float scratch[kNormThreads / 32];
    const std::int64_t t = blockIdx.y;
    const int half       = blockIdx.x;
    const auto* x        = (half ? b : a) + t * hidden;
    float values[kNormItems];
    float sq = 0;
#pragma unroll
    for (int i = 0; i < kNormItems; ++i) {
        const int h = threadIdx.x + i * kNormThreads;
        values[i]   = h < hidden ? bf(x, h) : 0.0F;
        sq += values[i] * values[i];
    }
    const float inv = rsqrtf(norm_pair_sum<kNormItems>(sq, scratch) / hidden + 1e-6F);
#pragma unroll
    for (int i = 0; i < kNormItems; ++i) {
        const int h = threadIdx.x + i * kNormThreads;
        if (h < hidden) {
            out[t * 2 * hidden + half * hidden + h] = __float2bfloat16(values[i] * inv);
        }
    }
}

// Each lane represents two adjacent scalar lanes. XOR 16..2 becomes
// XOR 8..1, then the channels meet for the last addition.
template <int Items>
__global__ void norm_pair_packets_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                         __nv_bfloat16* dest, int hidden) {
    const std::int64_t t = blockIdx.y;
    const int half       = blockIdx.x;
    const auto* in       = reinterpret_cast<const __nv_bfloat162*>((half ? b : a) + t * hidden);
    auto* out            = reinterpret_cast<__nv_bfloat162*>(dest + (2 * t + half) * hidden);
    __shared__ float sums[8];
    float2 values[Items];
    float lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int c = threadIdx.x + 128 * j;
        float2 v    = make_float2(0, 0);
        if (c < hidden / 2) v = __bfloat1622float2(in[c]);
        values[j] = v;
        lo += v.x * v.x;
        hi += v.y * v.y;
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        lo += __shfl_xor_sync(0xffffffffU, lo, d, 16);
        hi += __shfl_xor_sync(0xffffffffU, hi, d, 16);
    }
    if (threadIdx.x % 16 == 0) sums[threadIdx.x / 16] = lo + hi;
    __syncthreads();
    float sq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sq += sums[j];
    const float inv = rsqrtf(sq / hidden + 1e-6F);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int c = threadIdx.x + 128 * j;
        if (c >= hidden / 2) continue;
        const auto v = __floats2bfloat162_rn(values[j].x * inv, values[j].y * inv);
        out[c]       = v;
    }
}




template <int Block, int Passes, bool FourTerms>
__global__ void controller_norm_kernel(ControllerNorm first, ControllerNorm second,
                                       ControllerNorm third, int d, float eps) {
    const auto p    = blockIdx.y == 0 ? first : blockIdx.y == 1 ? second : third;
    const int pairs = d / 2;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * pairs;
    __nv_bfloat162 values[Passes], weights[Passes];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i >= pairs) continue;
        const auto at = base + i;
        const auto a = __bfloat1622float2(p.cur[at]), b = __bfloat1622float2(p.msg[at]),
                   g = __bfloat1622float2(p.gain[at]), f = __bfloat1622float2(p.forget[at]);
        values[j]      = __floats2bfloat162_rn(a.x - tanhf(f.x) * a.x + tanhf(g.x) * b.x,
                                               a.y - tanhf(f.y) * a.y + tanhf(g.y) * b.y);
        weights[j]     = p.weight[i];
        const float2 v = __bfloat1622float2(values[j]);
        if constexpr (FourTerms)
            sum = sum + v.x * v.x + v.y * v.y;
        else
            sum += v.x * v.x + v.y * v.y;
    }
    __shared__ float warps[Block / 32];
    __shared__ float inv;
    const float total = block_reduce_sum<Block>(sum, warps);
    if (threadIdx.x == 0) inv = rsqrtf(total / static_cast<float>(d) + eps);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i >= pairs) continue;
        const float2 v = __bfloat1622float2(values[j]), w = __bfloat1622float2(weights[j]);
        p.out[base + i] = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}



template <int Items, bool Common>
__global__ void controller_pairs_kernel(ControllerPairs p, int width) {
    constexpr int threads = kNormThreads;
    const int hidden      = Items == kFullPairItems ? Items * threads : width;
    __shared__ __align__(Items == kFullPairItems ? 16 : 4) float scratch[threads / 32];
    const std::int64_t t = blockIdx.x;
    const int plane      = blockIdx.y;
    const bool message   = Common ? plane != 0 : plane % 2 != 0;
    const int i          = Common ? (message ? plane - 1 : 0) : plane / 2;
    const auto* msg      = i == 0 ? p.msg[0] : i == 1 ? p.msg[1] : p.msg[2];
    const auto* cur      = i == 0 ? p.cur[0] : i == 1 ? p.cur[1] : p.cur[2];
    auto* out            = i == 0 ? p.out[0] : i == 1 ? p.out[1] : p.out[2];
    const auto* x        = (message ? msg : cur) + t * hidden;
    float values[Items];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int h = threadIdx.x + j * threads;
        values[j]   = h < hidden ? bf(x, h) : 0.0F;
        sum += values[j] * values[j];
    }
    const float inv = rsqrtf(norm_pair_sum<Items>(sum, scratch) / hidden + 1e-6F);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int h = threadIdx.x + j * threads;
        if (h >= hidden) continue;
        const auto v   = __float2bfloat16(values[j] * inv);
        const auto dst = (2 * t + int(message)) * hidden + h;
        out[dst]       = v;
        if (Common && !message) {
            p.out[1][dst] = v;
            p.out[2][dst] = v;
        }
    }
}

}
namespace u3 {
constexpr int kNormThreads = 256;
constexpr int kFullPairItems = 9;

// Full controller rows have a private set of eight warp sums. Nothing
// reads it before the reduction, so only the publication needs a barrier.
// Keep the original accumulation order even when copying the row.
template <int Items>
__device__ __forceinline__ float norm_pair_sum(float v, float* scratch) {
    if constexpr (Items != kFullPairItems) return block_sum(v, scratch);
    v = warp_sum(v);
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x / 32] = v;
    __syncthreads();
    float total = 0;
#pragma unroll
    for (int w = 0; w < kNormThreads / 32; ++w) total += scratch[w];
    return total;
}

template <int kNormItems>
__global__ void norm_pair_resident_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                          __nv_bfloat16* out, int width) {
    constexpr bool full = kNormItems == kFullPairItems;
    const int hidden    = full ? kNormItems * kNormThreads : width;
    __shared__ __align__(kNormItems == kFullPairItems ? 16 : 4) float scratch[kNormThreads / 32];
    const std::int64_t t = blockIdx.y;
    const int half       = blockIdx.x;
    const auto* x        = (half ? b : a) + t * hidden;
    float values[kNormItems];
    float sq = 0;
#pragma unroll
    for (int i = 0; i < kNormItems; ++i) {
        const int h = threadIdx.x + i * kNormThreads;
        values[i]   = h < hidden ? bf(x, h) : 0.0F;
        sq += values[i] * values[i];
    }
    const float inv = rsqrtf(norm_pair_sum<kNormItems>(sq, scratch) / hidden + 1e-6F);
#pragma unroll
    for (int i = 0; i < kNormItems; ++i) {
        const int h = threadIdx.x + i * kNormThreads;
        if (h < hidden) {
            out[t * 2 * hidden + half * hidden + h] = __float2bfloat16(values[i] * inv);
        }
    }
}

// Each lane represents two adjacent scalar lanes. XOR 16..2 becomes
// XOR 8..1, then the channels meet for the last addition.
template <int Items>
__global__ void norm_pair_packets_kernel(const __nv_bfloat16* a, const __nv_bfloat16* b,
                                         __nv_bfloat16* dest, int hidden) {
    const std::int64_t t = blockIdx.y;
    const int half       = blockIdx.x;
    const auto* in       = reinterpret_cast<const __nv_bfloat162*>((half ? b : a) + t * hidden);
    auto* out            = reinterpret_cast<__nv_bfloat162*>(dest + (2 * t + half) * hidden);
    __shared__ float sums[8];
    float2 values[Items];
    float lo = 0, hi = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int c = threadIdx.x + 128 * j;
        float2 v    = make_float2(0, 0);
        if (c < hidden / 2) v = __bfloat1622float2(in[c]);
        values[j] = v;
        lo += v.x * v.x;
        hi += v.y * v.y;
    }
#pragma unroll
    for (int d = 8; d > 0; d >>= 1) {
        lo += __shfl_xor_sync(0xffffffffU, lo, d, 16);
        hi += __shfl_xor_sync(0xffffffffU, hi, d, 16);
    }
    if (threadIdx.x % 16 == 0) sums[threadIdx.x / 16] = lo + hi;
    __syncthreads();
    float sq = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) sq += sums[j];
    const float inv = rsqrtf(sq / hidden + 1e-6F);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int c = threadIdx.x + 128 * j;
        if (c >= hidden / 2) continue;
        const auto v = __floats2bfloat162_rn(values[j].x * inv, values[j].y * inv);
        out[c]       = v;
    }
}




template <int Block, int Passes, bool FourTerms>
__global__ void controller_norm_kernel(ControllerNorm first, ControllerNorm second,
                                       ControllerNorm third, int d, float eps) {
    const auto p    = blockIdx.y == 0 ? first : blockIdx.y == 1 ? second : third;
    const int pairs = d / 2;
    const auto base = static_cast<std::int64_t>(blockIdx.x) * pairs;
    __nv_bfloat162 values[Passes], weights[Passes];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i >= pairs) continue;
        const auto at = base + i;
        const auto a = __bfloat1622float2(p.cur[at]), b = __bfloat1622float2(p.msg[at]),
                   g = __bfloat1622float2(p.gain[at]), f = __bfloat1622float2(p.forget[at]);
        values[j]      = __floats2bfloat162_rn(a.x - tanhf(f.x) * a.x + tanhf(g.x) * b.x,
                                               a.y - tanhf(f.y) * a.y + tanhf(g.y) * b.y);
        weights[j]     = p.weight[i];
        const float2 v = __bfloat1622float2(values[j]);
        if constexpr (FourTerms)
            sum = sum + v.x * v.x + v.y * v.y;
        else
            sum += v.x * v.x + v.y * v.y;
    }
    __shared__ float warps[Block / 32];
    __shared__ float inv;
    const float total = block_reduce_sum<Block>(sum, warps);
    if (threadIdx.x == 0) inv = rsqrtf(total / static_cast<float>(d) + eps);
    __syncthreads();
#pragma unroll
    for (int j = 0; j < Passes; ++j) {
        const int i = threadIdx.x + j * Block;
        if (i >= pairs) continue;
        const float2 v = __bfloat1622float2(values[j]), w = __bfloat1622float2(weights[j]);
        p.out[base + i] = __floats2bfloat162_rn(v.x * inv * w.x, v.y * inv * w.y);
    }
}



template <int Items, bool Common>
__global__ void controller_pairs_kernel(ControllerPairs p, int width) {
    constexpr int threads = kNormThreads;
    const int hidden      = Items == kFullPairItems ? Items * threads : width;
    __shared__ __align__(Items == kFullPairItems ? 16 : 4) float scratch[threads / 32];
    const std::int64_t t = blockIdx.x;
    const int plane      = blockIdx.y;
    const bool message   = Common ? plane != 0 : plane % 2 != 0;
    const int i          = Common ? (message ? plane - 1 : 0) : plane / 2;
    const auto* msg      = i == 0 ? p.msg[0] : i == 1 ? p.msg[1] : p.msg[2];
    const auto* cur      = i == 0 ? p.cur[0] : i == 1 ? p.cur[1] : p.cur[2];
    auto* out            = i == 0 ? p.out[0] : i == 1 ? p.out[1] : p.out[2];
    const auto* x        = (message ? msg : cur) + t * hidden;
    float values[Items];
    float sum = 0;
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int h = threadIdx.x + j * threads;
        values[j]   = h < hidden ? bf(x, h) : 0.0F;
        sum += values[j] * values[j];
    }
    const float inv = rsqrtf(norm_pair_sum<Items>(sum, scratch) / hidden + 1e-6F);
#pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int h = threadIdx.x + j * threads;
        if (h >= hidden) continue;
        const auto v   = __float2bfloat16(values[j] * inv);
        const auto dst = (2 * t + int(message)) * hidden + h;
        out[dst]       = v;
        if (Common && !message) {
            p.out[1][dst] = v;
            p.out[2][dst] = v;
        }
    }
}

}
void trial(int mode,int t,int count){
 constexpr int d=2304;
 const int n=t*d;
 const int inputs=mode==3?6:mode==4?2:4*count;
 const int outputs=mode==3?6:mode==4?2:count;
 Buf<B> x(n*inputs),y(n*outputs),w(d*3);
 auto block=vals<B>(4093,1.5f);
 std::vector<B> input(x.n);
 for(size_t i=0;i<x.n;++i)input[i]=block[i%block.size()];
 auto weight=vals<B>(w.n,.75f);
 x.up(input);w.up(weight);
 ControllerPairs p{};
 ControllerNorm c[3]{};
 using P=__nv_bfloat162;
 for(int i=0;i<3;++i){
   if(mode==3){
    p.cur[i]=x.p+(count?0:i*n);p.msg[i]=x.p+(i+3)*n;p.out[i]=y.p+(2*i)*n;
   }
   if(mode==5&&i<count){
    auto r=reinterpret_cast<P*>(x.p+i*4*n);
    c[i]={r,r+n/2,r+n,r+n+n/2,reinterpret_cast<P*>(w.p+i*d),reinterpret_cast<P*>(y.p+i*n)};
   }
 }
 auto launch=[&](bool cand){
   auto fn=count?base::controller_pairs_kernel<16,true>:base::controller_pairs_kernel<16,false>;
   if(t<=8)fn=count?base::controller_pairs_kernel<9,true>:base::controller_pairs_kernel<9,false>;
   if(cand)fn=count?u3::controller_pairs_kernel<9,true>:u3::controller_pairs_kernel<9,false>;
   fn<<<dim3(t,count?4:6),256,0,s>>>(p,d);
 };
 std::vector<B> gold;
 check(launch,[&](bool cand){
  auto z=y.get();if(cand)compare(z,gold);else{gold=z;y.reset();}
 });
 for(int row=0;row<t;++row){
  
  for(int j=0;j<outputs;++j){
   int start=mode==5?j*n+row*d:(j/2)*2*n+(row*2+j%2)*d;
   double sq=0;
   std::vector<double> vals(d);
   for(int h=0;h<d;++h){
    int i=row*d+h;
    if(mode==5){
      int a=j*4*n+i;
      double v=float(input[a]);
      vals[h]=double(float(B(float(v-std::tanh(double(float(input[a+3*n])))*v+std::tanh(double(float(input[a+2*n])))*float(input[a+n])))));
    }else{
      int plane=mode==4?j:j%2?j/2+3:count?0:j/2;
      vals[h]=float(input[plane*n+i]);
    }
    sq+=vals[h]*vals[h];
   }
   const double inv=1./std::sqrt(sq/d+1e-6);
   for(int h=0;h<d;++h){
    double want=vals[h]*inv*(mode==5?float(weight[j*d+h]):1.f);
    VALID(std::abs(want-float(gold[start+h]))<.00005+(mode==5?.016:.005)*std::abs(want));
   }
  }
 }
 auto name=std::string("u")+std::to_string(mode);
 bench(name.c_str(),d,t,count,0,int(t>8),t>=256?16:70,launch);
}

void run(){
 cudaDeviceProp p; CK(cudaGetDeviceProperties(&p,0));
 int limit=p.l2CacheSize/(12*2*2304);
 VALID(limit>9);
 fprintf(stderr,"Controller L2 %d bytes, max eligible %d tokens\n",p.l2CacheSize,limit);
 std::vector<int> cases={2,6,7,10,11,15,17,28,43,53,73,118,160,193,271,391,555,921,limit/4,2*limit/3,limit-3,limit};
 std::sort(cases.begin(),cases.end());
 cases.erase(std::unique(cases.begin(),cases.end()),cases.end());
 for(int t:cases)if(t<=limit){trial(3,t,0);trial(3,t,1);}
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");ink::run();CK(cudaStreamDestroy(s));return 0;}
