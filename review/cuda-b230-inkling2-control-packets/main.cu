#include "tim.cuh"
#include "warp.cuh"
using ninferno::ops::block_reduce_sum;
using ninferno::ops::warp_reduce_sum;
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

__device__ __forceinline__ float loadbf(const __nv_bfloat16* p, std::int64_t i) {
    return __bfloat162float(p[i]);
}
__global__ void control_kernel(const __nv_bfloat16* cur, const __nv_bfloat16* msg,
                               const __nv_bfloat16* gain, const __nv_bfloat16* forget,
                               __nv_bfloat16* out, std::int64_t n) {
    const std::int64_t i = blockIdx.x * static_cast<std::int64_t>(blockDim.x) + threadIdx.x;
    if (i >= n) { return; }
    const float c = loadbf(cur, i);
    out[i] = __float2bfloat16(c - tanhf(loadbf(forget, i)) * c + tanhf(loadbf(gain, i)) * loadbf(msg, i));
}

// Keep each lane's strided values in registers through the reduction. Both the
// per-lane and the block sum use the same order as the streaming path.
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
        values[i]   = h < hidden ? loadbf(x, h) : 0.0F;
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

struct ControllerNorm {
    const __nv_bfloat162 *cur, *msg, *gain, *forget, *weight;
    __nv_bfloat162* out;
};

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

struct ControllerPairs {
    const __nv_bfloat16* cur[3];
    const __nv_bfloat16* msg[3];
    __nv_bfloat16* out[3];
};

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
        values[j]   = h < hidden ? loadbf(x, h) : 0.0F;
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

// Each lane represents two adjacent scalar lanes. XOR 16..2 becomes
// XOR 8..1, then the channels meet for the last addition.
template<int Items>
__global__ void norm_pair_packets_kernel(const __nv_bfloat16* a,const __nv_bfloat16* b,
                                         __nv_bfloat16* dest,int hidden) {
    const std::int64_t t=blockIdx.y;
    const int half=blockIdx.x;
    const auto* in = reinterpret_cast<const __nv_bfloat162*>((half?b:a)+t*hidden);
    auto* out = reinterpret_cast<__nv_bfloat162*>(dest+(2*t+half)*hidden);
    __shared__ float sums[8];
    float2 values[Items];
    float lo = 0, hi = 0;
#pragma unroll
    for(int j=0;j<Items;++j){
        const int c=threadIdx.x+128*j;
        float2 v=make_float2(0,0);
        if(c<hidden/2)v=__bfloat1622float2(in[c]);
        values[j]=v;
        lo+=v.x*v.x;hi+=v.y*v.y;
    }
#pragma unroll
    for(int d=8;d>0;d>>=1) {
        lo+=__shfl_xor_sync(0xffffffffU,lo,d,16);
        hi+=__shfl_xor_sync(0xffffffffU,hi,d,16);
    }
    if(threadIdx.x%16==0)sums[threadIdx.x/16]=lo+hi;
    __syncthreads();
    float sq=0;
#pragma unroll
    for(int j=0;j<8;++j)sq+=sums[j];
    const float inv=rsqrtf(sq/hidden+1e-6F);
#pragma unroll
    for(int j=0;j<Items;++j){
        const int c=threadIdx.x+128*j;
        if(c>=hidden/2) continue;
        const auto v=__floats2bfloat162_rn(values[j].x*inv,values[j].y*inv);
        out[c]=v;
    }
}


__global__ void control_packet_kernel(const __nv_bfloat162* cur,const __nv_bfloat162* msg,
    const __nv_bfloat162* gain,const __nv_bfloat162* forget,__nv_bfloat162* out,std::int64_t pairs) {
    const std::int64_t i=blockIdx.x*static_cast<std::int64_t>(blockDim.x)+threadIdx.x;
    if(i>=pairs)return;
    const auto x=__bfloat1622float2(cur[i]);
    const auto v=__bfloat1622float2(msg[i]);
    const auto u=__bfloat1622float2(gain[i]);
    const auto z=__bfloat1622float2(forget[i]);
    out[i]=__floats2bfloat162_rn(x.x-tanhf(z.x)*x.x+tanhf(u.x)*v.x, x.y-tanhf(z.y)*x.y+tanhf(u.y)*v.y);
}


template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}

void inkcase(int h,int t,int offset,int sms){
 int n=h*t;
 Buf<bf> x(4*n+32),y(2*n+64);
 x.fillbf();
 for(int i=0;i<4*n;i+=79)x.cpu[i]=__float2bfloat16((int(rng()%300)-150)*0.25f);
 for(int i=3;i<4*n;i+=947)x.cpu[i]=__float2bfloat16(0.0F);
 x.put();
 int steps=t<=16?36:t<=128?16:6;string key=to_string(h)+"-"+to_string(t)+"-"+to_string(offset)+"-"+to_string(sms);
 auto a=x.d+offset;auto b=x.d+n;auto out=y.d+32;
 auto test=[&](string tag,bool enabled,fn old,fn next){
  vector<bf>ref;
  Jobs jobs{{"stock",old},{enabled?"pairs":"same",enabled?next:old}};
  bench(tag,key,jobs,[&]{y.clear();},[&]{compare(y,ref);},steps,4);
 };
 int items=h<=2048?8:h==2304&&t<=8?9:16;
 auto xm=x.d;
 test("ctl",n%2==0&&offset==0&&n>=8LL*256*sms,[&]{control_kernel<<<(n+255)/256,256,0,ST>>>(a,b,xm+2*n,xm+3*n,out,n);},
 [&]{control_packet_kernel<<<(n+255)/256,128,0,ST>>>((b2*)a,(b2*)b,(b2*)(xm+2*n),(b2*)(xm+3*n),(b2*)out,n/2);});
 auto last=items==8?norm_pair_resident_kernel<8>:items==9?norm_pair_resident_kernel<9>:norm_pair_resident_kernel<16>;
 auto next=h<=2048?norm_pair_packets_kernel<8>:h<=2560?norm_pair_packets_kernel<10>:h<=3072?norm_pair_packets_kernel<12>:norm_pair_packets_kernel<16>;
 test("pair",h%2==0&&offset==0&&items!=9,[&]{last<<<dim3(2,t),256,0,ST>>>(a,b,out,h);},[&]{next<<<dim3(2,t),128,0,ST>>>(a,b,out,h);});
}
int main(int argc,char**argv){
 start(argc,argv);int sm=0;CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));
 for(int h:{1024,1536,2048,2304,2560,2816,3072,4096}){
   vector<int> ts{1,2,3,4,8,9,16,24,32,63,64,96,128,192,256,512,1024,sm,sm+3,2*sm-1,(sm*2048+h-1)/h};
   sort(ts.begin(),ts.end());ts.erase(unique(ts.begin(),ts.end()),ts.end());
   for(int t:ts)inkcase(h,t,0,sm);
 }
 for(int h:{1031,1282,2050,2302,3074,4094})for(int t:{1,17,257})for(int o:{0,1})inkcase(h,t,o,sm);
 finish();
}
