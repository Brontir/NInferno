#include "tim.cuh"
#include <math_constants.h>
namespace ops {
__device__ __forceinline__ float rank_score(float value) {
    return isnan(value) ? __int_as_float(0xff800000) : value;
}

__device__ __forceinline__ std::uint32_t ordered_score_bits(float value) {
    value = rank_score(value);
    if (value == 0.0f) { value = 0.0f; }
    const std::uint32_t bits = __float_as_uint(value);
    return (bits & 0x80000000u) != 0 ? ~bits : (bits ^ 0x80000000u);
}

}
__device__ __forceinline__ float sigmoidf_(float x){return 1.f/(1.f+expf(-x));}
constexpr int kPredictionExperts = 512;

__global__ void prediction_topk_kernel(const __nv_bfloat16* __restrict__ logits, int e,
                                       const float* __restrict__ bias, int k,
                                       int* __restrict__ ids) {
    constexpr unsigned mask = 0xffffffffU;
    constexpr int per       = kPredictionExperts / 32;
    const int tid = threadIdx.x, t = blockIdx.x;
    const unsigned missing = ops::ordered_score_bits(-CUDART_INF_F);
    __shared__ unsigned row[kPredictionExperts];
    unsigned key = missing;
    if (tid < e) {
        const float v =
            sigmoidf_(__bfloat162float(logits[static_cast<std::size_t>(t) * e + tid])) + bias[tid];
        key = ops::ordered_score_bits(v);
    }
    row[tid] = key;
    __syncthreads();
    if (tid >= 32) return;
    unsigned value[per];
#pragma unroll
    for (int j = 0; j < per; ++j) value[j] = row[tid + j * 32];
    for (int r = 0; r < k; ++r) {
        unsigned best = 0;
#pragma unroll
        for (int j = 0; j < per; ++j) best = max(best, value[j]);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        best = __reduce_max_sync(mask, best);
#else
        for (int o = 16; o; o >>= 1) best = max(best, __shfl_xor_sync(mask, best, o));
#endif
        int at = kPredictionExperts;
#pragma unroll
        for (int j = 0; j < per; ++j)
            at = min(at, value[j] == best ? tid + j * 32 : kPredictionExperts);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        at = __reduce_min_sync(mask, at);
#else
        for (int o = 16; o; o >>= 1) at = min(at, __shfl_xor_sync(mask, at, o));
#endif
        if (tid == 0) ids[static_cast<std::size_t>(t) * k + r] = at;
        // Match the existing -inf replacement. Once all ranks are -inf, even in an all-NaN
        // row, id zero wins repeatedly and no padding index can win.
#pragma unroll
        for (int j = 0; j < per; ++j)
            if (tid + j * 32 == at) value[j] = missing;
    }
}

__global__ void wide_init_kernel(const __nv_bfloat16* __restrict__ e, int h, int s, int tokens,
                                 float* __restrict__ x) {
    const std::size_t n = static_cast<std::size_t>(h) * tokens;
    for (std::size_t idx = blockIdx.x * std::size_t(blockDim.x) + threadIdx.x; idx < n;
         idx += std::size_t(gridDim.x) * blockDim.x) {
        const std::size_t t = idx / h;
        const int i         = static_cast<int>(idx % h);
        const float v       = __bfloat162float(e[idx]);
        for (int k = 0; k < s; ++k) { x[t * h * s + k * h + i] = v; }
    }
}

constexpr int kThreads=256;
int grid_for(std::size_t n) {
    return static_cast<int>(std::min<std::size_t>((n + kThreads - 1) / kThreads, 4096));
}


namespace ntree{
constexpr int kPredictionExperts = 512;

__global__ void prediction_topk_kernel(const __nv_bfloat16* __restrict__ logits, int e,
                                       const float* __restrict__ bias, int k,
                                       int* __restrict__ ids) {
    constexpr unsigned mask = 0xffffffffU;
    constexpr int per       = kPredictionExperts / 32;
    const int tid = threadIdx.x, t = blockIdx.x;
    const unsigned missing = ops::ordered_score_bits(-CUDART_INF_F);
    // A lane owns consecutive ids. Padding rotates the bank on
    // the consumer load; ties across lanes reduce by a ballot.
    __shared__ unsigned row[32][per+1];
    unsigned key = missing;
    if (tid < e) {
        const float v =
            sigmoidf_(__bfloat162float(logits[static_cast<std::size_t>(t) * e + tid])) + bias[tid];
        key = ops::ordered_score_bits(v);
    }
    row[tid/per][tid%per]=key;
    __syncthreads();
    if (tid >= 32) return;
    unsigned value[per];
#pragma unroll
    for (int j = 0; j < per; ++j) value[j] = row[tid][j];
    for (int r = 0; r < k; ++r) {
        unsigned key[per];
        int pos[per];
#pragma unroll
        for(int j=0;j<per;++j){key[j]=value[j];pos[j]=j;}
#pragma unroll
        for(int span=1;span<per;span*=2){
#pragma unroll
            for(int j=0;j<per;j+=span*2){
                if(key[j+span]>key[j])pos[j]=pos[j+span];
                key[j]=max(key[j],key[j+span]);
            }
        }
        int at=pos[0];
        unsigned best=key[0];
        const unsigned local=best;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        best = __reduce_max_sync(mask, best);
#else
        for (int o = 16; o; o >>= 1) best = max(best, __shfl_xor_sync(mask, best, o));
#endif
        const int won=__ffs(__ballot_sync(mask,best==local))-1;
        if(tid==won) ids[static_cast<std::size_t>(t)*k+r]=tid*per+at;
#pragma unroll
        for(int j=0;j<per;++j) if(tid==won && at==j)value[j]=missing;
    }
}
}

namespace w1{

__global__ void init_row(const __nv_bfloat16* __restrict__ e, int h, int s,
                         float* __restrict__ x){
    constexpr int width=1;
    const auto t=static_cast<std::size_t>(blockIdx.y);
    const auto i=(blockIdx.x*blockDim.x+threadIdx.x)*width;
    if(i>=h)return;
    const auto start=t*h*s+i;
    const float v=__bfloat162float(e[t*h+i]);
    #pragma unroll
    for(int k=0;k<4;++k)if(k<s)x[start+static_cast<std::size_t>(k)*h]=v;

}
}

void rankcase(int e,int t,int k,int mode){
 Buf<bf> x(e*t);x.fillbf();Buf<float>b(e);
 if(mode==0){
   for(auto&v:b.cpu)v=(int(rng()%2049)-1024)/8192.f;
 }else{
   for(int i=0;i<e*t;++i)x.cpu[i]=mode==1?bf(i%5==1?INFINITY:i%5==2?-INFINITY:0.f):bf(NAN);
   for(auto&v:b.cpu)v=(rng()%3)*.125f;
   x.put();
 }
 b.put();
 Buf<int> ids(t*k+16);
 vector<int> ref;
 Jobs jobs{{"stock",[&]{prediction_topk_kernel<<<t,512,0,ST>>>(x.d,e,b.d,k,ids.d);}}};
 jobs.emplace_back("tree",[&]{ntree::prediction_topk_kernel<<<t,512,0,ST>>>(x.d,e,b.d,k,ids.d);});

 auto key=to_string(e)+"-"+to_string(t)+"-"+to_string(k)+"-"+to_string(mode);
 bench("prefetch",key,jobs,[&]{ids.clear();},[&]{
    ids.get();if(ref.empty())ref=ids.cpu;EQ(ref==ids.cpu,0);
    for(int i=0;i<16;++i)EQ(unsigned(ref[t*k+i])==0xc1c1c1c1u,i);
    for(int i=0;i<t;++i){
        vector<double> value(e);
        for(int j=0;j<e;++j){
            double v=float(x.cpu[e*i+j]);value[j]=isnan(v)?-INFINITY:1./(1.+exp(-v))+b.cpu[j];
        }
        for(int j=0;j<k;++j){
            int winner=ref[i*k+j];
            int best=max_element(value.begin(),value.end())-value.begin();
            EQ(winner>=0&&winner<e,i);
            if(mode)EQ(winner==best,i);
            else EQ(value[best]-value[winner]<.000001,i);
            value[winner]=-INFINITY;
        }
    }
 },12,4);
}
void initcase(int h,int t,int s){
 Buf<bf> x(t*h);x.fillbf();
 Buf<float> y(t*h*s+16);
 Jobs jobs{{"stock",[&]{wide_init_kernel<<<grid_for(size_t(t)*h),256,0,ST>>>(x.d,h,s,t,y.d);}}};
 jobs.emplace_back("row1",[&]{w1::init_row<<<dim3((h+255)/256,t),256,0,ST>>>(x.d,h,s,y.d);});

 string key=to_string(h)+"-"+to_string(t)+"-"+to_string(s);
 bench("init",key,jobs,[&]{y.clear();},[&]{
   y.get();
   for(int i=0;i<t*h*s;i++)EQ(y.cpu[i]==float(x.cpu[i/(h*s)*h+i%h]),i);
   for(int i=0;i<16;i++)EQ(!memcmp(&y.cpu[t*h*s+i],"\301\301\301\301",4),i);
 },t*h>200000?3:12,t*h>200000?2:4);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int e:{64,128,192,256,288,384,448,512})for(int t:{1,3,7,16,63,256,1024})for(int k:{1,2,6,8,16})rankcase(e,t,k,0);
 for(int e:{1,15,16,17,31,127,255,257,511,512})for(int m:{1,2})rankcase(e,7,min(e,16),m);
 for(int h:{769,1024,1536,2048,2304,2688,3072,3073,4096,5120,8192})for(int t:{1,2,5,8,16,32,64,129,513})for(int s:{1,2,3,4})initcase(h,t,s);
}
