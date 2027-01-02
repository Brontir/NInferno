#include "tim.cuh"
namespace pdl {
__device__ __forceinline__ void trigger_dependents(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 cudaTriggerProgrammaticLaunchCompletion();
#endif
}
__device__ __forceinline__ void wait_for_dependencies(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 cudaGridDependencySynchronize();
#endif
}
}
constexpr int S=4;
__device__ __forceinline__ float sigmoidf_(float x) {
    constexpr float kMost = 0x1p120F;
    const float sum = 1.0F + expf(-x), d = sum > kMost ? kMost : sum; // a NaN stays one
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return fmaf(r, fmaf(-d, r, 1.0F), r);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffU, v, o); }
    return v;
}

__global__ void gate_mix_kernel(const float* res, const float* rstd, const float* gamma,
                                const __nv_bfloat16* gate, int hidden, __nv_bfloat16* out) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int c = 2 * (blockIdx.x * blockDim.x + threadIdx.x), t = blockIdx.y;
    if (c >= hidden) { return; }
    const long long base = static_cast<long long>(t) * S * hidden;
    float2 m             = make_float2(0.0F, 0.0F);
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = base + s * hidden + c;
        const float2 r     = *reinterpret_cast<const float2*>(res + at);
        const float2 g     = *reinterpret_cast<const float2*>(gamma + s * hidden + c);
        const float2 gt = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(gate + at));
        const float rs  = rstd[t * S + s];
        m.x             = fmaf(r.x * rs * g.x, sigmoidf_(gt.x), m.x);
        m.y             = fmaf(r.y * rs * g.y, sigmoidf_(gt.y), m.y);
    }
    *reinterpret_cast<__nv_bfloat162*>(out + static_cast<long long>(t) * hidden + c) =
        __floats2bfloat162_rn(m.x * (1.0F / S), m.y * (1.0F / S));
}

__global__ void combine_kernel(const float* res, const __nv_bfloat16* block, const float* inject,
                               int hidden, long long count, float* out) {
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= count) { return; }
    const long long K = static_cast<long long>(S) * hidden;
    const int t = static_cast<int>(idx / K), k = static_cast<int>(idx % K);
    const int s = k / hidden, c = k % hidden;
    const float b = __bfloat162float(block[static_cast<long long>(t) * hidden + c]);
    out[idx]      = fmaf(2.0F * sigmoidf_(inject[t * S + s]), b, res[idx]);
}

// Only the carried BF16 channels survive this combine.
__global__ void combine_bf16_kernel(const float* res, const __nv_bfloat16* block,
                                    const float* inject, int hidden, int tokens,
                                    __nv_bfloat16* out) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= hidden) return;
    for (long long t = blockIdx.y; t < tokens; t += gridDim.y) {
        const float b = __bfloat162float(block[t * hidden + c]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const auto i = t * S + s, at = i * hidden + c;
            out[at] = __float2bfloat16_rn(fmaf(2.0F * sigmoidf_(inject[i]), b, res[at]));
        }
    }
}
// The block column and each stream's gate are shared by all four updates.
// Each lane owns its column in every stream, including when out aliases res.
__global__ void combine_streams_kernel(const float* res, const __nv_bfloat16* block,
        const float* inject, int hidden, int tokens, float* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= static_cast<unsigned>(hidden)) return;
    for (long long t = blockIdx.y; t < tokens; t += gridDim.y) {
        const float b = __bfloat162float(block[t * hidden + c]);
#pragma unroll
        for (int s = 0; s < S; ++s) {
            const auto i = t * S + s, at = i * hidden + c;
            out[at] = fmaf(2.0F * sigmoidf_(inject[i]), b, res[at]);
        }
    }
}
// A block owns one stream and one channel interval. The sigmoid is
// independent of channel, so each warp issues it once.
template <class Out, bool Leader>
__global__ void combine_by_row(const float* res, const __nv_bfloat16* block,
        const float* inject, int hidden, int tokens, Out* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long i = blockIdx.y; i < (long long)tokens * S; i += gridDim.y) {
        float a = 0;
        if (!Leader || !(threadIdx.x & 31)) a = 2.0F * sigmoidf_(inject[i]);
        if constexpr (Leader) a=__shfl_sync(0xffffffffu,a,0);
        if (c < static_cast<unsigned>(hidden)) {
            const long long at = i * hidden + c;
            const float b = __bfloat162float(block[(i / S) * hidden + c]);
            out[at] = Out(fmaf(a, b, res[at]));
        }
    }
}
// Work on pairs while the four stream gates are live. Load adjacent
// gates once per warp, and keep the original scalar path for odd rows.
__global__ void combine_carry_pairs(const float* res, const __nv_bfloat162* block,
        const float* inject, int half_hidden, int tokens, __nv_bfloat162* out) {
    const unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    for (long long t = blockIdx.y; t < tokens; t += gridDim.y) {
        const auto lane = threadIdx.x & 31;
        const float a = lane < S ? 2.0F * sigmoidf_(inject[t*S+lane]) : 0.0F;
        float gate[S];
#pragma unroll
        for(int s=0;s<S;++s) gate[s]=__shfl_sync(0xffffffffu,a,s);
        if (c >= static_cast<unsigned>(half_hidden)) continue;
        const float2 b=__bfloat1622float2(block[t*half_hidden+c]);
#pragma unroll
        for(int s=0;s<S;++s){
           long long at=(t*S+s)*half_hidden+c;
           float2 x=reinterpret_cast<const float2*>(res)[at];
           out[at]=__floats2bfloat162_rn(fmaf(gate[s],b.x,x.x),fmaf(gate[s],b.y,x.y));
        }
    }
}
__global__ void __launch_bounds__(512)
    inject_rows_kernel(const float* w, const __nv_bfloat16* xn, int K, float* inject) {
    __shared__ float part[512 / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;
    float acc              = 0.0F;
    for (int k = tid; k < K; k += 512) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < 512 / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}
__global__ void __launch_bounds__(512)
    piped_inject_kernel(const float* w, const __nv_bfloat16* xn, int K, float* inject) {
    __shared__ float part[512 / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;
    float acc              = 0.0F;
    #pragma unroll 8
    for (int k = tid; k < K; k += 512) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < 512 / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}

template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}
int sm,l2;
void hc(int H,int T,int mode){
 int N=H*T;
 Buf<bf> x(N);x.fillbf();
 Buf<float> r(4*N+32),f(4*N+32),w(4*T);
 r.fillbf();w.fillbf();
 Buf<bf> y(4*N+32);
 auto out=mode==1?r.d:f.d;
 Jobs fs;
 string key=to_string(H)+"-"+to_string(T)+"-"+to_string(mode);
 int steps=T<=16?20:T<=128?8:3;
 if(mode<2){
 fs.push_back({"stock",[&]{combine_kernel<<<(N*4+255)/256,256,0,ST>>>(r.d,x.d,w.d,H,4*N,out);}});

 if(1LL*H*T>=512LL*sm)fs.push_back({"fold",[&]{combine_streams_kernel<<<dim3((H+255)/256,min(65535,T)),256,0,ST>>>(r.d,x.d,w.d,H,T,out);}});
 else fs.push_back({"same",fs[0].second});
  vector<float> ref; auto initial=r.cpu;
 bench("res",key,fs,[&]{r.cpu=initial;r.put();f.clear();},[&]{compare(mode?r:f,ref);},steps,4);
 }else{
 fs.push_back({"stock",[&]{combine_bf16_kernel<<<dim3((H+255)/256,min(65535,T)),256,0,ST>>>(r.d,x.d,w.d,H,T,y.d);}});

 if(H>=2048 && H%2==0 && 1LL*H*T>=1024LL*sm && (26LL*H+16)*T<=l2)fs.push_back({"carry",[&]{combine_carry_pairs<<<dim3((H/2+127)/128,min(65535,T)),128,0,ST>>>(r.d,(b2*)x.d,w.d,H/2,T,(b2*)y.d);}});
 else fs.push_back({"same",fs[0].second});
  vector<bf> ref;bench("carry",key,fs,[&]{y.clear();},[&]{compare(y,ref);},steps,4);
 }
}

int main(int argc,char**argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));

 CK(cudaDeviceGetAttribute(&l2,cudaDevAttrL2CacheSize,0));
 for(int h:{2048,2050,2560,3072,3584,4096}){
   vector<int> ts={1,8,16,24,32,49,64,96,129,160,192,257,384,512,768};
   for(int m:{(1024*sm+h-1)/h,l2/(26*h+16)})for(int j=-2;j<=2;j++) if(m+j>0&&m+j<1600)ts.push_back(m+j);
   sort(ts.begin(),ts.end());ts.erase(unique(ts.begin(),ts.end()),ts.end());
   for(int t:ts)hc(h,t,2);
 }
 hc(2049,96,2);
 finish();
}
