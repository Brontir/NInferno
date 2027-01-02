#include "tim.cuh"
namespace pdl {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define NINFERNO_HAS_PDL 1
#else
#define NINFERNO_HAS_PDL 0
#endif
__device__ __forceinline__ void trigger_dependents() {
#if NINFERNO_HAS_PDL
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

// Call on every consumer control path before its first access to producer-dependent data.
__device__ __forceinline__ void wait_for_dependencies() {
#if NINFERNO_HAS_PDL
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
// Name the token and stream with grid coordinates. The FP32 store
// may alias its own input. Each thread owns every element it writes.
__global__ void combine_read_kernel(const float* res, const __nv_bfloat16* block,const float* inject,
                          int hidden,int tokens,float* out){
    const int c=blockIdx.x * blockDim.x + threadIdx.x;
    if (c>=hidden)return;
    for(long long t=blockIdx.y;t<tokens;t+=gridDim.y){
        const float b=__bfloat162float(block[t*hidden+c]);
        float base[S],g[S];
#pragma unroll
        for(int j=0;j<S;++j){
            const auto i=t*S+j;
            base[j]=res[i*hidden+c];
            g[j]=inject[i];
        }
#pragma unroll
        for(int j=0;j<S;++j){
            const auto i=t*S+j;
            out[i*hidden+c]=fmaf(2.0F*sigmoidf_(g[j]),b,base[j]);
        }
    }
}


template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}

int sms,cache;
void hc3test(int h,int t,bool stream){
 int size=h*t,cnt=size*4;
 int ring=stream?min(256,2+2*cache/(18*size)):1;
 Buf<float>r(cnt),inj(4*t),o(size_t(cnt)*ring+32);
 Buf<bf>b(size_t(size)*ring);
 for(auto buf:{&r,&inj}){for(auto& x:buf->cpu)x=(int(rng()%2049)-1024)/512.f;buf->put();}
 for(int i=1;i<4*t;i+=29)inj.cpu[i]=int(rng()%401)-200;inj.put();
 for(int i=0;i<size;i++)b.cpu[i]=__float2bfloat16((int(rng()%2049)-1024)/512.f);
 for(int j=1;j<ring;++j)copy(b.cpu.begin(),b.cpu.begin()+size,b.cpu.begin()+j*size);
 b.put();
 string key=to_string(h)+"-"+to_string(t)+"-"+to_string(sms)+"-"+to_string(cache)+"-"+to_string(ring);
 Jobs jobs;
 int reps=stream?ring:(t<=16?20:t<=128?8:3);
 int q=0;
 auto step=[&]{int n=q;q=(q+1)%ring;return n;};
 jobs.push_back({"stock",[&]{int j=step();auto a=o.d+16+cnt*j;combine_kernel<<<(cnt+255)/256,256,0,ST>>>(a,b.d+j*size,inj.d,h,cnt,a);}});
 auto add=[&](string name,auto f){jobs.push_back({name,[&,f]{int j=step();auto a=o.d+16+cnt*j;
  f<<<dim3((h+255)/256,t),256,0,ST>>>(a,b.d+j*size,inj.d,h,t,a);
 }});};
 if(size>=512LL*sms)add("reg",combine_read_kernel);else jobs.push_back({"same",jobs[0].second});
 vector<float>ref;
 bench(stream?"rolling":"warm",key,jobs,[&]{o.clear();q=0;for(int i=0;i<ring;++i)CK(cudaMemcpyAsync(o.d+16+cnt*i,r.d,sizeof(float)*cnt,cudaMemcpyDeviceToDevice,ST));},[&]{compare(o,ref);},reps,stream?2:4);
}

int main(int argc,char** argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));CK(cudaDeviceGetAttribute(&cache,cudaDevAttrL2CacheSize,0));
 for(int h:{1024,1536,1792,2048,2304,2560,3072,3584,4096,4608,6144}){
  int p=(sms*512+h-1)/h;
  vector<int> ts{1,8,16,24,32,63,96,129,257,513,p-1,p,p+1};
  sort(ts.begin(),ts.end());ts.erase(unique(ts.begin(),ts.end()),ts.end());
  for(int t:ts){hc3test(h,t,false);if(h*t>=512*sms)hc3test(h,t,true);}
 }
 for(int h:{1031,2306,4097})for(int t:{1,96,256})hc3test(h,t,false);
 finish();
}
