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
__global__ void combine_planes_kernel(const float* res, const __nv_bfloat16* block,const float* inject,
                          int hidden,int tokens,float* out){
    const int c=blockIdx.x * blockDim.x + threadIdx.x;
    if (c>=hidden)return;
    for(long long t=blockIdx.y;t<tokens;t+=gridDim.y){
        const float b=__bfloat162float(block[t*hidden+c]);
#pragma unroll
        for(int j=0;j<S;++j){
            const auto i=t*S+j,at=i*hidden+c;
            out[at]=fmaf(2.0F*sigmoidf_(inject[i]),b,res[at]);
        }
    }
}

__global__ void gate_mix_scalar_kernel(const float* res, const float* rstd, const float* gamma,
                                const __nv_bfloat16* gate, int hidden, __nv_bfloat16* out) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (c >= hidden) { return; }
    const long long base = static_cast<long long>(t) * S * hidden;
    float m=0.f;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = base + s * hidden + c;
        const float r=res[at],g=gamma[s*hidden+c];
        const float gt=__bfloat162float(gate[at]);
        m=fmaf(r*rstd[t*S+s]*g,sigmoidf_(gt),m);
    }
    out[static_cast<long long>(t)*hidden+c]=__float2bfloat16_rn(m*(1.0F/S));
}

template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}

int sms;
void hctest(int h,int t){
 int cnt=h*t*4;
 Buf<float>r(cnt),inj(4*t),g(4*h),o(cnt+32);
 Buf<bf>b(cnt),y(h*t+64);
 b.fillbf();
 for(auto buf:{&r,&g,&inj}){for(auto& x:buf->cpu)x=(int(rng()%2049)-1024)/512.f;buf->put();}
 for(int i=1;i<4*t;i+=29)inj.cpu[i]=int(rng()%401)-200;inj.put();
 string key=to_string(h)+"-"+to_string(t)+"-"+to_string(sms);
 Jobs jobs;
 int reps=t<=16?20:t<=128?8:3;

 for(int inplace=0;inplace<2;++inplace){
   bool fit=1LL*h*t>=512LL*sms;
   fn stock=[&]{combine_kernel<<<(cnt+255)/256,256,0,ST>>>(inplace?o.d+16:r.d,b.d,inj.d,h,cnt,o.d+16);};
   fn planes=[&]{combine_planes_kernel<<<dim3((h+255)/256,min(t,65535)),256,0,ST>>>(inplace?o.d+16:r.d,b.d,inj.d,h,t,o.d+16);};
   jobs={{"stock",stock},{fit?"planes":"same",fit?planes:stock}};
   vector<float>ref;
   bench(inplace?"alias":"other",key,jobs,[&]{o.clear();if(inplace)CK(cudaMemcpyAsync(o.d+16,r.d,sizeof(float)*cnt,cudaMemcpyDeviceToDevice,ST));},[&]{compare(o,ref);},reps,4);
 }
 jobs.clear();
 fn old=[&]{gate_mix_kernel<<<dim3((h+255)/256,t),128,0,ST>>>(r.d,inj.d,g.d,b.d,h,y.d+32);};
 fn next=[&]{gate_mix_scalar_kernel<<<dim3((h+127)/128,t),128,0,ST>>>(r.d,inj.d,g.d,b.d,h,y.d+32);};
 bool fit=((h+127)/128)*t<=sms;
 jobs={{"stock",old},{fit?"scalar":"same",fit?next:old}};
 vector<bf>bfref;bench("gm",key,jobs,[&]{y.clear();},[&]{compare(y,bfref);},reps,4);
}
int main(int argc,char** argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
 for(int h:{512,1024,1280,1536,1792,2048,2304,2560,3072,3200,3328,3584,3840,4096,4608,5120,6144}){
  int a=sms/((h+127)/128),p=(sms*512+h-1)/h;
  vector<int> ts{1,2,3,4,8,16,24,32,64,96,128,256,512,a-1,a,a+1,p-1,p,p+1};
  sort(ts.begin(),ts.end());ts.erase(unique(ts.begin(),ts.end()),ts.end());
  for(int t:ts)if(t>=1)hctest(h,t);
 }
 for(int h:{1030,2054,3070})for(int t:{1,96,513})hctest(h,t);
 finish();
}
