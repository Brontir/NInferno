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

__device__ __forceinline__ unsigned bf16_pair(float lo, float hi) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const unsigned*>(&v);
}
enum class Qwen4HcEntry{Plain,Combine,Init,Widen};
constexpr int kNormThreads = 512;

struct EntryNormParams {
    int entry = 0, hidden = 0;
    float eps                  = 0;
    const float* res_in        = nullptr;
    const __nv_bfloat16* block = nullptr;
    const float* inj_in        = nullptr;
    float* res_out             = nullptr; // null: R' = res_in, not written
    const float* gamma         = nullptr;
    __nv_bfloat16* xn          = nullptr; // [T][S*H]
    float* rstd                = nullptr; // [T][S], may be null
};

__device__ __forceinline__ float entry_value(const EntryNormParams& p, int t, int s, int c) {
    const int K        = S * p.hidden;
    const long long at = static_cast<long long>(t) * K + s * p.hidden + c;
    if (p.entry == static_cast<int>(Qwen4HcEntry::Plain)) { return p.res_in[at]; }
    if (p.entry == static_cast<int>(Qwen4HcEntry::Widen)) { return __bfloat162float(p.block[at]); }
    const float b = __bfloat162float(p.block[static_cast<long long>(t) * p.hidden + c]);
    if (p.entry == static_cast<int>(Qwen4HcEntry::Init)) { return b; }
    return fmaf(2.0F * sigmoidf_(p.inj_in[t * S + s]), b, p.res_in[at]);
}

// R' (written unless Plain), the 1/rms of each stream, BF16 gamma * R' / rms: a CTA a stream a
// column.
// Cache the residual where a lane's complete tile fits in eight registers.
// Keep the original streaming loop for wider inputs.
template <int Rounds, int Entry>
__global__ void __launch_bounds__(kNormThreads) entry_norm_kernel(EntryNormParams p) {
    // A CTA a (stream, column), four consecutive channels a thread a pass.
    __shared__ float part[kNormThreads / 32];
    __shared__ float rstd_s;
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long base = static_cast<long long>(t) * S * p.hidden + s * p.hidden;
    if constexpr (Entry >= 0) p.entry = Entry;
    float ss = 0.0F;
    float4 retained[Rounds ? Rounds : 1], weights[Rounds ? Rounds : 1];

    for (int c = 4 * tid, i = 0; Rounds ? i < Rounds : c < p.hidden; c += 4 * kNormThreads, ++i) {
        if constexpr (Rounds > 0) {
            if (c >= p.hidden) continue;
        }
        float r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { r[j] = entry_value(p, t, s, c + j); }
        if constexpr (Rounds > 0) {
            weights[i]  = *reinterpret_cast<const float4*>(p.gamma + s * p.hidden + c);
            retained[i] = make_float4(r[0], r[1], r[2], r[3]);
        }
        if (p.res_out != nullptr) {
            *reinterpret_cast<float4*>(p.res_out + base + c) = make_float4(r[0], r[1], r[2], r[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { ss = fmaf(r[j], r[j], ss); }
    }
    ss = warp_sum(ss);
    if (lane == 0) { part[warp] = ss; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int w = 0; w < kNormThreads / 32; ++w) { sum += part[w]; }
        rstd_s = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
        if (p.rstd != nullptr) { p.rstd[t * S + s] = rstd_s; }
    }
    __syncthreads();
    const float* res = p.res_out != nullptr ? p.res_out : p.res_in;
    const float rs   = rstd_s;
    for (int c = 4 * tid, i = 0; Rounds ? i < Rounds : c < p.hidden; c += 4 * kNormThreads, ++i) {
        if constexpr (Rounds > 0) {
            if (c >= p.hidden) continue;
        }
        const float4 r = Rounds ? retained[i] : *reinterpret_cast<const float4*>(res + base + c);
        const float4 g =
            Rounds ? weights[i] : *reinterpret_cast<const float4*>(p.gamma + s * p.hidden + c);
        const unsigned w0 = bf16_pair(r.x * rs * g.x, r.y * rs * g.y);
        const unsigned w1 = bf16_pair(r.z * rs * g.z, r.w * rs * g.w);
        *reinterpret_cast<uint2*>(p.xn + base + c) = make_uint2(w0, w1);
    }
}

template <int Rounds, int Entry>
__global__ void __launch_bounds__(kNormThreads) redundant_entry(EntryNormParams p) {
    // A CTA a (stream, column), four consecutive channels a thread a pass.
    __shared__ float part[kNormThreads / 32];

    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int s = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const long long base = static_cast<long long>(t) * S * p.hidden + s * p.hidden;
    if constexpr (Entry >= 0) p.entry = Entry;
    float ss = 0.0F;
    float4 retained[Rounds ? Rounds : 1], weights[Rounds ? Rounds : 1];

    for (int c = 4 * tid, i = 0; Rounds ? i < Rounds : c < p.hidden; c += 4 * kNormThreads, ++i) {
        if constexpr (Rounds > 0) {
            if (c >= p.hidden) continue;
        }
        float r[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) { r[j] = entry_value(p, t, s, c + j); }
        if constexpr (Rounds > 0) {
            weights[i]  = *reinterpret_cast<const float4*>(p.gamma + s * p.hidden + c);
            retained[i] = make_float4(r[0], r[1], r[2], r[3]);
        }
        if (p.res_out != nullptr) {
            *reinterpret_cast<float4*>(p.res_out + base + c) = make_float4(r[0], r[1], r[2], r[3]);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) { ss = fmaf(r[j], r[j], ss); }
    }
    ss = warp_sum(ss);
    if (lane == 0) { part[warp] = ss; }
    __syncthreads();
    float sum = 0.0F;
#pragma unroll
    for (int w = 0; w < kNormThreads / 32; ++w) { sum += part[w]; }
    const float rstd_s = rsqrtf(sum / static_cast<float>(p.hidden) + p.eps);
    if (tid == 0 && p.rstd != nullptr) { p.rstd[t * S + s] = rstd_s; }
    const float* res = p.res_out != nullptr ? p.res_out : p.res_in;
    const float rs   = rstd_s;
    for (int c = 4 * tid, i = 0; Rounds ? i < Rounds : c < p.hidden; c += 4 * kNormThreads, ++i) {
        if constexpr (Rounds > 0) {
            if (c >= p.hidden) continue;
        }
        const float4 r = Rounds ? retained[i] : *reinterpret_cast<const float4*>(res + base + c);
        const float4 g =
            Rounds ? weights[i] : *reinterpret_cast<const float4*>(p.gamma + s * p.hidden + c);
        const unsigned w0 = bf16_pair(r.x * rs * g.x, r.y * rs * g.y);
        const unsigned w1 = bf16_pair(r.z * rs * g.z, r.w * rs * g.w);
        *reinterpret_cast<uint2*>(p.xn + base + c) = make_uint2(w0, w1);
    }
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
__global__ void gate_lane_kernel(const float* res, const float* rstd, const float* gamma,
                                const __nv_bfloat16* gate, int hidden, __nv_bfloat16* out) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int c = (blockIdx.x * blockDim.x + threadIdx.x), t = blockIdx.y;
    if (c >= hidden) { return; }
    const long long base = static_cast<long long>(t) * S * hidden;
    float m = 0;
#pragma unroll
    for (int s = 0; s < S; ++s) {
        const long long at = base + s * hidden + c;
        m = fmaf(res[at] * rstd[t * S + s] * gamma[s * hidden + c], sigmoidf_(__bfloat162float(gate[at])),m);
    }
    out[static_cast<long long>(t) * hidden + c]=__float2bfloat16_rn(m*(1.0F/S));
}
template <bool Joined>
__global__ void lo_contiguous_kernel(const __nv_bfloat16* y, int n, int rank, int tokens,
                                     __nv_bfloat16* lo, float* inject) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const long long i  = blockIdx.x;
    const long long at = Joined ? i * n + threadIdx.x : i * blockDim.x + threadIdx.x;
    if (Joined ? threadIdx.x >= n : at >= static_cast<long long>(rank) * tokens) return;
    const float v = __bfloat162float(y[at]) * (1.0F / S);
    if (Joined && threadIdx.x >= rank) {
        inject[i * S + threadIdx.x - rank] = v;
    } else {
        lo[Joined ? i * rank + threadIdx.x : at] = __float2bfloat16(v * sigmoidf_(v));
    }
}

__global__ void lo_inject_kernel(const __nv_bfloat16* y, int n, int rank, int tokens,
                                 __nv_bfloat16* lo, float* inject) {
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<long long>(n) * tokens) { return; }
    const int t = static_cast<int>(idx / n), r = static_cast<int>(idx % n);
    const float v = __bfloat162float(y[idx]) * (1.0F / S);
    if (r < rank) {
        lo[static_cast<long long>(t) * rank + r] = __float2bfloat16(v * sigmoidf_(v));
    } else {
        inject[t * S + (r - rank)] = v;
    }
}

template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}

int sm;
template<int E>void entry(int H,int T,int store){
 int K=4*H,N=T*K;
 Buf<float> r(N),g(K),inj(4*T),res(N+16),rs(4*T+16);
 Buf<bf> x(N),y(N+16);
 x.fillbf();r.fillbf();g.fillbf();inj.fillbf();
 EntryNormParams p{E,H,1.e-6f,r.d,x.d,inj.d,E?res.d:nullptr,g.d,y.d,store?rs.d:nullptr};
 Jobs fs;
 auto add=[&](string name,auto fn){
   fs.push_back({name,[&,fn]{fn<<<dim3(S,T),512,0,ST>>>(p);}});
 };
 auto local= H<=2048 ?entry_norm_kernel<1,E>:entry_norm_kernel<2,E>;
 auto red= H<=2048 ?redundant_entry<1,E>:redundant_entry<2,E>;
 add("stock",T>16||4*T>sm?entry_norm_kernel<0,-1>:local);
 add(T>16||4*T>sm ? "retain":"same",local);
 vector<bf> a;vector<float>b,c;
 bench("entry",to_string(H)+"-"+to_string(T)+"-"+to_string(store),fs,[&]{y.clear();rs.clear();res.clear();},[&]{compare(y,a);compare(rs,b);compare(res,c);},T>64?4:14,3);
}
void mix(int H,int T){
 int K=4*H,N=T*K;
 Buf<float> r(N),g(K),rs(4*T);
 Buf<bf> x(N),y(N/4+16);
 x.fillbf();r.fillbf();g.fillbf();rs.fillbf();
 Jobs fs;
 auto add=[&](string name,auto fn,int n,int b){
 fs.push_back({name,[&,fn,n,b]{fn<<<dim3((H+n*b-1)/(n*b),T),b,0,ST>>>(r.d,rs.d,g.d,x.d,H,y.d);}});
 };
 add("stock",gate_mix_kernel,2,128);
 if(H*T<=256*sm)add("scalar",gate_lane_kernel,1,128);else add("same",gate_mix_kernel,2,128);
 vector<bf>a;
 bench("gate",to_string(H)+"-"+to_string(T),fs,[&]{y.clear();},[&]{compare(y,a);},T>64?4:16,3);
}
void lows(int R,int T){
 int N=R+4;
 Buf<bf>x(N*T),y(R*T+16);Buf<float>z(T*4+16);
 x.fillbf();
 Jobs fs;
 auto add=[&](string name,auto fn,int a,int b){fs.push_back({name,[&,fn,a,b]{fn<<<a,b,0,ST>>>(x.d,N,R,T,y.d,z.d);}});};
 add("stock",lo_inject_kernel,(N*T+255)/256,256);
 if(R>=256 && N<=512)add("joined",lo_contiguous_kernel<true>,T,(N+31)/32*32);else add("same",lo_inject_kernel,(N*T+255)/256,256);
 vector<bf>a;vector<float>b;
 bench("lo",to_string(R)+"-"+to_string(T),fs,[&]{y.clear();z.clear();},[&]{compare(y,a);compare(z,b);},16,3);
}
int main(int argc,char**argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));

 for(int h:{2048,2560,3072,3584,4096}) {
  for(int t:{1,8,16,17,25,48,63,97,128,193,256,387,513})for(int store:{0,1})entry<0>(h,t,store);
  int cut=256*sm/h;
  for(int t=1;t<=cut+2;t++)mix(h,t);
 }
 for(int r:{192,252,256,260,288,320,352,384,420,448,480,508,512})
  for(int t:{2*sm+1, 2*sm+2, 3*sm, 511, 768, 1023, 1539, 2048, 4113})lows(r,t);
 finish();
}
