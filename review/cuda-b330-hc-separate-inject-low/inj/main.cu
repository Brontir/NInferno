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
constexpr int S=4,kNormThreads=512;

int sms,major;
template<class F,class...Args>
void launch(F f,dim3 grid,int threads,Args...args){
 cudaLaunchAttribute a{};
 a.id=cudaLaunchAttributeProgrammaticStreamSerialization;
 a.val.programmaticStreamSerializationAllowed=1;
 cudaLaunchConfig_t cfg{};
 cfg.gridDim=grid;cfg.blockDim=dim3(threads);cfg.stream=ST;
 if(major>=9){cfg.attrs=&a;cfg.numAttrs=1;}
 CK(cudaLaunchKernelEx(&cfg,f,args...));
}
void init(int argc,char**argv){
 start(argc,argv);
 CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
 CK(cudaDeviceGetAttribute(&major,cudaDevAttrComputeCapabilityMajor,0));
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

// inject[t, r] = 1/4 <w[r], xn[:, t]> for inject rows stored apart from down (FP32 [S, K]): a CTA
// a (row, column). The same dot the merged rows take through linear(down), in FP32.
__global__ void __launch_bounds__(kNormThreads)
    inject_rows_kernel(const float* w, const __nv_bfloat16* xn, int K, float* inject) {
    __shared__ float part[kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;
    float acc              = 0.0F;
    for (int k = tid; k < K; k += kNormThreads) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}

// A prompt tile reuses each FP32 weight across four tokens and each BF16 input
// across two rows. Each dot keeps the lane stride, FFMA order, warp tree and
// ascending sum over warps of inject_rows_kernel.
__global__ void __launch_bounds__(kNormThreads)
    inject_tokens_kernel(const float* w, const __nv_bfloat16* xn, int K, float* inject,
                         int tokens) {
    constexpr int Rows = 2, Tokens = 4, Outputs = Rows * Tokens;
    __shared__ float part[Outputs][kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int tid = threadIdx.x, row = blockIdx.x * Rows, first = blockIdx.y * Tokens;
    const auto* weight = w + static_cast<long long>(row) * K;
    const __nv_bfloat16* x[Tokens];
#pragma unroll
    for (int i = 0; i < Tokens; ++i) {
        // Pad a final partial tile with its first column. Only real columns store.
        const int t = first + i < tokens ? first + i : first;
        x[i]        = xn + static_cast<long long>(t) * K;
    }
    float acc[Outputs] = {};
    for (int k = tid; k < K; k += kNormThreads) {
        float v[Tokens];
#pragma unroll
        for (int i = 0; i < Tokens; ++i) { v[i] = __bfloat162float(x[i][k]); }
#pragma unroll
        for (int j = 0; j < Rows; ++j) {
            const float a = weight[static_cast<long long>(j) * K + k];
#pragma unroll
            for (int i = 0; i < Tokens; ++i) {
                const int y = i * Rows + j;
                acc[y]      = fmaf(a, v[i], acc[y]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < Outputs; ++i) {
        acc[i] = warp_sum(acc[i]);
        if ((tid & 31) == 0) { part[i][tid >> 5] = acc[i]; }
    }
    __syncthreads();
    if (tid < Outputs && first + tid / Rows < tokens) {
        float sum = 0.0F;
#pragma unroll
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[tid][i]; }
        inject[(first + tid / Rows) * S + row + tid % Rows] = sum * (1.0F / S);
    }
}

// One CTA per two tokens on average. Keep at least a wave of blocks, and
// amortize the eight accumulators' reductions over at least 16 FMAs each.
bool tile_inject(int K, int tokens, int sms) { return K >= 16 * kNormThreads && tokens >= 2 * sms; }

__global__ void __launch_bounds__(kNormThreads)
    fuse(const float* w, const __nv_bfloat16* xn, int K, float* inject,const __nv_bfloat16* y,int rank,__nv_bfloat16* lo) {
    __shared__ float part[kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;

    // A quartet of dot blocks owns one low column. Split at warp
    // boundaries so default rank 320 takes three warps per block.
    const int width=((rank-1)/(32*S)+1)*32;
    const int i=r*width+tid;
    if(tid<width && i<rank) {
        const auto at=static_cast<long long>(t)*rank+i;
        const float v=__bfloat162float(y[at])*(1.0F/S);
        lo[at]=__float2bfloat16(v*sigmoidf_(v));
    }
    float acc              = 0.0F;
    for (int k = tid; k < K; k += kNormThreads) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}

__global__ void __launch_bounds__(kNormThreads)
    late4(const float* w, const __nv_bfloat16* xn, int K, float* inject,const __nv_bfloat16* y,int rank,__nv_bfloat16* lo) {
    __shared__ float part[kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;
    float acc              = 0.0F;
#pragma unroll 4
    for (int k = tid; k < K; k += kNormThreads) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }

    // A quartet of dot blocks owns one low column. Split at warp
    // boundaries so default rank 320 takes three warps per block.
    const int width=((rank-1)/(32*S)+1)*32;
    const int i=r*width+tid;
    if(tid<width && i<rank) {
        const auto at=static_cast<long long>(t)*rank+i;
        const float v=__bfloat162float(y[at])*(1.0F/S);
        lo[at]=__float2bfloat16(v*sigmoidf_(v));
    }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}

__global__ void __launch_bounds__(kNormThreads)
    pre4(const float* w, const __nv_bfloat16* xn, int K, float* inject,const __nv_bfloat16* y,int rank,__nv_bfloat16* lo) {
    __shared__ float part[kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;

    // A quartet of dot blocks owns one low column. Split at warp
    // boundaries so default rank 320 takes three warps per block.
    const int width=((rank-1)/(32*S)+1)*32;
    const int i=r*width+tid;
    if(tid<width && i<rank) {
        const auto at=static_cast<long long>(t)*rank+i;
        const float v=__bfloat162float(y[at])*(1.0F/S);
        lo[at]=__float2bfloat16(v*sigmoidf_(v));
    }
    float acc              = 0.0F;
#pragma unroll 4
    for (int k = tid; k < K; k += kNormThreads) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}

__global__ void __launch_bounds__(kNormThreads)
    late2(const float* w, const __nv_bfloat16* xn, int K, float* inject,const __nv_bfloat16* y,int rank,__nv_bfloat16* lo) {
    __shared__ float part[kNormThreads / 32];
    pdl::trigger_dependents();
    pdl::wait_for_dependencies();
    const int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* row       = w + static_cast<long long>(r) * K;
    const __nv_bfloat16* x = xn + static_cast<long long>(t) * K;
    float acc              = 0.0F;
#pragma unroll 2
    for (int k = tid; k < K; k += kNormThreads) { acc = fmaf(row[k], __bfloat162float(x[k]), acc); }

    // A quartet of dot blocks owns one low column. Split at warp
    // boundaries so default rank 320 takes three warps per block.
    const int width=((rank-1)/(32*S)+1)*32;
    const int i=r*width+tid;
    if(tid<width && i<rank) {
        const auto at=static_cast<long long>(t)*rank+i;
        const float v=__bfloat162float(y[at])*(1.0F/S);
        lo[at]=__float2bfloat16(v*sigmoidf_(v));
    }
    acc = warp_sum(acc);
    if ((tid & 31) == 0) { part[tid >> 5] = acc; }
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0F;
        for (int i = 0; i < kNormThreads / 32; ++i) { sum += part[i]; }
        inject[t * S + r] = sum * (1.0F / S);
    }
}


void run(int H,int T,int R){
 int K=4*H;
 if(tile_inject(K,T,sms))return;
 Buf<bf> x(K*T),y(R*T),lo(R*T+9);
 Buf<float> w(4*K),out(T*4+8);
 x.fillbf();y.fillbf();
 for(auto&v:w.cpu)v=(int(rng()%2049)-1024)/8192.f;w.put();
 vector<bf> ref;vector<float> gold;
 auto oracle=[&]{
  lo.get();out.get();
  if(ref.empty()){
   ref=lo.cpu;gold=out.cpu;
   for(int t=0;t<T;t++){
    for(int r=0;r<4;r++){
     double sum=0;for(int i=0;i<K;i++)sum+=w.cpu[r*K+i]*double(float(x.cpu[t*K+i]));
     EQ(abs(sum*.25-gold[t*4+r])<.00005,t);
    }
    for(int r=0;r<R;r++){
     int i=t*R+r;double v=.25*float(y.cpu[i]);
     EQ(abs(float(ref[i])-v/(1+exp(-v)))<.003,i);
    }
   }
  }else{
   EQ(!memcmp(lo.cpu.data(),ref.data(),ref.size()*2),T);
   EQ(!memcmp(out.cpu.data(),gold.data(),gold.size()*4),T);
  }
 };
 dim3 grid(4,T);
 Jobs j={{"stock",[&]{
    launch(lo_contiguous_kernel<false>,dim3((T*R+255)/256),256,y.d,R,R,T,lo.d,(float*)nullptr);
    launch(inject_rows_kernel,grid,kNormThreads,w.d,x.d,K,out.d);
 }}};
 j.push_back({"fuse",[&]{launch(fuse,grid,kNormThreads,w.d,x.d,K,out.d,y.d,R,lo.d);}});
 j.push_back({"late4",[&]{launch(late4,grid,kNormThreads,w.d,x.d,K,out.d,y.d,R,lo.d);}});
 j.push_back({"pre4",[&]{launch(pre4,grid,kNormThreads,w.d,x.d,K,out.d,y.d,R,lo.d);}});
 j.push_back({"late2",[&]{launch(late2,grid,kNormThreads,w.d,x.d,K,out.d,y.d,R,lo.d);}});

 bench("inject",to_string(H)+"-"+to_string(T)+"-"+to_string(R)+"-"+to_string(sms),j,[&]{lo.clear();out.clear();},oracle);
}
int main(int argc,char**argv){init(argc,argv);
for(int t:{1,2,4,8,12,16,24,32,48,64,96,128,192})run(2560,t,320);}
