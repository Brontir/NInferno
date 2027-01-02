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
__device__ __forceinline__ float loadbf(const __nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float silu(float v) { return v / (1.0F + __expf(-v)); }
struct GroupedInput {
    const __nv_bfloat16* ptr;
    std::int64_t group_stride;
    std::int64_t token_stride;
};

__device__ const __nv_bfloat16* norm_group(const __nv_bfloat16* y, int rows, int r0) {
    return y + static_cast<std::int64_t>(blockIdx.y) * rows + r0;
}

__device__ const __nv_bfloat16* norm_group(GroupedInput y, int, int) {
    return y.ptr + blockIdx.y * y.token_stride + blockIdx.x * y.group_stride;
}

// The same norm by one warp per (group, column), for a group of at most 32 * 8 * Runs features in
// 16-byte runs: lane l holds runs l, l + 32, ... of y, z and the gain in registers, so each is read
// once (the CTA form reads y and z twice, two features a thread, and reduces through shared
// memory). Launched as the scan's programmatic dependent: the gain (a weight) loads before the
// wait; y and z after it - z is the input projection's, and the projection, the conv and the scan
// each release their dependent early, so only the scan's completion orders it. y and z are not
// const __restrict__: nvcc hoisted their read-only loads above griddepcontrol.wait (Runs = 4).
template <int Runs, class Input = const __nv_bfloat16*>
__global__ void __launch_bounds__(32)
    gated_norm_warp_kernel(Input y, const __nv_bfloat16* z, std::int64_t ldz,
                           const __nv_bfloat16* __restrict__ w, int rows, int group, float eps,
                           __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int lane         = static_cast<int>(threadIdx.x);
    const int r0           = static_cast<int>(blockIdx.x) * group;
    const std::int64_t col = blockIdx.y;
    uint4 zr[Runs], wr[Runs], yr[Runs];
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f < group) wr[i] = *reinterpret_cast<const uint4*>(w + r0 + f);
    }
    pdl::wait_for_dependencies();
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f < group) {
            yr[i] = *reinterpret_cast<const uint4*>(norm_group(y, rows, r0) + f);
            zr[i] = *reinterpret_cast<const uint4*>(z + col * ldz + r0 + f);
        }
    }
    float v[Runs][8];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        if ((lane + 32 * i) * 8 >= group) continue;
        const auto* yh = reinterpret_cast<const __nv_bfloat16*>(&yr[i]);
        const auto* zh = reinterpret_cast<const __nv_bfloat16*>(&zr[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[i][j] = loadbf(yh[j]) * silu(loadbf(zh[j]));
            sum     = fmaf(v[i][j], v[i][j], sum);
        }
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, off);
    const float inv = rsqrtf(sum / static_cast<float>(group) + eps);
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f >= group) continue;
        const auto* wh = reinterpret_cast<const __nv_bfloat16*>(&wr[i]);
        uint4 packed;
        auto* o = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float n = __bfloat162float(__float2bfloat16_rn(v[i][j] * inv));
            o[j]          = __float2bfloat16_rn(loadbf(wh[j]) * n);
        }
        *reinterpret_cast<uint4*>(out + col * rows + r0 + f) = packed;
    }
}

__global__ void gated_norm_kernel(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ z,
                                  std::int64_t ldz, const __nv_bfloat16* __restrict__ w, int rows,
                                  int group, float eps, __nv_bfloat16* __restrict__ out) {
    // A programmatic dependent (the mixer's output projection at decode) may launch now: it waits
    // for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int gi  = static_cast<int>(blockIdx.x);
    const std::int64_t col = blockIdx.y;
    const int r0  = gi * group;
    float sum = 0.0F;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = loadbf(y[col * rows + r0 + i]) * silu(loadbf(z[col * ldz + r0 + i]));
        sum = fmaf(v, v, sum);
    }
    __shared__ float part[32];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, off);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x + 31) / 32 ? part[threadIdx.x] : 0.0F;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
        if (threadIdx.x == 0) part[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(part[0] / static_cast<float>(group) + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = loadbf(y[col * rows + r0 + i]) * silu(loadbf(z[col * ldz + r0 + i]));
        const float n = __bfloat162float(__float2bfloat16_rn(v * inv));
        out[col * rows + r0 + i] = __float2bfloat16_rn(loadbf(w[r0 + i]) * n);
    }
}

template<int Runs>
__global__ void gated_norm_retain_kernel(const __nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ z,
                                  std::int64_t ldz, const __nv_bfloat16* __restrict__ w, int rows,
                                  int group, float eps, __nv_bfloat16* __restrict__ out) {
    // A programmatic dependent (the mixer's output projection at decode) may launch now: it waits
    // for this kernel before it reads, and streams its weights meanwhile.
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int gi  = static_cast<int>(blockIdx.x);
    const std::int64_t col = blockIdx.y;
    const int r0  = gi * group;
    float sum = 0.0F;
    float saved[Runs];
#pragma unroll
    for(int j=0;j<Runs;++j){
        const int i=threadIdx.x+256*j;
        if(i>=group)continue;
        const float v = loadbf(y[col * rows + r0 + i]) * silu(loadbf(z[col * ldz + r0 + i]));
        saved[j]=v;
        sum = fmaf(v, v, sum);
    }
    __shared__ float part[32];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, off);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = sum;
    __syncthreads();
    if (threadIdx.x < 32) {
        float v = threadIdx.x < (blockDim.x + 31) / 32 ? part[threadIdx.x] : 0.0F;
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffU, v, off);
        if (threadIdx.x == 0) part[0] = v;
    }
    __syncthreads();
    const float inv = rsqrtf(part[0] / static_cast<float>(group) + eps);
#pragma unroll
    for(int j=0;j<Runs;++j){
        const int i=threadIdx.x+256*j;
        if(i>=group)continue;
        const float v=saved[j];
        const float n = __bfloat162float(__float2bfloat16_rn(v * inv));
        out[col * rows + r0 + i] = __float2bfloat16_rn(loadbf(w[r0 + i]) * n);
    }
}
__device__ const __nv_bfloat16* norm3_group(const __nv_bfloat16* y, int rows, int r0, int) {
    return y + static_cast<std::int64_t>(blockIdx.y) * rows + r0;
}

__device__ const __nv_bfloat16* norm3_group(GroupedInput y, int, int, int gi) {
    return y.ptr + blockIdx.y * y.token_stride + gi * y.group_stride;
}

// The same norm by one warp per (group, column), for a group of at most 32 * 8 * Runs features in
// 16-byte runs: lane l holds runs l, l + 32, ... of y, z and the gain in registers, so each is read
// once (the CTA form reads y and z twice, two features a thread, and reduces through shared
// memory). Launched as the scan's programmatic dependent: the gain (a weight) loads before the
// wait; y and z after it - z is the input projection's, and the projection, the conv and the scan
// each release their dependent early, so only the scan's completion orders it. y and z are not
// const __restrict__: nvcc hoisted their read-only loads above griddepcontrol.wait (Runs = 4).
template <int Runs, int Groups = 1, class Input = const __nv_bfloat16*>
__global__ void __launch_bounds__(Groups==4?64:32)
    gated_norm_warp3_kernel(Input y, const __nv_bfloat16* z, std::int64_t ldz,
                           const __nv_bfloat16* __restrict__ w, int rows, int group, float eps,
                           __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Up to 128 features need only sixteen lanes. The omitted
    // XOR 16 adds the unused half warp's zero to a sum of squares.
    static_assert(Groups == 1 || (Groups == 4 && Runs == 1));
    constexpr int width = Groups==4?16:32;
    const int lane = threadIdx.x % width;
    const int gi = blockIdx.x * Groups + threadIdx.x / width;
    const int r0           = gi * group;
    const std::int64_t col = blockIdx.y;
    uint4 zr[Runs], wr[Runs], yr[Runs];
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f < group) wr[i] = *reinterpret_cast<const uint4*>(w + r0 + f);
    }
    pdl::wait_for_dependencies();
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f < group) {
            yr[i] = *reinterpret_cast<const uint4*>(norm3_group(y, rows, r0, gi) + f);
            zr[i] = *reinterpret_cast<const uint4*>(z + col * ldz + r0 + f);
        }
    }
    float v[Runs][8];
    float sum = 0.0F;
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        if ((lane + 32 * i) * 8 >= group) continue;
        const auto* yh = reinterpret_cast<const __nv_bfloat16*>(&yr[i]);
        const auto* zh = reinterpret_cast<const __nv_bfloat16*>(&zr[i]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            v[i][j] = loadbf(yh[j]) * silu(loadbf(zh[j]));
            sum     = fmaf(v[i][j], v[i][j], sum);
        }
    }
    for (int off = width/2; off > 0; off >>= 1) sum += __shfl_xor_sync(0xffffffffU, sum, off, width);
    const float inv = rsqrtf(sum / static_cast<float>(group) + eps);
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f >= group) continue;
        const auto* wh = reinterpret_cast<const __nv_bfloat16*>(&wr[i]);
        uint4 packed;
        auto* o = reinterpret_cast<__nv_bfloat16*>(&packed);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float n = __bfloat162float(__float2bfloat16_rn(v[i][j] * inv));
            o[j]          = __float2bfloat16_rn(loadbf(wh[j]) * n);
        }
        *reinterpret_cast<uint4*>(out + col * rows + r0 + f) = packed;
    }
}


template<class T> void compare(Buf<T>& b,vector<T>& ref){
 b.get(); if(ref.empty()){ref=b.cpu;return;}
 if(memcmp(ref.data(),b.cpu.data(),ref.size()*sizeof(T))) {
   for(size_t i=0;i<ref.size();++i) if(memcmp(&ref[i],&b.cpu[i],sizeof(T))) {fprintf(stderr,"first diff %lld\n",(long long)i);exit(3);}
 }
}
int sms=0;

template<int Runs,bool Grouped>
void normtest(int d,int heads,int T){
 int rows=d*heads,s1=d+(Grouped?16:0),s2=heads*s1*(Grouped?3:1),zd=rows+32;
 Buf<bf> x(s2*T),z(zd*T),w(rows),out(rows*T+32);
 x.fillbf();z.fillbf();w.fillbf();
 for(int i=0;i<zd*T;i+=73)z.cpu[i]=__float2bfloat16((int(rng()%199)-99)/2.f);z.put();
 using In=conditional_t<Grouped,GroupedInput,const bf*>;
 In input;
 if constexpr(Grouped)input=GroupedInput{x.d,s1,s2};
 else input=x.d;
 Jobs fs;
 auto add=[&](string name,int warps,auto f){fs.push_back({name,[&,f,warps]{
  f<<<dim3((heads+warps-1)/warps,T),(warps==1?32:warps*16),0,ST>>>(input,z.d,zd,w.d,rows,d,1e-5f,out.d);
 }});};
 add("stock",1,gated_norm_warp_kernel<Runs,In>);


 const bool fit=heads%4==0&&d<=128&&heads*T>=16*sms;
 if(fit)add("four",4,gated_norm_warp3_kernel<1,4,In>);
 else add("same",1,gated_norm_warp3_kernel<1,1,In>);
 vector<bf>ref;
 bench(Grouped?"grouped":"plain",to_string(d)+"-"+to_string(heads)+"-"+to_string(T)+"-"+to_string(sms),fs,[&]{out.clear();},[&]{compare(out,ref);},T<=16?20:T<=128?7:2,3);
}
void retest(int d,int heads,int T,int pad){
 int rows=d*heads,zd=rows+pad;
 Buf<bf>x(rows*T),z(zd*T),w(rows),out(rows*T+64);
 x.fillbf();z.fillbf();w.fillbf();
 for(int i=0;i<zd*T;i+=73)z.cpu[i]=__float2bfloat16((int(rng()%199)-99)/2.f);z.put();
 Jobs fs;
 auto add=[&](string name,auto f){fs.push_back({name,[&,f]{
  f<<<dim3(heads,T),256,0,ST>>>(x.d,z.d,zd,w.d,rows,d,1e-5f,out.d);
 }});};
 add("stock",gated_norm_kernel);
 add("retain",d<=1536?gated_norm_retain_kernel<6>:d<=2048?gated_norm_retain_kernel<8>:d<=3072?gated_norm_retain_kernel<12>:gated_norm_retain_kernel<16>);
 vector<bf>ref;
 bench("large",to_string(d)+"-"+to_string(heads)+"-"+to_string(T)+"-"+to_string(pad),fs,[&]{out.clear();},[&]{compare(out,ref);},T<=16?16:T<=128?6:3,3);
}

int main(int argc,char**argv){
 start(argc,argv);CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
 for(int g:{8,24,32,48,64})for(int d:{32,64,96,120,128}){
   int crossover=(16*sms+g-1)/g;
   vector<int> ts{1,8,24,crossover-1,crossover,crossover+1,64,127,256,512};
   sort(ts.begin(),ts.end());ts.erase(unique(ts.begin(),ts.end()),ts.end());
   for(int t:ts){normtest<1,true>(d,g,t);normtest<1,false>(d,g,t);}
 }
 for(int d=8;d<=136;d+=8)for(int g:{15,18,28}){normtest<1,true>(d,g,129);normtest<1,false>(d,g,129);}
 for(int t:{1,3,16,96,257})for(int g:{1,3,8})for(int d:{1025,1152,1280,1536,1537,1792,2048,2049,2304,2560,3072,3073,3584,4096})for(int pad:{0,5})retest(d,g,t,pad);
 finish();
}
