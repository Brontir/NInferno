#include "tim.cuh"
namespace pdl{__device__ void trigger_dependents(){} __device__ void wait_for_dependencies(){}}
__device__ __forceinline__ float mbfloat(const __nv_bfloat16 v) { return __bfloat162float(v); }

__device__ __forceinline__ float silu(float v) { return v / (1.0F + __expf(-v)); }

struct GroupedInput {
    const __nv_bfloat16* ptr;
    std::int64_t group_stride;
    std::int64_t token_stride;
};

__device__ const __nv_bfloat16* norm_group(const __nv_bfloat16* y, int rows, int r0, int) {
    return y + static_cast<std::int64_t>(blockIdx.y) * rows + r0;
}

__device__ const __nv_bfloat16* norm_group(GroupedInput y, int, int, int gi) {
    return y.ptr + blockIdx.y * y.token_stride + gi * y.group_stride;
}

// The same norm by at most one warp per (group, column), for a group of at most 32 * 8 * Runs
// features in 16-byte runs: lane l holds runs l, l + 32, ... of y, z and the gain in registers, so
// each is read once (the CTA form reads y and z twice, two features a thread, and reduces through
// shared memory). Launched as the scan's programmatic dependent: the gain (a weight) loads before
// the wait; y and z after it - z is the input projection's, and the projection, the conv and the
// scan each release their dependent early, so only the scan's completion orders it. y and z are not
// const __restrict__: nvcc hoisted their read-only loads above griddepcontrol.wait (Runs = 4).
template <int Runs, int Groups = 1, class Input = const __nv_bfloat16*>
__global__ void __launch_bounds__(Groups == 4 ? 64 : 32)
    gated_norm_warp_kernel(Input y, const __nv_bfloat16* z, std::int64_t ldz,
                           const __nv_bfloat16* __restrict__ w, int rows, int group, float eps,
                           __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Up to 128 features need only sixteen lanes. The omitted
    // XOR 16 adds the unused half warp's zero to a sum of squares.
    static_assert(Groups == 1 || (Groups == 4 && Runs == 1));
    constexpr int width    = Groups == 4 ? 16 : 32;
    const int lane         = threadIdx.x % width;
    const int gi           = blockIdx.x * Groups + threadIdx.x / width;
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
            yr[i] = *reinterpret_cast<const uint4*>(norm_group(y, rows, r0, gi) + f);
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
            v[i][j] = mbfloat(yh[j]) * silu(mbfloat(zh[j]));
            sum     = fmaf(v[i][j], v[i][j], sum);
        }
    }
    for (int off = width / 2; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffffU, sum, off, width);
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
            o[j]          = __float2bfloat16_rn(mbfloat(wh[j]) * n);
        }
        *reinterpret_cast<uint4*>(out + col * rows + r0 + f) = packed;
    }
}

template <int Runs, int Groups = 1, class Input = const __nv_bfloat16*>
__global__ void __launch_bounds__(Groups == 4 ? 64 : 32)
    fixed_kernel(Input y, const __nv_bfloat16* z, std::int64_t ldz,
                           const __nv_bfloat16* __restrict__ w, int rows, int ignored, float eps,
                           __nv_bfloat16* __restrict__ out) {
    constexpr int group=256*Runs;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Up to 128 features need only sixteen lanes. The omitted
    // XOR 16 adds the unused half warp's zero to a sum of squares.
    static_assert(Groups == 1 || (Groups == 4 && Runs == 1));
    constexpr int width    = Groups == 4 ? 16 : 32;
    const int lane         = threadIdx.x % width;
    const int gi           = blockIdx.x * Groups + threadIdx.x / width;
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
            yr[i] = *reinterpret_cast<const uint4*>(norm_group(y, rows, r0, gi) + f);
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
            v[i][j] = mbfloat(yh[j]) * silu(mbfloat(zh[j]));
            sum     = fmaf(v[i][j], v[i][j], sum);
        }
    }
    for (int off = width / 2; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffffU, sum, off, width);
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
            o[j]          = __float2bfloat16_rn(mbfloat(wh[j]) * n);
        }
        *reinterpret_cast<uint4*>(out + col * rows + r0 + f) = packed;
    }
}

template <int Runs, int Groups = 1, class Input = const __nv_bfloat16*>
__global__ void __launch_bounds__(Groups == 4 ? 64 : 32)
    pair_kernel(Input y, const __nv_bfloat16* z, std::int64_t ldz,
                           const __nv_bfloat16* __restrict__ w, int rows, int group, float eps,
                           __nv_bfloat16* __restrict__ out) {
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Up to 128 features need only sixteen lanes. The omitted
    // XOR 16 adds the unused half warp's zero to a sum of squares.
    static_assert(Groups == 1 || (Groups == 4 && Runs == 1));
    constexpr int width    = Groups == 4 ? 16 : 32;
    const int lane         = threadIdx.x % width;
    const int gi           = blockIdx.x * Groups + threadIdx.x / width;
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
            yr[i] = *reinterpret_cast<const uint4*>(norm_group(y, rows, r0, gi) + f);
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
            v[i][j] = mbfloat(yh[j]) * silu(mbfloat(zh[j]));
            sum     = fmaf(v[i][j], v[i][j], sum);
        }
    }
    for (int off = width / 2; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffffU, sum, off, width);
    const float inv = rsqrtf(sum / static_cast<float>(group) + eps);
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f >= group) continue;
        uint4 packed;
#pragma unroll
        for(int j=0;j<4;++j){
            const auto v2=__floats2bfloat162_rn(v[i][2*j]*inv,v[i][2*j+1]*inv);
            reinterpret_cast<__nv_bfloat162*>(&packed)[j]=__hmul2(v2,reinterpret_cast<const __nv_bfloat162*>(&wr[i])[j]);
        }
        *reinterpret_cast<uint4*>(out + col * rows + r0 + f) = packed;
    }
}

template <int Runs, int Groups = 1, class Input = const __nv_bfloat16*>
__global__ void __launch_bounds__(Groups == 4 ? 64 : 32)
    full_kernel(Input y, const __nv_bfloat16* z, std::int64_t ldz,
                           const __nv_bfloat16* __restrict__ w, int rows, int ignored, float eps,
                           __nv_bfloat16* __restrict__ out) {
    constexpr int group=256*Runs;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Up to 128 features need only sixteen lanes. The omitted
    // XOR 16 adds the unused half warp's zero to a sum of squares.
    static_assert(Groups == 1 || (Groups == 4 && Runs == 1));
    constexpr int width    = Groups == 4 ? 16 : 32;
    const int lane         = threadIdx.x % width;
    const int gi           = blockIdx.x * Groups + threadIdx.x / width;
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
            yr[i] = *reinterpret_cast<const uint4*>(norm_group(y, rows, r0, gi) + f);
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
            v[i][j] = mbfloat(yh[j]) * silu(mbfloat(zh[j]));
            sum     = fmaf(v[i][j], v[i][j], sum);
        }
    }
    for (int off = width / 2; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffffU, sum, off, width);
    const float inv = rsqrtf(sum / static_cast<float>(group) + eps);
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f >= group) continue;
        uint4 packed;
#pragma unroll
        for(int j=0;j<4;++j){
            const auto v2=__floats2bfloat162_rn(v[i][2*j]*inv,v[i][2*j+1]*inv);
            reinterpret_cast<__nv_bfloat162*>(&packed)[j]=__hmul2(v2,reinterpret_cast<const __nv_bfloat162*>(&wr[i])[j]);
        }
        *reinterpret_cast<uint4*>(out + col * rows + r0 + f) = packed;
    }
}

template <int Runs, int Groups = 1, class Input = const __nv_bfloat16*>
__global__ void __launch_bounds__(128)
    bundle_kernel(Input y, const __nv_bfloat16* z, std::int64_t ldz,
                           const __nv_bfloat16* __restrict__ w, int rows, int ignored, float eps,
                           __nv_bfloat16* __restrict__ out) {
    constexpr int group=256*Runs;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    // Up to 128 features need only sixteen lanes. The omitted
    // XOR 16 adds the unused half warp's zero to a sum of squares.
    static_assert(Groups == 1 || (Groups == 4 && Runs == 1));
    constexpr int width    = Groups == 4 ? 16 : 32;
    const int lane         = threadIdx.x % width;
    const int gi           = blockIdx.x * 4 + threadIdx.x / width;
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
            yr[i] = *reinterpret_cast<const uint4*>(norm_group(y, rows, r0, gi) + f);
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
            v[i][j] = mbfloat(yh[j]) * silu(mbfloat(zh[j]));
            sum     = fmaf(v[i][j], v[i][j], sum);
        }
    }
    for (int off = width / 2; off > 0; off >>= 1)
        sum += __shfl_xor_sync(0xffffffffU, sum, off, width);
    const float inv = rsqrtf(sum / static_cast<float>(group) + eps);
#pragma unroll
    for (int i = 0; i < Runs; ++i) {
        const int f = (lane + 32 * i) * 8;
        if (f >= group) continue;
        uint4 packed;
#pragma unroll
        for(int j=0;j<4;++j){
            const auto v2=__floats2bfloat162_rn(v[i][2*j]*inv,v[i][2*j+1]*inv);
            reinterpret_cast<__nv_bfloat162*>(&packed)[j]=__hmul2(v2,reinterpret_cast<const __nv_bfloat162*>(&wr[i])[j]);
        }
        *reinterpret_cast<uint4*>(out + col * rows + r0 + f) = packed;
    }
}


using H=__nv_bfloat16;
template<int R>
void run(int G,int T){
 constexpr int D=R*256;int K=D*G;
 int LD=K*2+128;
 Buf<H> y(K*T),z(LD*T),w(K),o(K*T);
 y.fillbf();z.fillbf();w.fillbf();
 vector<H> truth;
 const float eps=1e-5f;
 vector<float> ref(y.cpu.size());
 for(int i=0;i<T;i++)for(int g=0;g<G;g++){
  double q=0;
  auto v=ref.data()+i*K+g*D;
  for(int j=0;j<D;j++){
   float u=z.cpu[LD*i+g*D+j];float a=y.cpu[K*i+g*D+j];
   v[j]=double(a)*u/(1.+exp(-double(u)));
   q+=double(v[j])*v[j];
  }
  for(int j=0;j<D;j++){
   float n=__bfloat162float(__float2bfloat16_rn(v[j]/sqrt(q/D+eps)));
   v[j]=__bfloat162float(__float2bfloat16_rn(n*float(w.cpu[g*D+j])));
  }
 }
 auto reset=[&]{o.clear();};
 auto oracle=[&]{
  o.get();if(truth.empty()){
    for(int i=0;i<T*K;i++)EQ(abs(float(o.cpu[i])-ref[i])<0.018f*max(1.f,abs(ref[i])),i);
    truth=o.cpu;
  }
  EQ(!memcmp(truth.data(),o.cpu.data(),2*truth.size()),D);
 };
 auto fire=[&](auto fn,int th){fn<<<dim3(G/(th/32),T),th,0,ST>>>(y.d,z.d,LD,w.d,K,D,eps,o.d);};
 Jobs jobs={{"stock",[&]{fire(gated_norm_warp_kernel<R>,32);}}};
 jobs.push_back({"fixed",[&]{fire(fixed_kernel<R>,32);}});
 jobs.push_back({"pair",[&]{fire(pair_kernel<R>,32);}});
 jobs.push_back({"full",[&]{fire(full_kernel<R>,32);}});
 jobs.push_back({"bundle",[&]{fire(bundle_kernel<R>,128);}});

 bench("norm",to_string(D)+"-"+to_string(G)+"-"+to_string(T),jobs,reset,oracle,T>128?3:12,T>128?2:4);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int t:{1,2,4,8,16,32,64,128,256,512})for(int g:{4,8,16}){run<1>(g,t);run<2>(g,t);run<4>(g,t);}}
