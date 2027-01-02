#include "bench.h"
struct QkvParams {
    const __nv_bfloat16* src[3];
    std::int64_t src_stride[3]; // elements between tokens
    const __nv_bfloat16* weight[2];
    const std::int32_t* positions;
    __nv_bfloat16* out[3];
    int head_dim;
    int heads;
    int tokens;
    float eps;
    float theta;
    float q_scale;
};

// Four adjacent heads share one set of Q/K rotations. The norm still
// visits the original per-lane sequence, including the partial last warp.
constexpr int kTileHeads = 4;

template <int D>
__global__ void vision_head_tile(const __grid_constant__ QkvParams p) {
    constexpr int half = D / 2, quart = D / 4;
    const int lane  = threadIdx.x & 31;
    const int t     = blockIdx.x;
    const int h     = blockIdx.y * kTileHeads + threadIdx.x / 96;
    const int which = (threadIdx.x / 32) % 3;
    __shared__ float2 rotation[half];
    if (threadIdx.x < half) {
        const int i      = threadIdx.x;
        const int axis   = i < quart ? 0 : 1;
        const int j      = i < quart ? i : i - quart;
        const float pos  = static_cast<float>(p.positions[2 * t + axis]);
        const float freq = powf(p.theta, -4.f * static_cast<float>(j) / static_cast<float>(D));
        float s, c;
        sincosf(pos * freq, &s, &c);
        rotation[i] = make_float2(s, c);
    }
    const auto* x = p.src[which] + std::int64_t(t) * p.src_stride[which] +
                    std::int64_t(h < p.heads ? h : 0) * D;
    float ss = 0;
    if (h < p.heads) {
#pragma unroll
        for (int i = lane; i < D; i += 32) {
            const float v = __bfloat162float(x[i]);
            ss += v * v;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffU, ss, o);
    const float inv = rsqrtf(ss / static_cast<float>(D) + p.eps);
    __syncthreads();
    if (h >= p.heads) return;
    auto* y = p.out[which] + (std::int64_t(t) * p.heads + h) * D;
    if (which == 2) {
#pragma unroll
        for (int i = lane; i < D; i += 32) y[i] = __float2bfloat16(__bfloat162float(x[i]) * inv);
        return;
    }
    const auto* w     = p.weight[which];
    const float scale = which == 0 ? p.q_scale : 1.f;
#pragma unroll
    for (int i = lane; i < half; i += 32) {
        const float a  = __bfloat162float(x[i]) * inv * __bfloat162float(w[i]);
        const float b  = __bfloat162float(x[i + half]) * inv * __bfloat162float(w[i + half]);
        const float2 r = rotation[i];
        // Match the generic kernel: round the sine term before
        // the cosine FMA. An unconstrained sum can swap that order.
        y[i]        = __float2bfloat16(__fmaf_rn(a, r.y, -__fmul_rn(b, r.x)) * scale);
        y[i + half] = __float2bfloat16(__fmaf_rn(b, r.y, __fmul_rn(a, r.x)) * scale);
    }
}

namespace before {
// One warp per head. The norm trees are independent, and both rotary
// projections can keep their original inputs live across the barrier.
template <int D>
__global__ void vision_head_warp(const __grid_constant__ QkvParams p) {
    constexpr int half = D / 2, quart = D / 4;
    int lane = threadIdx.x & 31;
    int t    = blockIdx.x;
    int head = blockIdx.y * kTileHeads + threadIdx.x / 32;
    __shared__ float2 rotation[half];
    float x[3][3] = {};
    float inv[3], total[3] = {};
#pragma unroll
    for (int k = 0; k < 3; k++) {
        if (head < p.heads) {
            const auto* src = p.src[k] + std::int64_t(t) * p.src_stride[k] + std::int64_t(head) * D;
#pragma unroll
            for (int j = 0; j < (D + 31) / 32; j++) {
                if (lane + j * 32 < D) {
                    x[k][j] = __bfloat162float(src[lane + j * 32]);
                    total[k] += x[k][j] * x[k][j];
                }
            }
        }
    }
    if (threadIdx.x < half) {
        const int i = threadIdx.x, axis = i < quart ? 0 : 1, j = i < quart ? i : i - quart;
        const float f = powf(p.theta, -4.f * float(j) / float(D));
        float s, c;
        sincosf(float(p.positions[2 * t + axis]) * f, &s, &c);
        rotation[i] = make_float2(s, c);
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) total[k] += __shfl_xor_sync(0xffffffffU, total[k], o);
        inv[k] = rsqrtf(total[k] / float(D) + p.eps);
    }
    __syncthreads();
    if (head >= p.heads) return;
    const auto at = (std::int64_t(t) * p.heads + head) * D;
#pragma unroll
    for (int j = 0; j < (D + 31) / 32; j++)
        if (lane + j * 32 < D) p.out[2][at + lane + j * 32] = __float2bfloat16(x[2][j] * inv[2]);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        float hi = x[k][1], tail = 0.f;
        if constexpr (D == 72) {
            // Pair i with i+36. The last four lanes wrap into the
            // third register. Four more pairs use its upper lanes.
            hi   = __shfl_sync(0xffffffffU, lane < 4 ? x[k][2] : x[k][1], (lane + 4) & 31);
            tail = __shfl_sync(0xffffffffU, x[k][2], (lane + 4) & 31);
        }
        auto* const dst   = p.out[k] + at;
        const auto* w     = p.weight[k];
        const float scale = k == 0 ? p.q_scale : 1.f;
#pragma unroll
        for (int j = 0; j < (half + 31) / 32; j++) {
            const int i = lane + j * 32;
            if (i < half) {
                const float a  = x[k][j] * inv[k] * __bfloat162float(w[i]);
                const float b  = (j ? tail : hi) * inv[k] * __bfloat162float(w[i + half]);
                const float2 r = rotation[i];
                dst[i]         = __float2bfloat16(__fmaf_rn(a, r.y, -__fmul_rn(b, r.x)) * scale);
                dst[i + half]  = __float2bfloat16(__fmaf_rn(b, r.y, __fmul_rn(a, r.x)) * scale);
            }
        }
    }
}

}
namespace after {
template <int D>
__global__ void vision_precompute(const int* pos, float theta, float2* rot, int tokens) {
    constexpr int half = D / 2, quart = D / 4;
    const int row = blockIdx.x * 4 + threadIdx.x / half, i = threadIdx.x % half;
    if (row >= tokens) return;
    int axis = i < quart ? 0 : 1, j = i < quart ? i : i - quart;
    float freq = powf(theta, -4.f * float(j) / float(D));
    float s, c;
    sincosf(float(pos[row * 2 + axis]) * freq, &s, &c);
    rot[std::int64_t(row) * half + i] = make_float2(s, c);
}

// One warp per head. The norm trees are independent, and both rotary
// projections can keep their original inputs live across the barrier.
template <int D, bool Cached = false>
__global__ void vision_head_warp(const __grid_constant__ QkvParams p,
                                 const float2* phases = nullptr) {
    constexpr int half = D / 2, quart = D / 4;
    int lane = threadIdx.x & 31;
    int t    = Cached ? blockIdx.y : blockIdx.x;
    int head = (Cached ? blockIdx.x : blockIdx.y) * kTileHeads + threadIdx.x / 32;
    __shared__ float2 rotation[half];
    float2 pairs[(half + 31) / 32];
    if constexpr (Cached) {
#pragma unroll
        for (int j = 0; j < (half + 31) / 32; ++j) {
            const int i = lane + j * 32;
            if (i < half) pairs[j] = phases[std::int64_t(t) * half + i];
        }
    }
    float x[3][3] = {};
    float inv[3], total[3] = {};
#pragma unroll
    for (int k = 0; k < 3; k++) {
        if (Cached || head < p.heads) {
            const auto* src = p.src[k] + std::int64_t(t) * p.src_stride[k] + std::int64_t(head) * D;
#pragma unroll
            for (int j = 0; j < (D + 31) / 32; j++) {
                if (lane + j * 32 < D) {
                    x[k][j] = __bfloat162float(src[lane + j * 32]);
                    total[k] += x[k][j] * x[k][j];
                }
            }
        }
    }
    if constexpr (!Cached) {
        if (threadIdx.x < half) {
            const int i = threadIdx.x, axis = i < quart ? 0 : 1, j = i < quart ? i : i - quart;
            const float f = powf(p.theta, -4.f * float(j) / float(D));
            float s, c;
            sincosf(float(p.positions[2 * t + axis]) * f, &s, &c);
            rotation[i] = make_float2(s, c);
        }
    }
#pragma unroll
    for (int k = 0; k < 3; k++) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) total[k] += __shfl_xor_sync(0xffffffffU, total[k], o);
        inv[k] = rsqrtf(total[k] / float(D) + p.eps);
    }
    if constexpr (!Cached) {
        __syncthreads();
        if (head >= p.heads) return;
    }
    const auto at = (std::int64_t(t) * p.heads + head) * D;
#pragma unroll
    for (int j = 0; j < (D + 31) / 32; j++)
        if (lane + j * 32 < D) p.out[2][at + lane + j * 32] = __float2bfloat16(x[2][j] * inv[2]);
#pragma unroll
    for (int k = 0; k < 2; k++) {
        float hi = x[k][1], tail = 0.f;
        if constexpr (D == 72) {
            // Pair i with i+36. The last four lanes wrap into the
            // third register. Four more pairs use its upper lanes.
            hi   = __shfl_sync(0xffffffffU, lane < 4 ? x[k][2] : x[k][1], (lane + 4) & 31);
            tail = __shfl_sync(0xffffffffU, x[k][2], (lane + 4) & 31);
        }
        auto* const dst   = p.out[k] + at;
        const auto* w     = p.weight[k];
        const float scale = k == 0 ? p.q_scale : 1.f;
#pragma unroll
        for (int j = 0; j < (half + 31) / 32; j++) {
            const int i = lane + j * 32;
            if (i < half) {
                const float a  = x[k][j] * inv[k] * __bfloat162float(w[i]);
                const float b  = (j ? tail : hi) * inv[k] * __bfloat162float(w[i + half]);
                const float2 r = Cached ? pairs[j] : rotation[i];
                dst[i]         = __float2bfloat16(__fmaf_rn(a, r.y, -__fmul_rn(b, r.x)) * scale);
                dst[i + half]  = __float2bfloat16(__fmaf_rn(b, r.y, __fmul_rn(a, r.x)) * scale);
            }
        }
    }
}

}
namespace trial {
template<int D>
void trial(int T,int H,int stride,int layers){
 int elems=H*D,TN=elems*T;
 Buf<B> src(3*TN),out(3*TN),weight(2*D);
 Buf<int> pos(2*T);
 Buf<float2> rot(T*D/2);
 auto x=vals<B>(src.n,3.f),g=vals<B>(2*D,.5f);
 for(auto& a:g)a=B(1.f+float(a));
 std::vector<int> coordinates(2*T);
 int w=std::max(3,(int)sqrt(T));
 for(int i=0;i<T;++i){coordinates[i*2]=i%w; coordinates[i*2+1]=i/w;}
 src.up(x);weight.up(g);pos.up(coordinates);
 QkvParams p{};
 int step=stride?elems:TN,st=stride?3*elems:elems;
 for(int k=0;k<3;++k){p.src[k]=src.p+k*step;p.src_stride[k]=st;p.out[k]=out.p+k*TN;}
 p.weight[0]=weight.p;p.weight[1]=weight.p+D;
 p.positions=pos.p;p.head_dim=D;p.heads=H;p.tokens=T;p.eps=1.e-6f;p.theta=100.f;p.q_scale=sqrtf(float(D));
 bool compact=std::int64_t(T)*H>=16*sms;
 if(!compact)return;
 dim3 grid(T,(H+3)/4);
 std::vector<B> gold;
 {
   cudaDeviceProp props{};CK(cudaGetDeviceProperties(&props,0));
   bool active=std::size_t(T)*D*(12*H+4)<=props.l2CacheSize*3/4;
   auto launch=[&](bool cand){
    if(cand&&active)after::vision_precompute<D><<<(T+3)/4,2*D,0,s>>>(pos.p,p.theta,rot.p,T);
    for(int i=0;i<layers;++i){
     if(!cand)before::vision_head_warp<D><<<grid,128,0,s>>>(p);
     else if(active)after::vision_head_warp<D,true><<<dim3(H/4,T),128,0,s>>>(p,rot.p);
     else after::vision_head_warp<D><<<grid,128,0,s>>>(p);
    }
   };
   check(launch,[&](bool cand){auto a=out.get();if(cand)compare(a,gold);else gold=a;out.reset();});
   for(int t=0;t<T;t+=1+T/30)for(int h:{0,H/2,H-1})for(int k=0;k<3;++k){
      int at=t*st+step*k+D*h;
      double ss=0;
      for(int d=0;d<D;++d){double v=float(x[at+d]);ss+=v*v;}
      double inv=1/sqrt(ss/D+1.e-6);
      for(int d=0;d<D;++d){
       double v=float(x[at+d])*inv;
       if(k!=2){
        int i=d%(D/2),axis=i/(D/4),j=i%(D/4);
        double phi=coordinates[2*t+axis]*pow(100.,-4.*j/D);
        double lo=float(x[at+i])*inv*float(g[k*D+i]),hi=float(x[at+i+D/2])*inv*float(g[k*D+i+D/2]);
        v=(k==0?sqrt(double(D)):1.)*(d<D/2?lo*cos(phi)-hi*sin(phi):hi*cos(phi)+lo*sin(phi));
       }
       double y=float(gold[(k*T+t)*elems+h*D+d]);
       VALID(std::abs(v-y)<.001+.004*std::abs(v));
      }
   }
   bench("u41g",T,layers,H,D,stride+2*active,1,launch);
 }
}
void run(){
 for(int t:{162,196,252,336,400,625,810,1080,1521,2025,2196,2844,3420})for(int k:{0,1}){
    trial<72>(t,16,k,27);trial<64>(t,12,k,16);trial<64>(t,16,k,27);
 }
}
}

int main(int argc,char** argv){start(argc,argv);const char* only=getenv("ONLY");trial::run();CK(cudaStreamDestroy(s));return 0;}
