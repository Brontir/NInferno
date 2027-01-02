#include "tim.cuh"
#include <cooperative_groups.h>
namespace cg=cooperative_groups;
constexpr int kQwen4PleStreams=4,kQwen4PleConvHistory=9;
__device__ __forceinline__ int ancestor(const std::int32_t* parents, int t, int d) {
    if (parents == nullptr) { return t >= d ? t - d : -(d - t); }
    int cur = t;
    for (int i = 1; i <= d; ++i) {
        const int p = parents[cur];
        if (p < 0) { return -(d - i + 1); }
        cur = p;
    }
    return cur;
}

constexpr int kPostThreads = 256;
// A stream's hidden values in chunks of 256 (Qwen4's 2048: 8, Flash-Next's 2560: 10), the four
// streams' chunks the channel blocks (32, 40); each block also takes 64 of the value's sum of
// squares (hidden / blocks = 64 at every hidden).
constexpr int kValueShare = kPostThreads / kQwen4PleStreams;

struct PostArgs {
    const __nv_bfloat16* key;
    std::int64_t key_ld; // elements between columns
    const __nv_bfloat16* value;
    std::int64_t value_ld;
    const float* r_in;
    float* r_out;
    const float* norm_key;
    const float* norm_query;
    const float* norm_conv;
    const float* conv;
    float eps;
    float* state;
    std::int64_t slot_stride;
    const std::int32_t* slots;
    const std::int32_t* parents;
    float* normalized;
    float4* part; // [N][4 streams][chunks]: sum k^2, sum r^2, sum k wk r wq, share of sum v^2
    int T, B, N;
    int hidden;   // a stream's values
    int chunks;   // hidden / 256
    int blocks;   // 4 chunks
    int channels; // 4 hidden
};

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { v += __shfl_xor_sync(0xffffffffu, v, o); }
    return v;
}

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// The gate and the norm factor of u (g / sqrt(g^2 mean(v^2) + eps)) of column j, stream s, from
// phase 1's partial sums (fixed order: the result is the same in every block and call).
template <int Chunks>
__device__ __forceinline__ void row_gate(const PostArgs& a, int j, int s, float& gate, float& nsc) {
    const int chunks  = Chunks ? Chunks : a.chunks;
    const int blocks  = Chunks ? kQwen4PleStreams * Chunks : a.blocks;
    const float inv_h = 1.0f / float(a.hidden);
    const float4* p   = a.part + std::int64_t(j) * blocks;
    float sk = 0, sr = 0, sd = 0, sv = 0;
    for (int i = 0; i < chunks; ++i) {
        const float4 v = p[s * chunks + i];
        sk += v.x;
        sr += v.y;
        sd += v.z;
    }
    for (int i = 0; i < blocks; ++i) { sv += p[i].w; }
    const float rk = 1.0f / sqrtf(sk * inv_h + a.eps);
    const float rq = 1.0f / sqrtf(sr * inv_h + a.eps);
    const float sc = sd * rk * rq / sqrtf(float(a.hidden));
    const float sg = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
    gate           = sigmoid(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
    nsc            = gate / sqrtf(gate * gate * (sv * inv_h) + a.eps);
}

template <bool Reuse, int Chunks = 0>
__global__ void __launch_bounds__(kPostThreads) ple_post_kernel(PostArgs a) {
    // Not written into `a`: a changed argument goes to every thread's stack whole.
    const int chunks = Chunks ? Chunks : a.chunks;
    const int blocks = Chunks ? kQwen4PleStreams * Chunks : a.blocks;
    __shared__ float4 red[kPostThreads / 32];
    __shared__ float gate_cache[4];
    __shared__ float nsc_cache[kQwen4PleConvHistory];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // Phase 1: the partial sums of every (column, stream, chunk).
    const int items1 = a.N * blocks;
    for (int item = blockIdx.x; item < items1; item += gridDim.x) {
        const int j = item / blocks, sq = item - j * blocks;
        const int s = sq / chunks, q = sq - s * chunks;
        const int c   = s * a.hidden + q * kPostThreads + tid;
        const float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        const float r = a.r_in[std::int64_t(j) * a.channels + c];
        float4 acc    = make_float4(k * k, r * r, (k * a.norm_key[c]) * (r * a.norm_query[c]), 0);
        if (tid < kValueShare) {
            const float v =
                __bfloat162float(a.value[std::int64_t(j) * a.value_ld + sq * kValueShare + tid]);
            acc.w         = v * v;
        }
        acc.x = warp_sum(acc.x);
        acc.y = warp_sum(acc.y);
        acc.z = warp_sum(acc.z);
        acc.w = warp_sum(acc.w);
        if (lane == 0) { red[warp] = acc; }
        __syncthreads();
        if (tid == 0) {
            float4 t = red[0];
            for (int w = 1; w < kPostThreads / 32; ++w) {
                t.x += red[w].x;
                t.y += red[w].y;
                t.z += red[w].z;
                t.w += red[w].w;
            }
            a.part[item] = t;
        }
        __syncthreads();
    }

    cg::this_grid().sync();

    // On long calls, compute each gate once. Each stream owns its x/y/z
    // partials. Recycle the first pair after this stream's reduction. Only
    // w is read across streams and stays read-only throughout.
    const auto factors = [&](int j, int s) -> float4& {
        return a.part[static_cast<std::int64_t>(j) * blocks + s * chunks];
    };
    if constexpr (Reuse) {
        for (int j = blockIdx.x; j < a.N; j += gridDim.x) {
            if (tid < kQwen4PleStreams) {
                float g, n;
                row_gate<Chunks>(a, j, tid, g, n);
                auto& first = factors(j, tid);
                first.x     = g;
                first.y     = n;
            }
        }
        cg::this_grid().sync();
    }

    // Phase 2: one row of 256 channels per item.
    const bool tree  = a.parents != nullptr;
    const int items2 = blocks * a.N;
    for (int item = blockIdx.x; item < items2; item += gridDim.x) {
        const int cb = item % blocks, j = item / blocks;
        const int b = j / a.T, t = j - b * a.T, s = cb / chunks;
        const std::int32_t* par = tree ? a.parents + std::int64_t(b) * a.T : nullptr;
        // rows[0] = t, rows[i] = the ancestor at 3 i (or -e: e positions before the call)
        int rows[4];
        rows[0] = t;
#pragma unroll
        for (int i = 1; i < 4; ++i) { rows[i] = ancestor(par, t, 3 * i); }
        if constexpr (!Reuse) {
            if (tid < 4 && rows[tid] >= 0) {
                float g, n;
                row_gate<Chunks>(a, b * a.T + rows[tid], s, g, n);
                gate_cache[tid] = g;
                nsc_cache[tid]  = n;
            }
            __syncthreads();
        }
        const int cin         = (cb - s * chunks) * kPostThreads + tid; // within the stream
        const int c           = s * a.hidden + cin;
        const int slot        = a.slots != nullptr ? a.slots[b] : b;
        const float* st       = a.state + std::int64_t(slot) * a.slot_stride + c;
        const std::int64_t at = std::int64_t(j) * a.channels + c;
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i] =
                rows[i] >= 0
                    ? __bfloat162float(a.value[std::int64_t(b * a.T + rows[i]) * a.value_ld + cin])
                    : st[std::int64_t(kQwen4PleConvHistory + rows[i]) * a.channels];
        }
        const float r_in = a.r_in[at];
        const float wn   = a.norm_conv[c];
        const float4 w   = reinterpret_cast<const float4*>(a.conv)[c];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            if (rows[i] >= 0) {
                const float n = Reuse ? factors(b * a.T + rows[i], s).y : nsc_cache[i];
                x[i]          = x[i] * n * wn;
            } // value -> u
        }
        const float v0 = __bfloat162float(a.value[std::int64_t(j) * a.value_ld + cin]);
        float y        = w.w * x[0];
        y              = fmaf(w.z, x[1], y);
        y              = fmaf(w.y, x[2], y);
        y              = fmaf(w.x, x[3], y);
        a.r_out[at]    = r_in + (v0 * (Reuse ? factors(j, s).x : gate_cache[0]) + y * sigmoid(y));
        if (a.normalized != nullptr) { a.normalized[at] = x[0]; }
        if constexpr (!Reuse) { __syncthreads(); }
    }
    if (a.normalized != nullptr) { return; }

    // Phase 3 (plain calls): each state becomes the last nine u of (state ++ rows), after every
    // read of it above.
    cg::this_grid().sync();
    const int items3 = blocks * a.B;
    for (int item = blockIdx.x; item < items3; item += gridDim.x) {
        const int cb = item % blocks, b = item / blocks, s = cb / chunks;
        const int first = a.T - kQwen4PleConvHistory; // the row state column 0 takes (if >= 0)
        if constexpr (!Reuse) {
            if (tid < kQwen4PleConvHistory && first + tid >= 0) {
                float g, n;
                row_gate<Chunks>(a, b * a.T + first + tid, s, g, n);
                nsc_cache[tid] = n;
            }
            __syncthreads();
        }
        const int cin  = (cb - s * chunks) * kPostThreads + tid;
        const int c    = s * a.hidden + cin;
        const int slot = a.slots != nullptr ? a.slots[b] : b;
        float* st      = a.state + std::int64_t(slot) * a.slot_stride + c;
        const float wn = a.norm_conv[c];
        // every source first (column T + m of the old state, or a row's u), then the nine stores
        float u[kQwen4PleConvHistory];
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) {
            const int row = first + m;
            u[m]          = row < 0
                                ? st[std::int64_t(a.T + m) * a.channels]
                                : __bfloat162float(a.value[std::int64_t(b * a.T + row) * a.value_ld + cin]) *
                             (Reuse ? factors(b * a.T + row, s).y : nsc_cache[m]) * wn;
        }
#pragma unroll
        for (int m = 0; m < kQwen4PleConvHistory; ++m) { st[std::int64_t(m) * a.channels] = u[m]; }
        if constexpr (!Reuse) { __syncthreads(); }
    }
}
template <bool Reuse, int Chunks = 0>
__global__ void __launch_bounds__(kPostThreads) advance(PostArgs a) {
    // Not written into `a`: a changed argument goes to every thread's stack whole.
    const int chunks = Chunks ? Chunks : a.chunks;
    const int blocks = Chunks ? kQwen4PleStreams * Chunks : a.blocks;
    __shared__ float4 red[kPostThreads / 32];
    __shared__ float gate_cache[4];
    __shared__ float nsc_cache[kQwen4PleConvHistory];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // Phase 1: the partial sums of every (column, stream, chunk).
    const int items1 = a.N * blocks;
    for (int item = blockIdx.x; item < items1; item += gridDim.x) {
        const int j = item / blocks, sq = item - j * blocks;
        const int s = sq / chunks, q = sq - s * chunks;
        const int c   = s * a.hidden + q * kPostThreads + tid;
        const float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        const float r = a.r_in[std::int64_t(j) * a.channels + c];
        float4 acc    = make_float4(k * k, r * r, (k * a.norm_key[c]) * (r * a.norm_query[c]), 0);
        if (tid < kValueShare) {
            const float v =
                __bfloat162float(a.value[std::int64_t(j) * a.value_ld + sq * kValueShare + tid]);
            acc.w         = v * v;
        }
        acc.x = warp_sum(acc.x);
        acc.y = warp_sum(acc.y);
        acc.z = warp_sum(acc.z);
        acc.w = warp_sum(acc.w);
        if (lane == 0) { red[warp] = acc; }
        __syncthreads();
        if (tid == 0) {
            float4 t = red[0];
            for (int w = 1; w < kPostThreads / 32; ++w) {
                t.x += red[w].x;
                t.y += red[w].y;
                t.z += red[w].z;
                t.w += red[w].w;
            }
            a.part[item] = t;
        }
        __syncthreads();
    }

    cg::this_grid().sync();

    for (int item = blockIdx.x; item < items1; item += gridDim.x) {
        const int j=item/blocks, sq=item-j*blocks, c=sq*256+tid;
        // One owner for a sequence and channel. No other lane reads these planes.
        const int stream = sq / chunks;
        const int slot = a.slots ? a.slots[j] : j;
        auto* st = a.state + std::int64_t(slot)*a.slot_stride+c;
        const auto at = std::int64_t(j)*a.channels+c;
        const float input = a.r_in[at];
        const float v0 = __bfloat162float(a.value[std::int64_t(j)*a.value_ld + c - stream*a.hidden]);
        const float wn = a.norm_conv[c];
        const float4 w = reinterpret_cast<const float4*>(a.conv)[c];
        float prev[kQwen4PleConvHistory];
#pragma unroll
        for(int i=0;i<kQwen4PleConvHistory;++i) prev[i]=st[std::int64_t(i)*a.channels];
        if (tid==0) row_gate<Chunks>(a,j,stream,gate_cache[0],nsc_cache[0]);
        __syncthreads();
        const float u = v0*nsc_cache[0]*wn;
        float y = w.w*u;
        y=fmaf(w.z,prev[6],y);
        y=fmaf(w.y,prev[3],y);
        y=fmaf(w.x,prev[0],y);
        a.r_out[at]=input+(v0*gate_cache[0]+y*sigmoid(y));
#pragma unroll
        for(int i=0;i<kQwen4PleConvHistory-1;++i) st[std::int64_t(i)*a.channels]=prev[i+1];
        st[std::int64_t(kQwen4PleConvHistory-1)*a.channels]=u;
        __syncthreads();
    }
}
template <bool Reuse, int Chunks = 0>
__global__ void __launch_bounds__(kPostThreads) early(PostArgs a) {
    // Not written into `a`: a changed argument goes to every thread's stack whole.
    const int chunks = Chunks ? Chunks : a.chunks;
    const int blocks = Chunks ? kQwen4PleStreams * Chunks : a.blocks;
    __shared__ float4 red[kPostThreads / 32];
    __shared__ float gate_cache[4];
    __shared__ float nsc_cache[kQwen4PleConvHistory];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;

    // Phase 1: the partial sums of every (column, stream, chunk).
    const int items1 = a.N * blocks;
    const int item=blockIdx.x;
        const int j = item / blocks, sq = item - j * blocks;
        const int s = sq / chunks, q = sq - s * chunks;
        const int c   = s * a.hidden + q * kPostThreads + tid;

        // One owner for a sequence and channel. No other lane reads these planes.
        const int stream = sq / chunks;
        const int slot = a.slots ? a.slots[j] : j;
        auto* st = a.state + std::int64_t(slot)*a.slot_stride+c;
        const auto at = std::int64_t(j)*a.channels+c;
        const float input = a.r_in[at];
        const float v0 = __bfloat162float(a.value[std::int64_t(j)*a.value_ld + c - stream*a.hidden]);
        const float wn = a.norm_conv[c];
        const float4 w = reinterpret_cast<const float4*>(a.conv)[c];
        float prev[kQwen4PleConvHistory];
#pragma unroll
        for(int i=0;i<kQwen4PleConvHistory;++i) prev[i]=st[std::int64_t(i)*a.channels];
        const float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        const float r = a.r_in[std::int64_t(j) * a.channels + c];
        float4 acc    = make_float4(k * k, r * r, (k * a.norm_key[c]) * (r * a.norm_query[c]), 0);
        if (tid < kValueShare) {
            const float v =
                __bfloat162float(a.value[std::int64_t(j) * a.value_ld + sq * kValueShare + tid]);
            acc.w         = v * v;
        }
        acc.x = warp_sum(acc.x);
        acc.y = warp_sum(acc.y);
        acc.z = warp_sum(acc.z);
        acc.w = warp_sum(acc.w);
        if (lane == 0) { red[warp] = acc; }
        __syncthreads();
        if (tid == 0) {
            float4 t = red[0];
            for (int w = 1; w < kPostThreads / 32; ++w) {
                t.x += red[w].x;
                t.y += red[w].y;
                t.z += red[w].z;
                t.w += red[w].w;
            }
            a.part[item] = t;
        }

    cg::this_grid().sync();

        if (tid==0) row_gate<Chunks>(a,j,stream,gate_cache[0],nsc_cache[0]);
        __syncthreads();
        const float u = v0*nsc_cache[0]*wn;
        float y = w.w*u;
        y=fmaf(w.z,prev[6],y);
        y=fmaf(w.y,prev[3],y);
        y=fmaf(w.x,prev[0],y);
        a.r_out[at]=input+(v0*gate_cache[0]+y*sigmoid(y));
#pragma unroll
        for(int i=0;i<kQwen4PleConvHistory-1;++i) st[std::int64_t(i)*a.channels]=prev[i+1];
        st[std::int64_t(kQwen4PleConvHistory-1)*a.channels]=u;
}

using Kernel=void(*)(PostArgs);
fn single(Kernel k,PostArgs &a, int lim=0){
 int occupancy,sms;
 CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occupancy,k,256,0));
 CK(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,0));
 int count=min(occupancy*sms,a.blocks*a.N);
 if(lim&&count<a.blocks*a.N)return {};
 return [&,count,k]{void* args[]={&a}; CK(cudaLaunchCooperativeKernel((const void*)k,count,256,args,0,ST));};
}
void run(int H,int T,int B,int mode) {
 int C=4*H,N=T*B,ld=H+C,slotlen=9*C+8;
 bool verify=mode&4,inplace=mode&1,remap=mode&2;
 Buf<bf> kv(ld*N);kv.fillbf();
 Buf<float> weights(7*C),res(C*N+8),out(C*N+8),state((B+2)*slotlen),norm(verify?C*N+8:8);
 Buf<float4> parts(C/256*N);
 Buf<int> slots(B);
 for(int b=0;b<B;++b)slots.cpu[b]=B-b;
 slots.put();
 for(auto v:{&weights,&res,&state}){for(auto& x:v->cpu)x=(int(rng()%2049)-1024)/2048.f;v->put();}
 PostArgs a{kv.d,ld,kv.d+C,ld,res.d,inplace?res.d:out.d,weights.d,weights.d+C,weights.d+2*C,weights.d+3*C,1.e-6f,state.d,slotlen,remap?slots.d:nullptr,nullptr,verify?norm.d:nullptr,parts.d,T,B,N,H,H/256,C/256,C};
 auto save=state.cpu,x=res.cpu;
 auto reset=[&]{state.cpu=save;state.put();res.cpu=x;res.put();out.clear();norm.clear();};
 vector<float> gold,after,normal;
 auto oracle=[&]{
  state.get();auto& z=inplace?res:out;z.get();norm.get();
  if(gold.empty()){
   gold=z.cpu;after=state.cpu;normal=norm.cpu;
   auto wt=weights.cpu.data();
   for(int b=0;b<B;b++){
    int slot=remap?B-b:b;
    vector<double> history(9*C);
    copy_n(&save[slot*slotlen],9*C,history.data());
    for(int t=0;t<T;t++){
     int j=b*T+t;auto src=kv.cpu.data()+ld*j;
     vector<double> newest(C);
     for(int s=0;s<4;s++){
      double a1=0,b1=0,dot=0,vv=0;
      for(int i=0;i<H;i++){
       int c=s*H+i;
       double k=float(src[c]),r=x[j*C+c],v=float(src[C+i]);
       a1+=k*k;b1+=r*r;dot+=k*wt[c]*r*wt[C+c];vv+=v*v;
      }
      double g=dot/sqrt((a1/H+1e-6)*(b1/H+1e-6)*H);
      double gate=1/(1+exp(-(g>0?1:g<0?-1:0)*sqrt(max(abs(g),1e-6))));
      for(int i=0;i<H;i++){
       int c=s*H+i;
       double v=float(src[C+i]);
       double u=v*gate/sqrt(gate*gate*vv/H+1e-6)*wt[2*C+c];
       newest[c]=u;
       auto w=wt+3*C+4*c;
       double q=w[3]*u+w[2]*history[6*C+c]+w[1]*history[3*C+c]+w[0]*history[c];
       EQ(abs(x[j*C+c]+v*gate+q/(1+exp(-q))-gold[j*C+c])<0.0007,j*C+c);
       if(verify) EQ(abs(u-normal[j*C+c])<0.0007,j*C+c);
      }
     }
     move(history.begin()+C,history.end(),history.begin());copy(newest.begin(),newest.end(),history.begin()+8*C);
    }
    if(!verify)for(int i=0;i<9*C;i++) EQ(abs(after[slot*slotlen+i]-history[i])<0.0007,i);
   }
  }else{
   EQ(!memcmp(gold.data(),z.cpu.data(),gold.size()*4),H);
   EQ(!memcmp(after.data(),state.cpu.data(),after.size()*4),H);
   EQ(!memcmp(normal.data(),norm.cpu.data(),normal.size()*4),H);
  }
 };
 Kernel old=a.blocks*a.N>=4096?ple_post_kernel<true>:H==2048?ple_post_kernel<false,8>:H==2560?ple_post_kernel<false,10>:ple_post_kernel<false>;
 Jobs j={{"stock",single(old,a)}};
  j.push_back({"advance",single(H==2048?advance<false,8>:advance<false,10>,a)});
 auto earlyver=single(H==2048?early<false,8>:early<false,10>,a,1);
 if(earlyver)j.push_back({"early",earlyver});
 bench("ple",to_string(H)+"-"+to_string(T)+"-"+to_string(B)+"-"+to_string(mode),j,reset,oracle,T>128?2:8,T>128?2:4);
}
int main(int argc,char**argv){
 start(argc,argv);
 for(int h:{2048,2560})for(int b:{1,2,4,8})for(int m:{0,3})run(h,1,b,m);
}
