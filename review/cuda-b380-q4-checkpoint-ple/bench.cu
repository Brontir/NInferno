#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <random>
#include <vector>
#include <string>
#include <span>
#include <array>
#include <functional>
#include <stdexcept>
#define CUDA_CHECK(call) do{auto e_=(call);if(e_!=cudaSuccess){fprintf(stderr,"%s line %d %s\n",#call,__LINE__,cudaGetErrorString(e_));exit(2);}}while(0)
#define EXPECT(expr) do{if(!(expr)){fprintf(stderr,"%s line %d\n",#expr,__LINE__);exit(3);}}while(0)
using fn=std::function<void()>;
cudaStream_t stream{};
std::mt19937 rng;
int pairs=11;
int seed;
void start(){
 seed=getenv("PAIR_SEED")?std::atoi(getenv("PAIR_SEED")):3919;
 pairs=getenv("PAIR_ROUNDS")?std::atoi(getenv("PAIR_ROUNDS")):11;
 EXPECT(pairs>=3);
 rng.seed(seed);
 cudaDeviceProp p{}; CUDA_CHECK(cudaGetDeviceProperties(&p,0));
 fprintf(stderr,"%s, %d SMs, cuda runtime %d, seed %d, rounds %d\n",p.name,p.multiProcessorCount,CUDART_VERSION,seed,pairs);
 CUDA_CHECK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
 puts("mode,seed,rows,columns,case_id,pair,base_us,new_us,speedup");
}
void finish(){CUDA_CHECK(cudaStreamSynchronize(stream));}
void stop(){finish();CUDA_CHECK(cudaStreamDestroy(stream));}
std::function<void()> restart;
void run(const char* label,int rows,int columns,int case_id,fn base,fn alt,int iters,bool graph=false){
 fn arms[2]={base,alt};
 cudaGraphExec_t exec[2]{};
 for(int i:{0,1}){
    for(int k=0;k<4;k++)arms[i]();
    finish();
    if(graph){
      cudaGraph_t g{};
      CUDA_CHECK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));arms[i]();
      CUDA_CHECK(cudaStreamEndCapture(stream,&g));
      CUDA_CHECK(cudaGraphInstantiate(exec+i,g,nullptr,nullptr,0));
      CUDA_CHECK(cudaGraphDestroy(g));
      arms[i]=[&,i]{CUDA_CHECK(cudaGraphLaunch(exec[i],stream));};
    }
 }
 for(int i:{0,1,1,0})for(int j=0;j<4;j++)arms[i]();
 finish();
 auto measure=[&](int i){
   using namespace std::chrono;
   if(restart)restart();
   const auto t=steady_clock::now();
   for(int k=0;k<iters;k++)arms[i]();
   finish();
   return duration<double,std::micro>(steady_clock::now()-t).count()/iters;
 };
 for(int k=0;k<pairs;k++){
   double duration[2]{};
   const int a=rng()%2;
   for(int i:{a,1-a,1-a,a})duration[i]+=measure(i)*0.5;
   printf("%s,%d,%d,%d,%d,%d,%.8f,%.8f,%.8f\n",label,seed,rows,columns,case_id,k,duration[0],duration[1],duration[0]/duration[1]);
 }
 if(graph)for(auto x:exec)CUDA_CHECK(cudaGraphExecDestroy(x));
 fflush(stdout);
}
template<typename T>struct Mem{
 T* d{};
 std::vector<T> host;
 Mem(int size):host(size){CUDA_CHECK(cudaMalloc(&d,bytes()));}
 std::size_t bytes()const{return host.size()*sizeof(T);}
 void put(){CUDA_CHECK(cudaMemcpyAsync(d,host.data(),bytes(),cudaMemcpyHostToDevice,stream));finish();}
 auto get(){std::vector<T> x(host.size());CUDA_CHECK(cudaMemcpyAsync(x.data(),d,bytes(),cudaMemcpyDeviceToHost,stream));finish();return x;}
 ~Mem(){CUDA_CHECK(cudaFree(d));}
};

#include <cooperative_groups.h>
#include <cuda_bf16.h>
#include <cstring>
namespace cg = cooperative_groups;
constexpr int kQwen4PleStreams = 4;
constexpr int kQwen4PleConvHistory = 9;
/// A packed call with intermediate capture points. Each row has one
/// original history and up to two extra snapshots. The first pointer is
/// both input and first output. All outputs are disjoint [4H,9] planes.
/// Ends are relative to the row's start, in increasing order.
struct Qwen4PleCuts {
    struct Row {
        float* history[3];
        int end[3];
        int begin, count;
    };

    Row rows[8];
    int count;
};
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

// Recording leaves state read-only. Each two-warp pair owns a 256-wide
// chunk. Recreate all eight original warp sums, then the chunk and
// stream sums in order. Retain the raw values for the record store.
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

template <bool Reuse, int Chunks = 0, bool Single = false>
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


    if constexpr (Single) {
        // No other block reads these planes for a one-row sequence.
        // Shift them here, before the next grid barrier or gate recomputation.
        for (int item = blockIdx.x; item < items1; item += gridDim.x) {
            const int j = item / blocks, sq = item - j * blocks, c = sq * kPostThreads + tid;

            const int stream  = sq / chunks;
            const int slot    = a.slots ? a.slots[j] : j;
            auto* st          = a.state + std::int64_t(slot) * a.slot_stride + c;
            const auto at     = std::int64_t(j) * a.channels + c;
            const float input = a.r_in[at];
            const float v0 =
                __bfloat162float(a.value[std::int64_t(j) * a.value_ld + c - stream * a.hidden]);
            const float wn = a.norm_conv[c];
            const float4 w = reinterpret_cast<const float4*>(a.conv)[c];
            float prev[kQwen4PleConvHistory];
#pragma unroll
            for (int i = 0; i < kQwen4PleConvHistory; ++i)
                prev[i] = st[std::int64_t(i) * a.channels];
            if (tid == 0) row_gate<Chunks>(a, j, stream, gate_cache[0], nsc_cache[0]);
            __syncthreads();
            const float u = v0 * nsc_cache[0] * wn;
            float y       = w.w * u;
            y             = fmaf(w.z, prev[6], y);
            y             = fmaf(w.y, prev[3], y);
            y             = fmaf(w.x, prev[0], y);
            a.r_out[at]   = input + (v0 * gate_cache[0] + y * sigmoid(y));
#pragma unroll
            for (int i = 0; i < kQwen4PleConvHistory - 1; ++i)
                st[std::int64_t(i) * a.channels] = prev[i + 1];
            st[std::int64_t(kQwen4PleConvHistory - 1) * a.channels] = u;
            __syncthreads();
        }
        return;
    }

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

template <int Chunks>
__global__ void ple_stream_kernel(PostArgs a) {
    const int j = blockIdx.x / 4, s = blockIdx.x % 4;
    const int q = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int start = (s * Chunks + q) * 256;
    // Keep the eight warp reductions and the left fold of their lane zeros
    // in the original order, but let one warp process the entire chunk.
    float sk = 0, sr = 0, sd = 0, sv[4] = {};
#pragma unroll
    for (int w = 0; w < 8; w++) {
        int c   = start + w * 32 + lane;
        float k = __bfloat162float(a.key[std::int64_t(j) * a.key_ld + c]);
        float r = a.r_in[std::int64_t(j) * a.channels + c];
        float x = warp_sum(k * k), y = warp_sum(r * r),
              z = warp_sum((k * a.norm_key[c]) * (r * a.norm_query[c]));
        sk += x;
        sr += y;
        sd += z;
        const float v =
            __bfloat162float(a.value[std::int64_t(j) * a.value_ld + q * 256 + w * 32 + lane]);
        sv[w / 2] += warp_sum(v * v);
    }
    __shared__ float4 sums[Chunks], squares[Chunks];
    if (lane == 0) {
        sums[q]    = make_float4(sk, sr, sd, 0);
        squares[q] = make_float4(sv[0], sv[1], sv[2], sv[3]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float sk = 0, sr = 0, sd = 0, sv = 0;
#pragma unroll
        for (int i = 0; i < Chunks; i++) {
            sk += sums[i].x;
            sr += sums[i].y;
            sd += sums[i].z;
            const float4 v = squares[i];
            sv += v.x;
            sv += v.y;
            sv += v.z;
            sv += v.w;
        }
        const float inv_h = 1.0f / float(a.hidden);
        float gate, nsc;
        const float rk    = 1.0f / sqrtf(sk * inv_h + a.eps);
        const float rq    = 1.0f / sqrtf(sr * inv_h + a.eps);
        const float sc    = sd * rk * rq / sqrtf(float(a.hidden));
        const float sg    = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
        gate              = sigmoid(sg * sqrtf(fmaxf(fabsf(sc), 1e-6f)));
        nsc               = gate / sqrtf(gate * gate * (sv * inv_h) + a.eps);
        a.part[j * 4 + s] = make_float4(gate, nsc, 0, 0);
    }
}

// Later tiles use only gates and values from this call. The first
// three warps stage all nine old planes before replacing any of them:
// a short cut can shift a plane between different dilation residues.
__global__ void ple_capture_sweep(PostArgs a, const __grid_constant__ Qwen4PleCuts cuts) {
    constexpr int width = 32, steps = 6;
    const auto& group = cuts.rows[blockIdx.z];
    const int first = group.begin, n = group.end[group.count - 1];
    const int r = threadIdx.x / width, lane = threadIdx.x % width;
    const int c = blockIdx.x * width + lane, s = c / a.hidden, i = c % a.hidden;
    const int start = blockIdx.y * 3 * steps;
    if (start >= n) return;
    __shared__ float initial[9][width];
    if (start == 0) {
#pragma unroll
        for (int j = 0; j < 3; j++)
            initial[r + 3 * j][lane] = group.history[0][(r + 3 * j) * a.channels + c];
        __syncthreads();
    }
    const float wn       = a.norm_conv[c];
    const float4 weights = reinterpret_cast<const float4*>(a.conv)[c];
    auto value           = [&](int t) {
        return __bfloat162float(a.value[std::int64_t(first + t) * a.value_ld + i]);
    };
    auto normalized = [&](int t) {
        if (t < 0) return initial[9 + t][lane];
        return value(t) * a.part[(first + t) * 4 + s].y * wn;
    };
    const int t = start + r;
    float x[steps + 3];
#pragma unroll
    for (int j = 0; j < 3; j++) x[j] = normalized(t - 9 + 3 * j);
#pragma unroll
    for (int j = 0; j < steps; j++) {
        const int row = t + 3 * j;
        if (row < n) {
            const auto part = a.part[(first + row) * 4 + s];
            const float v   = value(row);
            x[j + 3]        = v * part.y * wn;
            float y         = weights.w * x[j + 3];
            y               = fmaf(weights.z, x[j + 2], y);
            y               = fmaf(weights.y, x[j + 1], y);
            y               = fmaf(weights.x, x[j], y);
            const auto at   = std::int64_t(first + row) * a.channels + c;
            a.r_out[at]     = a.r_in[at] + (v * part.x + y * sigmoid(y));
        }
    }
    if (start == 0) {
        for (int p = 0; p < group.count; p++) {
#pragma unroll
            for (int j = 0; j < 3; j++) {
                const int plane                          = r + 3 * j;
                group.history[p][plane * a.channels + c] = normalized(group.end[p] - 9 + plane);
            }
        }
    }
}

struct Piece{
 int first, len, src, dest;
};
int cap[2]{};
void init(){
 cudaDeviceProp p{};CUDA_CHECK(cudaGetDeviceProperties(&p,0));
 for(int i=0;i<2;++i){
   int resident=0;
   auto f=i?ple_post_kernel<false,8,true>:ple_post_kernel<false,8>;
   CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident,f,256,0));
   cap[i]=resident*p.multiProcessorCount;
 }
}
void reference(PostArgs a){
 auto kernel=a.T==1?ple_post_kernel<false,8,true>:ple_post_kernel<false,8>;
 int blocks=std::min(a.N*a.blocks,cap[a.T==1]);
 cudaLaunchAttribute cooperative{};
 cooperative.id=cudaLaunchAttributeCooperative;
 cooperative.val.cooperative=1;
 cudaLaunchConfig_t cfg{};
 cfg.gridDim=dim3(blocks);
 cfg.blockDim=dim3(256);
 cfg.stream=stream;
 cfg.attrs=&cooperative;
 cfg.numAttrs=1;
 CUDA_CHECK(cudaLaunchKernelEx(&cfg,kernel,a));
}
void test(int clients,int pieces,int width,int mode){
 const int hidden=2048, channels=8192, stride=10*channels;
 std::vector<Piece> seq;
 int N=0,groups=0,prev=-1,remain=pieces, longest=0;
 Qwen4PleCuts cuts{};
 for(int b=0;b<clients;++b){
   int count=std::min(3,remain-(clients-b-1));remain-=count;
   auto& g=cuts.rows[groups++];g.begin=N;g.count=count;
   int size=0;
   for(int j=0;j<count;++j){
     int n=mode%2?1+int(rng()%width):width;
     int pos=pieces-1-int(seq.size());
     seq.push_back({N,n,j?prev:-1,pos});
     N+=n;size+=n;g.end[j]=size;
     prev=pos;
   }
   longest=std::max(longest,size);
 }
 EXPECT(remain==0);
 cuts.count=groups;
 int pad=(mode&2)?2048:0, vpad=(mode&2)?8192:0;
 Mem<__nv_bfloat16> key((channels+pad)*N), value((hidden+vpad)*N);
 Mem<float> res(N*channels), out(N*channels), hist(stride*pieces), w(channels*7);
 Mem<float4> scratch(N*32);
 std::uniform_real_distribution<float> uniform(-1.f,1.f);
 for(auto& x:key.host)x=__float2bfloat16(uniform(rng));
 for(auto& x:value.host)x=__float2bfloat16(uniform(rng));
 for(auto& x:res.host)x=uniform(rng);
 for(auto& x:hist.host)x=uniform(rng);
 for(auto& x:w.host)x=uniform(rng);
 key.put();value.put();w.put();
 PostArgs p{};p.key=key.d;p.value=value.d;p.key_ld=channels+pad;p.value_ld=hidden+vpad;
 p.r_in=res.d;
 p.r_out=(mode&4)?out.d:res.d;
 p.norm_key=w.d;p.norm_query=w.d+channels;p.norm_conv=w.d+channels*2;p.conv=w.d+channels*3;
 p.eps=1.e-6f;p.state=hist.d;p.slot_stride=stride;p.part=scratch.d;
 p.T=N;p.N=N;p.B=1;p.channels=channels;p.hidden=hidden;p.chunks=8;p.blocks=32;
 int j=0;
 for(int g=0;g<cuts.count;g++)for(int i=0;i<cuts.rows[g].count;++i)cuts.rows[g].history[i]=hist.d+seq[j++].dest*stride;
 auto before=[&]{
   for(auto z:seq){
     PostArgs a=p;a.T=z.len;a.N=z.len;
     a.key+=z.first*p.key_ld;a.value+=z.first*p.value_ld;
     a.r_in+=z.first*channels;a.r_out+=z.first*channels;
     a.state=hist.d+z.dest*stride;
     if(z.src>=0) CUDA_CHECK(cudaMemcpyAsync(a.state,hist.d+z.src*stride,9*channels*sizeof(float),cudaMemcpyDeviceToDevice,stream));
     reference(a);
   }
 };
 auto after=[&]{
    ple_stream_kernel<8><<<N*4,256,0,stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
    ple_capture_sweep<<<dim3(channels/32,(longest+17)/18,cuts.count),96,0,stream>>>(p,cuts);
    CUDA_CHECK(cudaGetLastError());
 };
 auto reset=[&]{hist.put();res.put();out.put();};
 auto getout=[&]{return ((mode&4)?out:res).get();};
 auto check=[&](auto& want,auto got){
   if(memcmp(want.data(),got.data(),want.size()*sizeof(float))!=0){
    for(auto i=0u;i<want.size();i++)if(memcmp(&want[i],&got[i],4)) {
      fprintf(stderr,"mismatch clients=%d pieces=%d width=%d mode=%d column=%d c=%d %.9g != %.9g\n",clients,pieces,width,mode,i/channels,i%channels,want[i],got[i]);
      exit(3);
    }
   }
 };
 reset();before();finish();
 auto want=getout(),state=hist.get();
 reset();after();finish();
 check(want,getout());check(state,hist.get());
 for(int i=0;i<pieces;++i)EXPECT(memcmp(state.data()+i*stride+9*channels,hist.host.data()+i*stride+9*channels,channels*4)==0);
 // Time matching finite inputs in both arms. Out-of-place controls
 // retain a separate output buffer. Repeated in-place updates stay finite.
 auto us=std::max(3,std::min(32,1400/N));
 Mem<float> frozen_r(N*channels), frozen_s(stride*pieces);
 frozen_r.host=res.host; frozen_s.host=hist.host; frozen_r.put(); frozen_s.put();
 restart=[&]{ CUDA_CHECK(cudaMemcpyAsync(res.d,frozen_r.d,res.bytes(),cudaMemcpyDeviceToDevice,stream)); CUDA_CHECK(cudaMemcpyAsync(hist.d,frozen_s.d,hist.bytes(),cudaMemcpyDeviceToDevice,stream)); finish(); };
 run((mode&4)?"separate":"captured",pieces,width,mode*10+clients,before,after,us);restart={};
}
int main(){
 start();init();
 for(auto [b,n]:std::vector<std::pair<int,int>>{{1,2},{1,3},{2,3},{2,4},{3,6},{4,8}}){
   for(int w:{1,3,7,9,16,32,64,96,127})for(int mode:{0,1,2,3,4,7})test(b,n,w,mode);
 }
 stop();
}
