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

#include <cuda_bf16.h>
#include <cstring>
namespace pdl {
__device__ __forceinline__ void trigger_dependents(){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
 cudaTriggerProgrammaticLaunchCompletion();
#endif
}
}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
inline constexpr int kCausalConvChannelTile = 32;

// Every global load below that only one arm of a condition needs has an index that is valid
// whatever the condition (clamped to row 0 or channel 0), and the condition selects the value.
// The same holds for the shared history rows (row 0 when the position is past them). CUDA 12.8's
// sm_120a code evaluated such loads in the arm not taken: the state at row t past its three, the
// input at row -1 or -2, the history row t + 3; it faulted (cudaErrorIllegalAddress) where 13.1's
// did not.

namespace detail {

// Position p's value of one channel: the shared history row p + 3 before the chunk (p < 0), else
// row p of the chunk, whose rows start at `rows` (the channel's column already added). Both
// addresses are valid whatever p is (the note above); the condition selects the value.
__device__ __forceinline__ __nv_bfloat16
causal_conv_tap(const __nv_bfloat16 (&history)[3][kCausalConvChannelTile], int lane,
                const __nv_bfloat16* rows, std::int64_t C64, std::int32_t p) {
    const bool before = p < 0;
    return before ? history[before ? p + 3 : 0][lane]
                  : rows[static_cast<std::int64_t>(before ? 0 : p) * C64];
}

// One destination column resolved for a fixed row: the address of element (row,0) and the row
// count of the destination that owns it.
template <class Element>
struct CausalConvOutputColumn {
    Element* base;
    std::int32_t rows;

    __device__ __forceinline__ Element* at(std::int32_t t) const {
        return base + static_cast<std::int64_t>(t) * rows;
    }
};

// Output address map for a single contiguous [rows,T] destination. One destination admits any
// row count, so the leading dimension stays a runtime value. The pointer is not restrict: the
// entries that use this map do not establish that their destination is disjoint from x.
template <class Element>
struct CausalConvContiguousOutput {
    Element* out;
    std::int32_t rows;

    __device__ __forceinline__ CausalConvOutputColumn<Element> column(std::int64_t row) const {
        return {out + row, rows};
    }
};

// Output address map for three destinations partitioned by row (the model's q/k/v row counts, read
// at run time). Callers writing pairs pass halved row counts, which requires every boundary to be
// even. The two compares per element cost nothing measurable in these memory-bound kernels (r64:
// against the compile-time partitions of Qwen3.5 27B and 35B-A3B it replaced).
template <class Element>
struct CausalConvSplitOutputRuntime {
    Element* __restrict__ out0;
    Element* __restrict__ out1;
    Element* __restrict__ out2;
    std::int32_t rows0;
    std::int32_t rows1;
    std::int32_t rows2;

    __device__ __forceinline__ CausalConvOutputColumn<Element> column(std::int64_t row) const {
        if (row < rows0) { return {out0 + row, rows0}; }
        if (row < rows0 + rows1) { return {out1 + (row - rows0), rows1}; }
        return {out2 + (row - rows0 - rows1), rows2};
    }
};

} // namespace detail

template <class Output>
__global__ void causal_conv1d_smallt_kernel(const __nv_bfloat16* x, const __nv_bfloat16* weight,
                                            const __nv_bfloat16* conv_state_in,
                                            __nv_bfloat16* conv_state_out, Output out,
                                            std::int32_t C, std::int32_t T, int release) {
    __shared__ __nv_bfloat16 history[3][kCausalConvChannelTile];
    __shared__ __nv_bfloat16 weights[4][kCausalConvChannelTile];
    // release: the next kernel joins this one by PDL and waits for it before it reads anything
    // this kernel writes (the GDN decode recurrence); letting it launch now puts its state loads
    // under this kernel.
    if (release != 0 && threadIdx.x == 0 && threadIdx.y == 0) pdl::trigger_dependents();

    const std::int32_t lane = static_cast<std::int32_t>(threadIdx.x);
    const std::int32_t t    = static_cast<std::int32_t>(threadIdx.y);
    const std::int64_t c64  = static_cast<std::int64_t>(blockIdx.x) * kCausalConvChannelTile + lane;
    const std::int64_t C64  = static_cast<std::int64_t>(C);
    const bool valid        = c64 < C64;

    if (t == 0) {
        for (std::int32_t s = 0; s < 3; ++s) {
            history[s][lane] =
                valid ? conv_state_in[static_cast<std::int64_t>(s) * C64 + (valid ? c64 : 0)]
                      : __float2bfloat16(0.0f);
        }
        for (std::int32_t r = 0; r < 4; ++r) {
            weights[r][lane] = valid
                                   ? weight[static_cast<std::int64_t>(r) * C64 + (valid ? c64 : 0)]
                                   : __float2bfloat16(0.0f);
        }
    }
    __syncthreads();
    if (!valid) { return; }

    const std::int32_t p0 = t - 3;
    const std::int32_t p1 = t - 2;
    const std::int32_t p2 = t - 1;
    const __nv_bfloat16 x0   = detail::causal_conv_tap(history, lane, x + c64, C64, p0);
    const __nv_bfloat16 x1   = detail::causal_conv_tap(history, lane, x + c64, C64, p1);
    const __nv_bfloat16 x2   = detail::causal_conv_tap(history, lane, x + c64, C64, p2);
    const std::int64_t x_idx = static_cast<std::int64_t>(t) * C64 + c64;
    const __nv_bfloat16 x3   = x[x_idx];

    float acc = 0.0f;
    acc += __bfloat162float(weights[0][lane]) * __bfloat162float(x0);
    acc += __bfloat162float(weights[1][lane]) * __bfloat162float(x1);
    acc += __bfloat162float(weights[2][lane]) * __bfloat162float(x2);
    acc += __bfloat162float(weights[3][lane]) * __bfloat162float(x3);
    *out.column(c64).at(t) = __float2bfloat16_rn(silu(acc));

    if (t == 0) {
        for (std::int32_t s = 0; s < 3; ++s) {
            const std::int32_t pos = T - 3 + s;
            conv_state_out[static_cast<std::int64_t>(s) * C64 + c64] =
                detail::causal_conv_tap(history, lane, x + c64, C64, pos);
        }
    }
}

template <int Tokens, class Output>
__global__ void causal_conv1d_short_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w,
                                           const __nv_bfloat16* initial, __nv_bfloat16* states,
                                           Output out, int C, bool release) {
    if (release && threadIdx.x == 0) pdl::trigger_dependents();
    using Index   = std::int64_t;
    const Index c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    auto a = initial[c], b = initial[c + C], d = initial[c + 2LL * C];
    const auto w0 = w[c], w1 = w[C + c], w2 = w[2LL * C + c], w3 = w[3LL * C + c];
    const auto col = out.column(c);
#pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const auto next = x[t * Index(C) + c];
        float f         = 0.0F;
        f += __bfloat162float(w0) * __bfloat162float(a);
        f += __bfloat162float(w1) * __bfloat162float(b);
        f += __bfloat162float(w2) * __bfloat162float(d);
        f += __bfloat162float(w3) * __bfloat162float(next);
        *col.at(t) = __float2bfloat16_rn(silu(f));
        a          = b;
        b          = d;
        d          = next;
    }
    states[c]           = a;
    states[c + C]       = b;
    states[c + 2LL * C] = d;
}

// All windows are independent and one lane owns its entire channel.
// Loading the three history words before the stores allows exact alias.
struct CausalConvShortRows {
    struct Row {
        const __nv_bfloat16* source;
        __nv_bfloat16* destination;
        int begin, length;
    };

    Row rows[8];
};

__global__ void
causal_conv1d_joined_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w,
                            const __grid_constant__ CausalConvShortRows batch,
                            detail::CausalConvSplitOutputRuntime<__nv_bfloat16> out) {
    constexpr int channels = 8192;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const int c    = blockIdx.x * blockDim.x + threadIdx.x;
    const auto row = batch.rows[blockIdx.y];
    auto a = row.source[c], b = row.source[channels + c], d = row.source[2 * channels + c];
    const auto w0 = w[c], w1 = w[channels + c], w2 = w[2 * channels + c], w3 = w[3 * channels + c];
    const auto col = out.column(c);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        const int at = row.begin + (i < row.length ? i : 0);
        const auto v = x[at * channels + c];
        if (i < row.length) {
            float f = 0.0f;
            f += __bfloat162float(w0) * __bfloat162float(a);
            f += __bfloat162float(w1) * __bfloat162float(b);
            f += __bfloat162float(w2) * __bfloat162float(d);
            f += __bfloat162float(w3) * __bfloat162float(v);
            *col.at(at) = __float2bfloat16_rn(silu(f));
            a           = b;
            b           = d;
            d           = v;
        }
    }
    row.destination[c]                = a;
    row.destination[channels + c]     = b;
    row.destination[2 * channels + c] = d;
}

using BF=__nv_bfloat16;
struct CausalConvHistoryGrid {
    struct Prompt {
        const __nv_bfloat16* source;
        __nv_bfloat16* snapshots[3];
        int end[3];
        int count, begin;
    };

    Prompt prompts[8];
};

__global__ void
causal_conv1d_history_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w,
                             const __grid_constant__ CausalConvHistoryGrid grid,
                             detail::CausalConvSplitOutputRuntime<__nv_bfloat16> out) {
    constexpr int channels = 8192, steps = 8;
    if (threadIdx.x == 0) pdl::trigger_dependents();
    const auto& row = grid.prompts[blockIdx.y];
    const int c     = blockIdx.x * blockDim.x + threadIdx.x;
    const int at    = blockIdx.z * steps;
    const int n     = row.end[row.count - 1];
    if (at >= n) return;
    const auto* base = x + row.begin * channels + c;
    const auto read  = [&](int relative) {
        return relative < 0 ? row.source[(relative + 3) * channels + c] : base[relative * channels];
    };
    auto a = read(at - 3), b = read(at - 2), d = read(at - 1);
    const auto w0 = w[c], w1 = w[c + channels], w2 = w[c + 2 * channels], w3 = w[c + 3 * channels];
    const auto col = out.column(c);
#pragma unroll
    for (int j = 0; j < steps; j++) {
        const int t  = at + j;
        const auto v = base[(t < n ? t : 0) * channels];
        if (t < n) {
            float f = 0.f;
            f += __bfloat162float(w0) * __bfloat162float(a);
            f += __bfloat162float(w1) * __bfloat162float(b);
            f += __bfloat162float(w2) * __bfloat162float(d);
            f += __bfloat162float(w3) * __bfloat162float(v);
            *col.at(row.begin + t) = __float2bfloat16_rn(silu(f));
            a                      = b;
            b                      = d;
            d                      = v;
        }
    }
    // The histories are independent of every computed output. Only tile
    // zero sees any mutable input. Walk back so the first state can alias
    // the source, loading its three words before the stores.
    if (at == 0) {
        for (int p = row.count - 1; p >= 0; p--) {
            const auto end = row.end[p];
            const auto a0 = read(end - 3), b0 = read(end - 2), c0 = read(end - 1);
            auto* dst         = row.snapshots[p] + c;
            dst[0]            = a0;
            dst[channels]     = b0;
            dst[2 * channels] = c0;
        }
    }
}

void test(int count,int width,int mode){
 constexpr int C=8192;
 int offset=mode&4?2:0;
 std::vector<int> len(count*3),size(count);
 int N=0, maximum=0;
 for(int i=0;i<count;i++){
   size[i]=mode&2?1+(2*i+1)%3:2;
   int t=0;
   for(int j=0;j<size[i];j++){auto& n=len[3*i+j];n=mode&2?1+rng()%width:width;t+=n;}
   N+=t;maximum=std::max(maximum,t);
 }
 Mem<BF> inp(C*N+32),w(C*4+32),state(C*3*count*4+32),out(C*N+32);
 std::uniform_real_distribution<float> uniform(-1.f,1.f);
 for(auto* mem:{&inp,&w,&state})for(auto& x:mem->host)x=__float2bfloat16(uniform(rng));
 inp.put();w.put();
 auto* x=inp.d+offset;
 auto* weights=w.d+offset;
 detail::CausalConvSplitOutputRuntime<BF> outputs{out.d+offset,out.d+offset+2048*N,out.d+offset+4096*N,2048,2048,4096};
 auto initial=[&](int i){return state.d+offset+3*C*(count-1-i);};
 auto dest=[&](int i,int j){return j==0&&(mode&1)?initial(i):state.d+offset+3*C*(i+(j+1)*count);};
 auto before=[&]{
    int at=0;
    for(int i=0;i<count;i++)for(int j=0;j<size[i];j++){
      const auto n=len[3*i+j];const auto* prior=j==0?initial(i):dest(i,j-1);
      auto a=outputs;
      a.out0+=at*2048;a.out1+=at*2048;a.out2+=at*4096;
      if(n==1)causal_conv1d_short_kernel<1><<<C/128,128,0,stream>>>(x+at*C,weights,prior,dest(i,j),a,C,true);
      else if(n==2)causal_conv1d_short_kernel<2><<<C/64,64,0,stream>>>(x+at*C,weights,prior,dest(i,j),a,C,true);
      else causal_conv1d_smallt_kernel<<<C/32,dim3(32,n),0,stream>>>(x+at*C,weights,prior,dest(i,j),a,C,n,1);
      CUDA_CHECK(cudaGetLastError());at+=n;
    }
 };
 auto prior=[&]{
    for(int j=0;j<3;j++){
       CausalConvShortRows batch{};int live=0,at=0;
       for(int i=0;i<count;i++)for(int p=0;p<size[i];p++){
          if(p==j)batch.rows[live++]={j==0?initial(i):dest(i,j-1),dest(i,j),at,len[3*i+j]};
          at+=len[3*i+p];
       }
       if(!live)continue;
       causal_conv1d_joined_kernel<<<dim3(C/128,live),128,0,stream>>>(x,weights,batch,outputs);
       CUDA_CHECK(cudaGetLastError());
    }
 };
 auto after=[&]{
    CausalConvHistoryGrid grid{};
    int at=0;
    for(int i=0;i<count;i++){
       auto& r=grid.prompts[i];r.begin=at;r.source=initial(i);r.count=size[i];
       for(int j=0;j<size[i];j++){
           at+=len[3*i+j];r.end[j]=at-r.begin;r.snapshots[j]=dest(i,j);
       }
    }
    causal_conv1d_history_kernel<<<dim3(C/128,count,(maximum+7)/8),128,0,stream>>>(x,weights,grid,outputs);
    CUDA_CHECK(cudaGetLastError());
 };
 auto reset=[&]{state.put();out.put();};
 reset();before();finish();
 auto want=out.get(),hist=state.get();
 if(width<=8){
   reset();prior();finish();
   EXPECT(!memcmp(want.data(),out.get().data(),out.bytes()));
   EXPECT(!memcmp(hist.data(),state.get().data(),state.bytes()));
 }
 reset();after();finish();
 auto got=out.get(),gotstate=state.get();
 EXPECT(memcmp(want.data(),got.data(),out.bytes())==0);
 EXPECT(memcmp(hist.data(),gotstate.data(),state.bytes())==0);
 int at=0;
 for(int i=0;i<count;i++){
   auto h=state.host.data()+(initial(i)-state.d);
   auto value=[&](int row,int c){return double(__bfloat162float(row<0?h[(row+3)*C+c]:inp.host[offset+(at+row)*C+c]));};
   int length=0;
   for(int p=0;p<size[i];p++){
      length+=len[3*i+p];
      for(int c=0;c<C;c++)for(int t=0;t<3;t++)
        EXPECT(double(__bfloat162float(gotstate[(dest(i,p)-state.d)+C*t+c]))==value(length-3+t,c));
   }
   for(int t=0;t<length;t++)for(int c=0;c<C;c++){
       double f=0;
       for(int a=0;a<4;a++)f+=value(t-3+a,c)*double(__bfloat162float(w.host[offset+a*C+c]));
       double ref=f/(1+exp(-f));
       int j=c<2048?(at+t)*2048+c:c<4096?N*2048+(at+t)*2048+c-2048:N*4096+(at+t)*4096+c-4096;
       EXPECT(std::abs(double(__bfloat162float(got[offset+j]))-ref)<=0.004*std::abs(ref)+0.000002);
   }
   at+=length;
 }
 run(count>=4?"capture":"control",count,width,mode,before,after,20);
 if(width<=8)run("waves",count,width,mode,prior,after,20);
 if(count>=4)run("graph",count,width,mode,before,after,20,true);
}
int main(){
 start();
 for(int n:{1,2,4,6,8})for(int width:{1,2,3,7,8,11,17,25,32})for(int mode:{0,1,2,7})test(n,width,mode);
 stop();
}
