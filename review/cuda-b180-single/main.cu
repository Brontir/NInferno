#include "tim.cuh"
namespace op {
namespace pdl{
__device__ __forceinline__ void trigger_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

}
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }

// ninferno::ops - causal_conv1d kernel: depthwise causal k=4 with fused SiLU.
// SiLU is computed as x / (1 + exp(-x)) in fp32, with no polynomial approximation.





__device__ __forceinline__ void causal_conv1d_acc_pair(__nv_bfloat162 w, __nv_bfloat162 x,
                                                       float& acc0, float& acc1) {
    acc0 += __low2float(w) * __low2float(x);
    acc1 += __high2float(w) * __high2float(x);
}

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

// Small-T ordinary form parallelized across both channels and tokens. Each CTA owns one channel
// tile for the full sequence. Loading history into shared memory before any state publication makes
// the exact-alias state form safe without a second kernel.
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

// Four successive outputs reuse their taps and weights. Only tile zero
// consumes the incoming history for its channel pair. It can therefore
// publish the final three inputs even when the two states alias exactly.
template <class Output, bool Full = false>
__global__ void causal_conv1d_stripe_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                            const __nv_bfloat162* initial,
                                            __nv_bfloat162* final_state, Output out, int pairs,
                                            int T) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    const auto stride = static_cast<std::int64_t>(pairs);
    const int t       = blockIdx.y * 4;
    const auto* row   = x + t * stride + p;
    // Bound both addresses independently, even on speculative loads.
    const auto* past     = x + (t == 0 ? 0 : t - 3) * stride + p;
    const auto* previous = t == 0 ? initial + p : past;
    auto a               = previous[0];
    auto b               = previous[stride];
    auto c               = previous[2 * stride];
    const auto w0        = weight[p];
    const auto w1        = weight[p + stride];
    const auto w2        = weight[p + 2 * stride];
    const auto w3        = weight[p + 3 * stride];
    const auto column    = out.column(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto next = row[(Full || t + i < T ? i : 0) * stride];
        if (Full || t + i < T) {
            float lo = 0.0F, hi = 0.0F;
            causal_conv1d_acc_pair(w0, a, lo, hi);
            causal_conv1d_acc_pair(w1, b, lo, hi);
            causal_conv1d_acc_pair(w2, c, lo, hi);
            causal_conv1d_acc_pair(w3, next, lo, hi);
            *column.at(t + i) = __floats2bfloat162_rn(silu(lo), silu(hi));
            a                 = b;
            b                 = c;
            c                 = next;
        }
    }
    if (t == 0) {
#pragma unroll
        for (int i = 0; i < 3; ++i) final_state[i * stride + p] = x[(T - 3 + i) * stride + p];
    }
}

// Two tokens fit in one short, fully unrolled channel update. Each
// lane owns its entire channel, including both history reads and stores.
template <class Output>
__global__ void causal_conv1d_two_kernel(const __nv_bfloat16* x, const __nv_bfloat16* w,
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
    for (int t = 0; t < 2; ++t) {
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

template <class Output, bool Full = false, bool Release = false>
__global__ void qualified_stripe_kernel(const __nv_bfloat162* x, const __nv_bfloat162* weight,
                                            const __nv_bfloat162* initial,
                                            __nv_bfloat162* final_state, Output out, int pairs,
                                            int T) {
    if constexpr (Release) {
        if (threadIdx.x == 0) pdl::trigger_dependents();
    }
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= pairs) return;
    const auto stride = static_cast<std::int64_t>(pairs);
    const int t       = blockIdx.y * 4;
    const auto* row   = x + t * stride + p;
    // Bound both addresses independently, even on speculative loads.
    const auto* past     = x + (t == 0 ? 0 : t - 3) * stride + p;
    const auto* previous = t == 0 ? initial + p : past;
    auto a               = previous[0];
    auto b               = previous[stride];
    auto c               = previous[2 * stride];
    const auto w0        = weight[p];
    const auto w1        = weight[p + stride];
    const auto w2        = weight[p + 2 * stride];
    const auto w3        = weight[p + 3 * stride];
    const auto column    = out.column(p);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const auto next = row[(Full || t + i < T ? i : 0) * stride];
        if (Full || t + i < T) {
            float lo = 0.0F, hi = 0.0F;
            causal_conv1d_acc_pair(w0, a, lo, hi);
            causal_conv1d_acc_pair(w1, b, lo, hi);
            causal_conv1d_acc_pair(w2, c, lo, hi);
            causal_conv1d_acc_pair(w3, next, lo, hi);
            *column.at(t + i) = __floats2bfloat162_rn(silu(lo), silu(hi));
            a                 = b;
            b                 = c;
            c                 = next;
        }
    }
    if (t == 0) {
#pragma unroll
        for (int i = 0; i < 3; ++i) final_state[i * stride + p] = x[(T - 3 + i) * stride + p];
    }
}


}
using namespace op;
void block(int C,int T,bool alias) {
 int H=C<=5120?1024:2048,V=C-2*H;
 Buf<bf> x(size_t(C)*T),weight(4*C),init(C*3+16),state(C*3+16),out(size_t(C)*T+16);
 x.fillbf();weight.fillbf();init.fillbf();
 auto d=alias?init.d:state.d;
 auto q=out.d,k=q+H*T,v=k+H*T;
 using Map=op::detail::CausalConvSplitOutputRuntime<bf>;
 using Pairs=op::detail::CausalConvSplitOutputRuntime<b2>;
 Map om{q,k,v,H,H,V};Pairs pm{(b2*)q,(b2*)k,(b2*)v,H/2,H/2,V/2};
 Jobs fs;
 auto t=128;
 fs.push_back({"stock",[&]{causal_conv1d_smallt_kernel<<<(C+31)/32,dim3(32,T),0,ST>>>(x.d,weight.d,init.d,d,om,C,T,1);}});
 if(T==1)fs.push_back({"one",[&,t]{causal_conv1d_short_kernel<1><<<(C+t-1)/t,t,0,ST>>>(x.d,weight.d,init.d,d,om,C,true);}});
 else fs.push_back({"paired",[&]{
  dim3 grid((C/2+63)/64,(T+3)/4);
  #define PS (b2*)x.d,(b2*)weight.d,(b2*)init.d,(b2*)d,pm,C/2,T
  if(T%4)qualified_stripe_kernel<Pairs,false,true><<<grid,64,0,ST>>>(PS);
  else qualified_stripe_kernel<Pairs,true,true><<<grid,64,0,ST>>>(PS);
  #undef PS
 }});
 vector<bf> ref;
 auto verify=[&]{
  out.get();if(!alias)state.get();else CK(cudaMemcpy(state.cpu.data(),init.d,state.cpu.size()*2,cudaMemcpyDeviceToHost));
  if(ref.empty()){
   ref=out.cpu;
   for(int j=0;j<T*C;j+=max(1,T*C/2048)){
    int row=j/C,c=j%C;
    float f=0;
    for(int i=0;i<4;i++){int t=row+i-3;f=fmaf(float(weight.cpu[i*C+c]),float(t<0?init.cpu[(t+3)*C+c]:x.cpu[t*C+c]),f);}
    size_t off=c<H?row*H+c:(c<2*H?H*T+row*H+c-H:2*H*T+row*V+c-2*H);
    float y=f/(1+expf(-f));EQ(abs(float(ref[off])-y)<0.0041f*abs(y)+1e-6f,j);
   }
  }
  if(memcmp(ref.data(),out.cpu.data(),ref.size()*2)){
   for(int j=0;j<int(ref.size());++j)if(memcmp(&ref[j],&out.cpu[j],2)){
    fprintf(stderr,"mismatch %d ref=%f got=%f\n",j,float(ref[j]),float(out.cpu[j]));break;
   }exit(3);
  }
  for(int s=0;s<3;s++){int t=T+s-3;auto src=t<0?init.cpu.data()+(t+3)*C:x.cpu.data()+t*C;
   EQ(!memcmp(src,state.cpu.data()+s*C,2*C),s);
  }
  EQ(!memcmp(state.cpu.data()+3*C,alias?init.cpu.data()+3*C:out.cpu.data()+T*C,32),C);
 };
 auto name=T<=8?"history":T<=32?"stripe":T%4?"tail":"strip8";
 int n= T<=32?18:T<=256?8:T<=1024?3:2;
 bench(name,to_string(C)+"-"+to_string(T)+"-"+to_string(alias),fs,[&]{out.clear();state.clear();init.put();},verify,n,T<=256?4:2);
}
int main(int argc,char**argv){
 start(argc,argv);
 int sm=0;CK(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,0));for(int C:{8192,10240,6144,4096,4098,8194,12288,16384,10242})for(int T:{1,25,26,27,28,29,30,31,32})for(int a:{0,1})if(T==1||((C+31)/32>2*sm))block(C,T,a);
 finish();
}
